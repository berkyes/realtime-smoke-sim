// Smoke3D — 3D grid smoke on the GPU (three.js / WebGL2), same model as Smoke2D:
// Stable Fluids (semi-Lagrangian advection + pressure projection) with temperature buoyancy, smoke weight and
// vorticity confinement (Fedkiw, Stam & Jensen 2001).
//
// MAC (staggered) grid, like Smoke2D: cell c stores the velocity on its three LOWER faces — x = u on the face
// between c-x and c, y = v between c-y and c, z = w between c-z and c. (A collocated grid was tried first: its
// central-difference divergence doesn't match the 7-point pressure Laplacian, projection removed only ~30% of the
// divergence, and the leftover compression destroyed ~15% of the smoke per second.)
//
// The volume (NX × NY × NZ cells) lives in 2D "atlas" render targets: z-slices laid out as tiles, so every
// solver pass is ONE fullscreen draw (rendering into a real 3D texture would need one draw per slice per pass).
// Exact cell reads use texelFetch; continuous reads do a hardware bilinear lookup in the two nearest slices and
// mix them (positions are clamped to cell centres, so tiles never bleed into each other).
//
// Textures (RGBA half float): vel (u, v, w on the lower faces), scal (R density, G temperature), curl (xyz),
// force (vorticity confinement force, xyz), div (R), p (R).
// Solids: an R8 atlas built on the CPU from the level's 2D CollisionField extruded along z, the tank glass at
// zMin / zMax, and any extra solid predicate (the crate).
// Open air: the outermost layer of non-solid cells is outside air — pressure 0, smoke entering it is removed —
// so smoke can leave through the room under the board and the ceiling vent, and air can come in.
// For game logic the density is averaged along z on the GPU into a small NX × NY RGBA8 map and read back.
import * as THREE from 'three';

const NB6 = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

const COMMON = /* glsl */ `
precision highp float; precision highp int; precision highp sampler2D;
uniform ivec3 uN; uniform int uTX; uniform vec2 uAtlas;
uniform sampler2D tSolid;
uniform vec3 uBoxC, uBoxH, uBoxV; // moving obstacle (the crate): centre / half size in cells, velocity in m/s
const ivec3 X = ivec3(1, 0, 0), Y = ivec3(0, 1, 0), Z = ivec3(0, 0, 1);
// velocity of a solid cell: the crate's velocity inside its box, 0 for the static level. Faces between fluid and a
// solid carry that velocity, so a moving crate pushes the air and smoke instead of only blocking it.
vec3 solidVel(ivec3 c){ return all(lessThan(abs(vec3(c) + 0.5 - uBoxC), uBoxH)) ? uBoxV : vec3(0.0); }
ivec2 texOf(ivec3 c){ return ivec2((c.z % uTX) * uN.x + c.x, (c.z / uTX) * uN.y + c.y); }
bool inside(ivec3 c){ return all(greaterThanEqual(c, ivec3(0))) && all(lessThan(c, uN)); }
ivec3 cellOfFrag(){ ivec2 f = ivec2(gl_FragCoord.xy); int tx = f.x / uN.x, ty = f.y / uN.y; return ivec3(f.x - tx * uN.x, f.y - ty * uN.y, ty * uTX + tx); }
vec4 fetchC(sampler2D t, ivec3 c){ return texelFetch(t, texOf(clamp(c, ivec3(0), uN - 1)), 0); }
bool isSolid(ivec3 c){ return inside(c) && texelFetch(tSolid, texOf(c), 0).r > 0.5; } // outside the grid: not solid
bool isAir(ivec3 c){ return any(equal(c, ivec3(0))) || any(equal(c, uN - 1)); } // outer layer = outside air
// continuous sample at p (cell units, cell centres at i + 0.5): bilinear in-slice (hardware) + linear across slices
vec4 samp(sampler2D t, vec3 p){
  vec3 n = vec3(uN);
  vec2 xy = clamp(p.xy, vec2(0.5), n.xy - 0.5);
  float z = clamp(p.z - 0.5, 0.0, n.z - 1.0), z0 = floor(z);
  int k0 = int(z0), k1 = min(k0 + 1, uN.z - 1);
  vec2 o0 = vec2(float((k0 % uTX) * uN.x), float((k0 / uTX) * uN.y));
  vec2 o1 = vec2(float((k1 % uTX) * uN.x), float((k1 / uTX) * uN.y));
  return mix(texture(t, (o0 + xy) / uAtlas), texture(t, (o1 + xy) / uAtlas), z - z0);
}
// staggered velocity at p: u is stored at (i, j+.5, k+.5), v at (i+.5, j, k+.5), w at (i+.5, j+.5, k)
vec3 velAt(sampler2D t, vec3 p){ return vec3(samp(t, p + vec3(0.5, 0.0, 0.0)).x, samp(t, p + vec3(0.0, 0.5, 0.0)).y, samp(t, p + vec3(0.0, 0.0, 0.5)).z); }
// RK2 backtrace over k = dt / h
vec3 trace(sampler2D t, vec3 p, float k){ vec3 v = velAt(t, p); return p - k * velAt(t, p - 0.5 * k * v); }
out vec4 fragColor;
`;
const VERT = /* glsl */ `void main(){ gl_Position = vec4(position.xy, 0.0, 1.0); }`;
// source weight at p (cell units): an ellipsoid (1 − |d|²), or with uEBox a box-like slab (flat-topped in x and z,
// e.g. a fan across the whole tank floor). Needs uEPos, uERv (radii per axis), uEBox declared by the pass.
const SRCW = /* glsl */ `
    float srcW(vec3 p){
      vec3 d = (p - uEPos) / uERv;
      if (uEBox > 0.5) { vec3 q = d * d; q *= q; return max(0.0, 1.0 - q.x) * max(0.0, 1.0 - d.y * d.y) * max(0.0, 1.0 - q.z); }
      return 1.0 - dot(d, d);
    }`;
// trilinear scalar sample that ignores solid cells (renormalised weights). With uUseOld the solid state BEFORE the
// crate's last move is used (texture B): the cells the crate just took still hold their smoke and still count as
// open, so the smoke ahead of the crate (which flows at the crate's speed and traces back into them) is carried
// forward by the advection itself — the crate pushes the smoke instead of deleting it.
const SAMPFLUID = /* glsl */ `
    uniform float uUseOld;
    bool solidO(ivec3 cc, bool old){ vec4 s = texelFetch(tSolid, texOf(cc), 0); return (old ? s.b : s.r) > 0.5; }
    bool solidS(ivec3 cc){ return solidO(cc, uUseOld > 0.5); }
    vec2 sampFluidO(sampler2D t, vec3 p, bool old){
      vec3 q = clamp(p - 0.5, vec3(0.0), vec3(uN) - 1.0);
      ivec3 i0 = ivec3(floor(q)); vec3 f = q - vec3(i0);
      vec2 acc = vec2(0.0); float ws = 0.0;
      for (int k = 0; k < 8; k++) {
        ivec3 o = ivec3(k & 1, (k >> 1) & 1, k >> 2), cc = min(i0 + o, uN - 1);
        if (solidO(cc, old)) continue;
        vec3 wv = mix(1.0 - f, f, vec3(o));
        float w = wv.x * wv.y * wv.z;
        acc += w * texelFetch(t, texOf(cc), 0).xy; ws += w;
      }
      return ws > 1e-4 ? acc / ws : vec2(0.0);
    }
    vec2 sampFluid(sampler2D t, vec3 p){ return sampFluidO(t, p, uUseOld > 0.5); }`;
// every pass starts with the cell of this fragment (unused atlas tiles -> 0)
const CELL = /* glsl */ `ivec3 c = cellOfFrag(); if (c.z >= uN.z) { fragColor = vec4(0.0); return; }`;

const PASSES = {
  // velocity self-advection, per face component; faces touching a solid keep the solid's velocity.
  // uRK2 = 0 (phones): single-step (Euler) backtrace, about half the reads of the RK2 one; the smoke itself keeps RK2.
  advectVel: `
    uniform sampler2D tVel; uniform float uK, uRK2;
    vec3 traceV(vec3 p){ return uRK2 > 0.5 ? trace(tVel, p, uK) : p - uK * velAt(tVel, p); }
    void main(){ ${CELL}
      bool sc = isSolid(c);
      vec3 o = sc ? solidVel(c) : vec3(solidVel(c - X).x, solidVel(c - Y).y, solidVel(c - Z).z); // closed faces
      if (!sc && !isSolid(c - X)) o.x = samp(tVel, traceV(vec3(c) + vec3(0.0, 0.5, 0.5)) + vec3(0.5, 0.0, 0.0)).x;
      if (!sc && !isSolid(c - Y)) o.y = samp(tVel, traceV(vec3(c) + vec3(0.5, 0.0, 0.5)) + vec3(0.0, 0.5, 0.0)).y;
      if (!sc && !isSolid(c - Z)) o.z = samp(tVel, traceV(vec3(c) + vec3(0.5, 0.5, 0.0)) + vec3(0.0, 0.0, 0.5)).z;
      fragColor = vec4(o, 0.0);
    }`,
  // Density / temperature: MacCormack advection (Selle et al. 2008) in three passes —
  //   scalFwd:  â = A(a)            plain semi-Lagrangian step (RK2 backtrace)
  //   scalBack: ã = A⁻¹(â)          the same step run backwards on the result
  //   scalMac:  a' = â + (a − ã)/2  corrected by half the round-trip error, clamped to the range of the cells the
  //                                 forward step read from (no new extremes), then dissipation and the source.
  // Plain semi-Lagrangian lost ~10%/s of the smoke in this flow (interpolation is not conservative) and smears it.
  // Sampling skips solid cells, so walls (which store 0) don't eat the smoke pressed against them.
  scalFwd: `
    uniform sampler2D tVel, tScal; uniform float uK;
    ${'SAMPFLUID'}
    void main(){ ${CELL}
      if (isSolid(c) || isAir(c)) { fragColor = vec4(0.0); return; }
      fragColor = vec4(sampFluid(tScal, trace(tVel, vec3(c) + 0.5, uK)), 0.0, 0.0);
    }`,
  scalBack: `
    uniform sampler2D tVel, tScal; uniform float uK;
    ${'SAMPFLUID'}
    void main(){ ${CELL}
      if (isSolid(c) || isAir(c)) { fragColor = vec4(0.0); return; }
      fragColor = vec4(sampFluid(tScal, trace(tVel, vec3(c) + 0.5, -uK)), 0.0, 0.0);
    }`,
  scalMac: `
    uniform sampler2D tVel, tScal, tFwd; uniform float uK, uFade, uCool, uMac, uSrc, uDt;
    uniform vec3 uEPos, uERv; uniform float uED, uET, uEBox;
    ${SRCW}
    ${'SAMPFLUID'}
    void main(){ ${CELL}
      if (isSolid(c) || isAir(c)) { fragColor = vec4(0.0); return; } // outside air is clean
      vec3 p = vec3(c) + 0.5;
      // ã (the backward step on â) is only needed at this cell, so it is computed here instead of in its own pass
      // (one grid pass per step saved); â lives on the new solid state
      vec2 a = fetchC(tScal, c).xy, f = fetchC(tFwd, c).xy;
      vec2 b = uMac > 0.5 ? sampFluidO(tFwd, trace(tVel, p, -uK), false) : f;
      vec2 s = f + uMac * 0.5 * (a - b);
      // clamp to the min / max of the (fluid) cells around the forward backtrace point
      vec3 q = clamp(trace(tVel, p, uK) - 0.5, vec3(0.0), vec3(uN) - 1.0);
      ivec3 i0 = ivec3(floor(q));
      vec2 lo = vec2(1e9), hi = vec2(-1e9);
      for (int k = 0; k < 8; k++) {
        ivec3 cc = min(i0 + ivec3(k & 1, (k >> 1) & 1, k >> 2), uN - 1);
        if (solidS(cc)) continue; // (the old field, so the same solid state as the forward step)
        vec2 v = texelFetch(tScal, texOf(cc), 0).xy; lo = min(lo, v); hi = max(hi, v);
      }
      s = hi.x >= lo.x ? clamp(s, lo, hi) : f;
      s *= vec2(uFade, uCool);
      float w = srcW(p);
      if (w > 0.0) {
        // expansion source: the gas it adds mixes in at the source's own concentration, dρ/dt = q·(ρ_src − ρ)
        // (the advection above carries concentration along but cannot dilute; without this a clean-air fan
        // would 'expand' the surrounding smoke and create mass)
        s += (vec2(uED, uET) - s) * (1.0 - exp(-uDt * uSrc * w));
        float e = min(1.0, w * 1.6); s = max(s, vec2(uED, uET) * e); // smoke source: keep its core topped up
      }
      s = mix(s, vec2(0.0), lessThan(s, vec2(1e-4))); // flush tiny values
      fragColor = vec4(s, 0.0, 0.0);
    }`,
  // vorticity at cell centres (from face velocities averaged to the centres)
  curl: `
    uniform sampler2D tVel; uniform float uH;
    vec3 cv(ivec3 c){ vec3 a = fetchC(tVel, c).xyz; return 0.5 * (a + vec3(fetchC(tVel, c + X).x, fetchC(tVel, c + Y).y, fetchC(tVel, c + Z).z)); }
    void main(){ ${CELL}
      if (isSolid(c)) { fragColor = vec4(0.0); return; }
      vec3 L = cv(c - X), R = cv(c + X), B = cv(c - Y), T = cv(c + Y), K = cv(c - Z), F = cv(c + Z);
      fragColor = vec4(vec3(T.z - B.z - (F.y - K.y), F.x - K.x - (R.z - L.z), R.y - L.y - (T.x - B.x)) * (0.5 / uH), 0.0);
    }`,
  // vorticity confinement force at cell centres: ε·h·(N × ω), N = ∇|ω| / |∇|ω||
  vforce: `
    uniform sampler2D tCurl; uniform float uH, uEps;
    void main(){ ${CELL}
      if (isSolid(c) || uEps <= 0.0) { fragColor = vec4(0.0); return; }
      vec3 w = fetchC(tCurl, c).xyz;
      vec3 g = vec3(length(fetchC(tCurl, c + X).xyz) - length(fetchC(tCurl, c - X).xyz),
                    length(fetchC(tCurl, c + Y).xyz) - length(fetchC(tCurl, c - Y).xyz),
                    length(fetchC(tCurl, c + Z).xyz) - length(fetchC(tCurl, c - Z).xyz));
      fragColor = vec4(uEps * uH * cross(g / (length(g) + 1e-5), w), 0.0);
    }`,
  // buoyancy + smoke weight (v faces), vorticity force (centres -> faces), the jet, drag, speed cap
  forces: `
    uniform sampler2D tVel, tScal, tForce; uniform float uDt, uBuoy, uWeight, uDrag, uVmax;
    uniform vec3 uEPos, uJet, uERv; uniform float uEBox;
    ${SRCW}
    float ball(vec3 p){ return srcW(p); }
    void main(){ ${CELL}
      bool sc = isSolid(c);
      bool ou = !sc && !isSolid(c - X), ov = !sc && !isSolid(c - Y), ow = !sc && !isSolid(c - Z);
      vec3 v = fetchC(tVel, c).xyz;
      vec2 sa = fetchC(tScal, c).xy, sb = fetchC(tScal, c - Y).xy;
      v.y += uDt * 0.5 * (uBuoy * (sa.y + sb.y) - uWeight * (sa.x + sb.x));
      vec3 f = fetchC(tForce, c).xyz;
      v += uDt * 0.5 * (f + vec3(fetchC(tForce, c - X).x, fetchC(tForce, c - Y).y, fetchC(tForce, c - Z).z));
      float bu = ball(vec3(c) + vec3(0.0, 0.5, 0.5)), bv = ball(vec3(c) + vec3(0.5, 0.0, 0.5)), bw = ball(vec3(c) + vec3(0.5, 0.5, 0.0));
      if (bu > 0.0) v.x = mix(v.x, uJet.x, min(1.0, bu * 1.6));
      if (bv > 0.0) v.y = mix(v.y, uJet.y, min(1.0, bv * 1.6));
      if (bw > 0.0) v.z = mix(v.z, uJet.z, min(1.0, bw * 1.6));
      v = clamp(v * uDrag, vec3(-uVmax), vec3(uVmax));
      vec3 cs = sc ? solidVel(c) : vec3(solidVel(c - X).x, solidVel(c - Y).y, solidVel(c - Z).z); // closed faces
      fragColor = vec4(ou ? v.x : cs.x, ov ? v.y : cs.y, ow ? v.z : cs.z, 0.0);
    }`,
  // Viscosity: one Jacobi iteration of the implicit diffusion (I − ν·dt·∇²) u = u*, per velocity component on its
  // own faces: x = (u* + α·Σ neighbours) / (1 + 6α), α = ν·dt/h². Implicit, so stable at any viscosity. Faces
  // touching a solid keep their wall velocity (0, or the crate's) and act as no-slip walls for their neighbours.
  viscosity: `
    uniform sampler2D tX, tB; uniform float uA;
    void main(){ ${CELL}
      vec3 b = fetchC(tB, c).xyz; bool sc = isSolid(c);
      bool ou = !sc && !isSolid(c - X), ov = !sc && !isSolid(c - Y), ow = !sc && !isSolid(c - Z);
      vec3 s = fetchC(tX, c + X).xyz + fetchC(tX, c - X).xyz + fetchC(tX, c + Y).xyz
             + fetchC(tX, c - Y).xyz + fetchC(tX, c + Z).xyz + fetchC(tX, c - Z).xyz;
      vec3 x = (b + uA * s) / (1.0 + 6.0 * uA);
      fragColor = vec4(ou ? x.x : b.x, ov ? x.y : b.y, ow ? x.z : b.z, 0.0);
    }`,
  // divergence of interior cells (outer air layer and solids: 0), minus the wanted divergence q:
  // the source ball expands (q = uSrc·w, smoke pushes outward and floods the space, like a grenade smoke);
  // in a sealed region the rest of that region gives the volume back (q = −uSink), or the pressure has no solution
  divergence: `
    uniform sampler2D tVel; uniform float uH, uSrc, uSink, uEBox; uniform vec3 uEPos, uERv;
    ${SRCW}
    void main(){ ${CELL}
      if (isSolid(c) || isAir(c)) { fragColor = vec4(0.0); return; }
      vec3 a = fetchC(tVel, c).xyz;
      float d = fetchC(tVel, c + X).x - a.x + fetchC(tVel, c + Y).y - a.y + fetchC(tVel, c + Z).z - a.z;
      float w = max(0.0, srcW(vec3(c) + 0.5));
      float q = uSrc * w - (texelFetch(tSolid, texOf(c), 0).g > 0.5 ? uSink : 0.0);
      fragColor = vec4(d / uH - q, 0.0, 0.0, 0.0);
    }`,
  // one Jacobi iteration: p = (Σ open-neighbour p − h²·div) / #open; solid neighbours are closed faces (Neumann),
  // air cells hold p = 0 (Dirichlet).
  // The pressure texture also carries each cell's "open" flag in G (1 = not solid), written by this pass, so a
  // neighbour costs one read instead of two (pressure + solid mask). After the solids change (crate moved) the
  // flags are one iteration behind, which the next iterations correct.
  jacobi: `
    uniform sampler2D tP, tDiv; uniform float uH, uW;
    void main(){ ${CELL}
      bool sc = isSolid(c);
      if (sc || isAir(c)) { fragColor = vec4(0.0, sc ? 0.0 : 1.0, 0.0, 0.0); return; }
      float s = 0.0, n = 0.0;
      ivec3 nb[6] = ivec3[6](c + X, c - X, c + Y, c - Y, c + Z, c - Z);
      for (int i = 0; i < 6; i++) { vec2 q = fetchC(tP, nb[i]).xy; s += q.x * q.y; n += q.y; }
      // weighted Jacobi (ω = uW < 1): plain Jacobi's checkerboard error mode flips sign every iteration and,
      // warm-started from the last step, built up with odd iteration counts until the flow blew up
      float pj = n > 0.0 ? (s - uH * uH * fetchC(tDiv, c).x) / n : 0.0;
      fragColor = vec4(mix(fetchC(tP, c).x, pj, uW), 1.0, 0.0, 0.0);
    }`,
  // subtract the pressure gradient on every face between two non-solid cells (faces into solids stay 0)
  project: `
    uniform sampler2D tP, tVel; uniform float uH;
    void main(){ ${CELL}
      vec3 v = fetchC(tVel, c).xyz; bool sc = isSolid(c); float pc = fetchC(tP, c).x;
      // faces touching a solid keep that solid's velocity (0 for walls, the crate's velocity for the crate)
      vec3 cs = sc ? solidVel(c) : vec3(solidVel(c - X).x, solidVel(c - Y).y, solidVel(c - Z).z);
      if (c.x > 0) v.x = sc || isSolid(c - X) ? cs.x : v.x - (pc - fetchC(tP, c - X).x) / uH;
      if (c.y > 0) v.y = sc || isSolid(c - Y) ? cs.y : v.y - (pc - fetchC(tP, c - Y).x) / uH;
      if (c.z > 0) v.z = sc || isSolid(c - Z) ? cs.z : v.z - (pc - fetchC(tP, c - Z).x) / uH;
      fragColor = vec4(v, 0.0);
    }`,
  // render-only smoothing of density / temperature: a [1 2 1]³ blur that skips solids. Rendering straight from the
  // 8 cm grid showed faceted, stair-stepped edges (trilinear interpolation of a sharp field); the solver keeps the
  // sharp field, only what is drawn is smoothed.
  // uAll = 1: blur every cell including solids (used on the light volume, whose values inside walls must stay,
  // or the smoke would darken along them). Smoothing the light removes the voxel-grid creases its trilinear
  // interpolation printed onto the shading (a visible criss-cross on the coarse phone grid).
  smooth: `
    uniform sampler2D tScal; uniform float uAll;
    void main(){ ${CELL}
      vec2 acc = vec2(0.0); float ws = 0.0;
      if (uAll < 0.5 && isSolid(c)) {
        // render-only dilation: a solid cell takes the average of its fluid neighbours, so the drawn smoke reaches
        // one cell into walls and closed blocks (hidden behind their geometry). Without it the visible edge landed
        // anywhere from 0 to ~1 grid cell short of a block, depending on how the grid happened to line up with it,
        // leaving uneven dark gaps beside some blocks. (Physics and game logic read the raw field, not this one.)
        for (int k = 0; k < 27; k++) {
          ivec3 o = ivec3(k % 3, (k / 3) % 3, k / 9) - 1, cc = c + o;
          if (!inside(cc) || isSolid(cc)) continue;
          float w = (o.x == 0 ? 2.0 : 1.0) * (o.y == 0 ? 2.0 : 1.0) * (o.z == 0 ? 2.0 : 1.0);
          acc += w * fetchC(tScal, cc).xy; ws += w;
        }
        fragColor = vec4(ws > 0.0 ? acc / ws : vec2(0.0), 0.0, 0.0);
        return;
      }
      for (int k = 0; k < 27; k++) {
        ivec3 o = ivec3(k % 3, (k / 3) % 3, k / 9) - 1, cc = c + o;
        if (!inside(cc) || (uAll < 0.5 && isSolid(cc))) continue;
        float w = (o.x == 0 ? 2.0 : 1.0) * (o.y == 0 ? 2.0 : 1.0) * (o.z == 0 ? 2.0 : 1.0);
        acc += w * fetchC(tScal, cc).xy; ws += w;
      }
      fragColor = vec4(acc / ws, 0.0, 0.0);
    }`,
  // light reaching each cell from the sun direction (render only): march toward the light, Beer–Lambert.
  // uStride cells per sample over the same 40-cell reach (phones: 2, half the samples)
  light: `
    uniform sampler2D tScal; uniform vec3 uSun; uniform float uSigma, uH, uHeatDens, uHeatRef, uStride;
    void main(){ ${CELL}
      vec3 p = vec3(c) + 0.5; float sum = 0.0;
      int nSteps = int(40.0 / uStride);
      for (int i = 0; i < 40; i++) {
        if (i >= nSteps) break;
        p += uSun * uStride; if (any(lessThan(p, vec3(0.0))) || any(greaterThan(p, vec3(uN)))) break;
        vec2 s = samp(tScal, p).xy;
        sum += uStride * s.x * max(0.0, 1.0 + uHeatDens * (clamp(s.y / uHeatRef, 0.0, 2.0) - 1.0)); // same heat -> density as the renderer
      }
      fragColor = vec4(exp(-uSigma * sum * uH), 0.0, 0.0, 0.0);
    }`,
  zero: `void main(){ fragColor = vec4(0.0); }`,
  // density averaged / max along z into an NX × NY map (RGBA8) for the CPU (game logic, HUD)
  reduce: `
    uniform sampler2D tScal; uniform float uZFluid;
    void main(){
      ivec2 f = ivec2(gl_FragCoord.xy); float s = 0.0, m = 0.0;
      for (int k = 0; k < uN.z; k++) { float d = texelFetch(tScal, texOf(ivec3(f, k)), 0).x; s += d; m = max(m, d); }
      fragColor = vec4(clamp(s / uZFluid, 0.0, 1.0), clamp(m, 0.0, 1.0), 0.0, 1.0);
    }`,
};

export class Smoke3D {
  constructor(renderer, opts = {}) {
    this.renderer = renderer;
    const o = (this.o = Object.assign(
      {
        cell: 0.08,
        bounds: { x0: -2.7, y0: -1.2, x1: 2.8, y1: 8.2 },
        zMin: 0.05, zMax: 1.75, // tank glass (front / back)
        // Upside-down level: the smoke has to RISE (collect under the board, vent out through the top), so it is hot
        // and cools slowly, with no weight. Expansion and swirl as chosen by the user; slow fade, damped.
        // fade is much lower than in 2D: the smoke spreads through the tank's whole depth
        // (user-chosen defaults, 2026-11-16)
        buoyancy: 3.9, weight: 0, vorticity: 10, fade: 0, cooling: 0.1, drag: 1, // slow cooling: keeps its lift to vent
        expansion: 11.1, // m³/s of smoke volume pushed out of the source (the tank is ~29 m³)
        iterations: 60, maxSpeed: 8,
        viscosity: 0, // m²/s (off by default; > 0 = stylised thick smoke, air is ~1.5e-5): diffuses velocity, damps swirls
        viscIterations: 10, // Jacobi iterations of the implicit viscosity solve
        maccormack: true, // false = plain semi-Lagrangian scalar advection (for comparison)
      },
      opts
    ));
    const h = (this.h = o.cell), b = o.bounds;
    this.NX = Math.ceil((b.x1 - b.x0) / h); this.NY = Math.ceil((b.y1 - b.y0) / h);
    this.NZ = Math.ceil((o.zMax - o.zMin) / h) + 2; // + one glass cell on each side
    this.x0 = b.x0; this.y0 = b.y0; this.z0 = o.zMin - h;
    this.W = this.NX; this.H = this.NY; // 2D-compatible names (HUD)
    const { NX, NY, NZ } = this;
    this.TX = Math.max(1, Math.min(NZ, Math.ceil(Math.sqrt((NZ * NY) / NX))));
    this.TY = Math.ceil(NZ / this.TX);
    this.AW = this.TX * NX; this.AH = this.TY * NY;
    if (!renderer.extensions.has('EXT_color_buffer_float') && !renderer.extensions.has('EXT_color_buffer_half_float'))
      console.warn('Smoke3D: no float render targets on this device');

    const rt = () => new THREE.WebGLRenderTarget(this.AW, this.AH, {
      type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false,
    });
    this.vel = [rt(), rt()]; this.scal = [rt(), rt()]; this.p = [rt(), rt()];
    this.curlRT = rt(); this.forceRT = rt(); this.divRT = rt(); this.lightRT = rt(); this.smoothRT = rt(); this.lightSmoothRT = rt();
    this.mapRT = new THREE.WebGLRenderTarget(NX, NY, { type: THREE.UnsignedByteType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, depthBuffer: false });
    this.map = new Uint8Array(NX * NY * 4); // R = z-average density, G = z-max density (×255)

    // RGBA8 atlas: R = solid, G = in the sealed region around the source (where the expansion is given back),
    // B = solid state before the crate's last move (used by the next scalar advection, see SAMPFLUID)
    this.solidData = new Uint8Array(this.AW * this.AH * 4);
    this.solidTex = new THREE.DataTexture(this.solidData, this.AW, this.AH, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.solidTex.unpackAlignment = 1;
    this.solidTex.minFilter = this.solidTex.magFilter = THREE.NearestFilter;
    this.solid2 = new Uint8Array(NX * NY); // solid at the tank's mid depth (for column scans)
    this._seen = new Uint8Array(NX * NY * NZ); this._queue = new Int32Array(NX * NY * NZ);
    this._regionKey = '';

    // shared by every pass; the moving-box uniforms are refreshed each step from this.box
    this._boxU = { uBoxC: { value: new THREE.Vector3(-1e3, -1e3, -1e3) }, uBoxH: { value: new THREE.Vector3() }, uBoxV: { value: new THREE.Vector3() } };
    const common = { uN: { value: new THREE.Vector3(NX, NY, NZ) }, uTX: { value: this.TX }, uAtlas: { value: new THREE.Vector2(this.AW, this.AH) }, tSolid: { value: this.solidTex }, ...this._boxU };
    this.box = null; // moving obstacle { x, y, z, hw, hh, hd, vx, vy } (world units, m/s)
    const mk = (body) => {
      const uniforms = { ...common };
      for (const m of body.matchAll(/uniform\s+(\w+)\s+([^;]+);/g)) for (const name of m[2].split(',').map((s) => s.trim()))
        if (!(name in uniforms)) uniforms[name] = { value: m[1] === 'vec3' ? new THREE.Vector3() : m[1] === 'vec2' ? new THREE.Vector2() : m[1] === 'sampler2D' ? null : 0 };
      return new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms, vertexShader: VERT, fragmentShader: COMMON + body, depthTest: false, depthWrite: false });
    };
    this.mats = Object.fromEntries(Object.entries(PASSES).map(([k, v]) => [k, mk(v.replace('SAMPFLUID', SAMPFLUID))]));
    const tri = new THREE.BufferGeometry();
    tri.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    this.quad = new THREE.Mesh(tri, this.mats.zero);
    this.quad.frustumCulled = false;
    this.passScene = new THREE.Scene();
    this.passScene.add(this.quad);
    this.cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.emitters = [];
    this.frame = 0;
    this.sunDir = new THREE.Vector3(0.12, 1, 0.3).normalize();
    this.shadowSigma = 12;
    this._ePos = new THREE.Vector3(); this._jet = new THREE.Vector3();
    this.clear();
  }

  _pass(name, target, uniforms = {}) {
    const m = this.mats[name];
    for (const k in uniforms) m.uniforms[k].value = uniforms[k];
    this.quad.material = m;
    this.renderer.setRenderTarget(target);
    this.renderer.render(this.passScene, this.cam);
  }

  clear() {
    const r = this.renderer, prev = r.getRenderTarget();
    for (const t of [...this.vel, ...this.scal, ...this.p, this.curlRT, this.forceRT, this.divRT, this.lightRT, this.smoothRT, this.lightSmoothRT]) this._pass('zero', t);
    r.setRenderTarget(prev);
  }

  // Solid mask from the level's 2D field (extruded along z), the tank glass and extra(x, y, z) -> bool.
  setSolids(field, extra = null) {
    this._writeSolids(field, extra, 0, this.NX - 1, 0, this.NY - 1);
    const d = this.solidData;
    for (let t = 0; t < d.length; t += 4) d[t + 2] = d[t]; // a full rebuild: old = new
    this._pushPending = false;
    this._regionKey = ''; // the source region has to be found again
  }

  // Same, only for the cells inside a world rectangle (all depths): cheap enough to run every frame for a moving
  // crate. The source region is kept (a crate inside the tank can't connect or seal it).
  setSolidsRegion(field, extra, wx0, wy0, wx1, wy1) {
    const h = this.h, cl = (v, n) => Math.max(0, Math.min(n - 1, v));
    this._writeSolids(field, extra, cl(Math.floor((wx0 - this.x0) / h), this.NX), cl(Math.ceil((wx1 - this.x0) / h), this.NX),
      cl(Math.floor((wy0 - this.y0) / h), this.NY), cl(Math.ceil((wy1 - this.y0) / h), this.NY), true);
    this._pushPending = true; // the next step advects with the pre-move solid state (the crate pushes the smoke)
  }

  // snapshot: remember the old solid state in B first (unless the last move hasn't been advected yet, then B
  // already holds the state from before it and must stay)
  _writeSolids(field, extra, i0, i1, j0, j1, snapshot = false) {
    const snap = snapshot && !this._pushPending;
    const { NX, NY, NZ, TX, AW, h, x0, y0, z0, solidData, solid2, o } = this;
    const zMid = Math.min(NZ - 2, Math.max(1, Math.floor(((o.zMin + o.zMax) / 2 - z0) / h)));
    for (let j = j0; j <= j1; j++) {
      const y = y0 + (j + 0.5) * h;
      for (let i = i0; i <= i1; i++) {
        const x = x0 + (i + 0.5) * h, wall = field.sample(x, y) < 0;
        for (let k = 0; k < NZ; k++) {
          const z = z0 + (k + 0.5) * h;
          const s = wall || z < o.zMin || z > o.zMax || (extra && extra(x, y, z));
          const t = 4 * (((k / TX) | 0) * NY * AW + j * AW + (k % TX) * NX + i);
          if (snap) solidData[t + 2] = solidData[t];
          solidData[t] = s ? 255 : 0;
          if (k === zMid) solid2[j * NX + i] = s ? 1 : 0;
        }
      }
    }
    this.solidTex.needsUpdate = true;
  }

  _tex(i, j, k) { return ((k / this.TX) | 0) * this.NY * this.AW + j * this.AW + (k % this.TX) * this.NX + i; }

  // Flood-fill the open cells connected to the source cell. If the region reaches the outer air layer, the
  // expansion simply pushes air out of the domain (sink 0); if it is sealed (the closed tank), every cell of it
  // gives back an equal share of the volume. Marks the region in the G channel of the solid texture.
  _updateRegion(si, sj, sk) {
    const { NX, NY, NZ, solidData } = this, seen = this._seen, q = this._queue;
    seen.fill(0);
    for (let t = 1; t < solidData.length; t += 4) solidData[t] = 0;
    let n = 0, air = false, head = 0, tail = 0;
    // start from the source cell, or the nearest open cell if something solid (the dragged crate) covers it
    const open = (i, j, k) => i >= 0 && j >= 0 && k >= 0 && i < NX && j < NY && k < NZ && !solidData[4 * this._tex(i, j, k)];
    let found = open(si, sj, sk);
    for (let r = 1; r <= 8 && !found; r++)
      for (let dk = -r; dk <= r && !found; dk++) for (let dj = -r; dj <= r && !found; dj++) for (let di = -r; di <= r && !found; di++)
        if (open(si + di, sj + dj, sk + dk)) { si += di; sj += dj; sk += dk; found = true; }
    const start = (sk * NY + sj) * NX + si;
    if (found) { seen[start] = 1; q[tail++] = start; }
    while (head < tail) {
      const c = q[head++], i = c % NX, j = ((c / NX) | 0) % NY, k = (c / (NX * NY)) | 0;
      if (i === 0 || j === 0 || k === 0 || i === NX - 1 || j === NY - 1 || k === NZ - 1) { air = true; continue; } // outer air layer
      n++;
      solidData[4 * this._tex(i, j, k) + 1] = 255;
      for (const [di, dj, dk] of NB6) {
        const ii = i + di, jj = j + dj, kk = k + dk, cc = (kk * NY + jj) * NX + ii;
        if (seen[cc] || solidData[4 * this._tex(ii, jj, kk)]) continue;
        seen[cc] = 1; q[tail++] = cc;
      }
    }
    this.solidTex.needsUpdate = true;
    this.region = { cells: n, sealed: !air };
  }

  step(dt) {
    const o = this.o, h = this.h, r = this.renderer, prev = r.getRenderTarget();
    // the first active source: a smoke source (density > 0) or a fan ({ fan: true, density 0, rate m³/s of clean air })
    const e = this.emitters.find((x) => x.enabled && (x.density > 0 || x.fan)) || null;
    // source (cell units) + a little jet wobble so the plume isn't perfectly symmetric
    const ePos = this._ePos.set(-1e3, -1e3, -1e3), jet = this._jet.set(0, 0, 0);
    // source shape: radius (x), radiusY, radiusZ (default: radius) — an ellipsoid, or a flat box with e.box
    const eRv = (this._eRv ||= new THREE.Vector3(1, 1, 1)).set(1, 1, 1);
    const eBox = e && e.box ? 1 : 0;
    let eR = 1;
    if (e) {
      e.t = (e.t || 0) + dt;
      const wk = e.fan ? 0 : 1; // a fan blows straight
      const wob = (Math.sin(e.t * 7.3) * 0.12 + Math.sin(e.t * 3.1) * 0.08) * wk, wz = Math.sin(e.t * 5.1) * 0.15 * wk;
      const cw = Math.cos(wob), sw = Math.sin(wob);
      jet.set((e.dirX * cw - e.dirY * sw) * e.speed, (e.dirX * sw + e.dirY * cw) * e.speed, wz * e.speed);
      ePos.set((e.x - this.x0) / h, (e.y - this.y0) / h, ((e.z ?? (o.zMin + o.zMax) / 2) - this.z0) / h);
      eRv.set(e.radius / h, (e.radiusY ?? e.radius) / h, (e.radiusZ ?? e.radius) / h);
      eR = Math.max(eRv.x, eRv.y, eRv.z);
    }
    const K = dt / h;
    // moving obstacle -> cell units (half size + half a cell so the boundary cells of the crate are included)
    const bx = this.box, bu = this._boxU;
    if (bx) {
      bu.uBoxC.value.set((bx.x - this.x0) / h, (bx.y - this.y0) / h, (bx.z - this.z0) / h);
      bu.uBoxH.value.set(bx.hw / h + 0.5, bx.hh / h + 0.5, bx.hd / h + 0.5);
      bu.uBoxV.value.set(bx.vx || 0, bx.vy || 0, 0);
    } else bu.uBoxC.value.set(-1e3, -1e3, -1e3);
    this._pass('advectVel', this.vel[1], { tVel: this.vel[0].texture, uK: K, uRK2: o.rk2Velocity === false ? 0 : 1 });
    // MacCormack scalar advection; curlRT / forceRT are free until the force passes below, so they hold â and ã
    // If the crate moved since the last step, the forward step (and its clamp) reads the old field with the old
    // solid state, so the smoke in the cells it just took is carried forward instead of deleted (see SAMPFLUID).
    const V = this.vel[0].texture, S = this.scal[0].texture, useOld = this._pushPending ? 1 : 0;
    this._pushPending = false;
    this._pass('scalFwd', this.curlRT, { tVel: V, tScal: S, uK: K, uUseOld: useOld });
    this._pass('scalMac', this.scal[1], { // (includes the backward step, see the shader)
      tVel: V, tScal: S, tFwd: this.curlRT.texture, uK: K, uMac: o.maccormack ? 1 : 0, uUseOld: useOld,
      uFade: Math.exp(-o.fade * dt), uCool: Math.exp(-o.cooling * dt), uEPos: ePos, uERv: eRv, uEBox: eBox, uED: e ? e.density : 0, uET: e ? e.temperature : 0,
      uSrc: e ? this._src || 0 : 0, uDt: dt, // expansion rate from the previous step (computed below)
    });
    this.scal.reverse();
    this._pass('curl', this.curlRT, { tVel: this.vel[1].texture, uH: h });
    this._pass('vforce', this.forceRT, { tCurl: this.curlRT.texture, uH: h, uEps: o.vorticity });
    this._pass('forces', this.vel[0], {
      tVel: this.vel[1].texture, tScal: this.scal[0].texture, tForce: this.forceRT.texture, uDt: dt,
      uBuoy: o.buoyancy, uWeight: o.weight, uDrag: Math.exp(-o.drag * dt), uVmax: o.maxSpeed, uEPos: ePos, uJet: jet, uERv: eRv, uEBox: eBox,
    });
    // expansion: o.expansion m³/s out of the source ball (weights w = 1 − r²/R² over its open cells)
    // (the region is kept up to date whenever there is a source: it also tells the game when the tank vents)
    let src = 0, sink = 0;
    if (e) {
      const ci = Math.floor(ePos.x), cj = Math.floor(ePos.y), ck = Math.floor(ePos.z), key = `${ci},${cj},${ck}`;
      if (key !== this._regionKey) { this._updateRegion(ci, cj, ck); this._regionKey = key; }
    }
    const rate = e ? e.rate ?? o.expansion : 0; // a fan brings its own flow rate
    if (e && rate > 0) {
      const ci = Math.floor(ePos.x), cj = Math.floor(ePos.y), ck = Math.floor(ePos.z);
      // Σ of the source weights over its open cells (same profile as srcW in the shaders), per-axis extent
      let sw = 0;
      const Rx = Math.ceil(eRv.x), Ry = Math.ceil(eRv.y), Rz = Math.ceil(eRv.z);
      for (let k = ck - Rz; k <= ck + Rz; k++) for (let j = cj - Ry; j <= cj + Ry; j++) for (let i = ci - Rx; i <= ci + Rx; i++) {
        if (i < 1 || j < 1 || k < 1 || i >= this.NX - 1 || j >= this.NY - 1 || k >= this.NZ - 1 || this.solidData[4 * this._tex(i, j, k)]) continue;
        const dx = (i + 0.5 - ePos.x) / eRv.x, dy = (j + 0.5 - ePos.y) / eRv.y, dz = (k + 0.5 - ePos.z) / eRv.z;
        const w = eBox ? Math.max(0, 1 - dx ** 4) * Math.max(0, 1 - dy * dy) * Math.max(0, 1 - dz ** 4) : 1 - dx * dx - dy * dy - dz * dz;
        if (w > 0) sw += w;
      }
      const vol = h * h * h;
      if (sw > 0) src = rate / (sw * vol);
      if (sw > 0 && this.region.sealed && this.region.cells > 0) sink = rate / (this.region.cells * vol);
    }
    this._src = src;
    // viscosity (implicit, Jacobi): curlRT / forceRT are free again, they ping-pong the iterate; u* = vel[0]
    let velT = this.vel[0].texture;
    if (o.viscosity > 0 && o.viscIterations > 0) {
      const a = (o.viscosity * dt) / (h * h), rts = [this.curlRT, this.forceRT];
      for (let i = 0; i < o.viscIterations; i++) {
        this._pass('viscosity', rts[i & 1], { tX: velT, tB: this.vel[0].texture, uA: a });
        velT = rts[i & 1].texture;
      }
    }
    this._pass('divergence', this.divRT, { tVel: velT, uH: h, uEPos: ePos, uERv: eRv, uEBox: eBox, uSrc: src, uSink: sink });
    for (let i = 0; i < o.iterations; i++) {
      this._pass('jacobi', this.p[1], { tP: this.p[0].texture, tDiv: this.divRT.texture, uH: h, uW: 0.8 });
      this.p.reverse();
    }
    this._pass('project', this.vel[1], { tP: this.p[0].texture, tVel: velT, uH: h });
    this.vel.reverse();
    this.frame++;
    r.setRenderTarget(prev);
  }

  // render volumes (call once per rendered frame): smoothed density, then the light volume from it
  // smoothed density only (what the renderer draws): cheap, run on every frame the simulation stepped, so the smoke
  // moves at the full step rate even when the light volume is rebuilt only every few frames
  updateSmooth() {
    if (this._smoothedFrame === this.frame) return;
    const r = this.renderer, prev = r.getRenderTarget();
    this._pass('smooth', this.smoothRT, { tScal: this.scal[0].texture, uAll: 0 });
    this._smoothedFrame = this.frame;
    r.setRenderTarget(prev);
  }

  updateLight() {
    const r = this.renderer, prev = r.getRenderTarget();
    this.updateSmooth();
    this._pass('light', this.lightRT, { tScal: this.smoothRT.texture, uSun: this.sunDir, uSigma: this.shadowSigma, uH: this.h,
      uHeatDens: this.heatDens ?? 0, uHeatRef: this.heatRef ?? 1, uStride: this.lightStride || 1 });
    // optional: smooth the light volume too (phones: removes the voxel-grid criss-cross from the shading)
    if (this.smoothLight) this._pass('smooth', this.lightSmoothRT, { tScal: this.lightRT.texture, uAll: 1 });
    r.setRenderTarget(prev);
  }

  // z-averaged density map -> this.map (GPU -> CPU readback; keep it infrequent)
  readback() {
    const r = this.renderer, prev = r.getRenderTarget();
    this._pass('reduce', this.mapRT, { tScal: this.scal[0].texture, uZFluid: this.NZ - 2 });
    r.readRenderTargetPixels(this.mapRT, 0, 0, this.NX, this.NY, this.map);
    r.setRenderTarget(prev);
  }

  // Same, without stalling: the copy is queued on the GPU and this.map updates a frame or two later. The plain
  // readback() waits for the GPU to finish everything queued, which costs several ms per call on phones.
  readbackAsync() {
    if (this._readPending || this._disposed) return;
    const r = this.renderer, prev = r.getRenderTarget();
    this._pass('reduce', this.mapRT, { tScal: this.scal[0].texture, uZFluid: this.NZ - 2 });
    r.setRenderTarget(prev);
    const buf = (this._readBuf ||= new Uint8Array(this.map.length));
    this._readPending = true;
    r.readRenderTargetPixelsAsync(this.mapRT, 0, 0, this.NX, this.NY, buf).then(
      () => { if (!this._disposed) this.map.set(buf); this._readPending = false; },
      () => { this._readPending = false; });
    // three.js leaves its pixel-pack buffer bound while it waits; any plain readPixels meanwhile would silently
    // read zeros. Unbind it (three rebinds it itself before collecting the data).
    const gl = r.getContext();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
  }

  totalSmoke() { let s = 0; const m = this.map; for (let i = 0; i < m.length; i += 4) s += m[i]; return (s / 255) * this.h * this.h * (this.o.zMax - this.o.zMin); }

  // same contract as Smoke2D.layerColumns, on the z-averaged density
  layerColumns(x0, x1, yTop, yBot, out, thr = 0.12) {
    const cols = out.length, w = (x1 - x0) / cols, { NX, h, map, solid2 } = this, t = thr * 255;
    const jTop = Math.floor((yTop - this.y0) / h), jBot = Math.max(0, Math.floor((yBot - this.y0) / h));
    for (let k = 0; k < cols; k++) {
      const i = Math.floor((x0 + (k + 0.5) * w - this.x0) / h);
      let j = jTop;
      while (j > jBot && solid2[j * NX + i]) j--;
      const top = j;
      while (j > jBot && !solid2[j * NX + i] && map[(j * NX + i) * 4] >= t) j--;
      out[k] = j === top ? yTop : this.y0 + (j + 1) * h;
    }
    return out;
  }

  get scalTex() { return this.smoothRT.texture; } // what the renderer draws (smoothed by updateLight)
  get lightTex() { return (this.smoothLight ? this.lightSmoothRT : this.lightRT).texture; }

  dispose() {
    this._disposed = true;
    for (const t of [...this.vel, ...this.scal, ...this.p, this.curlRT, this.forceRT, this.divRT, this.lightRT, this.smoothRT, this.lightSmoothRT, this.mapRT]) t.dispose();
    this.solidTex.dispose();
    for (const m of Object.values(this.mats)) m.dispose();
  }
}
