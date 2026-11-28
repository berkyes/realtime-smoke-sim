// Volumetric renderer for Smoke3D (three.js / WebGL2).
// 1) the scene is rendered into sceneRT (colour + depth)
// 2) Smoke3D.updateLight() smooths the density for drawing and fills a light volume (transmittance toward the sun)
// 3) march pass -> smokeRT (premultiplied smoke colour, alpha = 1 − transmittance), optionally below full
//    resolution: each view ray is marched through the grid box, stopping at the scene depth, integrating
//    emission-absorption: per step  a = 1 − exp(−σ·density·ds), colour += Tr·a·(lit smoke + heat glow), Tr *= 1 − a.
//    Lit smoke = mix(shadow colour, smoke colour, ambient + light), with a two-lobe multiple-scattering
//    approximation so thick smoke isn't black inside.
//    Thickness: the density is remapped (smoothstep up to `edge`) so the core is opaque with a defined silhouette;
//    noise displaces the lookup (billows) and erodes only the thin edges into wisps (grenade-style smoke).
// 4) composite pass: a small depth-aware (bilateral) blur of smokeRT over the scene. It removes the per-pixel
//    speckle of the jittered ray starts and the 1–2 px stair-stepped silhouette, without bleeding smoke across
//    objects in front of it (taps at a different scene depth are ignored).
import * as THREE from 'three';

const TRI = () => {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
  return g;
};
const VERT = /* glsl */ `out vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }`;

export class SmokeVolume3D {
  constructor(renderer, camera, opts = {}) {
    this.renderer = renderer;
    this.camera = camera;
    this.o = Object.assign({ noiseTex: null }, opts);
    this.resScale = 1; // smoke render resolution relative to the screen
    this.quadCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.mat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        tDepth: { value: null }, tScal: { value: null }, tLight: { value: null }, tNoise: { value: this.o.noiseTex },
        uInvProj: { value: new THREE.Matrix4() }, uCamToWorld: { value: new THREE.Matrix4() }, uNear: { value: 1 }, uFar: { value: 100 },
        uN: { value: new THREE.Vector3(1, 1, 1) }, uTX: { value: 1 }, uAtlas: { value: new THREE.Vector2(1, 1) },
        uB0: { value: new THREE.Vector3() }, uH: { value: 0.08 }, uTime: { value: 0 },
        // user-chosen defaults (2026-11-16): soft volume (thick at 1, no erosion or billows), full self-shadow
        uSigma: { value: 3.1 }, uStep: { value: 0.5 }, uShadow: { value: 1 }, uAmb: { value: 0.3 }, uDetail: { value: 0 }, uGlow: { value: 0 },
        uEdge: { value: 1 }, uNoiseScale: { value: 4 }, uWarp: { value: 0 }, // warp in grid cells
        uTint: { value: 1 }, // colour by density: how far thin smoke shifts toward uThinColor
        uHeatDens: { value: 5 }, uHeatRef: { value: 1 }, // heat -> density: strength, temperature of normal density
        uHashJitter: { value: 0 }, // 1 (phones): white-noise ray jitter instead of interleaved gradient noise
        uFrameOff: { value: 0 }, // per-frame jitter rotation (temporal accumulation only)
        uThinColor: { value: new THREE.Color('#2bff00') },
        uColor: { value: new THREE.Color('#1a9900') }, uShadowColor: { value: new THREE.Color('#0f3800') }, uGlowColor: { value: new THREE.Color('#2a9e00') },
      },
      vertexShader: VERT,
      fragmentShader: /* glsl */ `
        precision highp float; precision highp int; precision highp sampler2D;
        #include <packing>
        uniform sampler2D tDepth, tScal, tLight, tNoise;
        uniform mat4 uInvProj, uCamToWorld; uniform float uNear, uFar;
        uniform ivec3 uN; uniform int uTX; uniform vec2 uAtlas; uniform vec3 uB0; uniform float uH, uTime;
        uniform float uSigma, uStep, uShadow, uAmb, uDetail, uGlow, uEdge, uNoiseScale, uWarp, uTint, uHeatDens, uHeatRef, uHashJitter, uFrameOff;
        uniform vec3 uColor, uShadowColor, uGlowColor, uThinColor;
        in vec2 vUv; out vec4 fragColor;
        vec4 samp(sampler2D t, vec3 p){
          vec3 n = vec3(uN);
          vec2 xy = clamp(p.xy, vec2(0.5), n.xy - 0.5);
          float z = clamp(p.z - 0.5, 0.0, n.z - 1.0), z0 = floor(z);
          int k0 = int(z0), k1 = min(k0 + 1, uN.z - 1);
          vec2 o0 = vec2(float((k0 % uTX) * uN.x), float((k0 / uTX) * uN.y));
          vec2 o1 = vec2(float((k1 % uTX) * uN.x), float((k1 / uTX) * uN.y));
          return mix(texture(t, (o0 + xy) / uAtlas), texture(t, (o1 + xy) / uAtlas), z - z0);
        }
        float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
        // irregular per-pixel random value (integer hash, precise on mobile GPUs). Interleaved gradient noise has a
        // regular diagonal structure meant to be averaged over frames; rendered once at half resolution (phones) it
        // showed as a criss-cross lattice. White-noise jitter leaves fine grain that the blend smooths away.
        float hash2(vec2 p){
          uvec2 q = uvec2(p);
          uint h = q.x * 1597334677u ^ q.y * 3812015801u;
          h = (h ^ (h >> 16u)) * 2246822519u; h ^= h >> 13u;
          return float(h & 0xffffu) / 65535.0;
        }
        void main(){
          vec4 v = uInvProj * vec4(vUv * 2.0 - 1.0, 1.0, 1.0);
          vec3 dirV = normalize(v.xyz / v.w);
          vec3 rd = normalize(mat3(uCamToWorld) * dirV), ro = uCamToWorld[3].xyz;
          float sceneT = -perspectiveDepthToViewZ(texture(tDepth, vUv).x, uNear, uFar) / max(-dirV.z, 1e-4);
          vec3 b1 = uB0 + vec3(uN) * uH;
          vec3 inv = 1.0 / rd, ta = (uB0 - ro) * inv, tb = (b1 - ro) * inv, tmn = min(ta, tb), tmx = max(ta, tb);
          float t0 = max(max(tmn.x, tmn.y), max(tmn.z, 0.0)), t1 = min(min(tmx.x, tmx.y), min(tmx.z, sceneT));
          if (t1 <= t0) { fragColor = vec4(0.0); return; }
          // ray-start jitter; with temporal accumulation it is rotated by the golden ratio every frame, so each pixel
          // walks through evenly spread offsets and the history averages the noise away
          float jit = fract((uHashJitter > 0.5 ? hash2(gl_FragCoord.xy) : ign(gl_FragCoord.xy)) + uFrameOff);
          float ds = uH * uStep, t = t0 + ds * jit;
          vec3 col = vec3(0.0); float Tr = 1.0;
          for (int i = 0; i < 400; i++) {
            if (t > t1) break;
            vec3 pw = ro + rd * t, pc = (pw - uB0) / uH;
            // pseudo-3D noise from two crossed planes of the noise texture, slowly drifting (skipped entirely when
            // neither edge erosion nor billows use it: two texture reads per step saved)
            float n1 = 0.5, n2 = 0.5;
            if (uDetail > 0.0 || uWarp > 0.0) {
              n1 = texture(tNoise, pw.xy * uNoiseScale + vec2(uTime * 0.015, -uTime * 0.05)).r;
              n2 = texture(tNoise, pw.zy * uNoiseScale * 1.37 + vec2(-uTime * 0.02, -uTime * 0.035)).g;
            }
            float nz = clamp(n1 + n2 - 0.5, 0.0, 1.0);
            // billows: read the density at a noise-displaced point, so the whole surface bulges in and out
            vec2 s = samp(tScal, pc + vec3(n1 - 0.5, n2 - 0.5, n1 + n2 - 1.0) * uWarp).xy;
            // heat -> density: hot smoke looks thick, cooling smoke thins out: ×(1 + k·(T/Tref − 1)), T/Tref ≤ 2, ≥ 0
            s.x *= max(0.0, 1.0 + uHeatDens * (clamp(s.y / uHeatRef, 0.0, 2.0) - 1.0));
            if (s.x > 0.002) {
              // erosion: thin smoke (edges) is eaten by the noise into wisps, the dense core stays solid
              float d = s.x - uDetail * uEdge * (1.0 - nz) * (1.0 - smoothstep(uEdge, uEdge * 3.0, s.x));
              // thickness remap: anything above uEdge is fully thick smoke; the ramp starts at 0 so the edge fades
              float th = smoothstep(0.0, uEdge, d);
              float a = 1.0 - exp(-uSigma * th * ds);
              float L = samp(tLight, pc).x;
              // two-lobe multiple-scattering approximation: the inside of a thick cloud isn't pitch black
              float Lms = 0.65 * L + 0.35 * sqrt(sqrt(L));
              float lit = clamp(uAmb + (1.0 - uAmb) * mix(1.0, Lms, uShadow), 0.0, 1.0);
              // colour by density: thin smoke shifts toward the thin-smoke colour (by uTint), the dense core keeps uColor
              float dn = clamp(s.x, 0.0, 1.0);
              vec3 base = mix(mix(uColor, uThinColor, uTint), uColor, dn * dn);
              vec3 c = mix(uShadowColor, base, lit) + uGlowColor * (s.y * s.y) * uGlow;
              col += Tr * a * c; Tr *= 1.0 - a;
              if (Tr < 0.01) break;
            }
            t += ds;
          }
          fragColor = vec4(col, 1.0 - Tr); // premultiplied
        }`,
      depthTest: false, depthWrite: false,
    });
    this.compMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        tScene: { value: null }, tDepth: { value: null }, tSmoke: { value: null }, uTexel: { value: new THREE.Vector2(1, 1) },
        uNear: { value: 1 }, uFar: { value: 100 }, uSoft: { value: 2 }, uDebug: { value: 0 },
        uTapR: { value: 2 }, // blur radius in taps: 2 = 5×5 (25 taps), 1 = 3×3 (9 taps)
        uCross: { value: 0 }, // 1 (phones): 4 diagonal bilinear taps instead of the square (cheap, isotropic)
        uSmokeTexel: { value: new THREE.Vector2(1, 1) },
      },
      vertexShader: VERT,
      fragmentShader: /* glsl */ `
        precision highp float;
        #include <packing>
        uniform sampler2D tScene, tDepth, tSmoke; uniform vec2 uTexel, uSmokeTexel; uniform float uNear, uFar, uSoft, uDebug, uCross; uniform int uTapR;
        in vec2 vUv; out vec4 fragColor;
        float viewZ(vec2 uv){ return -perspectiveDepthToViewZ(texture(tDepth, uv).x, uNear, uFar); }
        void main(){
          vec3 base = texture(tScene, vUv).rgb;
          vec4 s;
          // uCross 2 (phones, with temporal accumulation, which already removes the speckle): one bilinear tap, no
          // depth reads — the cheapest upsample of the half-resolution smoke
          if (uSoft < 0.05 || uCross > 1.5) s = texture(tSmoke, vUv);
          else if (uCross > 0.5) {
            // phones: 4 taps on the diagonals, each at a corner between smoke texels so the hardware's bilinear
            // filter averages 2×2 texels per tap -> an isotropic 3×3 tent for 4 reads. (A 5-tap plus smeared the
            // dither along the axes into a visible criss-cross.) Depth-aware like the full blur.
            float zc = viewZ(vUv); vec4 acc = vec4(0.0); float ws = 0.0;
            vec2 o = 0.5 * max(uSoft * 0.5, 1.0) * uSmokeTexel;
            for (int k = 0; k < 4; k++) {
              vec2 uv = vUv + o * vec2(k == 0 || k == 2 ? -1.0 : 1.0, k < 2 ? -1.0 : 1.0);
              float dz = (viewZ(uv) - zc) / zc, w = exp(-dz * dz * 2000.0) + 1e-4;
              acc += w * texture(tSmoke, uv); ws += w;
            }
            s = acc / ws;
          } else {
            // (2·uTapR+1)² Gaussian over ±uSoft screen pixels; taps at a different scene depth (an object edge) are dropped
            float zc = viewZ(vUv); vec4 acc = vec4(0.0); float ws = 0.0;
            float sp = uSoft / float(uTapR); // tap spacing: the blur keeps the same width with fewer taps
            for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) {
              if (abs(i) > uTapR || abs(j) > uTapR) continue;
              vec2 uv = vUv + vec2(float(i), float(j)) * sp * uTexel;
              float dz = (viewZ(uv) - zc) / zc;
              float w = exp(-float(i * i + j * j) * 1.0 / float(uTapR * uTapR) - dz * dz * 2000.0);
              acc += w * texture(tSmoke, uv); ws += w;
            }
            s = acc / ws;
          }
          vec3 c = uDebug > 0.5 ? mix(base, vec3(1.0, 0.2, 0.1), s.a) : base * (1.0 - s.a) + s.rgb;
          fragColor = linearToOutputTexel(vec4(c, 1.0));
        }`,
      depthTest: false, depthWrite: false,
    });
    // temporal accumulation (phones): blend this frame's smoke into a running history so the ray-jitter noise
    // averages out over ~uKeep frames. The history is clamped to the range of the current frame's 3×3
    // neighbourhood, so anything that really changed (moving crate, fast smoke, camera) can't leave a trail.
    this.accMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: { tCur: { value: null }, tHist: { value: null }, // uNew: weight of the new frame (0.1 ≈ the last ~10 frames: with the 1.5-cell march, 0.2 left a visible
        // shimmer; 0.1 is as smooth as a 1-cell march at no cost); uClip: allowed spread in std. deviations (lower = less trail)
        uNew: { value: 0.1 }, uFirst: { value: 1 }, uClip: { value: 0.75 },
        // uSpatial 0.5: the new frame always comes in half-smoothed by its 3×3 mean, fully where the history was
        // clipped (uRejBlur). Venting at 40 fps: 4× less grain at the moving edges, closer to a clean render, no more trail.
        uSpatial: { value: 0.5 }, uRejBlur: { value: 1 } },
      vertexShader: VERT,
      fragmentShader: /* glsl */ `
        precision highp float;
        uniform sampler2D tCur, tHist; uniform float uNew, uFirst, uClip, uSpatial, uRejBlur;
        in vec2 vUv; out vec4 fragColor;
        void main(){
          ivec2 p = ivec2(gl_FragCoord.xy), mx = textureSize(tCur, 0) - 1;
          vec4 c = texelFetch(tCur, p, 0);
          if (uFirst > 0.5) { fragColor = c; return; }
          // mean and spread of the 3×3 neighbourhood; the history may differ from the mean by uClip standard
          // deviations (variance clipping: tighter than min/max, so changes are followed quickly)
          vec4 m1 = vec4(0.0), m2 = vec4(0.0);
          for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) {
            vec4 s = texelFetch(tCur, clamp(p + ivec2(i, j), ivec2(0), mx), 0);
            m1 += s; m2 += s * s;
          }
          m1 /= 9.0; m2 /= 9.0;
          vec4 sd = sqrt(max(m2 - m1 * m1, 0.0)) * uClip + 0.004;
          vec4 hRaw = texelFetch(tHist, p, 0), h = clamp(hRaw, m1 - sd, m1 + sd);
          // where the history had to be clipped (fast-moving smoke, e.g. thin edges while venting) the frames can't
          // average the ray noise, so the new frame comes in pre-smoothed: its 3×3 mean (already fetched) instead of
          // the raw pixel. uSpatial: always-on share of that smoothing.
          float rej = clamp(length(hRaw - h) / (length(sd) + 1e-3), 0.0, 1.0);
          vec4 cur = mix(c, m1, max(uSpatial, rej * uRejBlur));
          fragColor = mix(h, cur, uNew);
        }`,
      depthTest: false, depthWrite: false,
    });
    this.accQuad = new THREE.Mesh(TRI(), this.accMat);
    this.accQuad.frustumCulled = false;
    this.accScene = new THREE.Scene();
    this.accScene.add(this.accQuad);
    this.temporal = false;
    this.quad = new THREE.Mesh(TRI(), this.mat);
    this.quad.frustumCulled = false;
    this.marchScene = new THREE.Scene();
    this.marchScene.add(this.quad);
    this.compQuad = new THREE.Mesh(TRI(), this.compMat);
    this.compQuad.frustumCulled = false;
    this.compScene = new THREE.Scene();
    this.compScene.add(this.compQuad);
    this._w = 1; this._h = 1;
    this.setSize(1, 1);
  }

  setSize(w, h) {
    this._w = w; this._h = h;
    const pr = this.renderer.getPixelRatio(), W = Math.max(1, Math.floor(w * pr)), H = Math.max(1, Math.floor(h * pr));
    this.sceneRT?.dispose(); this.smokeRT?.dispose(); this.histRT?.forEach((t) => t.dispose()); this.histRT = null;
    const depth = new THREE.DepthTexture(W, H);
    depth.type = THREE.UnsignedIntType;
    this.sceneRT = new THREE.WebGLRenderTarget(W, H, { depthTexture: depth, depthBuffer: true, samples: 0 });
    this.sceneRT.texture.colorSpace = THREE.SRGBColorSpace;
    const s = this.resScale;
    this.smokeRT = new THREE.WebGLRenderTarget(Math.max(1, Math.round(W * s)), Math.max(1, Math.round(H * s)), {
      type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false,
    });
    this.mat.uniforms.tDepth.value = depth;
    const cu = this.compMat.uniforms;
    cu.tScene.value = this.sceneRT.texture; cu.tDepth.value = depth; cu.tSmoke.value = this.smokeRT.texture;
    cu.uTexel.value.set(1 / W, 1 / H);
    cu.uSmokeTexel.value.set(1 / this.smokeRT.width, 1 / this.smokeRT.height);
  }

  setResolution(scale) { if (scale !== this.resScale) { this.resScale = scale; this.setSize(this._w, this._h); } }

  update(sim, time) {
    this.sim = sim;
    const u = this.mat.uniforms, cam = this.camera;
    u.uN.value.set(sim.NX, sim.NY, sim.NZ); u.uTX.value = sim.TX; u.uAtlas.value.set(sim.AW, sim.AH);
    u.uB0.value.set(sim.x0, sim.y0, sim.z0); u.uH.value = sim.h; u.uTime.value = time;
    cam.updateMatrixWorld();
    u.uInvProj.value.copy(cam.projectionMatrixInverse);
    u.uCamToWorld.value.copy(cam.matrixWorld);
    u.uNear.value = this.compMat.uniforms.uNear.value = cam.near;
    u.uFar.value = this.compMat.uniforms.uFar.value = cam.far;
  }

  render(scene) {
    const r = this.renderer, sim = this.sim;
    // profiling (?prof): this.prof accumulates GPU-synced ms per stage
    const P = this.prof, gl = P && r.getContext();
    const mark = (k) => { if (!P) return; gl.finish(); const t = performance.now(); P[k] = (P[k] || 0) + t - P._t; P._t = t; };
    if (P) { gl.finish(); P._t = performance.now(); }
    if (this.shadowSigma != null) sim.shadowSigma = this.shadowSigma;
    sim.heatDens = this.mat.uniforms.uHeatDens.value; sim.heatRef = this.mat.uniforms.uHeatRef.value; // same in the light pass
    sim.lightStride = this.lightStride || 1; sim.smoothLight = !!this.smoothLight;
    // smoothed density + light volume: every lightEvery-th frame (phones: every 2nd, lighting changes slowly),
    // always right away for a new simulation
    this._frame = (this._frame || 0) + 1;
    if (sim !== this._litSim || this._frame % (this.lightEvery || 1) === 0) { sim.updateLight(); this._litSim = sim; }
    else sim.updateSmooth(); // the drawn density follows every simulation step (else the smoke looks low-fps)
    mark('light');
    const u = this.mat.uniforms;
    u.tScal.value = sim.scalTex; u.tLight.value = sim.lightTex;
    r.setRenderTarget(this.sceneRT);
    r.render(scene, this.camera);
    mark('scene');
    const cc = r.getClearColor(new THREE.Color()), ca = r.getClearAlpha();
    r.setClearColor(0x000000, 0);
    this._jf = ((this._jf || 0) + 1) % 1024;
    u.uFrameOff.value = this.temporal ? (this._jf * 0.6180339887) % 1 : 0;
    r.setRenderTarget(this.smokeRT);
    r.render(this.marchScene, this.quadCam);
    mark('march');
    let smokeTex = this.smokeRT.texture;
    if (this.temporal) {
      if (!this.histRT) {
        const mk = () => new THREE.WebGLRenderTarget(this.smokeRT.width, this.smokeRT.height, {
          type: THREE.HalfFloatType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false,
        });
        this.histRT = [mk(), mk()]; this._histFresh = true;
      }
      const [read, write] = this.histRT, a = this.accMat.uniforms;
      a.tCur.value = this.smokeRT.texture; a.tHist.value = read.texture;
      a.uFirst.value = this._histFresh || sim !== this._histSim ? 1 : 0;
      this._histFresh = false; this._histSim = sim;
      r.setRenderTarget(write);
      r.render(this.accScene, this.quadCam);
      this.histRT = [write, read];
      smokeTex = write.texture;
      mark('accum');
    }
    this.compMat.uniforms.tSmoke.value = smokeTex;
    r.setClearColor(cc, ca);
    r.setRenderTarget(null);
    r.render(this.compScene, this.quadCam);
    mark('blend');
  }
}
