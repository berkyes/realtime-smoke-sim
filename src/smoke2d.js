// Smoke2D — lightweight 2D grid smoke for playable ads.
// Stam 1999 "Stable Fluids" (semi-Lagrangian advection + pressure projection) with the smoke model of
// Fedkiw, Stam & Jensen 2001 (temperature buoyancy, smoke weight, vorticity confinement).
//
// MAC (staggered) grid: u lives on vertical cell faces, v on horizontal faces, density d and temperature T at
// cell centres. Solids come from the level's CollisionField (negative = solid), sampled at cell centres; faces
// touching a solid cell or the domain edge are closed (zero normal velocity).
// Step order (Bridson): advect everything with the divergence-free velocity -> sources -> forces -> project.
// Engine agnostic: no three.js dependency. Units are world units (1 ≈ 1 m), y up. Fixed-size typed arrays.

export class Smoke2D {
  constructor(opts = {}) {
    const o = (this.o = Object.assign(
      {
        cell: 0.05, // grid cell size (world units)
        bounds: { x0: -2.7, y0: -1.2, x1: 2.8, y1: 8.2 },
        substeps: 1,
        buoyancy: 3, // upward acceleration per unit temperature (m/s²)
        weight: 0.25, // downward acceleration per unit density (m/s²): cooled smoke slowly sinks
        vorticity: 2, // vorticity confinement (keeps the curls the grid would smear out)
        fade: 0.03, // density dissipation per second
        cooling: 0.6, // temperature dissipation per second
        drag: 0, // velocity damping per second
        iterations: 30, // pressure solve iterations (red-black SOR, warm-started)
        viscosity: 0, // m²/s (off by default; > 0 = stylised thick smoke, air is ~1.5e-5): diffuses velocity, damps swirls
        viscIterations: 10, // Gauss–Seidel iterations of the implicit viscosity solve
        sor: 1.7, // over-relaxation factor
        maxSpeed: 8,
      },
      opts
    ));
    const b = o.bounds, h = (this.h = o.cell);
    const W = (this.W = Math.ceil((b.x1 - b.x0) / h)), H = (this.H = Math.ceil((b.y1 - b.y0) / h));
    this.x0 = b.x0; this.y0 = b.y0;
    const n = W * H, nu = (W + 1) * H, nv = W * (H + 1);
    this.u = new Float32Array(nu); this.u2 = new Float32Array(nu);
    this.v = new Float32Array(nv); this.v2 = new Float32Array(nv);
    this.d = new Float32Array(n); this.d2 = new Float32Array(n);
    this.T = new Float32Array(n); this.T2 = new Float32Array(n);
    this.p = new Float32Array(n); this.div = new Float32Array(n);
    this.uc = new Float32Array(n); this.vc = new Float32Array(n); // cell-centre velocity (vorticity pass)
    this.curl = new Float32Array(n); this.fx = new Float32Array(n); this.fy = new Float32Array(n);
    this.solid = new Uint8Array(n);
    this.uOpen = new Uint8Array(nu); this.vOpen = new Uint8Array(nv);
    this.nOpen = new Uint8Array(n); // open faces per cell (pressure stencil size)
    this.emitters = [];
    this.box = null; // moving obstacle, see _boxFaces
    this._tx = 0; this._ty = 0; this._s1 = 0; this._s2 = 0;
    this.field = null;
    this._updateFaces();
  }

  // ---------------------------------------------------------------- level
  // Rebuild the solid mask from a CollisionField plus an optional extra(x, y) -> bool (e.g. the crate); call after
  // the level changed (e.g. a hex was cleared). Cells that turn from solid to open start empty and still.
  // Cells that turn solid keep their smoke until the next advection, which still samples the old solid state: the
  // smoke ahead of a moving crate traces back into them and is carried forward (the crate pushes it, nothing is lost).
  setSolids(field, extra = null) {
    this.field = field;
    const { W, H, h, x0, y0, solid, d, T, p } = this;
    if (!this._useOld) (this._solidOld ||= new Uint8Array(W * H)).set(solid); // state before this change
    for (let j = 0; j < H; j++) {
      const y = y0 + (j + 0.5) * h;
      for (let i = 0; i < W; i++) {
        const x = x0 + (i + 0.5) * h, c = j * W + i, s = field.sample(x, y) < 0 || (extra && extra(x, y)) ? 1 : 0;
        if (s !== solid[c]) p[c] = 0;
        if (!s && solid[c]) { d[c] = 0; T[c] = 0; } // freed cells start empty
        solid[c] = s;
      }
    }
    this._useOld = true;
    this._updateFaces();
    this._solidVer = (this._solidVer || 0) + 1;
  }

  // true if the open cells connected to (x, y) reach the domain edge (outside air) — e.g. the tank vents.
  // Flood fill, cached until the solids change.
  reachesAir(x, y) {
    let c0 = this.cellIndex(x, y);
    const key = `${this._solidVer}:${c0}`;
    if (key === this._airKey) return this._air;
    const { W, H, solid, h } = this;
    // if something solid (the dragged crate) covers the point, start from the nearest open cell
    for (let r = 1; r <= 8 && c0 >= 0 && solid[c0]; r++)
      for (let dj = -r; dj <= r; dj++) for (let di = -r; di <= r; di++) {
        const c = this.cellIndex(x + di * h, y + dj * h);
        if (c >= 0 && !solid[c]) { c0 = c; dj = di = r + 1; }
      }
    let air = false;
    if (c0 >= 0 && !solid[c0]) {
      const seen = (this._seen ||= new Uint8Array(W * H)), q = (this._q ||= new Int32Array(W * H));
      seen.fill(0);
      let head = 0, tail = 0;
      seen[c0] = 1; q[tail++] = c0;
      while (head < tail) {
        const c = q[head++], i = c % W, j = (c / W) | 0;
        if (i === 0 || j === 0 || i === W - 1 || j === H - 1) { air = true; break; }
        for (const n of [c - 1, c + 1, c - W, c + W]) if (!seen[n] && !solid[n]) { seen[n] = 1; q[tail++] = n; }
      }
    }
    this._airKey = key; this._air = air;
    return air;
  }

  // Face flags. A face is open when both cells beside it are free. Faces on the domain edge are open when the
  // cell inside is free: the domain edge is outside air at rest pressure (smoke can leave, air can come in).
  _updateFaces() {
    const { W, H, solid, uOpen, vOpen, nOpen, u, v } = this, W1 = W + 1;
    for (let j = 0; j < H; j++)
      for (let i = 0; i <= W; i++) {
        const k = j * W1 + i, L = i > 0 ? !solid[j * W + i - 1] : true, R = i < W ? !solid[j * W + i] : true;
        const o = L && R ? 1 : 0;
        uOpen[k] = o; if (!o) u[k] = 0;
      }
    for (let j = 0; j <= H; j++)
      for (let i = 0; i < W; i++) {
        const k = j * W + i, Bm = j > 0 ? !solid[(j - 1) * W + i] : true, Tp = j < H ? !solid[j * W + i] : true;
        const o = Bm && Tp ? 1 : 0;
        vOpen[k] = o; if (!o) v[k] = 0;
      }
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) {
        const c = j * W + i;
        nOpen[c] = solid[c] ? 0 : uOpen[j * W1 + i] + uOpen[j * W1 + i + 1] + vOpen[c] + vOpen[c + W];
      }
  }

  clear() { for (const a of [this.u, this.v, this.d, this.T, this.p]) a.fill(0); }

  // ---------------------------------------------------------------- stepping
  step(dt) {
    const n = this.o.substeps, h = dt / n;
    for (let s = 0; s < n; s++) this._substep(h);
  }

  _substep(dt) {
    this._advect(dt);
    for (let e = 0; e < this.emitters.length; e++) this.emitters[e].apply(this, dt);
    this._forces(dt);
    this._viscosity(dt);
    this._boxFaces();
    this._project();
  }

  // Viscosity: implicit diffusion (I − ν·dt·∇²) u = u*, Gauss–Seidel on the open faces of each component;
  // closed faces (walls) keep their velocity and act as no-slip boundaries. Stable at any viscosity.
  _viscosity(dt) {
    const o = this.o;
    if (!(o.viscosity > 0) || !(o.viscIterations > 0)) return;
    const { W, H, h, u, v, uOpen, vOpen } = this, W1 = W + 1, a = (o.viscosity * dt) / (h * h), inv = 1 / (1 + 4 * a);
    const u0 = (this._u0 ||= new Float32Array(u.length)), v0 = (this._v0 ||= new Float32Array(v.length));
    u0.set(u); v0.set(v);
    for (let it = 0; it < o.viscIterations; it++) {
      for (let j = 0; j < H; j++)
        for (let i = 0; i <= W; i++) {
          const f = j * W1 + i;
          if (!uOpen[f]) continue;
          const s = (i > 0 ? u[f - 1] : u[f]) + (i < W ? u[f + 1] : u[f]) + (j > 0 ? u[f - W1] : u[f]) + (j < H - 1 ? u[f + W1] : u[f]);
          u[f] = (u0[f] + a * s) * inv;
        }
      for (let j = 0; j <= H; j++)
        for (let i = 0; i < W; i++) {
          const f = j * W + i;
          if (!vOpen[f]) continue;
          const s = (i > 0 ? v[f - 1] : v[f]) + (i < W - 1 ? v[f + 1] : v[f]) + (j > 0 ? v[f - W] : v[f]) + (j < H ? v[f + W] : v[f]);
          v[f] = (v0[f] + a * s) * inv;
        }
    }
  }

  // Moving obstacle (this.box = { x, y, hw, hh, vx, vy }, world units, m/s): closed faces next to its solid cells
  // carry its velocity instead of 0, so the pressure solve pushes the air and smoke out of its way.
  _boxFaces() {
    const b = this.box;
    if (!b || (!b.vx && !b.vy)) return;
    const { W, H, h, x0, y0, solid, u, v, uOpen, vOpen } = this, W1 = W + 1;
    const i0 = Math.max(0, Math.floor((b.x - b.hw - x0) / h) - 1), i1 = Math.min(W - 1, Math.ceil((b.x + b.hw - x0) / h) + 1);
    const j0 = Math.max(0, Math.floor((b.y - b.hh - y0) / h) - 1), j1 = Math.min(H - 1, Math.ceil((b.y + b.hh - y0) / h) + 1);
    const inBox = (i, j) => i >= 0 && j >= 0 && i < W && j < H && solid[j * W + i] &&
      Math.abs(x0 + (i + 0.5) * h - b.x) < b.hw + h && Math.abs(y0 + (j + 0.5) * h - b.y) < b.hh + h;
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1 + 1; i++) {
        const f = j * W1 + i;
        if (!uOpen[f] && (inBox(i - 1, j) || inBox(i, j))) u[f] = b.vx || 0;
      }
    for (let j = j0; j <= j1 + 1; j++)
      for (let i = i0; i <= i1; i++) {
        const f = j * W + i;
        if (!vOpen[f] && (inBox(i, j - 1) || inBox(i, j))) v[f] = b.vy || 0;
      }
  }

  // ---------------------------------------------------------------- sampling (positions in cell units)
  // velocity at (X, Y) -> this._s1, this._s2
  _vel(X, Y) {
    this._s1 = bilerp(this.u, this.W + 1, this.H, X, Y - 0.5);
    this._s2 = bilerp(this.v, this.W, this.H + 1, X - 0.5, Y);
  }
  // RK2 backtrace from (X, Y) over k = dt / h -> this._tx, this._ty
  _trace(X, Y, k) {
    this._vel(X, Y);
    const mx = X - 0.5 * k * this._s1, my = Y - 0.5 * k * this._s2;
    this._vel(mx, my);
    this._tx = X - k * this._s1; this._ty = Y - k * this._s2;
  }
  // density and temperature at (X, Y), ignoring solid cells (no dark halo along walls) -> this._s1, this._s2
  _sampleScalars(X, Y) {
    const W = this.W, H = this.H, s = this._useOld ? this._solidOld : this.solid;
    let gx = X - 0.5, gy = Y - 0.5;
    if (gx < 0) gx = 0; else if (gx > W - 1) gx = W - 1;
    if (gy < 0) gy = 0; else if (gy > H - 1) gy = H - 1;
    let i = gx | 0, j = gy | 0;
    if (i > W - 2) i = W - 2; if (j > H - 2) j = H - 2;
    const tx = gx - i, ty = gy - j, k = j * W + i;
    const w00 = s[k] ? 0 : (1 - tx) * (1 - ty), w10 = s[k + 1] ? 0 : tx * (1 - ty);
    const w01 = s[k + W] ? 0 : (1 - tx) * ty, w11 = s[k + W + 1] ? 0 : tx * ty;
    const sw = w00 + w10 + w01 + w11;
    if (sw < 1e-4) { this._s1 = this._s2 = 0; return; }
    const d = this.d, T = this.T, inv = 1 / sw;
    this._s1 = (d[k] * w00 + d[k + 1] * w10 + d[k + W] * w01 + d[k + W + 1] * w11) * inv;
    this._s2 = (T[k] * w00 + T[k + 1] * w10 + T[k + W] * w01 + T[k + W + 1] * w11) * inv;
  }

  // ---------------------------------------------------------------- advection
  _advect(dt) {
    const { W, H, u, v, u2, v2, uOpen, vOpen, solid, d2, T2, o } = this, W1 = W + 1, k = dt / this.h;
    for (let j = 0; j < H; j++)
      for (let i = 0; i <= W; i++) {
        const f = j * W1 + i;
        if (!uOpen[f]) { u2[f] = 0; continue; }
        this._trace(i, j + 0.5, k);
        u2[f] = bilerp(u, W1, H, this._tx, this._ty - 0.5);
      }
    for (let j = 0; j <= H; j++)
      for (let i = 0; i < W; i++) {
        const f = j * W + i;
        if (!vOpen[f]) { v2[f] = 0; continue; }
        this._trace(i + 0.5, j, k);
        v2[f] = bilerp(v, W, H + 1, this._tx - 0.5, this._ty);
      }
    const fd = Math.exp(-o.fade * dt), fT = Math.exp(-o.cooling * dt);
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) {
        const c = j * W + i;
        if (solid[c]) { d2[c] = 0; T2[c] = 0; continue; }
        this._trace(i + 0.5, j + 0.5, k);
        this._sampleScalars(this._tx, this._ty);
        // flush tiny values to 0: decaying floats otherwise go denormal and the CPU slows down several-fold
        const dv = this._s1 * fd, tv = this._s2 * fT;
        d2[c] = dv < 1e-5 ? 0 : dv; T2[c] = tv < 1e-5 ? 0 : tv;
      }
    [this.u, this.u2] = [u2, u]; [this.v, this.v2] = [v2, v];
    [this.d, this.d2] = [d2, this.d]; [this.T, this.T2] = [T2, this.T];
    this._useOld = false; // the old solid state has been used once (cells that turned solid are now empty)
  }

  // ---------------------------------------------------------------- forces
  _forces(dt) {
    const { W, H, u, v, d, T, uOpen, vOpen, solid, uc, vc, curl, fx, fy, o } = this, W1 = W + 1, h = this.h;
    // buoyancy (hot rises, dense smoke is heavy), sampled at cell centres, applied on horizontal faces
    const kb = o.buoyancy * dt, kw = o.weight * dt;
    for (let j = 1; j < H; j++)
      for (let i = 0; i < W; i++) {
        const f = j * W + i;
        if (!vOpen[f]) continue;
        const a = f - W, b = f; // cells below / above the face
        v[f] += 0.5 * (kb * (T[a] + T[b]) - kw * (d[a] + d[b]));
      }
    // vorticity confinement: push along N × ω, N = ∇|ω| / |∇|ω||
    const eps = o.vorticity;
    if (eps > 0) {
      for (let j = 0; j < H; j++)
        for (let i = 0; i < W; i++) {
          const c = j * W + i;
          uc[c] = 0.5 * (u[j * W1 + i] + u[j * W1 + i + 1]);
          vc[c] = 0.5 * (v[c] + v[c + W]);
        }
      const inv2h = 0.5 / h;
      curl.fill(0);
      for (let j = 1; j < H - 1; j++)
        for (let i = 1; i < W - 1; i++) {
          const c = j * W + i;
          if (solid[c]) continue;
          curl[c] = (vc[c + 1] - vc[c - 1] - uc[c + W] + uc[c - W]) * inv2h;
        }
      fx.fill(0); fy.fill(0);
      const ke = eps * h;
      for (let j = 1; j < H - 1; j++)
        for (let i = 1; i < W - 1; i++) {
          const c = j * W + i;
          if (solid[c]) continue;
          const gx = Math.abs(curl[c + 1]) - Math.abs(curl[c - 1]), gy = Math.abs(curl[c + W]) - Math.abs(curl[c - W]);
          const l = Math.sqrt(gx * gx + gy * gy) + 1e-5, w = curl[c];
          fx[c] = ke * (gy / l) * w; fy[c] = -ke * (gx / l) * w;
        }
      for (let j = 0; j < H; j++)
        for (let i = 1; i < W; i++) { const f = j * W1 + i; if (uOpen[f]) u[f] += dt * 0.5 * (fx[j * W + i - 1] + fx[j * W + i]); }
      for (let j = 1; j < H; j++)
        for (let i = 0; i < W; i++) { const f = j * W + i; if (vOpen[f]) v[f] += dt * 0.5 * (fy[f - W] + fy[f]); }
    }
    // drag + speed cap
    const damp = Math.exp(-o.drag * dt), vm = o.maxSpeed;
    for (let f = 0; f < u.length; f++) { const x = u[f] * damp; u[f] = x > vm ? vm : x < -vm ? -vm : x > -1e-6 && x < 1e-6 ? 0 : x; }
    for (let f = 0; f < v.length; f++) { const x = v[f] * damp; v[f] = x > vm ? vm : x < -vm ? -vm : x > -1e-6 && x < 1e-6 ? 0 : x; }
  }

  // ---------------------------------------------------------------- pressure projection
  // Solves Σ_open (p_nb - p_c) = div_c (p in velocity units, absorbs dt/ρh), then u -= ∇p on open faces.
  // Open faces on the domain edge lead to outside air with p = 0 (counted in the stencil, contribute nothing).
  _project() {
    const { W, H, u, v, p, div, uOpen, vOpen, nOpen, o } = this, W1 = W + 1;
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) {
        const c = j * W + i;
        div[c] = nOpen[c] ? u[j * W1 + i + 1] - u[j * W1 + i] + v[c + W] - v[c] : 0;
      }
    const w = o.sor;
    for (let it = 0; it < o.iterations; it++)
      for (let color = 0; color < 2; color++)
        for (let j = 0; j < H; j++) {
          const r = j * W1;
          for (let i = (j + color) & 1; i < W; i += 2) {
            const c = j * W + i, n = nOpen[c];
            if (!n) continue;
            let s = 0;
            if (i > 0 && uOpen[r + i]) s += p[c - 1];
            if (i < W - 1 && uOpen[r + i + 1]) s += p[c + 1];
            if (j > 0 && vOpen[c]) s += p[c - W];
            if (j < H - 1 && vOpen[c + W]) s += p[c + W];
            p[c] += w * ((s - div[c]) / n - p[c]);
          }
        }
    for (let j = 0; j < H; j++) {
      const r = j * W1, c = j * W;
      for (let i = 1; i < W; i++) { const f = r + i; if (uOpen[f]) u[f] -= p[c + i] - p[c + i - 1]; }
      if (uOpen[r]) u[r] -= p[c]; // left edge (outside p = 0)
      if (uOpen[r + W]) u[r + W] += p[c + W - 1]; // right edge
    }
    for (let j = 1; j < H; j++)
      for (let i = 0; i < W; i++) { const f = j * W + i; if (vOpen[f]) v[f] -= p[f] - p[f - W]; }
    for (let i = 0; i < W; i++) {
      if (vOpen[i]) v[i] -= p[i]; // bottom edge
      if (vOpen[H * W + i]) v[H * W + i] += p[(H - 1) * W + i]; // top edge
    }
  }

  // ---------------------------------------------------------------- queries
  cellIndex(x, y) {
    const i = Math.floor((x - this.x0) / this.h), j = Math.floor((y - this.y0) / this.h);
    return i < 0 || j < 0 || i >= this.W || j >= this.H ? -1 : j * this.W + i;
  }
  densityAt(x, y) { this._sampleScalars((x - this.x0) / this.h, (y - this.y0) / this.h); return this._s1; }
  totalSmoke() { let s = 0; const d = this.d; for (let c = 0; c < d.length; c++) s += d[c]; return s * this.h * this.h; }
  maxVelocity() { let m = 0; for (const a of [this.u, this.v]) for (let f = 0; f < a.length; f++) m = Math.max(m, Math.abs(a[f])); return m; }
  // remaining divergence (RMS over open cells) — how well the pressure solve converged
  residual() {
    const { W, H, u, v, nOpen } = this, W1 = W + 1;
    let s = 0, n = 0;
    for (let j = 0; j < H; j++)
      for (let i = 0; i < W; i++) {
        const c = j * W + i;
        if (!nOpen[c]) continue;
        const dv = u[j * W1 + i + 1] - u[j * W1 + i] + v[c + W] - v[c];
        s += dv * dv; n++;
      }
    return Math.sqrt(s / Math.max(n, 1));
  }

  // Smoke layer under a ceiling: per column, scan down from yTop and return the y where the smoke
  // (density >= thr) first stops. The layer bottom is yTop where there's no smoke, yBot if it reaches the floor.
  layerColumns(x0, x1, yTop, yBot, out, thr = 0.12) {
    const cols = out.length, w = (x1 - x0) / cols, { W, h, d, solid } = this;
    const jTop = Math.floor((yTop - this.y0) / h), jBot = Math.max(0, Math.floor((yBot - this.y0) / h));
    for (let k = 0; k < cols; k++) {
      const i = Math.floor((x0 + (k + 0.5) * w - this.x0) / h);
      let j = jTop;
      while (j > jBot && solid[j * W + i]) j--; // skip the ceiling
      const top = j;
      while (j > jBot && !solid[j * W + i] && d[j * W + i] >= thr) j--;
      out[k] = j === top ? yTop : this.y0 + (j + 1) * h;
    }
    return out;
  }
}

// bilinear sample of an nx × ny array at fractional index (gx, gy), clamped to the array
function bilerp(a, nx, ny, gx, gy) {
  if (gx < 0) gx = 0; else if (gx > nx - 1) gx = nx - 1;
  if (gy < 0) gy = 0; else if (gy > ny - 1) gy = ny - 1;
  let i = gx | 0, j = gy | 0;
  if (i > nx - 2) i = nx - 2; if (j > ny - 2) j = ny - 2;
  const tx = gx - i, ty = gy - j, k = j * nx + i;
  return (a[k] * (1 - tx) + a[k + 1] * tx) * (1 - ty) + (a[k + nx] * (1 - tx) + a[k + nx + 1] * tx) * ty;
}

// Round smoke source: keeps a disc of the grid at the given density / temperature and pushes air through it
// along (dirX, dirY) at `speed`. Soft edge (weights fall off toward the rim).
export class SmokeEmitter {
  constructor({ x, y, dirX = 0, dirY = 1, speed = 1.5, radius = 0.15, density = 1, temperature = 1 }) {
    Object.assign(this, { x, y, dirX, dirY, speed, radius, density, temperature });
    this.enabled = true;
    this.t = 0;
  }
  apply(sim, dt) {
    if (!this.enabled) return;
    this.t += dt;
    const { W, H, h, x0, y0, d, T, u, v, solid, uOpen, vOpen } = sim, W1 = W + 1, R = this.radius, R2 = R * R;
    // a little wobble in the jet direction so the plume doesn't stay perfectly symmetric
    const wob = Math.sin(this.t * 7.3) * 0.12 + Math.sin(this.t * 3.1) * 0.08;
    const cw = Math.cos(wob), sw = Math.sin(wob);
    const dx = this.dirX * cw - this.dirY * sw, dy = this.dirX * sw + this.dirY * cw;
    const tu = dx * this.speed, tv = dy * this.speed;
    const i0 = Math.max(0, Math.floor((this.x - R - x0) / h)), i1 = Math.min(W - 1, Math.ceil((this.x + R - x0) / h));
    const j0 = Math.max(0, Math.floor((this.y - R - y0) / h)), j1 = Math.min(H - 1, Math.ceil((this.y + R - y0) / h));
    const wt = (px, py) => { const r2 = (px - this.x) ** 2 + (py - this.y) ** 2; return r2 >= R2 ? 0 : 1 - r2 / R2; };
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++) {
        const c = j * W + i, cx = x0 + (i + 0.5) * h, cy = y0 + (j + 0.5) * h;
        const w = wt(cx, cy);
        if (w > 0 && !solid[c]) {
          const a = Math.min(1, w * 1.6); // flat-topped profile
          if (d[c] < this.density * a) d[c] = this.density * a;
          if (T[c] < this.temperature * a) T[c] = this.temperature * a;
        }
        const fu = j * W1 + i, wu = wt(x0 + i * h, cy);
        if (wu > 0 && uOpen[fu]) u[fu] += (tu - u[fu]) * Math.min(1, wu * 1.6);
        const fv = j * W + i, wv = wt(cx, y0 + j * h);
        if (wv > 0 && vOpen[fv]) v[fv] += (tv - v[fv]) * Math.min(1, wv * 1.6);
      }
  }
}
