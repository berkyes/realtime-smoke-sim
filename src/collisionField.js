// Static signed-distance grid for fluid collisions (positive = free space, negative = inside solid).
// Built once from an SDF function; regions can be rebuilt cheaply when the level changes
// (e.g. a hex stack is cleared).

export class CollisionField {
  constructor(x0, y0, x1, y1, res = 0.02, maxDist = 0.3) {
    this.x0 = x0; this.y0 = y0; this.res = res; this.inv = 1 / res;
    this.w = Math.ceil((x1 - x0) / res) + 1;
    this.h = Math.ceil((y1 - y0) / res) + 1;
    this.d = new Float32Array(this.w * this.h);
    this.maxDist = maxDist; // field is clamped to ±maxDist (collisions only need the near band)
    this.outside = 1e3; // value returned outside the grid (free space)
    const m = Math.max(this.w, this.h);
    this._f = new Float64Array(m); this._o = new Float64Array(m);
    this._v = new Int32Array(m); this._z = new Float64Array(m + 1);
  }

  // fn(x,y): signed distance-like function, negative inside solids. Unions of shapes built with min()
  // are fine: only fn's SIGN is trusted far from real walls; the magnitude comes from an exact
  // Euclidean distance transform, so internal edges between merged shapes don't create fake walls.
  build(fn, rx0 = -Infinity, ry0 = -Infinity, rx1 = Infinity, ry1 = Infinity) {
    const { x0, y0, res, w, h, d, inv } = this;
    const M = Math.ceil(this.maxDist * inv) + 2;
    const i0 = Math.max(0, Math.floor((rx0 - x0) * inv)), i1 = Math.min(w - 1, Math.ceil((rx1 - x0) * inv));
    const j0 = Math.max(0, Math.floor((ry0 - y0) * inv)), j1 = Math.min(h - 1, Math.ceil((ry1 - y0) * inv));
    // work window = region + margin
    const a0 = Math.max(0, i0 - M), a1 = Math.min(w - 1, i1 + M), b0 = Math.max(0, j0 - M), b1 = Math.min(h - 1, j1 + M);
    const W = a1 - a0 + 1, H = b1 - b0 + 1, n = W * H;
    const an = new Float32Array(n);
    for (let j = 0; j < H; j++) {
      const y = y0 + (b0 + j) * res;
      for (let i = 0; i < W; i++) an[j * W + i] = fn(x0 + (a0 + i) * res, y);
    }
    const toSolid = this._edt(an, W, H, true); // squared cell distance to nearest solid cell
    const toFree = this._edt(an, W, H, false);
    const near = 2.5 * res, md = this.maxDist;
    for (let j = j0; j <= j1; j++)
      for (let i = i0; i <= i1; i++) {
        const k = (j - b0) * W + (i - a0), av = an[k];
        let s = av >= 0 ? Math.sqrt(toSolid[k]) * res - 0.5 * res : -(Math.sqrt(toFree[k]) * res - 0.5 * res);
        if (Math.abs(s) < near) s = av; // close to a real boundary: analytic value is exact and smooth
        d[j * w + i] = s > md ? md : s < -md ? -md : s;
      }
  }

  // 2D squared Euclidean distance transform (Felzenszwalb & Huttenlocher) of cells where (an<0)==solid
  _edt(an, W, H, solid) {
    const INF = 1e20, out = new Float64Array(W * H), f = this._f, o = this._o;
    for (let k = 0; k < W * H; k++) out[k] = (an[k] < 0) === solid ? 0 : INF;
    for (let i = 0; i < W; i++) { // columns
      for (let j = 0; j < H; j++) f[j] = out[j * W + i];
      this._edt1(f, H, o);
      for (let j = 0; j < H; j++) out[j * W + i] = o[j];
    }
    for (let j = 0; j < H; j++) { // rows
      const r = j * W;
      for (let i = 0; i < W; i++) f[i] = out[r + i];
      this._edt1(f, W, o);
      for (let i = 0; i < W; i++) out[r + i] = o[i];
    }
    return out;
  }

  _edt1(f, n, d) {
    const v = this._v, z = this._z;
    let k = 0;
    v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
    for (let q = 1; q < n; q++) {
      let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
      while (s <= z[k]) { k--; s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]); }
      k++; v[k] = q; z[k] = s; z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
      while (z[k + 1] < q) k++;
      const dq = q - v[k];
      d[q] = dq * dq + f[v[k]];
    }
  }

  sample(x, y) {
    const fx = (x - this.x0) * this.inv, fy = (y - this.y0) * this.inv;
    const w = this.w;
    if (fx < 0 || fy < 0 || fx >= w - 1 || fy >= this.h - 1) return this.outside;
    const i = fx | 0, j = fy | 0, tx = fx - i, ty = fy - j, k = j * w + i, d = this.d;
    const a = d[k] + (d[k + 1] - d[k]) * tx;
    const b = d[k + w] + (d[k + w + 1] - d[k + w]) * tx;
    return a + (b - a) * ty;
  }

  gradient(x, y, out) {
    const e = this.res;
    const gx = this.sample(x + e, y) - this.sample(x - e, y);
    const gy = this.sample(x, y + e) - this.sample(x, y - e);
    const l = Math.hypot(gx, gy) || 1;
    out[0] = gx / l; out[1] = gy / l;
    return out;
  }
}

// ---- SDF helpers (negative inside the shape) ----
export function sdBox(x, y, cx, cy, hx, hy) {
  const dx = Math.abs(x - cx) - hx, dy = Math.abs(y - cy) - hy;
  const ox = Math.max(dx, 0), oy = Math.max(dy, 0);
  return Math.hypot(ox, oy) + Math.min(Math.max(dx, dy), 0);
}

// Pointy-top hexagon with apothem a (flat sides left/right). Inigo Quilez' sdHexagon with axes swapped.
export function sdHexPointy(x, y, cx, cy, a) {
  const kx = -0.866025404, ky = 0.5, kz = 0.577350269;
  let px = Math.abs(y - cy), py = Math.abs(x - cx);
  const dt = 2 * Math.min(kx * px + ky * py, 0);
  px -= dt * kx; py -= dt * ky;
  const cl = Math.min(Math.max(px, -kz * a), kz * a);
  px -= cl; py -= a;
  return Math.hypot(px, py) * Math.sign(py);
}
