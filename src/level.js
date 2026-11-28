// Peril map layout in map-local units (front view: x right, y up). Measured from map.gltf (see Water_Sim).
import { sdBox, sdHexPointy } from './collisionField.js';

export const MAP = {
  tank: { x0: -2.36, x1: 2.40, floor: 3.97, ceiling: 7.52 },
  slab: { x0: -2.5, x1: 2.55, y0: -0.01, y1: 3.97 }, // board block incl. frame (solid unless carved)
  board: { x0: -2.112, x1: 2.221, y0: 0.18, y1: 3.78 }, // inner board area
  gap: { x0: -0.27, x1: 0.38 }, // opening in the top frame
  drain: { x0: -0.54, x1: 0.16 }, // opening in the bottom frame (outer_ring sits here)
  // pipe mouth, from pipe node transform (points down-left)
  pipe: { x: 1.83, y: 6.06, dirX: -0.966, dirY: -0.26, width: 0.2 },
  sheetZ: 1.9, // z of the flat (milestone 1) smoke sheet: in front of the tank interior, behind the hex stacks
  waterZ: 0.9, // centre depth of the tank volume (between back wall z≈-1.76 and board front z≈2.1)
  waterHalfDepth: 0.85,
  // optional ceiling vent (collision only, no mesh): a slot through the tank ceiling up to the open domain edge
  vent: { x0: 1.15, x1: 1.65, y0: 7.3, y1: 8.4 },
};

// The smoke level is shown UPSIDE DOWN: the board (destroyable hex stacks) sits above the tank, the drain ring at
// the board's bottom becomes the vent at the very top, the tank ceiling becomes its floor. MAP and Board stay in
// map coordinates; the scene and the simulation use world y = FLIP_Y − map y (a mirror about the middle of the view).
export const FLIP_Y = 7.5;
export const flipY = (y) => FLIP_Y - y;

export class Board {
  // shape 'grid' (default): a Toon Blast style board — blocks in straight rows and columns, edge to edge, filling
  // the inner board wall to wall (cell cw × ch; 9 × 8 → 0.481 × 0.45). Neighbours are the 4 orthogonal cells.
  // 'hex': the original pointy-top hex stacks in offset rows (6 neighbours).
  constructor({ cols = 9, rows = 8, shape = 'grid' } = {}) {
    const b = MAP.board;
    this.cols = cols; this.rows = rows; this.shape = shape;
    const W = b.x1 - b.x0, H = b.y1 - b.y0, cx = (b.x0 + b.x1) / 2, cy = (b.y0 + b.y1) / 2;
    this.cells = [];
    if (shape === 'grid') {
      this.cw = W / cols; this.ch = H / rows;
      this.a = Math.min(this.cw, this.ch) / 2; // half the short side (connector widths)
      this.R = Math.hypot(this.cw, this.ch) / 2; // half diagonal (neighbourhood radii)
      this.carveScale = 1;
      for (let r = 0; r < rows; r++)
        for (let c = 0; c < cols; c++)
          this.cells.push({ r, c, x: b.x0 + (c + 0.5) * this.cw, y: b.y1 - (r + 0.5) * this.ch, open: false, id: r * cols + c });
    } else {
      this.R = W / ((cols + 0.5) * Math.sqrt(3)); // circumradius
      this.a = (this.R * Math.sqrt(3)) / 2; // apothem
      this.carveScale = 1.12;
      const w = Math.sqrt(3) * this.R;
      for (let r = 0; r < rows; r++)
        for (let c = 0; c < cols; c++) {
          const x = cx - (cols * w) / 2 + w / 2 - w / 4 + c * w + (r & 1) * (w / 2);
          const y = cy + ((rows - 1) / 2 - r) * 1.5 * this.R;
          this.cells.push({ r, c, x, y, open: false, id: r * cols + c });
        }
    }
    // connectors: carve the frame gap down into the top-row cell, and the drain up into the bottom-row cell
    const top = this.nearest(0, (MAP.gap.x0 + MAP.gap.x1) / 2);
    const bot = this.nearest(rows - 1, (MAP.drain.x0 + MAP.drain.x1) / 2);
    this.topCell = top; this.drainCell = bot;
    if (shape === 'grid') {
      // the frame openings are snapped to exactly one column each (main.js moves the frame mesh's opening edges to
      // match): the connector is the full column wide and stops at the board edge, so the single
      // block next to an opening is all that separates it from the board
      const e = 0.004;
      this.gapX = [top.x - this.cw / 2, top.x + this.cw / 2];
      this.drainX = [bot.x - this.cw / 2, bot.x + this.cw / 2];
      // Inside the frame (from 0.03 past the board edge outward) each passage is also carved `pad` wider on both
      // sides, hidden behind the frame. The simulation grid (0.06–0.11 cells) rounds the opening to whole cells;
      // without this a cell straddling an edge came out solid and left a dark sliver between the smoke and the
      // frame. The 0.03 of solid frame keeps the widened part away from the neighbouring blocks.
      const pad = 0.07, m = 0.03;
      this.connectors = [
        { x0: this.gapX[0], x1: this.gapX[1], y0: b.y1 - e, y1: MAP.slab.y1 + 0.2, fill: true },
        { x0: this.drainX[0], x1: this.drainX[1], y0: MAP.slab.y0 - 0.6, y1: b.y0 + e, fill: false },
        { x0: this.gapX[0] - pad, x1: this.gapX[1] + pad, y0: b.y1 + m, y1: MAP.slab.y1 + 0.2, fill: true },
        { x0: this.drainX[0] - pad, x1: this.drainX[1] + pad, y0: MAP.slab.y0 - 0.6, y1: b.y0 - m, fill: false, drain: true },
      ];
      return;
    }
    const ta = this.a * 0.86, ba = this.a * 0.82;
    this.connectors = [
      { x0: Math.max(top.x - ta, MAP.gap.x0), x1: Math.min(top.x + ta, MAP.gap.x1), y0: top.y, y1: MAP.slab.y1 + 0.2, fill: true },
      { x0: Math.max(bot.x - ba, MAP.drain.x0), x1: Math.min(bot.x + ba, MAP.drain.x1), y0: MAP.slab.y0 - 0.6, y1: bot.y, fill: false },
    ];
  }
  cell(r, c) { return r >= 0 && r < this.rows && c >= 0 && c < this.cols ? this.cells[r * this.cols + c] : null; }
  nearest(r, x) {
    let best = null;
    for (let c = 0; c < this.cols; c++) { const k = this.cell(r, c); if (!best || Math.abs(k.x - x) < Math.abs(best.x - x)) best = k; }
    return best;
  }
  // Pre-carved channel: a zig-zag funnel from the top gap, like the original level.
  carveDefault() {
    const t = this.topCell.c;
    const open = [[0, t], [1, t - 1], [1, t], [2, t], [3, t - 1], [3, t], [4, t]];
    for (const k of this.cells) { k.open = false; k.wet = false; }
    for (const [r, c] of open) { const k = this.cell(r, c); if (k) { k.open = true; k.wet = true; } }
    this.drainOpen = true;
  }

  // neighbours: grid = the 4 orthogonal cells; hex = 6 (odd rows are shifted right by half a cell)
  neighbors(k) {
    const r = k.r, c = k.c, odd = r & 1;
    if (this.shape === 'grid') return [[0, -1], [0, 1], [-1, 0], [1, 0]].map(([dr, dc]) => this.cell(r + dr, c + dc)).filter(Boolean);
    const d = [[0, -1], [0, 1], [-1, odd ? 0 : -1], [-1, odd ? 1 : 0], [1, odd ? 0 : -1], [1, odd ? 1 : 0]];
    return d.map(([dr, dc]) => this.cell(r + dr, c + dc)).filter(Boolean);
  }

  // Fill test: only the ring of stacks walling the default channel remains, everything else is open and the
  // drain is closed — breaking any ring hex lets the water flood the whole board.
  carveFillTest() {
    this.carveDefault();
    const ring = new Set();
    for (const k of this.cells) if (k.wet) for (const n of this.neighbors(k)) if (!n.wet) ring.add(n);
    for (const k of this.cells) if (!k.wet) k.open = !ring.has(k);
    this.drainOpen = false;
  }

  // SDF of the open (carved) space inside the board: negative inside a carved region.
  openSdf(x, y) {
    let d = 1e3;
    // carve a bit wider than the cell: widens the hex-to-hex throats (hidden behind neighbouring prisms)
    const a = this.a * this.carveScale;
    // grid: each open cell is its own box, 0.004 past the cell so neighbouring open cells join without a seam
    // (diagonal cells only touch at a corner, far below the simulation's resolution: no leak)
    const grid = this.shape === 'grid';
    const Bd = MAP.board, a0 = (grid ? this.cw / 2 : this.a) + 0.004, hy = (grid ? this.ch / 2 : this.R * 0.75) + 0.004;
    for (const k of this.cells) {
      if (!k.open) continue;
      const dx = x - k.x, dy = y - k.y;
      if (dx * dx + dy * dy > 1.0) continue;
      let s = grid ? sdBox(x, y, k.x, k.y, a0, hy) : sdHexPointy(x, y, k.x, k.y, a);
      // Open cells on the board's edge extend to the frame, so the collision walls match the visible flat
      // frame (otherwise the floor/sides are the zigzag of hex tips and water rests on a sawtooth).
      const L = k.c === 0, Rt = k.c === this.cols - 1, Bt = k.r === this.rows - 1, Tp = k.r === 0;
      const rect = (x0, y0, x1, y1) => { s = Math.min(s, sdBox(x, y, (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2)); };
      // edge strips; corner cells stretch theirs all the way into the corner
      if (Bt) rect(L ? Bd.x0 : k.x - a0, Bd.y0, Rt ? Bd.x1 : k.x + a0, k.y);
      if (Tp) rect(L ? Bd.x0 : k.x - a0, k.y, Rt ? Bd.x1 : k.x + a0, Bd.y1);
      if (L) rect(Bd.x0, Bt ? Bd.y0 : k.y - hy, k.x, Tp ? Bd.y1 : k.y + hy);
      if (Rt) rect(k.x, Bt ? Bd.y0 : k.y - hy, Bd.x1, Tp ? Bd.y1 : k.y + hy);
      if (s < d) d = s;
    }
    for (let i = 0; i < this.connectors.length; i++) {
      if ((i === 1 || this.connectors[i].drain) && this.drainOpen === false) continue;
      const c = this.connectors[i];
      const s = sdBox(x, y, (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2, (c.x1 - c.x0) / 2, (c.y1 - c.y0) / 2);
      if (s < d) d = s;
    }
    return d;
  }

  // Whole-level SDF: positive in free space. `obstacles`: solid boxes {x, y, hw, hh} (e.g. the crate);
  // `ventOpen` cuts MAP.vent through the tank ceiling.
  sdf(x, y) {
    const T = MAP.tank, S = MAP.slab;
    let d = Math.min(x - T.x0, T.x1 - x, T.ceiling - y);
    const slab = sdBox(x, y, (S.x0 + S.x1) / 2, (S.y0 + S.y1) / 2, (S.x1 - S.x0) / 2, (S.y1 - S.y0) / 2);
    if (slab < 0.6) d = Math.min(d, Math.max(slab, -this.openSdf(x, y)));
    for (const o of this.obstacles || []) d = Math.min(d, sdBox(x, y, o.x, o.y, o.hw, o.hh));
    if (this.ventOpen) { const V = MAP.vent; d = Math.max(d, -sdBox(x, y, (V.x0 + V.x1) / 2, (V.y0 + V.y1) / 2, (V.x1 - V.x0) / 2, (V.y1 - V.y0) / 2)); }
    return d;
  }
}
