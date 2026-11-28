// Headless Smoke2D check against the real level: cost, stability, solver convergence, and the two sources.
//  pipe: smoke pours from the pipe, rises and fills the tank from the ceiling down (layer bottom should fall)
//  fire: smoke from under the board must stay out of the tank until a path to the drain is carved
// usage: node tools/smoke.mjs [cell] [seconds] [key=value ...]   e.g. node tools/smoke.mjs 0.05 20 vorticity=3
import { Smoke2D, SmokeEmitter } from '../src/smoke2d.js';
import { CollisionField, sdBox } from '../src/collisionField.js';
import { MAP, Board } from '../src/level.js';

const args = process.argv.slice(2);
const cell = +(args[0] || 0.05), secs = +(args[1] || 20);
const over = Object.fromEntries(args.slice(2).map((a) => a.split('=')).map(([k, v]) => [k, +v]));
const B = { x0: -2.7, y0: -1.2, x1: 2.8, y1: 8.2 };
const board = new Board();
board.obstacles = [{ x: -1.55, y: MAP.tank.floor + 0.3, hw: 0.3, hh: 0.3 }]; // crate
const field = new CollisionField(B.x0, B.y0, B.x1, B.y1, 0.02);
const build = () => field.build((x, y) => board.sdf(x, y));
const T = MAP.tank, cols = new Float32Array(48);
const layer = (sim) => {
  sim.layerColumns(T.x0, T.x1, T.ceiling, T.floor, cols);
  const s = Array.from(cols).sort((a, b) => a - b);
  let l = 0; for (let i = 10; i < 38; i++) l += s[i]; return l / 28;
};
const smokeIn = (sim, y0, y1) => { // smoke mass between y0 and y1
  let m = 0;
  for (let j = 0; j < sim.H; j++) { const y = sim.y0 + (j + 0.5) * sim.h; if (y < y0 || y > y1) continue; for (let i = 0; i < sim.W; i++) m += sim.d[j * sim.W + i]; }
  return m * sim.h * sim.h;
};
const bad = (sim) => sim.d.some((x) => x !== x) || sim.u.some((x) => x !== x);

// ---- pipe (vent=1 opens the ceiling vent)
{
  board.carveDefault(); board.ventOpen = !!over.vent; build();
  const sim = new Smoke2D({ cell, bounds: B, ...over });
  sim.setSolids(field);
  const P = MAP.pipe;
  sim.emitters = [new SmokeEmitter({ x: P.x, y: P.y, dirX: P.dirX, dirY: P.dirY, speed: 1.5, radius: 0.16 })];
  console.log(`pipe | grid ${sim.W}x${sim.H} (${sim.W * sim.H} cells) cell ${cell} ${JSON.stringify(over)}`);
  let ms = 0, n = 0;
  for (let s = 1; s <= secs * 60; s++) {
    const a = performance.now(); sim.step(1 / 60); ms += performance.now() - a; n++;
    if (s % 120 === 0) {
      console.log(`  t=${(s / 60).toFixed(0).padStart(2)}s smoke ${sim.totalSmoke().toFixed(2)} in-tank ${smokeIn(sim, T.floor, T.ceiling).toFixed(2)} below-floor ${smokeIn(sim, -9, T.floor).toFixed(3)}` +
        ` | layer bottom ${layer(sim).toFixed(2)} | vmax ${sim.maxVelocity().toFixed(2)} div ${sim.residual().toFixed(4)} | ${(ms / n).toFixed(2)} ms/step${bad(sim) ? ' NaN!' : ''}`);
      ms = 0; n = 0;
    }
  }
}

// ---- fire under the board (ceiling vent open): blocked by stacks, then carve a path to the drain
{
  board.carveDefault(); board.ventOpen = true; build();
  const sim = new Smoke2D({ cell, bounds: B, ...over });
  sim.setSolids(field);
  const dc = board.drainCell;
  sim.emitters = [new SmokeEmitter({ x: dc.x, y: -0.85, dirX: 0, dirY: 1, speed: 1.0, radius: 0.22 })];
  const half = Math.min(8, secs / 2) * 60;
  for (let s = 0; s < half; s++) sim.step(1 / 60);
  const before = smokeIn(sim, T.floor, T.ceiling), inBoard = smokeIn(sim, MAP.slab.y0, MAP.slab.y1);
  for (const [r, c] of [[5, board.topCell.c - 1], [6, dc.c], [6, dc.c + 1], [7, dc.c]]) { const k = board.cell(r, c); if (k) k.open = true; }
  build(); sim.setSolids(field);
  for (let s = 0; s < half; s++) sim.step(1 / 60);
  const after = smokeIn(sim, T.floor, T.ceiling);
  let top = -9; for (let c = 0; c < sim.d.length; c++) if (sim.d[c] > 0.05) top = Math.max(top, sim.y0 + (((c / sim.W) | 0) + 0.5) * sim.h);
  console.log(`fire | blocked: in-tank ${before.toFixed(3)} in-board ${inBoard.toFixed(3)} | after carving: in-tank ${after.toFixed(2)} highest smoke y ${top.toFixed(2)} layer ${layer(sim).toFixed(2)}${bad(sim) ? ' NaN!' : ''}`);
}
