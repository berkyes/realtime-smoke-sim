import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RGBELoader } from 'three/addons/loaders/RGBELoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CollisionField } from './collisionField.js';
import { createMilestonePanel } from './milestones.js';
import { Smoke2D, SmokeEmitter } from './smoke2d.js';
import { Smoke3D } from './smoke3d.js';
import { SmokeSheet } from './smokeSheet.js';
import { SmokeVolume3D } from './smokeVolume3d.js';
import { MAP, Board, FLIP_Y, flipY } from './level.js';

const params = new URLSearchParams(location.search);
const QUALITY = {
  // cell: 2D grid cell size (milestone 1); c3: 3D GPU grid cell size; pr: max pixel ratio;
  // smokeRes: smoke render resolution vs. the screen; iters: pressure iterations (3D);
  // lightEvery: rebuild the smoothed-density / light volumes every Nth frame; blur: composite blur radius in taps
  // (1 = 3×3, 2 = 5×5); simHz: simulation steps per second (rendering stays at the frame rate); march: ray-march
  // step in grid cells; aa: MSAA on the canvas; rk2: two-step velocity backtrace (false = one step, phones);
  // lightStride: light-pass sample spacing in cells; cross: 4-tap diagonal blend instead of the square;
  // smoothLight: blur the light volume (removes the voxel-grid criss-cross on the coarse grid). 'low' = phones.
  // low (phones): 10 pressure iterations (warm-started; vs. 20 the fill and the crate push changed < 1%);
  // march 1.5 cells (with temporal accumulation the result differs from 1 cell by < 0.1%, and isn't noisier);
  // cross 1 = the 4-tap blend (cross 2, a single tap, is cheaper but shows the leftover grain again)
  low: { cell: 0.07, c3: 0.11, pr: 1, smokeRes: 0.5, iters: 10, lightEvery: 3, blur: 1, simHz: 60, march: 1.5, aa: false, rk2: false, lightStride: 2, cross: 1, smoothLight: true, temporal: true },
  med: { cell: 0.05, c3: 0.08, pr: 1.75, smokeRes: 1, iters: 60, lightEvery: 1, blur: 2, simHz: 60, march: 0.5, aa: true, rk2: true, lightStride: 1, cross: false, smoothLight: false },
  high: { cell: 0.04, c3: 0.06, pr: 2, smokeRes: 1, iters: 60, lightEvery: 1, blur: 2, simHz: 60, march: 0.5, aa: true, rk2: true, lightStride: 1, cross: false, smoothLight: false },
};
// phones (touch screen with a coarse pointer, small screen) start on the phone profile unless ?q= says otherwise
const isPhone = matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 900;
const qName = QUALITY[params.get('q')] ? params.get('q') : isPhone ? 'low' : 'med';
const BUILD = 'blocks-2'; // shown in the HUD: confirms which version a device is running
const Q = { ...QUALITY[qName] };
// any profile value can be overridden from the URL for A/B tests on a device, e.g. ?march=1&iters=20&temporal=false
for (const k in Q) if (params.has(k)) { const v = params.get(k); Q[k] = v === 'true' ? true : v === 'false' ? false : Number.isNaN(+v) ? v : +v; }

// The level is upside down (see level.js): the tank is at the bottom, the hex board above it, the vent on top.
// Smoke rises, collects under the board and the layer comes down toward the character until a path of stacks is
// broken up to the vent. TANK is in world coordinates (MAP.tank is in map coordinates).
const TANK = { x0: MAP.tank.x0, x1: MAP.tank.x1, floor: flipY(MAP.tank.ceiling), ceiling: flipY(MAP.tank.floor) };

// ------------------------------------------------------------------ tunables
const CFG = {
  source: params.get('source') === 'fire' ? 'fire' : 'pipe', // 'pipe' (in the tank wall) | 'fire' (on the tank floor)
  jetSpeed: 2.75, // m/s out of the source
  srcDensity: 1, // smoke concentration at the source (0 = source off)
  srcTemp: 3, // temperature at the source (drives buoyancy and glow)
  srcRadius: 0.2, // (×1.8 in the 3D simulation)
  // floor fan: switches on when the gate opens and blows clean outside air up through the tank (no mesh, just air)
  fanRate: 10.7, // m³/s of clean air (3D)
  fanSpeed: 2.05, // m/s
  fanWidth: MAP.tank.x1 - MAP.tank.x0, // m: the whole floor, wall to wall (and the full tank depth)
  charHeight: 1.0,
  hexColors: [0xcfb222, 0x2c30d2, 0x9a39d5, 0xd90000], // block colours (the original yellow, blue, purple, red at 85%)
};

// ------------------------------------------------------------------ renderer / scene
// (the scene is drawn into a render target and composited, so canvas MSAA only matters for the final pass)
const renderer = new THREE.WebGLRenderer({ antialias: Q.aa, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, Q.pr));
renderer.outputColorSpace = THREE.SRGBColorSpace;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a2233);
const camera = new THREE.PerspectiveCamera(35, 1, 1, 80);
scene.add(new THREE.AmbientLight(0xffffff, 0.6));
const sun = new THREE.DirectionalLight(0xffffff, 2.2);
sun.position.set(0, 15, 30);
scene.add(sun);

const hud = document.getElementById('hud');

const gltfLoader = new GLTFLoader();
const [mapGltf, charGltf, env, noiseTex, cubeGltf] = await Promise.all([
  gltfLoader.loadAsync('assets/map/map.gltf'),
  gltfLoader.loadAsync('assets/char/char.gltf'),
  new RGBELoader().loadAsync('assets/env.hdr'),
  new THREE.TextureLoader().loadAsync('assets/map/textures/water_normy.jpg'),
  gltfLoader.loadAsync('assets/board/cube.glb'), // bevelled cube: the destroyable stacks
]);
env.mapping = THREE.EquirectangularReflectionMapping;
scene.environment = env;
noiseTex.wrapS = noiseTex.wrapT = THREE.RepeatWrapping;

// ------------------------------------------------------------------ map
const map = mapGltf.scene;
scene.add(map);
const N = (name) => map.getObjectByName(name);
for (const n of ['wave', 'water_source', 'water_out', 'mask']) { const o = N(n); if (o) o.visible = false; } // the playable's baked water
N('pipe').position.z += MAP.waterZ - 0.17; // pipe mouth at the tank's centre depth
N('outer_ring').position.z += 0.25;
map.updateMatrixWorld(true);

// Stone slab instead of the metal grate ('ladder'), built from the board frame's left side strip ('playground'
// triangles with x < -2), rotated 90° so its inner bevelled face points into the tank, stretched wall to wall and
// seated on MAP.tank.ceiling. In map coordinates it is the tank's ceiling; after the flip it is the tank FLOOR.
N('ladder').visible = false;
let stoneSlab;
{
  const pg = N('playground');
  const g = pg.geometry.index ? pg.geometry.toNonIndexed() : pg.geometry.clone();
  g.applyMatrix4(pg.matrixWorld);
  const pos = g.attributes.position, keep = [];
  for (let t = 0; t < pos.count / 3; t++) if (pos.getX(3 * t) < -2 && pos.getX(3 * t + 1) < -2 && pos.getX(3 * t + 2) < -2) keep.push(t);
  const strip = new THREE.BufferGeometry();
  for (const [name, a] of Object.entries(g.attributes)) {
    const n = a.itemSize, arr = new a.array.constructor(keep.length * 3 * n);
    keep.forEach((t, i) => arr.set(a.array.subarray(3 * t * n, 3 * t * n + 3 * n), 3 * i * n));
    strip.setAttribute(name, new THREE.BufferAttribute(arr, n, a.normalized));
  }
  strip.computeBoundingBox();
  const b = strip.boundingBox, len = b.max.y - b.min.y;
  const frame = new THREE.Box3().setFromObject(pg), width = frame.max.x - frame.min.x, cx = (frame.min.x + frame.max.x) / 2;
  const M = new THREE.Matrix4().makeTranslation(cx, MAP.tank.ceiling + b.max.x, 0) // inner face (x = b.max.x) -> ceiling
    .multiply(new THREE.Matrix4().makeScale(width / len, 1, 1))
    .multiply(new THREE.Matrix4().makeRotationZ(-Math.PI / 2)) // (x, y) -> (y, -x): the inner +x face now faces down
    .multiply(new THREE.Matrix4().makeTranslation(0, -(b.min.y + b.max.y) / 2, 0));
  strip.applyMatrix4(M);
  stoneSlab = new THREE.Mesh(strip, pg.material);
  stoneSlab.name = 'stone_slab';
}

// crate: detach from the baked wave rig; it now stands on the tank floor (a solid obstacle for the smoke)
const crateMesh = N('crate');
const crateBox = new THREE.Box3().setFromObject(crateMesh);
const crateGroup = new THREE.Group();
crateBox.getCenter(crateGroup.position);
scene.add(crateGroup);
crateGroup.attach(crateMesh);
const crateSize = crateBox.getSize(new THREE.Vector3());
const crate = { x: -1.55, y: TANK.floor + crateSize.y * 0.5, z: MAP.waterZ, hw: crateSize.x * 0.47, hh: crateSize.y * 0.5, hd: crateSize.z * 0.47 };
crate.home = { x: crate.x, y: crate.y };
crateGroup.position.set(crate.x, crate.y, crate.z);
// drag limits: inside the tank walls, on or above the floor, and low enough that the character on top keeps
// its head below the tank ceiling (the underside of the board)
crate.lim = {
  x0: TANK.x0 + crate.hw + 0.03, x1: TANK.x1 - crate.hw - 0.03,
  y0: TANK.floor + crate.hh, y1: TANK.ceiling - 0.06 - CFG.charHeight - crate.hh,
};
const inCrate2 = (x, y) => Math.abs(x - crate.x) < crate.hw && Math.abs(y - crate.y) < crate.hh;
const inCrate3 = (x, y, z) => inCrate2(x, y) && Math.abs(z - crate.z) < crate.hd;

// meter indicator shows the smoke layer's lower edge
const meterInd = N('meter_indicator');
scene.attach(meterInd);

// Flip the level: everything that stays in map coordinates (map, stone slab, hex stacks) goes into a group mirrored
// about y = FLIP_Y. The crate, the character and the meter arrow were detached above, so they stay upright.
const flip = new THREE.Group();
flip.position.y = FLIP_Y;
flip.scale.y = -1;
scene.add(flip);
flip.add(map, stoneSlab);

// character on the crate
const charRoot = charGltf.scene;
const charBox = new THREE.Box3().setFromObject(charRoot);
const charScale = CFG.charHeight / charBox.getSize(new THREE.Vector3()).y;
charRoot.scale.setScalar(charScale);
charRoot.position.set(0.05, crateSize.y * 0.5 - charBox.min.y * charScale, 0);
crateGroup.add(charRoot);
const headY = () => crate.y + crate.hh + CFG.charHeight * 0.85; // roughly mouth / nose height (crate is movable)
const mixer = new THREE.AnimationMixer(charRoot);
const actions = Object.fromEntries(charGltf.animations.map((c) => [c.name, mixer.clipAction(c)]));
let curAction = null;
function playAnim(name, fade = 0.3) {
  const a = actions[name];
  if (!a || a === curAction) return;
  a.reset().fadeIn(fade).play();
  curAction?.fadeOut(fade);
  curAction = a;
}

// ------------------------------------------------------------------ board
const board = new Board(); // the crate is added per simulation (2D box / 3D box), not to the shared 2D field

// Frame openings snapped to the block columns (grid board): the gap between board and tank and the drain (the vent
// at the top of the view) each become exactly one column wide, so breaking the one block next to an opening
// opens it. The opening edges of the frame mesh ('playground') are moved: each edge is a cluster of bevel
// vertices, shifted together so the bevel keeps its shape. (Edge windows measured from map.gltf, in map
// coordinates.) The metal drain ring is hidden.
if (board.shape === 'grid') {
  const pg = N('playground'), geo = pg.geometry, pos = geo.attributes.position;
  flip.updateMatrixWorld(true);
  const toMap = new THREE.Matrix4().copy(flip.matrixWorld).invert().multiply(pg.matrixWorld), toLocal = toMap.clone().invert();
  const v = new THREE.Vector3();
  const moveEdge = (yBand, xWin, inner, target) => { // inner: the edge vertex closest to the opening (min/max x)
    const ids = [];
    let edge = inner === 'max' ? -1e9 : 1e9;
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(toMap);
      if (v.y < yBand[0] || v.y > yBand[1] || v.x < xWin[0] || v.x > xWin[1]) continue;
      ids.push(i); edge = inner === 'max' ? Math.max(edge, v.x) : Math.min(edge, v.x);
    }
    const dx = target - edge;
    for (const i of ids) { v.fromBufferAttribute(pos, i).applyMatrix4(toMap); v.x += dx; v.applyMatrix4(toLocal); pos.setXYZ(i, v.x, v.y, v.z); }
  };
  // board ↔ tank gap (top frame in map coordinates): edges at x ≈ −0.295 / 0.322
  moveEdge([3.6, 4.2], [-0.36, -0.27], 'max', board.gapX[0]);
  moveEdge([3.6, 4.2], [0.30, 0.38], 'min', board.gapX[1]);
  // drain / vent (bottom frame): edges at x ≈ −0.563 / 0.078
  moveEdge([-0.3, 0.4], [-0.62, -0.54], 'max', board.drainX[0]);
  moveEdge([-0.3, 0.4], [0.06, 0.12], 'min', board.drainX[1]);
  pos.needsUpdate = true;
  geo.computeBoundingBox(); geo.computeBoundingSphere();
}
N('outer_ring').visible = false; // the metal ring over the vent: removed (the vent is just the opening in the wall)
// block mesh: the cube model (assets/board/cube.glb), centred and scaled to BLOCK_FILL × one cell (cw × ch, edge to
// edge like a Toon Blast board; 9 × 8 cells make it 7% wider than tall), as deep as a cell is tall. Its front face
// sits where the old hex prisms' did (z ≈ 2.19). The size is baked into the geometry because clearCell animates
// the mesh scale.
const STACK_FRONT_Z = 2.19;
const hexGeo = (() => {
  let src = null;
  cubeGltf.scene.traverse((o) => { if (o.isMesh && !src) src = o; });
  const g = src.geometry.clone();
  g.computeBoundingBox();
  const bb = g.boundingBox, c = bb.getCenter(new THREE.Vector3()), size = bb.getSize(new THREE.Vector3());
  // BLOCK_FILL > 1: the model's rounded edges take ~27% of each side, so blocks drawn at exactly one cell showed
  // wide dark seams; scaled up they overlap a little (only the curved edges meet: no z-fighting)
  const BLOCK_FILL = +(params.get('blockFill') ?? 1.1);
  const sx = (board.cw * BLOCK_FILL) / size.x, sy = (board.ch * BLOCK_FILL) / size.y, sz = board.ch / size.z;
  g.translate(-c.x, -c.y, -c.z).scale(sx, sy, sz); // (normals go through the inverse transpose: stay correct)
  g.translate(0, 0, STACK_FRONT_Z - board.ch / 2 - 2.05); // meshes are placed at z = 2.05
  return g;
})();
const hexMats = CFG.hexColors.map((c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.4, metalness: 0.2 }));
const hexGroup = new THREE.Group(); // hex meshes are placed in map coordinates
flip.add(hexGroup);

// ------------------------------------------------------------------ smoke (world coordinates)
// map-space domain y ∈ [-1.2, 8.2] mirrored: the open air above the vent is now at the top edge
const B = { x0: -2.7, y0: flipY(8.2), x1: 2.8, y1: flipY(-1.2) };
const field = new CollisionField(B.x0, B.y0, B.x1, B.y1, 0.02);
const simOverrides = { '2d': {}, '3d': {} }; // physics slider values per simulation, survive reset()
let sim, emitter, fan, game, smoke;
let simMode = params.get('milestone') === 'flat' ? '2d' : '3d'; // '2d' (milestone 1) or '3d' (milestone 2, default)
let layoutMode = params.has('fillTest') ? 'fillTest' : 'default';

// same grid dimensions as Smoke2D builds
const sheet = new SmokeSheet(renderer, camera, scene, {
  W: Math.ceil((B.x1 - B.x0) / Q.cell), H: Math.ceil((B.y1 - B.y0) / Q.cell), x0: B.x0, y0: B.y0, h: Q.cell,
  planeZ: MAP.sheetZ, noiseTex,
});
const volume = new SmokeVolume3D(renderer, camera, { noiseTex });
volume.resScale = Q.smokeRes; volume.lightEvery = Q.lightEvery; volume.compMat.uniforms.uTapR.value = Q.blur;
volume.mat.uniforms.uStep.value = Q.march;
volume.lightStride = Q.lightStride; volume.compMat.uniforms.uCross.value = +Q.cross || 0; volume.smoothLight = Q.smoothLight;
volume.mat.uniforms.uHashJitter.value = Q.cross ? 1 : 0; // (the phone profile: half-res smoke + small blend)
volume.temporal = !!Q.temporal;
if (params.has('tnew')) volume.accMat.uniforms.uNew.value = +params.get('tnew'); // A/B: weight of the new frame
smoke = simMode === '3d' ? volume : sheet;
sheet.setVisible(smoke === sheet);

const T = TANK, COLS = 48;
const layerCols = new Float32Array(COLS);

// (z is used by the 3D simulation only; a 3D source is a ball, so it gets a slightly bigger radius)
function makeEmitter() {
  const k3 = simMode === '3d' ? 1.8 : 1;
  if (CFG.source === 'fire') // a fire on the tank floor, right of the crate
    return new SmokeEmitter({ x: 0.6, y: T.floor + 0.3, dirX: 0, dirY: 1, speed: CFG.jetSpeed * 0.7, radius: CFG.srcRadius * 1.4 * k3, density: CFG.srcDensity, temperature: CFG.srcTemp * 1.5 });
  const P = MAP.pipe; // the pipe is mirrored with the map: it now sits low in the right wall, pointing up-left
  return new SmokeEmitter({ x: P.x, y: flipY(P.y), dirX: P.dirX, dirY: -P.dirY, speed: CFG.jetSpeed, radius: CFG.srcRadius * k3, density: CFG.srcDensity, temperature: CFG.srcTemp });
}
// clean-air fan in the tank floor: a thin slab spanning the floor (fanWidth wide, centred, full tank depth) that
// blows straight up. Cells inside the crate are solid and simply skipped. (The 2D sim has round sources only, so
// there it is a small upward jet in the middle of the floor.)
function makeFan() {
  const r = simMode === '3d' ? CFG.fanWidth / 2 : 0.4;
  const f = new SmokeEmitter({ x: (T.x0 + T.x1) / 2, y: T.floor + 0.1, dirX: 0, dirY: 1, speed: CFG.fanSpeed, radius: r, density: 0, temperature: 0 });
  Object.assign(f, { fan: true, box: true, rate: CFG.fanRate, radiusY: 0.16, radiusZ: MAP.waterHalfDepth, enabled: false });
  return f;
}
function syncEmitter() {
  const e = makeEmitter(), f = makeFan();
  for (const k of ['speed', 'radius', 'density', 'temperature']) emitter[k] = e[k];
  for (const k of ['speed', 'radius', 'rate']) fan[k] = f[k];
}

// (region in world coordinates; the level SDF is evaluated at the mirrored map point)
function rebuildField(x0, y0, x1, y1) {
  field.build((x, y) => board.sdf(x, flipY(y)), x0, y0, x1, y1);
  sim.setSolids(field, simMode === '3d' ? inCrate3 : inCrate2);
}

function reset() {
  sim?.dispose?.(); // GPU render targets of the previous 3D simulation
  const zMin = MAP.waterZ - MAP.waterHalfDepth, zMax = MAP.waterZ + MAP.waterHalfDepth;
  sim = simMode === '3d'
    ? new Smoke3D(renderer, { cell: Q.c3, bounds: B, zMin, zMax, iterations: Q.iters, rk2Velocity: Q.rk2, ...simOverrides['3d'] })
    : new Smoke2D({ cell: Q.cell, bounds: B, ...simOverrides['2d'] });
  if (layoutMode === 'fillTest') board.carveFillTest(); else board.carveDefault();
  moveCrate(crate.home.x, crate.home.y); // the crate goes back onto the floor
  crate.vy = 0;
  Object.assign(crateSynced, crate.home); Object.assign(cratePrev, crate.home); // no velocity spike from the jump home
  rebuildField();
  clearFx();
  hexGroup.clear();
  for (const k of board.cells) {
    k.color = (k.r * 7 + k.c * 3 + ((k.r * k.c) % 5)) % hexMats.length; // fixed pattern (same board every reset)
    if (k.open) continue;
    const m = new THREE.Mesh(hexGeo, hexMats[k.color]);
    m.position.set(k.x, k.y, 2.05);
    m.userData.cell = k;
    k.mesh = m;
    hexGroup.add(m);
  }
  emitter = makeEmitter();
  fan = makeFan();
  sim.emitters = [emitter, fan];
  game = { t: 0, layer: T.ceiling };
  playAnim('idle');
}

// ------------------------------------------------------------------ block pop FX
// Each popped block (toned down from the first, fully arcade version): a small swell to 1.12× with a soft light-up
// (70 ms), then it shrinks to nothing (110 ms) while 4 small shards in its colour drift out and fall (~0.35 s).
// No spin, no camera shake (fx.shake stays 0; the shake code is kept). Driven by updateFx(dt) in the loop.
const fx = { pops: [], bits: [], shake: 0 };
const bitGeo = new THREE.BoxGeometry(1, 1, 1);
const FX_GROW = 0.07, FX_SHRINK = 0.11, BIT_LIFE = 0.35, FX_POP = 0.12, FX_FLASH = 0.35, FX_BITS = 4;
function popBlock(k, delayMs) {
  const m = k.mesh;
  m.material = m.material.clone(); // own material for the flash
  m.material.emissive.set(0xffffff); m.material.emissiveIntensity = 0;
  fx.pops.push({ m, k, t: -delayMs / 1000, burst: false });
}
function burstBits(k) {
  const x = k.x, y = flipY(k.y), s = Math.min(board.cw, board.ch);
  for (let i = 0; i < FX_BITS; i++) {
    const a = (i / FX_BITS) * Math.PI * 2 + Math.random() * 0.8, sp = 1.0 + Math.random() * 0.9;
    const b = new THREE.Mesh(bitGeo, hexMats[k.color]);
    b.position.set(x + Math.cos(a) * s * 0.2, y + Math.sin(a) * s * 0.2, STACK_FRONT_Z + 0.05);
    b.rotation.set(Math.random() * 3, Math.random() * 3, Math.random() * 3);
    const size = s * (0.1 + Math.random() * 0.06);
    b.scale.setScalar(size);
    scene.add(b);
    fx.bits.push({ b, vx: Math.cos(a) * sp, vy: Math.sin(a) * sp + 0.6, vz: 0.2 + Math.random() * 0.3, w: (Math.random() - 0.5) * 8, t: 0, size });
  }
}
function updateFx(dt) {
  for (let i = fx.pops.length - 1; i >= 0; i--) {
    const p = fx.pops[i]; p.t += dt;
    if (p.t < 0) continue;
    const m = p.m;
    if (p.t < FX_GROW) { // pop out: ease-out to 1 + FX_POP, light up
      const u = p.t / FX_GROW, e = 1 - (1 - u) * (1 - u);
      m.scale.setScalar(1 + FX_POP * e);
      m.material.emissiveIntensity = FX_FLASH * e;
    } else {
      if (!p.burst) { p.burst = true; burstBits(p.k); }
      const u = Math.min(1, (p.t - FX_GROW) / FX_SHRINK), e = u * u; // snap in: ease-in to 0
      m.scale.setScalar((1 + FX_POP) * (1 - e));
      m.material.emissiveIntensity = FX_FLASH * (1 - u);
      if (u >= 1) { hexGroup.remove(m); m.material.dispose(); fx.pops.splice(i, 1); }
    }
  }
  for (let i = fx.bits.length - 1; i >= 0; i--) {
    const q = fx.bits[i]; q.t += dt;
    q.vy -= 8 * dt;
    q.b.position.x += q.vx * dt; q.b.position.y += q.vy * dt; q.b.position.z += q.vz * dt;
    q.b.rotation.x += q.w * dt; q.b.rotation.y += q.w * 0.7 * dt;
    const u = q.t / BIT_LIFE;
    q.b.scale.setScalar(q.size * Math.max(0, 1 - u * u));
    if (u >= 1) { scene.remove(q.b); fx.bits.splice(i, 1); }
  }
  fx.shake = Math.max(0, fx.shake - dt * 0.25);
}
function clearFx() {
  for (const q of fx.bits) scene.remove(q.b);
  for (const p of fx.pops) p.m.material.dispose();
  fx.pops.length = 0; fx.bits.length = 0; fx.shake = 0;
}

// remove a block: pop animation (optionally delayed), then the collision opens around it (unless the caller
// rebuilds one region for a whole group)
function clearCell(k, delay = 0, rebuild = true) {
  if (k.open) return;
  k.open = true;
  popBlock(k, delay);
  if (!rebuild) return;
  const R = board.R * 2, y = flipY(k.y);
  rebuildField(k.x - R, y - R, k.x + R, y + R);
}

// Toon Blast tap: the tapped block and every block of the same colour connected to it through block sides
// (flood fill over the board's neighbours) pop together, rippling outward from the tapped one. A lone block
// still breaks on its own. The smoke's collision is rebuilt once, over the whole group.
function blast(k0) {
  if (k0.open) return;
  const group = [k0], depth = new Map([[k0, 0]]);
  for (let i = 0; i < group.length; i++)
    for (const n of board.neighbors(group[i]))
      if (!n.open && n.color === k0.color && !depth.has(n)) { depth.set(n, depth.get(group[i]) + 1); group.push(n); }
  let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
  for (const k of group) {
    clearCell(k, depth.get(k) * 28, false);
    const y = flipY(k.y);
    x0 = Math.min(x0, k.x); x1 = Math.max(x1, k.x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  const R = board.R * 2;
  rebuildField(x0 - R, y0 - R, x1 + R, y1 + R);
  // (camera shake off; for the arcade version: fx.shake = Math.min(0.07, 0.025 + 0.006 * group.length))
  return group.length;
}

// ------------------------------------------------------------------ game flow (experiment area: no win/lose)
function updateGame(dt) {
  game.t += dt;
  // 3D: the density lives on the GPU; read a z-averaged map back ~10 times a second, without stalling the GPU
  if (simMode === '3d' && (game.reads = (game.reads || 0) + 1) % 6 === 0) sim.readbackAsync();
  // once a path of stacks is broken up to the vent, the smoke source stops and the floor fan starts: clean air
  // from below pushes the smoke up and out through the gate (positive-pressure ventilation)
  const venting = simMode === '3d' ? !!sim.region && !sim.region.sealed : sim.reachesAir(emitter.x, emitter.y);
  if (venting && emitter.enabled) { emitter.enabled = false; fan.enabled = true; game.ventedAt = game.t; }
  // smoke layer: per column where the smoke under the ceiling stops; robust mean of the middle 60%
  sim.layerColumns(T.x0, T.x1, T.ceiling, T.floor, layerCols);
  const s = Array.from(layerCols).sort((a, b) => a - b);
  let lv = 0;
  for (let i = Math.floor(COLS * 0.2); i < Math.floor(COLS * 0.8); i++) lv += s[i];
  lv /= Math.floor(COLS * 0.8) - Math.floor(COLS * 0.2);
  game.layer += (lv - game.layer) * Math.min(1, dt * 3);
  meterInd.position.y = game.layer;
  // smoke right at the character's head (catches heavy smoke pooling up from the floor, not only the ceiling layer)
  let atHead;
  const hy = headY();
  if (simMode === '3d') {
    const i = Math.floor((crate.x - sim.x0) / sim.h), j = Math.floor((hy - sim.y0) / sim.h);
    atHead = sim.map[(j * sim.NX + i) * 4] / 255;
  } else atHead = sim.densityAt(crate.x, hy);
  game.atHead = atHead;
  const choking = game.layer < hy - 0.15 || atHead > 0.3, near = game.layer < hy + 0.5 || atHead > 0.08;
  playAnim(choking ? 'help' : near ? 'scared' : 'idle');
}

// ------------------------------------------------------------------ input
const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();
const pointerRay = (e) => { ndc.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1); ray.setFromCamera(ndc, camera); };

// Crate drag: grab the crate (or the character on it) and move it in the plane z = crate.z, inside crate.lim.
// The crate is a solid obstacle for the smoke, so its cells are refreshed while it moves (throttled).
const dragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), dragHit = new THREE.Vector3();
let drag = null, crateSolidsDirty = false;
const crateSynced = { x: crate.x, y: crate.y }, cratePrev = { x: crate.x, y: crate.y };
function planePoint(e) { pointerRay(e); dragPlane.constant = -crate.z; return ray.ray.intersectPlane(dragPlane, dragHit); }
// The crate's solid cells follow it every frame it moves: only the area around its old and new position is
// rewritten (3D), the 2D grid is cheap enough to redo whole.
function syncCrateSolids(force = false) {
  if (!force && !crateSolidsDirty) return;
  if (simMode === '3d' && !force) {
    const m = 0.2;
    sim.setSolidsRegion(field, inCrate3, Math.min(crateSynced.x, crate.x) - crate.hw - m, Math.min(crateSynced.y, crate.y) - crate.hh - m,
      Math.max(crateSynced.x, crate.x) + crate.hw + m, Math.max(crateSynced.y, crate.y) + crate.hh + m);
  } else sim.setSolids(field, simMode === '3d' ? inCrate3 : inCrate2);
  crateSynced.x = crate.x; crateSynced.y = crate.y;
  crateSolidsDirty = false;
}
// crate velocity (from dragging or falling) -> the simulation's moving obstacle, so it pushes the smoke
function updateCrateMotion(dt) {
  const k = 1 / Math.max(dt, 1e-3), lim = 8;
  const vx = THREE.MathUtils.clamp((crate.x - cratePrev.x) * k, -lim, lim), vy = THREE.MathUtils.clamp((crate.y - cratePrev.y) * k, -lim, lim);
  cratePrev.x = crate.x; cratePrev.y = crate.y;
  sim.box = { x: crate.x, y: crate.y, z: crate.z, hw: crate.hw, hh: crate.hh, hd: crate.hd, vx, vy };
}
// released crate falls (g = 9.8 m/s²) and lands on the floor with a small damped bounce
crate.vy = 0;
function updateCrateFall(dt) {
  const floorY = crate.lim.y0;
  if (drag || (crate.y <= floorY + 1e-4 && crate.vy === 0)) return;
  crate.vy -= 9.8 * dt;
  let y = crate.y + crate.vy * dt;
  if (y <= floorY) { y = floorY; crate.vy = crate.vy < -1.2 ? -crate.vy * 0.25 : 0; } // bounce only off a real impact
  moveCrate(crate.x, y);
}
function moveCrate(x, y) {
  const L = crate.lim;
  crate.x = THREE.MathUtils.clamp(x, L.x0, L.x1);
  crate.y = THREE.MathUtils.clamp(y, L.y0, L.y1);
  crateGroup.position.x = crate.x; crateGroup.position.y = crate.y;
  crateSolidsDirty = true;
}

// a tap (not a drag) clears a hex, so orbit drags in free-cam mode don't clear stacks by accident
let downAt = null;
// (registered before OrbitControls, so a crate grab can stop the orbit from starting)
renderer.domElement.addEventListener('pointerdown', (e) => {
  downAt = [e.clientX, e.clientY];
  pointerRay(e);
  if (ray.intersectObject(crateGroup, true).length && planePoint(e)) {
    drag = { id: e.pointerId, ox: dragHit.x - crate.x, oy: dragHit.y - crate.y };
    crate.vy = 0; // caught mid-fall
    try { renderer.domElement.setPointerCapture(e.pointerId); } catch { /* no active pointer (synthetic events) */ }
    e.stopImmediatePropagation();
    hideHint();
  }
});
renderer.domElement.addEventListener('pointermove', (e) => {
  if (drag && e.pointerId === drag.id && planePoint(e)) moveCrate(dragHit.x - drag.ox, dragHit.y - drag.oy);
});
const endDrag = (e) => { if (drag && e.pointerId === drag.id) { drag = null; downAt = null; } }; // solids follow per frame
renderer.domElement.addEventListener('pointerup', endDrag); // before the tap handler: a crate drag is never a tap
renderer.domElement.addEventListener('pointercancel', endDrag);

// tutorial hand: shows the crate can be dragged; goes away after the first drag (?nohint skips it)
const hint = document.createElement('div');
hint.id = 'dragHint';
// (trail: a curved dashed path from the crate up-right to where the hand releases, with an arrowhead)
hint.innerHTML = '<div class="glow"></div>' +
  '<svg class="trail" viewBox="0 0 130 112"><path d="M6 104 Q 40 40 110 14"/><polygon points="122,8 104,6 112,22"/></svg>' +
  '<div class="ring"></div><div class="hand">👆</div><div class="label">Drag to move</div>';
document.body.append(hint);
let hintOn = !params.has('nohint');
hint.style.display = hintOn ? 'block' : 'none';
function hideHint() { hintOn = false; hint.style.display = 'none'; }
const _hv = new THREE.Vector3();
function placeHint() {
  if (!hintOn) return;
  _hv.set(crate.x, crate.y, crate.z + crate.hd).project(camera);
  const x = (_hv.x * 0.5 + 0.5) * innerWidth;
  hint.style.left = x + 'px';
  hint.style.top = (-_hv.y * 0.5 + 0.5) * innerHeight + 'px';
  // keep the label on screen (the crate sits near the left wall; on a phone the centred label would be cut off)
  const lab = hintLabel, half = lab.offsetWidth / 2, pad = 8;
  lab.style.marginLeft = Math.min(Math.max(0, pad + half - x), innerWidth - pad - half - x) + 'px';
}
const hintLabel = hint.querySelector('.label');

renderer.domElement.addEventListener('pointerup', (e) => {
  if (!downAt || Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 8) return;
  downAt = null;
  pointerRay(e);
  const hit = ray.intersectObjects(hexGroup.children, false)[0];
  if (hit) blast(hit.object.userData.cell);
});

// ------------------------------------------------------------------ free camera (A)
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.enabled = false;
orbit.enableDamping = true;
orbit.dampingFactor = 0.1;
let freeCam = false;
const camBtn = document.getElementById('freecam');
function setFreeCam(on) {
  freeCam = on;
  orbit.enabled = on;
  camBtn.classList.toggle('on', on);
  if (on) {
    orbit.target.set(0.05, 3.75, MAP.waterZ);
    camera.near = 0.1; camera.far = 200;
    camera.updateProjectionMatrix();
    orbit.update();
  } else resize(); // snap back to the game framing
}
addEventListener('keydown', (e) => { if (e.code === 'KeyA' && !e.repeat) setFreeCam(!freeCam); });
camBtn.onclick = () => setFreeCam(!freeCam);
document.getElementById('reset').onclick = () => { layoutMode = 'default'; reset(); };
document.getElementById('filltest').onclick = () => { layoutMode = 'fillTest'; reset(); };
document.getElementById('quality').value = qName;
document.getElementById('quality').onchange = (e) => { params.set('q', e.target.value); location.search = params.toString(); };
let debugDens = false;
document.getElementById('debug').onclick = (e) => {
  debugDens = !debugDens; e.target.classList.toggle('on', debugDens);
  sheet.mat.uniforms.uDebug.value = volume.compMat.uniforms.uDebug.value = debugDens ? 1 : 0;
};

// ------------------------------------------------------------------ layout
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  volume.setSize(w, h);
  if (freeCam) { camera.updateProjectionMatrix(); return; }
  // fit x∈[-2.75,2.85], y∈[-0.9,8.4] at the board plane (z≈2)
  const fitW = 5.6, fitH = 9.3, cy = 3.75, t = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const dist = Math.max(fitH / (2 * t), fitW / (2 * t * camera.aspect));
  camera.position.set(0.05, cy, 2 + dist);
  camera.lookAt(0.05, cy, 2);
  camBase.copy(camera.position); // (the blast shake offsets from here)
  camera.near = Math.max(1, dist - 6); camera.far = dist + 12;
  camera.updateProjectionMatrix();
  // free screen space left of the tank -> dock the milestone panel there
  const edge = new THREE.Vector3(MAP.tank.x0 - 0.45, cy, 2).project(camera);
  freeLeftPx = (edge.x * 0.5 + 0.5) * w;
  panel?.layout(freeLeftPx);
}
let freeLeftPx = 0, panel = null;
var camBase = new THREE.Vector3(); // (var: resize() below runs before this line would otherwise initialise it)
addEventListener('resize', resize);
resize();
reset();

// ------------------------------------------------------------------ milestone panel
{
  const su = sheet.mat.uniforms, vu = volume.mat.uniforms;
  const look = { color: params.get('smokeColor') ? '#' + params.get('smokeColor') : '#1a9900', shadow: '#0f3800', glow: '#2a9e00', thin: '#2bff00' };
  const lookSection = {
    label: 'Smoke look (all)',
    desc: 'Lit colour, colour in its own shadow, and the glow colour of hot smoke, shared by every renderer.',
    params: [
      { key: 'color', label: 'smoke color', color: true, value: look.color },
      { key: 'shadow', label: 'shadow color', color: true, value: look.shadow },
      { key: 'glow', label: 'glow color', color: true, value: look.glow },
      { key: 'thin', label: 'thin smoke color', color: true, value: look.thin, title: 'colour of thin smoke (edges, wisps); the dense core uses the smoke color' },
      { key: 'tint', label: 'density tint', min: 0, max: 1, step: 0.01, value: vu.uTint.value, title: 'how far thin smoke shifts toward the thin smoke color (0 = one flat colour)' },
      { key: 'heatDens', label: 'heat → density', min: 0, max: 5, step: 0.01, value: vu.uHeatDens.value, title: 'hot smoke looks dense, cooling smoke thins out: density × (1 + strength·(T/Tref − 1)), T/Tref capped at 2, never below 0. 1 = proportional to temperature, above 1 = stronger contrast; 0 = off' },
      { key: 'heatRef', label: 'normal at temp', min: 0.1, max: 3, step: 0.05, value: vu.uHeatRef.value, title: 'temperature at which smoke has its normal density (the source is at "source heat"); lower = smoke stays dense longer as it cools' },
      { label: 'presets', buttons: [
        { label: 'Gray gas', title: 'grey smoke colours (the defaults)', onClick: () => applyLookPreset(LOOK_PRESETS.gray) },
        { label: 'Green gas', title: 'toxic green smoke colours', onClick: () => applyLookPreset(LOOK_PRESETS.green) },
      ] },
    ],
    apply: (key, v) => {
      if (key === 'tint') { su.uTint.value = vu.uTint.value = v; return; }
      if (key === 'heatDens') { vu.uHeatDens.value = sheet.heatDens = v; return; }
      if (key === 'heatRef') { vu.uHeatRef.value = sheet.heatRef = v; return; }
      look[key] = v;
      for (const u of [su, vu]) { u.uColor.value.set(look.color); u.uShadowColor.value.set(look.shadow); u.uGlowColor.value.set(look.glow); u.uThinColor.value.set(look.thin); }
    },
  };
  // colour presets: set every look value and move the pickers / slider to match
  const LOOK_PRESETS = {
    gray: { color: '#949494', shadow: '#383838', glow: '#969696', thin: '#c9c9c9', tint: 1 },
    green: { color: '#1a9900', shadow: '#0f3800', glow: '#2a9e00', thin: '#2bff00', tint: 1 }, // (= the defaults)
  };
  function applyLookPreset(preset) {
    for (const p of lookSection.params) {
      if (!(p.key in preset)) continue;
      p._set?.(preset[p.key]);
      lookSection.apply(p.key, preset[p.key]);
    }
  }
  lookSection.apply('color', look.color);
  const methods = [
    {
      id: 'flat', label: '1 · Flat smoke sheet', renderer: sheet,
      desc: 'The 2D grid as one transparent sheet in the tank: Beer–Lambert opacity, light from above with self-shadowing, scrolling noise for detail.',
      params: [
        { key: 'opacity', label: 'opacity', min: 0.2, max: 20, log: true, step: 0.05, value: su.uOpacity.value, title: 'how opaque one unit of density is' },
        { key: 'shadow', label: 'self shadow', min: 0, max: 1, step: 0.01, value: su.uShadow.value },
        { key: 'shadowK', label: 'shadow depth', min: 0.1, max: 12, log: true, step: 0.05, value: sheet.shadowK, title: 'light extinction from above (higher = darker lower layers)' },
        { key: 'detail', label: 'noise detail', min: 0, max: 1, step: 0.01, value: su.uDetail.value },
        { key: 'glow', label: 'heat glow', min: 0, max: 4, step: 0.05, value: CFG.source === 'fire' ? 1.5 : 0, title: 'hot smoke glows (fire look)' },
      ],
      apply: (v) => { su.uOpacity.value = v.opacity; su.uShadow.value = v.shadow; sheet.shadowK = v.shadowK; su.uDetail.value = v.detail; su.uGlow.value = v.glow; },
    },
    {
      id: 'vol3d', label: '2 · Full 3D volume', renderer: volume, sim: '3d',
      desc: 'A real 3D smoke grid simulated on the GPU (z-slices in one atlas texture), raymarched as a volume: absorption along the view ray, light from above with self-shadowing, heat glow.',
      params: [
        { key: 'sigma', label: 'density', min: 0.2, max: 20, log: true, step: 0.05, value: vu.uSigma.value, title: 'extinction per unit density and length' },
        { key: 'shadow', label: 'self shadow', min: 0, max: 1, step: 0.01, value: vu.uShadow.value },
        { key: 'shadowSigma', label: 'shadow depth', min: 0.1, max: 12, log: true, step: 0.05, value: 12, title: 'light extinction toward the sun (higher = darker inside)' },
        { key: 'amb', label: 'ambient', min: 0, max: 1, step: 0.01, value: vu.uAmb.value, title: 'light that reaches even fully shadowed smoke' },
        { key: 'stepScale', label: 'march step', min: 0.2, max: 2, step: 0.05, value: vu.uStep.value, title: 'in grid cells (smaller = finer, slower)' },
        { key: 'edge', label: 'thick at', min: 0.01, max: 1, log: true, step: 0.005, value: vu.uEdge.value, title: 'density at which smoke becomes fully thick (lower = denser, more solid smoke)' },
        { key: 'detail', label: 'edge erosion', min: 0, max: 1, step: 0.01, value: vu.uDetail.value, title: 'noise eats the thin edges into wisps; the dense core stays solid' },
        { key: 'soft', label: 'edge softness', min: 0, max: 8, step: 0.1, value: volume.compMat.uniforms.uSoft.value, title: 'depth-aware blur of the smoke layer in screen pixels: removes speckle and jagged edges (0 = off)' },
        { key: 'res', label: 'smoke resolution', min: 0.25, max: 1, step: 0.05, value: volume.resScale, title: 'smoke render resolution vs. the screen (lower = faster, softer)' },
        { key: 'warp', label: 'billows', min: 0, max: 12, step: 0.1, value: vu.uWarp.value, title: 'how far noise pushes the smoke surface in and out (grid cells): lumpy, billowy outline' },
        { key: 'noiseScale', label: 'noise scale', min: 0.2, max: 4, log: true, step: 0.01, value: vu.uNoiseScale.value, title: 'higher = smaller, finer wisps' },
        { key: 'glow', label: 'heat glow', min: 0, max: 4, step: 0.05, value: CFG.source === 'fire' ? 1.5 : 0.1, title: 'hot smoke glows (fire look)' },
      ],
      apply: (v) => {
        vu.uSigma.value = v.sigma; vu.uShadow.value = v.shadow; vu.uAmb.value = v.amb; vu.uStep.value = v.stepScale; vu.uDetail.value = v.detail; vu.uGlow.value = v.glow;
        vu.uEdge.value = v.edge; vu.uNoiseScale.value = v.noiseScale; vu.uWarp.value = v.warp;
        volume.compMat.uniforms.uSoft.value = v.soft; volume.setResolution(v.res);
        volume.shadowSigma = v.shadowSigma;
      },
    },
  ];
  const so = sim.o;
  const shared = {
    label: 'Physics (all)',
    desc: '2D grid smoke (Stable Fluids + buoyancy + vorticity confinement) shared by every renderer; changes apply live and survive reset.',
    params: [
      { key: 'source', label: 'source', options: ['pipe', 'fire'], value: CFG.source, title: 'pipe: low in the tank wall · fire: on the tank floor' },
      { key: 'buoyancy', label: 'buoyancy', min: 0, max: 12, step: 0.1, value: so.buoyancy, title: 'upward push per unit temperature' },
      { key: 'weight', label: 'smoke weight', min: 0, max: 20, step: 0.05, value: so.weight, title: 'downward pull per unit density (m/s²): high values make the smoke sink and pool on the floor' },
      { key: 'expansion', label: 'fill rate m³/s', min: 0, max: 50, step: 0.1, value: so.expansion ?? 0, title: '3D only: smoke volume pushed out of the source each second (the tank is ~29 m³)' },
      { key: 'viscosity', label: 'viscosity m²/s', min: 0, max: 2, step: 0.005, value: so.viscosity, title: 'thickness of the smoke flow: diffuses velocity, so swirls die out and the smoke moves in smooth, slow masses (air ≈ 0.000015; 0 = off)' },
      { key: 'vorticity', label: 'swirl', min: 0, max: 10, step: 0.1, value: so.vorticity, title: 'vorticity confinement: keeps small curls alive' },
      { key: 'cooling', label: 'cooling /s', min: 0, max: 3, step: 0.01, value: so.cooling },
      { key: 'fade', label: 'fade /s', min: 0, max: 1, step: 0.005, value: so.fade, title: 'density dissipation' },
      { key: 'drag', label: 'air drag /s', min: 0, max: 3, step: 0.01, value: so.drag },
      { key: 'iterations', label: 'pressure iters', min: 4, max: 150, step: 1, value: so.iterations, title: 'pressure solve iterations (cost vs. incompressibility)' },
      { key: 'jetSpeed', label: 'jet speed', min: 0, max: 6, step: 0.05, value: CFG.jetSpeed },
      { key: 'srcDensity', label: 'source density', min: 0, max: 1, step: 0.01, value: CFG.srcDensity, title: '0 turns the source off' },
      { key: 'srcTemp', label: 'source heat', min: 0, max: 3, step: 0.05, value: CFG.srcTemp },
      { key: 'srcRadius', label: 'source radius', min: 0.05, max: 0.5, step: 0.01, value: CFG.srcRadius },
      { key: 'fanRate', label: 'fan m³/s', min: 0, max: 20, step: 0.1, value: CFG.fanRate, title: 'floor fan, on once the gate opens: clean air pushed in per second (3D)' },
      { key: 'fanSpeed', label: 'fan speed', min: 0, max: 5, step: 0.05, value: CFG.fanSpeed, title: 'floor fan air speed (m/s)' },
      { key: 'fanWidth', label: 'fan width', min: 0.1, max: 12, step: 0.01, value: +CFG.fanWidth.toFixed(2), title: 'floor fan width (m), centred; 4.76 = wall to wall. Wider than the tank, the same air is spread more evenly right up to the walls (the fan profile tapers at its ends). Always spans the full tank depth (3D)' },
    ],
    apply: (key, v) => {
      if (key === 'source') { CFG.source = v; reset(); return; }
      if (key in CFG) { CFG[key] = v; syncEmitter(); return; }
      sim.o[key] = v; simOverrides[simMode][key] = v;
    },
  };
  panel = createMilestonePanel({
    title: 'Smoke rendering milestones',
    methods, shared, sections: [lookSection], initial: simMode === '3d' ? 'vol3d' : 'flat',
    onSelect: (m) => {
      smoke = m.renderer;
      sheet.setVisible(smoke === sheet);
      const want = m.sim || '2d';
      if (want !== simMode) {
        simMode = want;
        reset();
        panel?.setShared(Object.fromEntries(shared.params.filter((p) => !(p.key in CFG) && p.key in sim.o).map((p) => [p.key, sim.o[p.key]])));
      }
    },
  });
  panel.layout(freeLeftPx);
}
if (params.has('orbitTest')) { setFreeCam(true); const v = (params.get('orbitTest') || '5,7,11').split(',').map(Number); camera.position.set(v[0], v[1], v[2]); orbit.update(); }

// ------------------------------------------------------------------ loop
const STEP = 1 / Q.simHz; // simulation step (30 Hz on phones: half the simulation cost, rendering stays per frame)
let acc = 0, last = performance.now(), fpsT = 0, frames = 0, simMs = 0, simAcc = 0, fps = 0;
// ?prof: GPU-synced per-stage timings in the HUD (the syncs cost a little themselves; read the split, not the fps)
const PROF = params.has('prof') ? {} : null, gl = renderer.getContext();
let profLine = '';
if (PROF) volume.prof = PROF;
renderer.setAnimationLoop(() => {
  const now = performance.now();
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  acc += dt;
  let steps = 0;
  if (PROF) gl.finish();
  const t0 = performance.now();
  while (acc >= STEP && steps < 2) { sim.step(STEP); acc -= STEP; steps++; }
  if (steps === 2) acc = 0; // drop time instead of spiralling on slow devices
  if (PROF) { gl.finish(); PROF.sim = (PROF.sim || 0) + performance.now() - t0; PROF.steps = (PROF.steps || 0) + steps; }
  simAcc += performance.now() - t0;
  if (steps) updateGame(STEP * steps);
  updateCrateFall(dt);
  updateCrateMotion(dt); // before the solids sync: the solvers need the crate's current box
  syncCrateSolids();
  placeHint();
  mixer.update(dt);
  if (freeCam) orbit.update();
  updateFx(dt);
  if (!freeCam) { // blast shake: a random offset of the fixed game camera, fading out over ~0.25 s
    camera.position.copy(camBase);
    if (fx.shake > 0) camera.position.add(new THREE.Vector3((Math.random() - 0.5) * 2 * fx.shake, (Math.random() - 0.5) * 2 * fx.shake, 0));
  }
  smoke.update(sim, now / 1000);
  smoke.render(scene);

  frames++; fpsT += dt;
  if (fpsT > 0.5) {
    if (PROF) { // averages per frame
      const f = (k) => ((PROF[k] || 0) / frames).toFixed(1);
      profLine = `\nms/frame: sim ${f('sim')} (${((PROF.steps || 0) / frames).toFixed(2)} steps) | light ${f('light')} | scene ${f('scene')} | march ${f('march')} | accum ${f('accum')} | blend ${f('blend')}`;
      for (const k in PROF) if (k !== '_t') PROF[k] = 0;
    }
    fps = frames / fpsT; simMs = simAcc / frames; frames = 0; fpsT = 0; simAcc = 0;
    // HUD text only twice a second: rewriting it every frame re-lays out the page (measurable on phones)
    const grid = simMode === '3d' ? `${sim.NX}x${sim.NY}x${sim.NZ} GPU (${Q.c3})` : `${sim.W}x${sim.H} (${Q.cell})`;
    hud.textContent = `${fps.toFixed(0)} fps | sim ${simMs.toFixed(2)} ms | grid ${grid} | q=${qName}${isPhone ? ' (phone)' : ''} | build ${BUILD}\n` +
      `smoke ${sim.totalSmoke().toFixed(2)} | layer ${game.layer.toFixed(2)} / head ${headY().toFixed(2)} (smoke at head ${(game.atHead ?? 0).toFixed(2)}) | ${CFG.source}${game.ventedAt != null ? ` | venting, fan on (since ${game.ventedAt.toFixed(1)} s)` : ' | sealed'}` + profLine;
  }
});
window.dbg = {
  get sim() { return sim; }, board, field, game: () => game, camera, clearCell, blast, updateFx, fx, sheet, volume, CFG, renderer, scene, crate, moveCrate, headY, updateCrateFall,
  // deterministic stepping for tests (works even when rAF is throttled)
  advance(sec) {
    for (let i = 0; i < Math.round(sec * Q.simHz); i++) { sim.step(STEP); updateGame(STEP); updateCrateFall(STEP); updateCrateMotion(STEP); syncCrateSolids(); mixer.update(STEP); }
    if (simMode === '3d') sim.readback();
    smoke.update(sim, performance.now() / 1000); smoke.render(scene);
    return { smoke: +sim.totalSmoke().toFixed(3), layer: +game.layer.toFixed(3) };
  },
  // clear the cells forming a path from the channel up to the vent (the drain ring, now at the top)
  // open a path from the end of the default channel (row 4) to the drain cell: straight down, then along the
  // bottom row (grid: orthogonal steps only; hex: the original zig-zag)
  carvePath() {
    const d = board.drainCell, t = board.topCell.c, cells = [];
    if (board.shape === 'grid') {
      for (let r = 5; r < board.rows; r++) cells.push([r, t]);
      for (let c = Math.min(t, d.c); c <= Math.max(t, d.c); c++) cells.push([board.rows - 1, c]);
    } else cells.push([5, t - 1], [6, d.c], [6, d.c + 1], [7, d.c]);
    for (const [r, c] of cells) { const k = board.cell(r, c); if (k && !k.open) clearCell(k); }
  },
};
// test hooks: ?carve opens the drain path, ?advance=S simulates S seconds up front
if (params.has('carve')) dbg.carvePath();
if (params.has('advance')) dbg.advance(+params.get('advance') || 1);
