// Build a single self-contained HTML file: all JS (incl. three.js) bundled + inlined, all assets embedded.
// usage: node tools/build-single.mjs [outFile]   (default: ~/Desktop/smoke_sim.html)
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.resolve(process.argv[2] || path.join(os.homedir(), 'Desktop', 'smoke_sim.html'));
const rd = (p) => fs.readFileSync(path.join(root, p));
const mime = (p) => ({ '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.bin': 'application/octet-stream', '.hdr': 'application/octet-stream', '.glb': 'model/gltf-binary' })[path.extname(p).toLowerCase()] || 'application/octet-stream';
const dataUri = (p) => `data:${mime(p)};base64,${rd(p).toString('base64')}`;

// glTF with its buffers + images embedded as data URIs (kept as a JSON string -> GLTFLoader.parseAsync, no double base64)
function embedGltf(gltfPath) {
  const dir = path.dirname(gltfPath);
  const j = JSON.parse(rd(gltfPath).toString('utf8'));
  for (const b of j.buffers || []) if (b.uri && !b.uri.startsWith('data:')) b.uri = dataUri(path.join(dir, b.uri));
  for (const im of j.images || []) if (im.uri && !im.uri.startsWith('data:')) im.uri = dataUri(path.join(dir, im.uri));
  return JSON.stringify(j);
}

// 1) copy src to a temp dir and point the asset loads at embedded data
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'smokesim-'));
fs.cpSync(path.join(root, 'src'), path.join(tmp, 'src'), { recursive: true });
fs.writeFileSync(path.join(tmp, 'src', 'embedded-assets.js'),
  `export const MAP_GLTF = ${JSON.stringify(embedGltf('assets/map/map.gltf'))};\n` +
  `export const CHAR_GLTF = ${JSON.stringify(embedGltf('assets/char/char.gltf'))};\n` +
  `export const ENV_HDR = ${JSON.stringify(dataUri('assets/env.hdr'))};\n` +
  `export const WATER_NORMAL = ${JSON.stringify(dataUri('assets/map/textures/water_normy.jpg'))};\n` +
  `export const CUBE_GLB = ${JSON.stringify(dataUri('assets/board/cube.glb'))};\n`);
const mainPath = path.join(tmp, 'src', 'main.js');
let main = fs.readFileSync(mainPath, 'utf8');
const swaps = [
  ["gltfLoader.loadAsync('assets/map/map.gltf')", "gltfLoader.parseAsync(EMB.MAP_GLTF, '')"],
  ["gltfLoader.loadAsync('assets/char/char.gltf')", "gltfLoader.parseAsync(EMB.CHAR_GLTF, '')"],
  ["new RGBELoader().loadAsync('assets/env.hdr')", 'new RGBELoader().loadAsync(EMB.ENV_HDR)'],
  ["new THREE.TextureLoader().loadAsync('assets/map/textures/water_normy.jpg')", 'new THREE.TextureLoader().loadAsync(EMB.WATER_NORMAL)'],
  ["gltfLoader.loadAsync('assets/board/cube.glb')", 'gltfLoader.loadAsync(EMB.CUBE_GLB)'], // (GLB as a data: URI)
];
for (const [a, b] of swaps) {
  if (!main.includes(a)) throw new Error('asset load not found in main.js: ' + a);
  main = main.replace(a, b);
}
main = "import * as EMB from './embedded-assets.js';\n" + main;
fs.writeFileSync(mainPath, main);

// 2) bundle (three resolved from node_modules; ESM output keeps top-level await)
const result = await esbuild.build({
  entryPoints: [mainPath],
  bundle: true,
  format: 'esm',
  minify: true,
  target: 'es2022',
  write: false,
  nodePaths: [path.join(root, 'node_modules')],
  legalComments: 'none',
  logLevel: 'warning',
});
const js = result.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');

// 3) inline into index.html (drop the CDN import map and the external module script)
let html = rd('index.html').toString('utf8');
html = html.replace(/<script type="importmap">[\s\S]*?<\/script>\s*/, '');
const tag = '<script type="module" src="src/main.js"></script>';
if (!html.includes(tag)) throw new Error('main.js script tag not found in index.html');
html = html.replace(tag, () => `<script type="module">${js}</script>`);
fs.writeFileSync(out, html);
fs.rmSync(tmp, { recursive: true, force: true });
console.log(`wrote ${out} (${(fs.statSync(out).size / 1048576).toFixed(2)} MB)`);
