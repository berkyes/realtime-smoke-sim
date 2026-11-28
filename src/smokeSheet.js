// Milestone 1 — flat smoke sheet for Smoke2D (three.js).
// The grid (density, temperature, light from above) is uploaded each frame as a small RGBA8 texture and drawn
// on one transparent plane in the tank at z = planeZ, behind the hex stacks and in front of the tank interior.
//  R = density, G = temperature, B = light reaching the cell from above (exp(-k·Σ density above), self-shadow),
//  A = solid mask (debug view only).
// Shading: alpha = 1 - exp(-density·opacity) (Beer–Lambert), colour = mix(shadow, smoke, light) + glow·T²,
// with two scrolling noise lookups that break up the grid look (UV wobble + density breakup).
import * as THREE from 'three';

export class SmokeSheet {
  constructor(renderer, camera, scene, { W, H, x0, y0, h, planeZ = 1.9, noiseTex = null } = {}) {
    this.renderer = renderer;
    this.camera = camera;
    this.W = W; this.H = H;
    this.data = new Uint8Array(W * H * 4);
    this.tex = new THREE.DataTexture(this.data, W, H, THREE.RGBAFormat, THREE.UnsignedByteType);
    this.tex.minFilter = this.tex.magFilter = THREE.LinearFilter;
    this.tex.needsUpdate = true;
    this.shadowK = 2.5; // light extinction per unit density·length (self-shadow strength from above)
    this.heatDens = 5; this.heatRef = 1; // heat -> density (see update)
    this.mat = new THREE.ShaderMaterial({
      uniforms: {
        tSmoke: { value: this.tex }, tNoise: { value: noiseTex }, uTime: { value: 0 },
        uColor: { value: new THREE.Color('#c9ccd2') }, uShadowColor: { value: new THREE.Color('#2b2d33') }, uGlowColor: { value: new THREE.Color('#ff7a2a') },
        uOpacity: { value: 4 }, uShadow: { value: 0.8 }, uDetail: { value: 0.6 }, uGlow: { value: 0 }, uDebug: { value: 0 },
        uTint: { value: 1 }, uThinColor: { value: new THREE.Color('#6e6e6e') }, // colour by density (see the volume renderer)
        uAspect: { value: new THREE.Vector2(W * h, H * h) },
      },
      vertexShader: /* glsl */ `varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
      fragmentShader: /* glsl */ `
        uniform sampler2D tSmoke, tNoise; uniform vec3 uColor, uShadowColor, uGlowColor, uThinColor; uniform vec2 uAspect;
        uniform float uTime, uOpacity, uShadow, uDetail, uGlow, uDebug, uTint;
        varying vec2 vUv;
        void main(){
          if (uDebug > 0.5) { vec4 s = texture2D(tSmoke, vUv); gl_FragColor = vec4(vec3(s.r) + vec3(s.a * 0.5, 0.0, 0.0), 0.85); return; }
          vec2 w = vUv * uAspect; // world-scaled coordinates so the noise isn't stretched
          vec2 n = texture2D(tNoise, w * 0.35 + vec2(0.0, -uTime * 0.04)).rg - 0.5;
          vec4 s = texture2D(tSmoke, vUv + n * uDetail * 0.012);
          float br = texture2D(tNoise, w * 0.8 + vec2(uTime * 0.015, -uTime * 0.09)).r;
          float d = s.r * mix(1.0, 0.55 + 0.9 * br, uDetail); // breakup: puffy, not a smooth gradient
          float a = 1.0 - exp(-d * uOpacity);
          if (a < 0.003) discard;
          float lit = mix(1.0, s.b, uShadow);
          // colour by density: thin smoke shifts toward a pale version of the smoke colour, the dense core keeps it
          float dn = clamp(s.r, 0.0, 1.0);
          vec3 base = mix(mix(uColor, uThinColor, uTint), uColor, dn * dn);
          vec3 col = mix(uShadowColor, base, lit) + uGlowColor * (s.g * s.g) * uGlow;
          gl_FragColor = vec4(col, a);
          #include <colorspace_fragment>
        }`,
      transparent: true, depthWrite: false,
    });
    const geo = new THREE.PlaneGeometry(W * h, H * h);
    this.mesh = new THREE.Mesh(geo, this.mat);
    this.mesh.position.set(x0 + (W * h) / 2, y0 + (H * h) / 2, planeZ);
    this.mesh.renderOrder = 10;
    scene.add(this.mesh);
  }

  setVisible(on) { this.mesh.visible = on; }

  update(sim, time) {
    const { W, H, data } = this, d = sim.d, T = sim.T, solid = sim.solid, k = this.shadowK * sim.h;
    const hk = this.heatDens || 0, href = this.heatRef || 1;
    // light from straight above: march each column top-down, accumulating density
    for (let i = 0; i < W; i++) {
      let acc = 0;
      for (let j = H - 1; j >= 0; j--) {
        const c = j * W + i, o = c * 4, tv = T[c];
        // heat -> density (as in the volume renderer): ×(1 + k·(T/Tref − 1)), T/Tref capped at 2, never below 0
        const dv = d[c] * Math.max(0, 1 + hk * (Math.min(Math.max(tv / href, 0), 2) - 1));
        data[o] = dv >= 1 ? 255 : dv * 255;
        data[o + 1] = tv >= 1 ? 255 : tv * 255;
        data[o + 2] = Math.exp(-acc) * 255;
        data[o + 3] = solid[c] ? 255 : 0;
        acc += dv * k;
      }
    }
    this.tex.needsUpdate = true;
    this.mat.uniforms.uTime.value = time;
  }

  render(scene) { this.renderer.setRenderTarget(null); this.renderer.render(scene, this.camera); }
}
