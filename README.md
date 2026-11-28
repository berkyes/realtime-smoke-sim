# Real-Time 3D Smoke Simulation

[![Real-Time 3D Smoke Simulation](docs/thumbnail.png)](https://berkyesildurak.com/experiments/smoke-simulation)

Interactive GPU fluid with volumetric rendering.

A grid-based fluid running entirely on the GPU. Walls, destructible blocks and a draggable crate act as solid boundaries, and the crate pushes the smoke around.

**Demo:** [Live demo scenes](https://berkyesildurak.com/experiments/smoke-simulation)

## Technical notes

**Libraries:** three.js 0.169, GLSL shaders, esbuild.

**Techniques**
- Stable Fluids solver in GPU shaders: advect the smoke along the flow, add buoyancy and swirl, then solve pressure so the gas stays incompressible.
- Solid boundaries from the level, and the crate's velocity is passed into the flow so it pushes the smoke instead of cutting through it.
- Volumetric ray marching through the density field, accumulating light and absorption, with a precomputed light volume for self-shadowing.
