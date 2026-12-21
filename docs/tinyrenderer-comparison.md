# Tinyrenderer And Habr Comparison

`octo-render` started from the same educational direction as tinyrenderer: implement enough of the graphics pipeline in software to understand what OpenGL normally hides. It is not a line-for-line port. It is a Rust implementation with a CLI, tests, docs, benchmarks, gallery renders and a separate `wgpu` viewer.

References:

- Habr article provided in planning: <https://habr.com/en/post/248153/>
- Tinyrenderer wiki: <https://github.com/ssloy/tinyrenderer/wiki/>

## Lesson Coverage

| Tinyrenderer/Habr topic | Repo status | Evidence |
| --- | --- | --- |
| Lesson 0: image output and project setup | Implemented | PNG/TGA-capable CLI output and gallery renders |
| Lesson 1: Bresenham line drawing | Implemented | `draw_line` plus line benchmark and tests |
| Lesson 2: triangle rasterization and culling | Implemented and extended | Barycentric rasterizer, top-left fill rule, cull state, front-face winding. Geometric normals point outward for counter-clockwise faces, the OBJ convention; tinyrenderer's lesson 2 uses the inward normal with a light-travel direction instead |
| Lesson 3: hidden-face removal / z-buffer | Implemented and extended | depth clear/test/write state and z-buffer tests |
| Lesson 4: perspective projection | Implemented | model/view/projection transforms and perspective-correct varyings |
| Lesson 5: moving camera | Implemented | `--camera` and look-at transform; the light is fixed in world space and lighting is evaluated in view space. The projection keeps tinyrenderer's form, so framing is fixed and perspective corresponds to twice the camera distance |
| Lesson 6: shader abstraction | Implemented and extended | Rust `Shader` trait with Gouraud, texture, normal-map, normal-debug, depth and shadow shaders, Blinn-Phong specular and per-face materials. Flat mode is a separate per-face path, not a trait shader |
| Lesson 6bis: tangent-space normal mapping | Implemented | Per-pixel tangent frame from UV gradients, orthogonalized against the interpolated vertex normal; CLI or MTL normal map |
| Lesson 7: shadow mapping | Implemented and extended | configurable shadow size, bias, no-filter/PCF, debug shadow map |
| Lesson 8: ambient occlusion | Implemented subset | Screen-space pass that counts neighbours above each pixel's tangent plane; AO debug map. Not hemisphere sampling |
| Lesson 9: real OpenGL / GLSL app | Separated deliberately | `octo-app` is a `wgpu` viewer/comparison layer, not the CPU proof |

## Extended Beyond The Lessons

Around the lesson material the repo adds:

- robust OBJ parsing with polygon triangulation, negative indices and smooth normals for meshes without `vn`
- OBJ/MTL material loading with per-face `usemtl` materials and diffuse and normal-map references
- explicit OpenGL-like render state exposed through CLI flags
- six-plane frustum clipping with varying preservation
- deterministic top-left raster fill behavior
- texture wrap/filter controls including simplified mipmaps
- alpha and additive blending
- debug outputs for depth, normals, shadow map, and AO
- Criterion benchmarks for primitives and full-frame renders
- golden-image tests for every render mode, plus a regression test for each defect fixed after the December 2026 audit
- written architecture, benchmark, profiling and case-study docs

## Not Implemented

These are outside the current claim:

- full OpenGL API compatibility
- GLSL/SPIR-V shader compilation
- command buffers, VAOs, VBOs, or uniform-buffer abstractions
- stencil buffer
- MSAA
- cubemaps
- instancing
- derivative-based shader functions
- gamma-correct color pipeline
- full material system with PBR or multiple texture formats

## Scope

The claim is:

> A from-scratch Rust CPU software rasterizer implementing core OpenGL-style pipeline stages, with tests, benchmarks and debug outputs.

The claim is not:

> A replacement for OpenGL.

The distinction matters: the repo shows the graphics fundamentals implemented by hand, and asks no one to believe a compatibility claim it cannot back.

