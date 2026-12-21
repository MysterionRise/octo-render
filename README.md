# octo-render

A from-scratch Rust software renderer that implements the core of an OpenGL-style pipeline on the CPU: OBJ and MTL loading, vertex transforms, six-plane clipping, barycentric rasterization with a top-left fill rule, z-buffering, shader-style Blinn-Phong lighting, shadow mapping and screen-space ambient occlusion.

![Hero render: a teapot with PCF shadows and a Blinn-Phong highlight, drawn by the CPU renderer](renders/hero.png)

The repository has two parts:

- `app` is the CPU software renderer and the main proof of graphics fundamentals.
- `octo-app` is an interactive `wgpu` viewer, kept as a GPU comparison layer.

Technical notes: [software renderer write-up](docs/software-renderer.md), [case study and December 2026 audit](docs/case-study.md), [benchmarks](docs/benchmarks.md), [profiling notes](docs/profiling.md) and [tinyrenderer comparison](docs/tinyrenderer-comparison.md).

## Gallery

Every image is drawn by the CPU renderer, not by `wgpu`. [`scripts/render-gallery.sh`](scripts/render-gallery.sh) regenerates all of them and holds the exact command for each file.

| Wireframe | Flat | Gouraud |
| --- | --- | --- |
| ![Wireframe teapot](renders/wireframe-teapot.png) | ![Flat-shaded teapot](renders/flat-teapot.png) | ![Gouraud-shaded teapot](renders/gouraud-teapot.png) |

| Textured | Normal Map | Normal Debug |
| --- | --- | --- |
| ![Textured quad](renders/textured-quad.png) | ![Normal-mapped quad with a specular highlight on each bump](renders/normal-map-quad.png) | ![View-space normals of the teapot](renders/normals-teapot.png) |

| Shadow | Shadow PCF | Shadow + SSAO |
| --- | --- | --- |
| ![Shadowed teapot](renders/shadow-teapot.png) | ![Teapot with PCF shadows](renders/shadow-pcf-teapot.png) | ![Teapot with shadows and ambient occlusion](renders/ssao-teapot.png) |

| Depth Debug | Shadow Map Debug | AO Debug |
| --- | --- | --- |
| ![Depth buffer](renders/debug/teapot-ssao/depth.png) | ![Shadow map seen from the light](renders/debug/teapot-ssao/shadow-map.png) | ![Ambient-occlusion factor](renders/debug/teapot-ssao/ao.png) |

| Near-Plane Clip | Alpha Blend | MTL Material |
| --- | --- | --- |
| ![Camera inside the teapot wall; the near plane cuts it open](renders/frustum-clipped-teapot.png) | ![Alpha-blended quad](renders/blend-alpha-quad.png) | ![Quad with an MTL material](renders/material-quad.png) |

| Bilinear, minified | Mipmap, minified |
| --- | --- |
| ![Minified checker with bilinear filtering, showing moire](renders/texture-linear-minified.png) | ![Minified checker with mipmap filtering](renders/texture-mipmap-minified.png) |

The minification pair draws a 2048-texel checker about 220 pixels wide. Bilinear sampling aliases into moiré; the mipmap filter selects a coarser level. In the near-plane tile the camera sits inside the teapot's wall, so the near plane cuts the wall open and shows the inside.

Debug outputs are written under `renders/debug/`: depth, shadow map, normals and AO.

## Build And Run

```bash
cargo build --release --workspace
```

Render with the CPU software renderer:

```bash
cargo run --release --bin app -- \
  --model resources/teapot.obj \
  --shader shadow \
  --width 768 \
  --height 768 \
  --output renders/shadow-teapot.png \
  --debug-dir renders/debug/teapot-shadow
```

Supported shader modes:

```text
wireframe, flat, gouraud, texture, normal-map, normal-debug, shadow, ssao
```

Scene options:

```text
--model <path>          OBJ model [default: resources/teapot.obj]
--width, --height <px>  Output size, up to 16384 [default: 1024 x 1024]
--camera <x,y,z>        Camera position; it looks at the origin [default: 0,0.25,3]
--light <x,y,z>         Direction from the scene toward the light [default: 1,1,1]
--debug-dir <path>      Also write depth, shadow-map, normal and AO images
```

OpenGL-style render state:

```text
--cull off|front|back
--front-face ccw|cw
--depth-test on|off
--depth-write on|off
--fill solid|wireframe
--scissor x,y,width,height
--clear-color r,g,b
--clear-depth <z>
--color-write on|off
--blend off|alpha|additive
```

Textures and materials:

```text
--texture <path>
--normal-map <path>
--texture-wrap repeat|clamp
--texture-filter nearest|linear|mipmap
--material <name>       Draw every face with this MTL material (default: each face's usemtl)
--base-color r,g,b
--ambient <value>       [default: 0.1]
--diffuse <value>       [default: 1]
--specular <value>      Blinn-Phong strength [default: 0]
--shininess <value>     Blinn-Phong exponent [default: 32]
--alpha <value>
```

Shadows:

```text
--shadow-size <px>      Square shadow map, up to 16384 [default: output size]
--shadow-bias <z>       In light-space screen-depth units [default: 4]
--shadow-filter none|pcf
```

Texture example:

```bash
cargo run --release --bin app -- \
  --model resources/textured-quad.obj \
  --shader texture \
  --texture resources/checker.ppm \
  --width 768 --height 768 \
  --output renders/textured-quad.png
```

Normal-map example:

```bash
cargo run --release --bin app -- \
  --model resources/textured-quad.obj \
  --shader normal-map \
  --texture resources/checker.ppm \
  --normal-map resources/bumps-normal.png \
  --texture-filter linear \
  --light 1,1,0.6 --specular 0.4 --shininess 32 \
  --width 768 --height 768 \
  --output renders/normal-map-quad.png
```

Run the interactive GPU viewer:

```bash
cargo run --release -p octo-app
```

## Conventions

- Faces wound counter-clockwise, seen from outside, are front faces, and their geometric normals point outward, as authored OBJ `vn` normals do.
- `--light` is the direction from the scene toward a directional light, in world space. Lighting is evaluated in view space, so the lit side stays fixed in the world as the camera moves. The shadow map is rendered from the same direction.
- Each model is centred at the origin and scaled to a bounding radius of 2. `--camera` places the eye in that space, looking at the origin with +Y up.
- Models without `vn` normals get vertex normals at load time: smooth within a 60 degree crease angle, or by the file's smoothing groups (`s`) when it declares them.

## Pipeline

```mermaid
flowchart LR
    OBJ["OBJ + MTL"] --> Parse["parser\ntriangulation, negative indices\nsmooth normals, usemtl"]
    Parse --> Vertex["vertex transform\nmodel, view, projection"]
    Vertex --> Clip["six-plane frustum clipping\nsource-face barycentrics"]
    Clip --> Viewport["viewport transform\nsquare pixels"]
    Viewport --> Raster["barycentric rasterizer\ntop-left rule, perspective-correct"]
    Raster --> State["render state\ncull, depth, fill, scissor, blend"]
    State --> Fragment["fragment shader\nBlinn-Phong, texture, normal map"]
    Fragment --> Shadow["shadow-map pass\nbias, size, PCF"]
    Shadow --> AO["screen-space AO"]
    AO --> PNG["PNG output + debug maps"]
```

Implemented CPU features:

- Bresenham line drawing
- OBJ parser for `v`, `vt`, `vn`, polygonal `f` faces, `mtllib` and `usemtl`, with fan triangulation and negative indices
- Normal generation for meshes without `vn`: angle-weighted, with a 60 degree crease angle or the file's smoothing groups, welded across duplicated seam vertices
- MTL parser for `Ka`, `Kd`, `Ks`, `Ns`, alpha, diffuse maps and normal-map keys
- Per-face materials from `usemtl`
- Perspective projection and viewport mapping with square pixels at any aspect ratio
- Six-plane frustum clipping that keeps varyings correct
- Barycentric triangle rasterization with a top-left fill rule and pixel-centre sampling
- Z-buffer with clear, test and write state
- Explicit render state: culling, front-face winding, depth, fill mode, scissor, clear, colour writes and blending
- Blinn-Phong lighting: ambient, diffuse and specular, in view space
- Texture sampling at texel centres: repeat and clamp; nearest, bilinear and per-triangle mipmaps
- Tangent-space normal mapping on the interpolated vertex normal
- Shadow mapping with configurable size, bias and 3x3 PCF
- Screen-space ambient occlusion against each pixel's tangent plane
- Debug outputs for depth, normals, shadow map and AO

## OpenGL-Style Coverage

| Area | Status | Notes |
| --- | --- | --- |
| Vertex transform | Implemented | Model, view, projection and viewport in Rust |
| Frustum clipping | Implemented | Six planes in this renderer's projection convention; varyings stay correct |
| Triangle rasterization | Implemented | Barycentric, top-left rule, pixel-centre sampling |
| Depth buffer | Implemented | Clear depth, depth test, depth write |
| Render state | Implemented subset | Culling, winding, fill, scissor, colour write, blend, sampler, shadow options |
| Lighting | Implemented subset | One directional light, Blinn-Phong, 8-bit sRGB arithmetic |
| Textures | Implemented subset | Any format the `image` crate reads (the bundled ones are PPM and PNG); repeat and clamp; nearest, bilinear, per-triangle mipmaps |
| Materials | Implemented subset | Per-face OBJ/MTL materials and CLI overrides; one diffuse texture and one normal map per render |
| Shadows and post-process | Implemented subset | Shadow map with PCF, screen-space AO, debug maps |
| Not claimed | Out of scope | Stencil, MSAA, cubemaps, instancing, shader language, linear-light pipeline, OpenGL conformance |

## Performance Snapshot

Measured on an Apple M1 Max, compiled natively for `aarch64-apple-darwin`; methodology and the full Criterion table are in [docs/benchmarks.md](docs/benchmarks.md). `resources/teapot.obj` has 6,320 triangles.

| Mode | Teapot at 128x128 (Criterion) | Teapot at 1920x1080 (CLI, best of 5) |
| --- | ---: | ---: |
| Flat | 2.44 ms | 10.0 ms |
| Gouraud | 2.63 ms | 12.7 ms |
| Shadow | 5.00 ms | 23.9 ms |
| SSAO | not in the suite | 62.3 ms |

At 128x128 most triangles cover less than a pixel, so those numbers mostly measure per-triangle work. The renderer is single-threaded scalar code.

```bash
cargo bench --target aarch64-apple-darwin   # on Apple silicon; omit --target elsewhere
```

## Quality Gates

```bash
cargo fmt --check
cargo clippy --workspace --all-targets
cargo test --workspace
```

The tests cover:

- **Behaviour:** the lit side faces the light in every lit mode and stays fixed in the world as the camera moves; a convex surface does not shadow itself; an occluder's shadow falls away from the light; unlit surfaces are drawn and occlude; non-square images keep square pixels; clipping leaves surviving pixels unchanged; specular changes the image; each face takes its own `usemtl` material; generated normals weld seams, keep hard edges, honour smoothing groups and do not depend on model scale; the shadow pass ignores the camera pass's render state; ambient occlusion spares open slopes and the near side of a depth step and darkens creases; texel centres sample exactly; minified textures use coarser mip levels.
- **Golden images:** one or more per render mode, in `tests/golden/`.
- **Units:** OBJ and MTL parsing, line endpoints, triangle coverage, the top-left rule, depth state, culling, blending, sampling, mipmaps, clipping and AO bounds.

After an intended rendering change, regenerate the goldens and review every changed image before committing it:

```bash
UPDATE_GOLDENS=1 cargo test -p octo-render --lib golden
```

## Architecture

The workspace has two layers:

- Root package `octo-render`: the CPU software-renderer library (`renderer`) and the `app` CLI.
- `crates/*`: the GPU viewer stack, split into core data, asset loading, `wgpu` helpers, renderer passes and `octo-app`.

The CPU renderer is the OpenGL-style reimplementation. The GPU viewer is separate because it delegates rasterization to `wgpu` on Metal or Vulkan.

## Known Limitations

CPU renderer:

- The projection keeps tinyrenderer's form. The image is always framed on the model, perspective strength corresponds to a centre of projection at twice the camera's distance, and there is no field-of-view or orthographic option.
- Lighting and blending use 8-bit sRGB values; there is no linear-light workflow or tone mapping.
- One diffuse texture and one normal map per render. Per-face materials change colours and coefficients, not textures.
- Mipmap level is chosen per triangle, not per pixel, and levels are not blended.
- Shadow mapping uses a fixed bias and 3x3 PCF, not slope-scaled bias or cascades; surfaces lit at grazing angles show some acne.
- Ambient occlusion is a screen-space heuristic with a fixed 11x11-pixel window, so its reach depends on resolution, and surfaces just behind a nearer object darken along its outline.
- Blending supports alpha and additive modes, not full `glBlendFunc`/`glBlendEquation` configurability, and transparent faces are not sorted.
- Rendering is single-threaded scalar code: educational and measurable, not real-time.

`wgpu` viewer:

- It draws one mesh per frame with one transform and one material, and it uses flat face normals when the OBJ has none.
- The shadow light box and bias are fixed for one scene size; on the small teapot and cow, shadows appear only after lowering the bias slider.
- It has no automated tests, and it pins `wgpu` 24, several major versions behind current releases.

## References

- Tinyrenderer lessons: <https://github.com/ssloy/tinyrenderer/wiki/>
- Future ray tracing direction: <https://github.com/ssloy/tinyraytracer/wiki>
