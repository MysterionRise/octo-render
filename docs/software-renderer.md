# Software Renderer Notes

`octo-render` is a CPU software renderer that implements the core stages of an OpenGL-style pipeline in Rust. It is not an OpenGL replacement. What it shows is the central transform, clipping, rasterization, depth and shading stages implemented directly on the CPU, with tests that pin their behaviour down.

## Pipeline

```mermaid
flowchart LR
    OBJ["OBJ model"] --> Parse["parse v/vt/vn/f\ntriangulate polygons\nsmooth normals if vn missing"]
    Parse --> MTL["parse mtllib/usemtl\nper-face materials"]
    Parse --> Normalize["normalize model bounds"]
    MTL --> Normalize
    Normalize --> Vertex["model/view/projection transform"]
    Vertex --> Clip["six-plane frustum clipping\nkeeps source-face barycentrics"]
    Clip --> Viewport["viewport transform"]
    Viewport --> Raster["top-left barycentric rasterization\nperspective-correct varyings"]
    Raster --> State["render state\ncull/front-face/depth/fill/scissor/blend"]
    State --> Fragment["fragment shader\nflat/Gouraud/texture/normal-map/shadow\nBlinn-Phong"]
    Fragment --> Post["screen-space AO / debug maps"]
    Post --> PNG["PNG output"]
```

## Conventions

- **Winding and normals.** Faces wound counter-clockwise when seen from outside are front faces, and their geometric normal `(v1 - v0) x (v2 - v0)` points outward. That is the OBJ convention, so geometric normals and authored `vn` normals agree.
- **Light.** `light_dir` (CLI `--light`) is the direction from the scene toward a directional light, in world space. `render_model` rotates it into view space once, and every shader lights in view space. The shadow map is rendered from the same direction, so shading and shadows always agree, and the lit side stays fixed in the world when the camera moves.
- **Depth.** Larger depth values are nearer. The z-buffer clears to negative infinity, and the depth test passes when a fragment is nearer than the stored value.
- **Scene space.** Each model is centred at the origin and scaled to a bounding radius of 2. The camera (`--camera`) is placed in that space and always looks at the origin with +Y up.

## Implemented Stages

- **Asset loading.** The OBJ loader parses positions, UVs, normals, triangle and polygon faces, negative indices, `mtllib` and `usemtl`. Polygons are fan-triangulated. Face vertices without a `vn` get a generated normal: the average of the normals of the faces sharing that position, weighted by each face's angle at the corner, so the result does not depend on how polygons were triangulated. If the file declares smoothing groups (`s`), a face smooths only with faces of its own group and `s off` faces stay flat. Otherwise a face smooths only with neighbours whose normals are within 60 degrees of its own, so a cube keeps hard edges while a sphere shades smoothly. Vertices with identical coordinates are welded, `-0.0` and `0.0` included, so meshes with duplicated seam vertices, such as `resources/teapot.obj`, shade without seams. Normalization is relative, so the result does not depend on the model's scale.
- **Materials.** The MTL loader supports `Ka`, `Kd`, `Ks`, `Ns`, `d`/`Tr`, `map_Kd` and common normal-map keys. Each face is drawn with the material its `usemtl` selected; faces with no `usemtl`, or an unknown name, use the default material. `--material NAME` instead draws every face with one material. CLI material flags override MTL values on every material.
- **Model normalization.** Meshes are centred and scaled so CLI renders frame consistently.
- **Transforms.** Vertices pass through model, view, projection and viewport transforms. Before the viewport, clip-space x and y are scaled so a scene unit covers the same number of pixels horizontally and vertically, and the model fits the shorter side with an 8% margin. Non-square images therefore keep square pixels, and clipping happens at the image edge.
- **Clipping.** Triangles are clipped against the left, right, bottom, top, near and far planes. Every emitted vertex records where it sits in the original face (its source barycentrics) and its own clip-space `w`. See [Clipping with correct varyings](#clipping-with-correct-varyings).
- **Rasterization.** Triangles are filled at pixel centres with a deterministic top-left edge rule, scanning the screen-space bounding box, optionally limited by a scissor rectangle.
- **Depth.** The z-buffer supports clear value, test and write state.
- **Fragment shading.** Modes are wireframe, flat, Gouraud, texture, normal map, normal debug, shadow and SSAO. Lit modes use Blinn-Phong: ambient plus diffuse `n.l` plus specular `(n.h)^shininess`, scaled by the material's ambient, diffuse and specular coefficients. Flat evaluates once per face at its centroid; Gouraud, texture and shadow per vertex; normal map per pixel. Surfaces facing away from the light are still drawn, at ambient level, and still write depth.
- **Blending.** Colour writes can replace the destination, use source-over alpha, or add.
- **Texture sampling.** Repeat and clamp wrapping; nearest and bilinear filtering at texel centres; generated mip levels down to 1x1 with one level of detail per triangle.
- **Shadow mapping.** A depth-only pass renders the model from the light direction. It uses its own render state: no culling, no scissor, depth test and write on, no colour writes. The main pass then compares each lit fragment's light-space depth against that map, with a fixed bias and optional 3x3 PCF. Shadowed fragments keep 35% of their diffuse light and lose their specular.
- **Ambient occlusion.** A screen-space pass over the final z-buffer. For each pixel it estimates the local depth slope, using the smaller of the two one-sided differences so a depth jump to another surface does not tilt it, and counts neighbours in an 11x11 window that rise above the tangent plane through that pixel. Open surfaces, tilted or not, stay unoccluded, and so does the near side of a silhouette; creases, contact areas, concave regions and surfaces just behind a nearer one darken.
- **Debug outputs.** Depth, normal, shadow-map and AO images can be written next to the render.

## Render State

The CPU renderer exposes a small OpenGL-like render state:

- `CullMode`: `off`, `front`, `back`
- `FrontFace`: `ccw`, `cw`
- `DepthState`: depth test on/off, depth write on/off
- `FillMode`: `solid`, `wireframe`
- `ScissorRect`: optional screen-space raster bounds, origin at the bottom left
- clear colour and clear depth
- colour writes on/off
- `BlendMode`: `off`, source-over `alpha`, or `additive`
- `TextureSampler`: nearest, bilinear, or mipmap sampling with `repeat` or `clamp` wrapping

The defaults are no culling, counter-clockwise front faces, depth test and write on, solid fill, no scissor, colour writes on, blending off, repeat wrapping and nearest filtering. This state applies to the camera pass only; the shadow pass uses its own, described above.

## Perspective-Correct Interpolation

Screen-space barycentrics interpolate attributes correctly only when depth is constant across the triangle. Under perspective, the raster path weights each vertex's barycentric by its reciprocal clip-space `w` and renormalizes, which gives weights that are linear in 3D. Shaders interpolate UVs, normals and positions with those weights.

## Clipping With Correct Varyings

Clipping replaces a face's vertices with new ones on the frustum planes. Each new vertex is a clip-space blend of two originals, so its source barycentrics are blended with the same factor. They are linear in 3D, not in screen space.

The rasterizer therefore works in two steps. It first makes the screen-space barycentrics perspective-correct inside the emitted primitive, using that primitive's own vertex `w` values. It then maps the corrected weights back to the source face through the stored source barycentrics. The result matches an unclipped render to within one texel: `clipping_does_not_change_the_attributes_of_surviving_pixels` renders the same quad with and without a near or far plane cutting it and compares every pixel both renders draw.

An earlier version blended the source barycentrics in screen space and then corrected them with the original vertices' `w`. That produced texture errors of up to the whole texture width whenever a clipped triangle's vertices had different depths. The December 2026 audit found it; the test above now guards it.

## Top-Left Fill Rule

Rasterization samples at pixel centres and uses a top-left edge rule. A point exactly on an edge shared by two triangles belongs to only one of them, which prevents double writes and cracks for consistently wound meshes. Real GPU rasterizers specify the same kind of rule, because "inside the triangle" must be unambiguous at pixel boundaries.

## Texture And Material Pipeline

OBJ material libraries are resolved relative to the OBJ file. The diffuse and normal maps come from one material: the one `--material` names, or else the first material in the file. `--texture` and `--normal-map` override them. All faces share that one diffuse texture and that one normal map; per-face materials change colour and lighting coefficients, not textures.

Texel `i` of an `n`-texel row covers `[i/n, (i+1)/n)` in UV space, with its centre at `(i + 0.5)/n`. Nearest filtering returns the texel containing the sample; bilinear blends the four nearest texel centres, wrapping across the seam in repeat mode and holding the edge texel in clamp mode.

The mipmap filter selects one level per triangle, from the ratio of texel area to screen area, and samples it bilinearly. That is enough to remove the moiré of a minified texture, as the minification pair in the README gallery shows. It is not GLSL-equivalent: there are no per-pixel derivatives (`dFdx`/`dFdy`) and no blending between levels.

## Blending

Fragments carry colour plus alpha. With blending off the source replaces the destination; alpha mode applies source-over; additive mode adds the source, scaled by its alpha, and saturates. Transparent geometry is not sorted, so results depend on draw order, as in unsorted OpenGL. This is not a full implementation of `glBlendFunc` or `glBlendEquation`.

## Where The Time Goes

The renderer is single-threaded scalar code. A frame has a per-triangle part and a per-pixel part:

- **Per triangle:** three vertex transforms, clipping, which allocates small vectors for every face, and bounding-box setup.
- **Per pixel:** coverage tests over the bounding box, depth test, perspective correction and the fragment shader.

At small output sizes most of the teapot's 6,320 triangles cover less than a pixel, so the per-triangle part dominates. At large sizes, and with shadows or AO, the per-pixel part does. [benchmarks.md](benchmarks.md) has the measurements.

The `wgpu` viewer exists separately because `wgpu` delegates rasterization to the GPU. It is useful for interaction and comparison, but it is not the proof that the rasterizer was implemented from scratch.

## Differences From Real OpenGL

- No programmable shader language; shaders are Rust structs implementing a trait.
- Clipping follows this renderer's projection convention and is not conformance-tested against OpenGL.
- The projection is tinyrenderer-style: the image is always framed on the model, and perspective strength corresponds to a centre of projection at twice the camera's distance from the origin. There is no field-of-view or orthographic option.
- Lighting and blending operate on 8-bit sRGB values; there is no linear-light workflow or tone mapping.
- Mipmap selection is per triangle, not per pixel.
- Blending has alpha and additive modes, not arbitrary blend factors and equations.
- No stencil buffer, multisampling, cubemaps, instancing, or uniform-buffer abstraction.
- Shadow mapping uses one fixed depth bias and simple PCF. Without slope-scaled bias, surfaces lit at grazing angles show some shadow acne.
- Ambient occlusion is a screen-space heuristic over the depth buffer, not hemisphere sampling, and its fixed 11x11-pixel window makes its reach depend on resolution.

## What To Look At In The Code

- `Model::load` and `Model::generate_missing_normals`: OBJ parsing, triangulation and smooth normals.
- `build_transforms` and `frame_fit`: camera, projection, aspect handling and the view-space light.
- `clip_varying_triangle_against_frustum` and `triangle_shader_perspective_with_render_state`: clipping, coverage, depth state and perspective-correct varyings.
- `blinn_phong` and the shader structs (`GouraudShader`, `TextureShader`, `NormalMapShader`, `ShadowShader`): lighting.
- `render_shadow_map` and `sample_shadow`: the shadow pass and lookup.
- `compute_ssao`: the ambient-occlusion pass.
- `sample_texture_with_mipmaps` and `build_mipmaps`: texture filtering.
- `render_model`: orchestration and render-mode dispatch.
