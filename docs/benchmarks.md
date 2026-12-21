# Benchmark Results

All numbers come from the Criterion suite in `benches/line_benchmark.rs`, except the 1080p table, which times the CLI.

## Environment

- Date: 2026-12-21
- Machine: Apple M1 Max, 64 GiB, macOS 15.7.4 (build 24G517)
- Rust: `rustc 1.92.0 (ded5c06cf 2025-12-08)`, compiled natively for `aarch64-apple-darwin`
- Profile: Criterion bench profile (optimized)
- Code: the corrective pass after the December 2026 audit

Reproduce with:

```bash
cargo bench --target aarch64-apple-darwin   # on Apple silicon; omit --target elsewhere
```

On an Apple silicon Mac whose default Rust toolchain is `x86_64-apple-darwin`, a plain `cargo bench` runs under Rosetta 2 translation and is roughly twice as slow. The `--target` flag avoids that without changing the toolchain.

## Criterion Summary

Means; Criterion's 95% interval is in `target/criterion/`.

| Benchmark | Mean | Scene |
| --- | ---: | --- |
| Line drawing | 2.597 ms | 100 seeded random lines in a 10000x10000 image |
| Z-buffered triangle | 0.708 ms | One large triangle in a 512x512 image |
| Full frame, flat | 2.438 ms | `resources/teapot.obj`, 128x128 |
| Full frame, Gouraud | 2.631 ms | Same |
| Full frame, shadow | 4.997 ms | Same, shadow map at output size |
| Flat, 128x128 | 2.367 ms | Teapot |
| Flat, 512x512 | 3.801 ms | Teapot |
| Flat, 1024x1024 | 7.944 ms | Teapot |
| Clipping test, unclipped | 0.182 ms | One-triangle model, 256x256 |
| Clipping test, near-plane clipped | 0.168 ms | Same model, cut by the near plane |
| Texture, nearest | 1.029 ms | `resources/textured-quad.obj`, 256x256 |
| Texture, bilinear | 1.745 ms | Same |
| Texture, mipmap | 1.949 ms | Same; the 4x4 texture is magnified, so level 0 is sampled bilinearly |
| Blend off | 0.984 ms | Textured quad, 256x256 |
| Blend alpha | 1.385 ms | Same |
| Blend additive | 1.084 ms | Same |
| Shadow, no filter | 6.095 ms | Teapot, 256x256, 256-pixel shadow map |
| Shadow, PCF | 6.074 ms | Same with 3x3 PCF; the difference is within run noise |

`resources/teapot.obj` has 6,320 triangles.

## 1080p Frame Times

Times for `render_model` as printed by the CLI, built natively for `aarch64-apple-darwin`: the minimum of five runs of `app --shader <mode> --width 1920 --height 1080` on the teapot, which covers about a tenth of the frame.

| Mode | Frame time |
| --- | ---: |
| Flat | 10.0 ms |
| Gouraud | 12.7 ms |
| Shadow | 23.9 ms |
| SSAO | 62.3 ms |

A single small model at 1080p is interactive in flat and Gouraud modes. Shadows exceed a 16.7 ms frame budget, and the ambient-occlusion pass costs about 40 ms on its own. A full-screen scene would cost several times more.

## Interpreting The Numbers

- **Per-triangle work dominates small frames.** At 128x128 most of the teapot's triangles cover less than a pixel, yet the frame costs about 2.4 ms. Going from 128x128 to 1024x1024 multiplies the pixel count by 64 but the flat frame time by only 3.4. The fixed part is per-triangle: three vertex transforms, clipping, which allocates small vectors for every face, and bounding-box setup.
- **Per-pixel work dominates large frames and extra passes.** Shadows add a full depth pass from the light. Ambient occlusion reads 120 depth samples per covered pixel.
- **Filtering and blending cost what they read.** Bilinear sampling reads four texels instead of one. Alpha and additive blending read the destination pixel before writing it.
- **PCF is close to free here.** The nine shadow taps per pixel cost little next to the extra depth pass.
- **Clipping is cheap.** On the one-triangle scene the clipped render is no slower than the unclipped one, because the clipped triangle covers fewer pixels.

## Optimization Notes

- Rasterization scans each triangle's bounding box. Scanline edge walking or tiled traversal would skip more empty candidates.
- Clipping allocates per face even when a triangle is entirely inside the frustum; a trivial-accept path would remove most of the per-triangle overhead.
- Each vertex is transformed again for every face that uses it, about six times on a closed triangle mesh; a shared-vertex cache would remove most of that work.
- Fragment shading is scalar and single-threaded. Tiled parallel rasterization is the largest available speed-up.
