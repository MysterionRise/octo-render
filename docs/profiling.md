# Profiling Notes

The goal of profiling `octo-render` is to make the performance story defensible: benchmark first, identify the hot path, then optimize one thing at a time. The CPU renderer is intentionally scalar and educational, so the useful question is not "is this faster than a GPU?" It is "where does the software pipeline spend time, and what evidence supports that?"

## Current Evidence

The reproducible baseline is Criterion:

```bash
cargo bench --target aarch64-apple-darwin   # on Apple silicon; omit --target elsewhere
```

Detailed benchmark numbers, and why the target flag matters on a Mac with an x86_64 toolchain, are in [benchmarks.md](benchmarks.md). The benchmark suite covers:

- line drawing
- z-buffered triangle rasterization
- full-frame flat, Gouraud, and shadow renders
- clipped versus unclipped triangles
- nearest, linear, and mipmap texture sampling
- shadow no-filter versus PCF
- alpha/additive blending
- resolution scaling

## Hotspots

No profile is committed, so this list is the expected cost structure of the code, not a measured call tree. Record a profile with the workflow below before acting on it.

- per-triangle setup: three vertex transforms per face and clipping, which allocates small vectors for every face; at small output sizes this dominates
- triangle bounding-box scans
- edge/barycentric coverage tests for every candidate pixel
- perspective-correct varying interpolation
- z-buffer reads/writes
- texture sampling, especially bilinear and mipmap paths
- shadow-map lookups
- the ambient-occlusion pass, which reads 120 depth samples per covered pixel

The first optimization targeted the per-pixel coverage loop. The initial top-left implementation computed edge inclusion and then recomputed barycentrics separately; reusing one precomputed edge-function coverage object made the z-buffered triangle benchmark about 26% faster in July 2026. The code before that change was never committed separately, so the comparison cannot be re-run from history.

The code to inspect first is:

- `triangle_shader_perspective_with_render_state` for coverage, depth, perspective interpolation and fragment dispatch
- `clipped_primitives_for_face` for per-triangle clipping cost
- `sample_texture_with_mipmaps` for sampler cost
- `blend_fragment` for color write state
- `render_shadow_map` and `ShadowShader` for shadow pass cost
- `compute_ssao` for post-process cost

## Instruments And Flamegraph Workflow

On macOS, use Instruments Time Profiler for call-tree confirmation:

```bash
cargo build --release --bin app
xcrun xctrace record \
  --template "Time Profiler" \
  --output target/profiles/octo-render.trace \
  --launch ./target/release/app -- \
  --model resources/teapot.obj \
  --shader shadow \
  --width 1024 \
  --height 1024 \
  --output /tmp/octo-render-profile.png
```

If `cargo-flamegraph` is installed locally, a portable Linux-style workflow is:

```bash
cargo flamegraph --bin app -- \
  --model resources/teapot.obj \
  --shader shadow \
  --width 1024 \
  --height 1024 \
  --output /tmp/octo-render-profile.png
```

No profiler artifact is committed because `.trace` and flamegraph output are machine-specific. The committed evidence is the reproducible Criterion suite plus this profiling playbook.

## Interpretation

What the benchmarks in [benchmarks.md](benchmarks.md) show:

- Cost grows with resolution, but far less than pixel count at small sizes, where per-triangle work dominates.
- Bilinear and mipmap sampling cost more than nearest sampling.
- PCF and single-tap shadow lookups measure within run-to-run noise of each other on the teapot, so shadow cost is dominated by the extra depth pass, not by the filter.
- Clipping adds a small amount of geometry work.

## Measured Improvement Path

Do not optimize by guessing. The next measured optimization should be one of:

- replace bounding-box barycentric scans with scanline edge walking
- tile the framebuffer and parallelize independent tiles
- cache per-triangle edge deltas and reciprocal area more aggressively
- split shadow and texture paths so simple flat/Gouraud shaders do less per-pixel branching
- SIMD-pack color and depth operations where the code remains understandable

The best first optimization is tiled parallel rasterization because it targets the dominant pixel loop while preserving the current architecture and tests.

## Reporting Format

When publishing new performance numbers, record:

- date
- OS and CPU
- Rust and Cargo versions
- build profile
- model and triangle count
- resolution
- shader mode
- texture/shadow/filter state
- frame time and approximate triangles/sec
