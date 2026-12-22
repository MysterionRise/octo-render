# Painted-room kit

This kit runs the go/no-go test for a painted-background renderer: can one room be painted so that it lines up with 3D geometry? A renderer can only put 3D characters behind a painted pillar, light them to match the painting and cast their shadows onto it if the painting matches the geometry pixel for pixel.

The test has five steps:

1. Block out the room in Blender, or use the demo room.
2. Export the reference passes with `export_passes.py`.
3. Send the painter `colour.png`, `edges.png`, `shadow.png`, `ids.png` and [PAINTER_BRIEF.md](PAINTER_BRIEF.md).
4. Check the finished painting with `--overlay`. It passes when the verdict is "lines up".
5. Keep the passes with the painting. The renderer needs `depth.png`, `normals.png`, `shadow.png`, `scene.json` and `blockout.obj`.

![Demo room passes: colour, guide lines over colour, depth; normals, sun shadow, object IDs](demo-passes.png)

## Running

With the Blender app (tested with Blender 5.3.1; written for 4.2 or newer):

```bash
# The sample room: an 8 x 8 m corner room with a doorway, a pillar, a table and crates
blender --background --python tools/painted-room/export_passes.py -- --demo-room --out room-passes

# Your own blockout
blender --background room.blend --python tools/painted-room/export_passes.py -- --out room-passes
```

Without the Blender app, use the `bpy` module (tested with 5.0.1), which needs Python 3.11 and downloads about 400 MB:

```bash
uv venv --python 3.11 .venv-bpy
VIRTUAL_ENV=.venv-bpy uv pip install bpy
.venv-bpy/bin/python tools/painted-room/export_passes.py --demo-room --out room-passes
```

Check a painting against the passes:

```bash
# With the Blender app
blender --background --python tools/painted-room/export_passes.py -- --out room-passes --overlay painting.png

# With the bpy module
.venv-bpy/bin/python tools/painted-room/export_passes.py --out room-passes --overlay painting.png
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--out DIR` | `painted-room-out` | Folder for the passes, or the folder to read them from with `--overlay` |
| `--demo-room` | off | Replace the scene with the sample room, camera `PaintCam` and sun `PaintSun` |
| `--camera NAME` | scene camera | Camera to export from |
| `--sun NAME` | first sun lamp | Sun lamp for `shadow.png` and `direction_to_light` |
| `--width`, `--height` | 1920, 1080 | Canvas size in pixels |
| `--projection ortho\|persp` | the camera's | Override the camera projection |
| `--samples N` | 64 | Cycles samples for `colour.png` |
| `--skip-colour` | off | Write only the data passes; no Cycles render |
| `--overlay PAINTING` | none | Score a painting and write `overlay.png`; exits 1 unless it lines up |

A full 1920x1080 export of the demo room takes 20 to 28 s on an M1 Max: 8 to 11 s of rays and 12 to 15 s of Cycles.

### Blocking out your own room

- Work in metres, with one camera and one sun lamp as the key light.
- Keep viewport and render settings the same. The rays see the viewport version of each object, and Cycles renders the render version; the script warns about objects or modifiers that differ.
- Every solid object counts. Transparent or alpha-cut materials are solid to the rays.
- Make each flat wall or floor one object. Every object gets an outline, so pieces that sit flush leave guide lines where there is no visible edge. The painter may paint those lines in, and the overlay check marks the painting down if they don't.

## Outputs

All images are at the canvas size, with row 0 at the top. `scene.json` repeats every encoding below.

| File | Contents | Encoding |
| --- | --- | --- |
| `colour.png` | Cycles render: what the painter paints over | RGBA, 8-bit sRGB, transparent where there is no geometry |
| `depth.png` | View depth | 16-bit grey. 0 = no geometry; v = 1..65535 is `near + (v - 1) / 65534 * (far - near)` metres along the camera's forward axis |
| `normals.png` | World-space face normals, turned toward the camera | 8-bit RGB, `(n * 0.5 + 0.5) * 255`; (128, 128, 128) = no geometry |
| `shadow.png` | Sun visibility | 8-bit grey: 255 lit; 0 in shadow, facing away from the sun, or no geometry |
| `ids.png` | One flat colour per object | 8-bit RGB; `scene.json` maps each colour to an object name; black = no geometry |
| `edges.png` | Guide layer for the painter | RGBA: object outlines, depth jumps over 2% and creases over 25°, black on transparent |
| `outlines.png` | Object outlines only | 8-bit grey mask; the overlay check scores against it |
| `blockout.obj` | The blockout geometry | Y up: obj (x, y, z) = Blender (x, z, -y) |
| `scene.json` | Camera, sun and encodings | Camera matrix, frame corners, field of view, clip planes, sun direction, depth range, ID legend, and the outline-match score of `colour.png` |

Depth, normals, shadow and IDs come from one ray per pixel centre, cast through the same camera frame Cycles renders. They are exact, not anti-aliased.

These passes were checked against Cycles' own coverage of each pixel. Coverage matched for orthographic and perspective cameras, landscape and portrait canvases, and cameras with lens shift, on every pixel except anti-aliased edges.

## How the overlay check works

The check finds the painting's strongest edges, the top 15% of brightness gradients. It then scores the share of outline pixels that have one of those edges within 2 pixels.

- **Relative threshold:** soft, painterly edges still count, because a blurred edge stays among the strongest where it is.
- **Chance level:** the same score measured against outlines moved 4 to 6 pixels. A busy painting scores well by accident; an aligned one scores far above its chance level.
- **Verdict:** "lines up" when the score is at least 90% and at least 15 points above the chance level. The command exits 1 otherwise.
- **`overlay.png`:** the painting with the outlines drawn in magenta, to see where it drifted.

Results on the demo room at 960x540, with stand-ins for a painting:

| Stand-in | Score | Chance level | Verdict |
| --- | ---: | ---: | --- |
| `colour.png` itself | 99.9% | 71.8% | lines up |
| Oil-paint filter (ImageMagick `-paint 4`) | 97.5% | 51.6% | lines up |
| Blurred, 1.5 px | 99.6% | 73.7% | lines up |
| Shifted 2 px right, 1 down | 99.4% | 70.2% | lines up |
| Blurred, 3 px | 98.3% | 84.8% | too soft to confirm |
| Shifted 4 px right, 3 down | 70.8% | 74.9% | drifted |
| Shifted 6 px right, 4 down | 66.6% | 73.0% | drifted |

These stand-ins are filters, not paintings. Calibrate the thresholds on the first real painting.

## Limits

- `shadow.png` covers only one sun, with hard shadows from the sun's centre. Other lamps, and the soft edges from the sun's angle in Cycles, are not in it.
- Normals are face normals of the evaluated mesh. Smooth-shading normals are not interpolated.
- The kit has been run on macOS with the Blender 5.3.1 app and the `bpy` 5.0.1 module. Both write byte-identical depth, normals, shadow, ID and outline passes; only the Cycles noise in `colour.png` differs. It has not been run with Blender 4.x or on Linux or Windows.
