# Painted-room kit

This kit runs the go/no-go test for a painted-background renderer: can one room be painted so that it lines up with 3D geometry? A renderer can only put 3D characters behind a painted pillar, light them to match the painting and cast their shadows onto it if the painting matches the geometry pixel for pixel.

The test has six steps:

1. Block out the room in Blender, or use the demo room.
2. Export the reference passes with `export_passes.py`.
3. Send the painter `colour.png`, `edges.png`, `shadow.png`, `ids.png` and [PAINTER_BRIEF.md](PAINTER_BRIEF.md), or paint the room with an image model on your own computer with `paint_room.py`.
4. Check the finished painting with `--overlay`. It passes when the verdict is "lines up".
5. Keep the passes with the painting. The renderer needs `depth.png`, `normals.png`, `shadow.png`, `scene.json` and `blockout.obj`.
6. Walk a 3D figure around the painted room with `octo-app`.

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

Paint the room with an image model. The first run downloads about 40 GB, and a 1920x1080 painting then takes 7 to 8 minutes on an M1 Max with 64 GB:

```bash
uv venv --python 3.11 .venv-paint
VIRTUAL_ENV=.venv-paint uv pip install torch diffusers==0.43.0 transformers accelerate pillow numpy
.venv-paint/bin/python tools/painted-room/paint_room.py --passes room-passes
```

The prompt and settings are in `demo-room-painting.json`; the script's header explains them. For your own room, copy that file, change the prompt and pass it with `--jobs`. The underpainting `"base_image": "strokes"` takes its colours from the render, so it works for any room. The demo room's own, `"brushwork"`, picks them by object name (`STROKES` in the script). Add `--guides-only` to write the underpainting of each painting to the folder `guides` without loading the model, and look at those first.

A painting that already exists is kept. `--overwrite` paints it again.

The underpainting sets the style much more than the prompt does: the model keeps to the strokes it is given, and naming a style in the prompt alone changes very little. `brush` in a job changes the strokes: their length, width, number, curl and colour, and whether lines are drawn around everything. The script lists all settings under `BRUSH`.

Look at every painting before using it. The model sometimes adds things that are not in the room, such as an extra pot on the floor. The overlay check cannot see those, and a figure would walk right through them.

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
| `--even` | off | With `--overlay`: the painting should be evenly lit, so the sun's shadows must *not* be painted in |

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
| `materials.png` | One flat colour per material | The same for materials. The painting scripts use it to keep the colours of one object apart, such as the stripes of a lighthouse |
| `edges.png` | Guide layer for the painter | RGBA: object outlines, depth jumps over 2% and creases over 25°, black on transparent |
| `outlines.png` | Object outlines only | 8-bit grey mask; the overlay check scores against it |
| `blockout.obj` | The blockout geometry | Y up: obj (x, y, z) = Blender (x, z, -y) |
| `scene.json` | Camera, sun and encodings | Camera matrix, frame corners, field of view, clip planes, sun direction, depth range, ID legend, and the outline-match score of `colour.png` |

Depth, normals, shadow and IDs come from one ray per pixel centre, cast through the same camera frame Cycles renders. They are exact, not anti-aliased.

These passes were checked against Cycles' own coverage of each pixel. Coverage matched for orthographic and perspective cameras, landscape and portrait canvases, and cameras with lens shift, on every pixel except anti-aliased edges.

## Rooms with changing light

A painting with the light painted in shows one hour of one day. `rooms.py` builds three furnished rooms for paintings that are lit by the viewer instead:

| Room | Light | Weather |
| --- | --- | --- |
| `lounge` | Evening, night, grey day | Haze and dust in the evening sun, rain on the grey day |
| `printshop` | Night, moonlight, grey day | Rain, and a leak that drips into a bucket |
| `glasshouse` | Morning, snowfall, dusk | Snow, which also falls in through the roof |

```bash
blender --background --python tools/painted-room/rooms.py -- --room lounge --out rooms/lounge --samples 128
blender --background --python tools/painted-room/rooms.py -- --room printshop --out rooms/printshop --samples 128
blender --background --python tools/painted-room/rooms.py -- --room glasshouse --out rooms/glasshouse --samples 128

cargo run --release -p octo-app -- --room rooms/lounge --relight
```

The rooms are connected: walk through a door, and the figure comes out in the next room. A door to a room that has not been exported yet stays closed. L changes the light. `--relight` shows `painting.png` in each room's folder, or else the first of its styles, or else the evenly lit render `colour-even.png`.

`places.py` adds four more in the same way, most of them outdoors:

| Place | Light | Weather | How to get there |
| --- | --- | --- | --- |
| `rooftop` | Night, moonlight, grey dawn | Rain all around the figure, puddles | Up the ladder in the print shop |
| `quay` | Dusk, mist, rainy night | Mist over open water | Down the fire escape from the roof |
| `station` | Fog, first sun, night | Fog around a steam train | Along the road from the quay |
| `abbey` | Morning, rain, candlelight | Sunbeams through stained glass | By boat from the jetty |

```bash
for place in rooftop quay station abbey; do
  blender --background --python tools/painted-room/places.py -- --room $place --out rooms/$place --samples 96
done
```

Glass lets the sun through and colours it: an object with the custom property `glass` is in the picture, but casts no shadow and is not part of `blockout.obj`.

The custom property `fine` marks foliage, candles and the like: `scene.json` lists those objects, and the painting scripts draw most of their outlines faintly or not at all, because lines around every leaf would turn the whole tree black. The guide image for the model still has them all.

### Styles

`styles.json` describes these seven places and eight styles to paint them in: loose oil, palette knife, swirling, weathered, gouache, ink wash, fauvist and pastel. Any style goes with any room:

```bash
# One style, several (a,d) or all of them, in rooms/lounge/styles/
.venv-paint/bin/python tools/painted-room/paint_room.py --passes rooms/lounge --style loose-oil

# Quick tests at half size, in rooms/lounge/style-tests/
.venv-paint/bin/python tools/painted-room/paint_room.py --passes rooms/lounge --style all --half
```

The viewer finds all paintings in the `styles` folders. The keys 1 to 9 switch between them in the order of their names, 0 goes back to each room's own painting, and `--style loose-oil` starts in one. The chosen style stays when the figure goes to another room.

`--styles` puts only the styles you name on the keys, in that order:

```
cargo run --release -p octo-app -- --room rooms/lounge --relight \
  --styles monet,turner,cubist,cubist-bold,matisse,modigliani,starry,arles
```

The figure is painted to match: each of the looks below also has colours, brush marks and outlines for the figure, and some change its build, such as the facets of the Cubist looks and the long neck and blank eyes of `modigliani`. The viewer picks the look by the name of the painting's file. They are in `crates/renderer/src/look.rs`; paintings in other styles get the plain figure. Marks have fixed places on the body, so they do not flicker when it walks.

Light, water and weather follow the painter too, in rooms with changing light:

- **Light** falls in the painter's own strokes: small dabs for `monet`, veils of mist for `turner`, planes for the Cubists, flat cut shapes for `matisse`, and rings of dashes around the lamps for `starry`. Shadows and bright light take the painter's colours. A stroke never runs over the edge of the object it lies on.
- **Water** has ripples and mirrored light in the painter's colours. `"water"` in a room's `room.json` names the objects that are water, and `rooms.py` fills it in.
- **Fog** lies on the ground in slow banks, thicker far away, and hides the figure too. It comes in two colours of the painter's: lilac and rose dabs for `monet`, gold for `turner`, panes of clear and dull glass for the Cubists, and layers of cut paper for `matisse`. `haze` is something else: it only shows where light falls through the air.
- **Rain, snow, drips and dust** are marks of the same brush: splinters, paper cut-outs, thin lines or small stars.

Only water, weather, fog and the rings of light move. All other strokes stay where they are.

The image model grinds thick strokes and facets down to a tidy illustration, whatever the prompt says. Two scripts paint those looks over a finished painting instead, in under a minute and without the model. Everything stays where the room has it, because strokes and facets end at the edges of the objects. They need only NumPy and Pillow, and keep a finished painting unless you add `--overwrite`:

```
# flowing, short, broad, monet, turner, gauguin, modigliani, matisse, starry or arles;
# --help lists the settings
.venv-paint/bin/python tools/painted-room/impasto.py \
  rooms/lounge rooms/lounge/styles/e-gouache.png rooms/lounge/styles/m-turner.png --look turner

# muted or bold
.venv-paint/bin/python tools/painted-room/cubist.py \
  rooms/lounge rooms/lounge/styles/e-gouache.png rooms/lounge/styles/n-cubist.png --look muted
```

To add a style, add it to `styles.json`: `opening` and `look` are the start and the end of the prompt, and the rest are settings for `paint_room.py`. To add a room, build it in `rooms.py` or `places.py`, which writes the evenly lit render that the styles start from, and add its description to `styles.json` under the name of its folder.

Besides the passes above, the script writes these files:

| File | Contents |
| --- | --- |
| `colour-even.png` | The room under even, white light from everywhere: what the painter paints over |
| `light-NAME.png` | What one light, or a group of them, adds to the room: linear 16-bit RGB, relative to the even light. 65535 stands for the layer's `peak` |
| `lights.json` | The layers with their `peak`, flicker, and the positions and strengths of their lamps; and the moods, which set the strength of each layer and how much haze, fog, dust, rain and snow is in the air |
| `room.json` | Title, doors to other rooms and the objects that belong to them (`by`), the space between the walls, and the places where rain or snow falls |

- **Light:** the viewer multiplies the painting by the sum of the layers, each as strong as the mood says. Moods fade into each other over 4 seconds. Bright light is held back so that the paint keeps its colour.
- **The figure in that light:** the sun and each lamp light it, past the room's walls and furniture, and it casts a shadow for each. A lamp's shadow is that of an upright rod with soft edges, not of the figure's exact shape.
- **Haze:** the sun's beams are added up along each line of sight, using a shadow map of the whole room. Light that comes in over the cut-away walls is left out, as if there were a ceiling.
- **Rain, snow and dust:** these are 3D specks, hidden by the painting's depth like the figure. Dust shows only where the sun reaches it.

`--skip-colour` leaves out the light layers and `colour-even.png` as well, and removes those of an earlier export.

Check a painting of these rooms with `--even`:

```bash
blender --background --python tools/painted-room/export_passes.py -- \
  --out rooms/lounge --overlay rooms/lounge/styles/a-loose-oil.png --even
```

Busy or flat styles can match every outline and still get "too soft or too busy to confirm", because their many edges match shifted outlines almost as well. The palette knife, swirling, gouache, ink wash and fauvist styles do so in some of the rooms. Compare `overlay.png` by eye for those. Pastel misses the pass mark in all three rooms.

## Walking around the painted room

Click on the floor, and the figure finds its way there around the furniture. A click on something solid leads next to it, and one on a doorway leads through it. So does one on whatever belongs to a door, such as the ladder in the print shop or the boat at the quay, with `--relight`. Hold the button to lead the figure along. A mark in the painter's manner shows where it is going. WASD and the arrow keys work as well, and take over at once.

```bash
cargo run --release -p octo-app -- --room room-passes --painting room-passes/paintings/demo-room.png --at 0.25,1.35
```

![A 3D figure half-hidden behind the painted pillar](painted-room-viewer.jpg)

WASD or the arrow keys walk, and Esc quits. Without `--painting`, the viewer shows `colour.png`, so a blockout can be tried before it is painted. `--shot out.png` saves one picture without opening a window, and `--help` lists the other options.

`--route` walks by script, and `--film` saves that as raw frames for ffmpeg. `X,Y` walks straight to a place on the floor, and `click:X,Y` clicks on that pixel of the picture:

```bash
cargo run --release -p octo-app -- --room rooms/lounge --relight --at 0.2,-0.6 \
  --route "0.2,1.2 style:4 2.0,2.0 2.3,3.4 wait:1 1,-1 light wait:5" --film - |
  ffmpeg -f rawvideo -pix_fmt rgba -s 1920x1080 -r 30 -i - -pix_fmt yuv420p walk.mp4
```

- **Hiding:** the painting is drawn with the depths from `depth.png`, so painted objects hide the figure through the ordinary depth test. The room without a figure is the painting, unchanged.
- **Shadow on the painting:** where the figure blocks the sun, the paint changes to the colour the painter used for shadows on the same object. Paint that is already in shadow stays as it is. The colours are measured from the painting with `shadow.png` and `ids.png`.
- **Light on the figure:** the sun comes from `scene.json`, and `blockout.obj` casts the room's shadows onto the figure.
- **Walking:** `blockout.obj` also says where the floor is and what is in the way. The floor is the level with the most upward-facing area below a perspective camera, or at any height for an orthographic one. Stairs and slopes are not supported. In a room more than 50 m across, the figure stays within 25 m of the point the camera looks at.

The figure is modelled and animated by code, from rounded limbs. It has no textures or animation files. Each foot stays where it was put down until it takes the next step, so the feet do not slide when the figure starts, stops or turns.

## How the overlay check works

The check finds the painting's strongest edges, the top 15% of brightness gradients. It then scores the share of outline pixels that have one of those edges within 2 pixels.

- **Relative threshold:** soft, painterly edges still count, because a blurred edge stays among the strongest where it is.
- **Chance level:** the same score measured against outlines moved 4 to 6 pixels. A busy painting scores well by accident; an aligned one scores far above its chance level.
- **Floor shadows:** the brightness of the paint inside the sun's shadows on the floor, compared with the lit floor beside them. The render has 0.45, and 1.00 means that no shadow is painted where the sun casts one. Outlines alone cannot catch a painting that is lit from the wrong side.
- **Verdict:** "lines up" when the score is at least 90% and at least 15 points above the chance level, and floor shadows are at most 0.80. With `--even` they must be at least 0.85 instead. The command exits 1 otherwise. Rooms with too little shadow on the floor skip that last test.
- **`overlay.png`:** the painting with the outlines drawn in magenta, to see where it drifted.

Results on the demo room at 960x540, with stand-ins for a painting:

| Stand-in | Score | Chance level | Floor shadows | Verdict |
| --- | ---: | ---: | ---: | --- |
| `colour.png` itself | 99.9% | 72.3% | 0.45 | lines up |
| Oil-paint filter (ImageMagick `-paint 4`) | 97.9% | 51.7% | 0.44 | lines up |
| Blurred, 1.5 px | 99.6% | 74.6% | 0.44 | lines up |
| Shifted 2 px right, 1 down | 99.6% | 70.6% | 0.46 | lines up |
| Blurred, 3 px | 98.4% | 85.0% | 0.46 | too soft to confirm |
| Shifted 4 px right, 3 down | 71.9% | 74.6% | 0.46 | drifted |
| Shifted 6 px right, 4 down | 65.8% | 72.9% | 0.48 | drifted |

Results on paintings from `paint_room.py`:

| Painting | Score | Chance level | Floor shadows | Verdict |
| --- | ---: | ---: | ---: | --- |
| `demo-room-painting.json`, 1920x1080, specks outside the room removed | 99.6% | 74.0% | 0.39 | lines up |
| Guided by outlines only, from noise, 960x540 enlarged | 90.3% | 65.8% | 0.96 | floor shadows missing |

The scores of the renders move by about a point between exports, because Cycles noise differs.

## Limits

- The viewer and `paint_room.py` have only been run on macOS, on one M1 Max. The viewer needs a Metal or Vulkan GPU, and no image side may be longer than 8192 pixels.
- `shadow.png` covers only one sun, with hard shadows from the sun's centre. Other lamps, and the soft edges from the sun's angle in Cycles, are not in it.
- Normals are face normals of the evaluated mesh. Smooth-shading normals are not interpolated.
- The kit has been run on macOS with the Blender 5.3.1 app and the `bpy` 5.0.1 module. Both write byte-identical depth, normals, shadow, ID and outline passes; only the Cycles noise in `colour.png` differs. It has not been run with Blender 4.x or on Linux or Windows.
