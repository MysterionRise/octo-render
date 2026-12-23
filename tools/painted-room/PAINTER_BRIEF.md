# Painted room: brief for the painter

This is one painted background for a game scene. Characters made in 3D will walk through the room, pass behind its furniture and cast shadows on its floor. For that to work, the painting has to keep every object exactly where the 3D blockout has it. Everything inside those outlines is yours.

## What you receive

| File | What it is | How to use it |
| --- | --- | --- |
| `colour.png` | A plain render of the blockout | Paint over it; it sets the composition, the light direction and the proportions |
| `edges.png` | The outlines and corners of every object, as thin black lines | Keep it as the top layer while you paint, and hide it before exporting |
| `shadow.png` | Where the key light's shadows fall: white is lit, black is shadow | Keep cast shadows in these places; their edges can be as soft as you like |
| `ids.png` | One flat colour per object | Use it to select an object or a surface quickly |

The canvas is 1920 x 1080 pixels unless the commissioner says otherwise.

## What to deliver

- **The painting:** a flattened PNG at exactly the canvas size, 8-bit sRGB. Don't crop, resize, rotate or change the perspective.
- **The layered source file** (PSD or Krita), with these layers kept apart where you can:
    1. the base painting;
    2. cast shadows;
    3. light sources and glow: lamps, windows, light pools on the floor;
    4. atmosphere: dust, haze, smoke.

The separate layers let the game change the time of day and the weather later.

## Rules that keep the painting usable

1. **Outlines stay where `edges.png` puts them, within 2 pixels.** This covers object silhouettes and the edges where one object passes in front of another. Inside a surface you can add any texture, cracks, stains or brushwork.
2. **Don't add objects that stand in front of others** without asking first: hanging lamps, plants, people, new furniture. These need to go into the blockout too, or the characters will walk through them. Details painted flat on a wall or floor are fine: posters, rugs, cracks, graffiti.
3. **Keep the light direction of `colour.png`.** The 3D characters will be lit from the same direction, so a painting lit from elsewhere will look wrong around them.
4. **Openings** such as the doorway can show what lies beyond them, painted as a flat backdrop.
5. **Outside the room**, leave the canvas transparent or one flat dark colour.
6. **Paint no characters, animals or anything that moves.** The game adds those.
7. **The work must be original.** Don't trace or copy existing game art, screenshots or other artists' work.

## Style

The commissioner's reference board sets the style. Unless it says otherwise: a loose oil-paint look with visible brush strokes, a muted palette with a few saturated accents, and silhouettes that stay readable at full size.

## How the painting is checked

The commissioner runs a script that draws the outlines over your painting in magenta and scores how well they line up. If some part has drifted, you get that overlay image back, with the places to fix marked.

## Agreed for this room

- **Painter:** an image model run locally, guided by the room's depth and outline images.
- **Canvas size:** 1920 x 1080.
- **Deadline:** no fixed date.
- **Revision rounds:** 2 after the first version. The first fixes outlines that drifted; the second is for style and colour.
- **Rights:** the licences of the model and of every add-on must allow commercial use of the images, including in a public repository, a portfolio and a game that is sold. Models for non-commercial use only are ruled out.
- **Style:** Expressionist, in place of the default above. Bold, visible strokes and strong, unnatural colour, with object edges kept crisp enough to follow the outlines.
- **Reference board:** public-domain paintings, for mood, colour and brushwork only: Vincent van Gogh, *The Night Café* (1888) and *Bedroom in Arles* (1888); Edvard Munch, *Death in the Sickroom* (1893); Egon Schiele, *Schiele's Room in Neulengbach* (1911). Don't put game titles, game screenshots or living artists' names in the prompt.
- **Layers:** a flat PNG is enough, because an image model doesn't paint in layers. Keep the model name and version, the prompt, the seed and the settings with the image, so it can be made again.
