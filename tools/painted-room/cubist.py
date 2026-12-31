"""Repaint a finished painting of a room in flat, angular facets, the Cubist way.

    cubist.py rooms/lounge rooms/lounge/styles/e-gouache.png out.png --look bold

Every face of every object is cut into facets by straight lines. A facet shows
its piece of the painting from a slightly different place, flatter, and shaded
from dark to light. Then it gets brush strokes of its own, and black lines. The
cuts stop where an object ends, so everything stays where the room has it.
"""

import argparse
import json
import time

import impasto
import numpy as np
from impasto import LUMA, below, blur, borders, mix, ramp, rgb
from PIL import Image, ImageFilter

LOOKS = {
    # Early Cubism: ochre, umber and grey, with large planes across everything.
    "muted": dict(
        accents="#8f3b2a,#c9a45c,#4b6076,#2a2522",
        accent=0.16,  # share of facets that lean to an accent colour
        facet=92,  # size of a facet on a wall, in pixels
        flat=0.55,  # how far a facet goes to a single colour
        shade=0.34,  # how strongly it is shaded
        planes=0.42,  # and the large planes that cross walls, floor and things
        pattern=0,  # share of large facets with stripes, dots or checks
        shift=16,  # how far away a facet looks, in pixels
        line=2.2,  # width of the lines between facets, and of the outlines
        contour=5,
        dab=11,  # width of the brush
        ceiling=215,  # brightest paint
    ),
    # Later Cubism: strong flat colours, patterns and heavy outlines.
    "bold": dict(
        accents="#d8392b,#f0c23a,#2f5fb0,#f2e6d0,#1f7a5a",
        accent=0.2,
        facet=125,
        flat=0.8,
        shade=0.2,
        planes=0.18,
        pattern=0.2,
        shift=16,
        line=3,
        contour=7,
        dab=15,
        ceiling=190,
    ),
}


def muted(c):
    level = np.clip(c @ LUMA / 255 * 1.1, 0, 1)
    warm = ramp(level, ["#17120f", "#5a4128", "#a37c4a", "#d3b685", "#f1e6cc"])
    cool = ramp(level, ["#14171b", "#3f4b55", "#7d8a8a", "#b9bcae", "#ece7d6"])
    w = np.clip((c[..., 0] - c[..., 2]) / 110 + 0.5, 0, 1)
    return mix(mix(cool, warm, w), c, np.full(level.shape, 0.24))


def bold(c):
    grey = (c @ LUMA)[..., None]
    return np.clip(grey + (c - grey) * 1.75 + 6, 0, 255)


def across(x, y, angle):
    """Distance of each pixel from a line through the origin."""
    return -np.sin(angle) * x + np.cos(angle) * y


def shares(d):
    return (d - d.min()) / max(np.ptp(d), 1)


def cut(y, x, want, along, rng):
    """Cut the pixels of a face into facets of about `want` pixels."""
    stack, done = [(y, x, 0)], []
    while stack:
        y, x, deep = stack.pop()
        if len(x) < want * rng.uniform(0.7, 2.2) or len(x) < 140 or deep > 9:
            done.append((y, x))
            continue
        q = np.stack([x - x.mean(), y - y.mean()])
        size, axis = np.linalg.eigh(np.cov(q))
        if size[1] > 2.6 * max(size[0], 1):  # long pieces are cut across
            angle = np.arctan2(axis[1, 1], axis[0, 1]) + np.pi / 2 + rng.normal(0, 0.45)
        else:
            angle = rng.choice([*along, *np.deg2rad([62, -62, 8])]) + rng.normal(0, 0.16)
        d = across(*q, angle)
        m = d > np.quantile(d, rng.uniform(0.34, 0.66))
        stack += [(y[m], x[m], deep + 1), (y[~m], x[~m], deep + 1)]
    return done


def figures(u, v, along, rng):
    """Stripes, dots or checks: where a pattern is, on a facet."""
    kind, w = rng.integers(3), rng.uniform(9, 15)
    e = rng.choice(along[:2]) + rng.choice([0, np.pi / 2])
    u, v = np.cos(e) * u + np.sin(e) * v, across(u, v, e)
    if kind == 0:
        return (v / w) % 1 < 0.42
    if kind == 1:
        return np.hypot((u / w / 1.5) % 1 - 0.5, (v / w / 1.5) % 1 - 0.5) < 0.24
    return ((u / w / 1.6) % 1 < 0.5) ^ ((v / w / 1.6) % 1 < 0.5)


def large_planes(ids, along, strength, rng):
    """Brightness of large planes that ignore what is there, and their borders."""
    H, W = ids.shape
    cells = [np.nonzero(ids)]
    for _ in range(4):
        halves = []
        for y, x in cells:
            angle = rng.choice([along[0], along[1], *np.deg2rad([58, -58, 80])])
            d = across(x, y, angle + rng.normal(0, 0.2))
            m = d > np.quantile(d, rng.uniform(0.36, 0.64))
            halves += [(y[m], x[m]), (y[~m], x[~m])]
        cells = halves
    plane, tone = np.zeros((H, W), np.int32), np.ones((H, W), np.float32)
    for k, (y, x) in enumerate(cells):
        plane[y, x] = k + 1
        g = rng.uniform(0, 2 * np.pi)
        tone[y, x] = 1 + strength * (1.5 * shares(np.cos(g) * x + np.sin(g) * y) ** 1.4 - 0.62)
    return tone, borders(plane) & ~borders(ids > 0)


def repaint(passes, painting, o, seed=3):
    rng = np.random.default_rng(seed)
    ids = impasto.codes_of(f"{passes}/ids.png").astype(np.int64)
    things = impasto.things_of(passes, ids).astype(np.int64)
    H, W = ids.shape
    n = np.asarray(Image.open(f"{passes}/normals.png").convert("RGB")).astype(np.float32) - 127.5
    parts = things * 3 + np.abs(n).argmax(-1)
    with open(f"{passes}/scene.json") as f:
        camera = json.load(f)["camera"]
    along = [np.arctan2(-camera["up"][k], camera["right"][k]) for k in range(3)]
    whole = impasto.load(painting, (W, H))
    src = np.asarray(whole.filter(ImageFilter.MedianFilter(5)), np.float32)
    src = {"muted": muted, "bold": bold}[o.look](src).astype(np.float32)
    accents = [rgb(c) for c in o.accents.split(",")]

    out, facet, count = src.copy(), np.zeros((H, W), np.int32), 0
    pattern = np.ones((H, W), np.float32)
    ys, xs = np.nonzero(ids)
    order = np.argsort(parts[ys, xs], kind="stable")
    ys, xs = ys[order], xs[order]
    faces = np.flatnonzero(np.diff(parts[ys, xs])) + 1
    for face in zip(np.split(ys, faces), np.split(xs, faces)):
        want = o.facet**2 * np.clip((len(face[0]) / 60000) ** 0.45, 0.12, 1.6)
        for y, x in cut(*face, want, along, rng):
            count += 1
            facet[y, x] = count
            # The piece of the painting that it shows, a little moved and turned.
            reach = min(o.shift, np.sqrt(len(x)) * 0.22)
            sx, sy, turn = rng.normal(0, reach), rng.normal(0, reach), rng.normal(0, 0.10)
            cx, cy = x.mean(), y.mean()
            u, v = x - cx, y - cy
            i = cx + u * np.cos(turn) - v * np.sin(turn) + sx
            j = cy + u * np.sin(turn) + v * np.cos(turn) + sy
            i, j = np.clip(i.astype(int), 0, W - 1), np.clip(j.astype(int), 0, H - 1)
            c = np.where((things[j, i] == things[y, x])[:, None], src[j, i], src[y, x])
            mean = c.mean(0)
            c = c + (mean - c) * o.flat
            if rng.random() < o.accent and len(x) > 500:
                pure = accents[rng.integers(len(accents))]
                level = np.clip((mean @ LUMA) / max(pure @ LUMA, 1), 0.5, 1.25)
                c = c + (pure * level - c) * rng.uniform(0.45, 0.85)
            c = c * (1 + rng.normal(0, o.shade * 0.45))
            g = rng.choice([0, 1, 2, 3]) * np.pi / 2 + rng.normal(0.6, 0.4)
            d = shares(np.cos(g) * u + np.sin(g) * v)
            c = c * (1 + o.shade * (d[:, None] ** 0.8 * 1.7 - 0.95))
            if o.pattern and rng.random() < o.pattern and len(x) > 1500:
                where = figures(u, v, along, rng)
                pattern[y, x] = np.where(where, rng.choice([0.55, 1.4]), 1)
            out[y, x] = c
    tone, long_lines = large_planes(ids, along, o.planes, np.random.default_rng(seed + 2))
    out = below(np.clip(out * tone[..., None], 0, 400), o.ceiling)

    # Short strokes, in a direction of its own for each facet.
    rng = np.random.default_rng(seed + 1)
    turn = rng.choice([along[0], along[1], 0.0, 1.35], count + 1) + rng.normal(0, 0.25, count + 1)
    brush = impasto.settings(
        dab=o.dab,
        length=2.6,
        cover=1.7,
        spread=10,
        vivid=1,
        noise=5,
        contrast=0.075,
        accent=0,
        relief=0.42,
        rim=0.1,
        contour=0,
        detail=6,
        small=0.3 * 8 / 17,
        opacity=0.8,
    )
    flat = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    lean = turn[facet].astype(np.float32)
    painted, _ = impasto.repaint(passes, flat, brush, seed, facet.astype(np.int64), lean)
    out = np.asarray(painted, np.float32) * blur(pattern, 0.8)[..., None]

    # Black lines of uneven weight, thinner where they crowd.
    wobble = blur(rng.normal(0, 1, (H, W)), 7)
    wobble /= wobble.std()

    def ink(mask, width):
        d = blur(mask, width * 0.55) * width * 2.2
        return np.clip((d * (1 + wobble * 0.5) - 0.42) / 0.3, 0, 1)

    cuts = borders(facet)
    lines = ink(cuts, o.line) * (1 - 0.65 * np.clip(blur(cuts, 9) / 0.3, 0, 1))
    lines = lines * np.clip(0.62 + 0.38 * wobble, 0.1, 1) * 0.85
    lines = np.maximum(lines, ink(long_lines, o.line * 0.8) * np.clip(0.45 + 0.4 * wobble, 0, 0.8))
    lines = lines * (1 - 0.8 * impasto.fine_parts(passes))
    lines = np.maximum(lines, impasto.outline(passes, o.contour, wobble))
    out = mix(out, rgb("#120f12"), lines)
    out[ids == 0] = np.asarray(whole, np.float32)[ids == 0]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), count


def main():
    parser = argparse.ArgumentParser(description="Repaint a painting of a room in facets.")
    parser.add_argument("passes", help="the room's folder, written by rooms.py")
    parser.add_argument("painting", help="a finished, evenly lit painting of it")
    parser.add_argument("out", help="the new painting")
    parser.add_argument("--look", choices=LOOKS, default="muted")
    parser.add_argument("--overwrite", action="store_true", help="replace a finished painting")
    args = parser.parse_args()
    impasto.can_save(args.out, args.painting, args.overwrite)
    start = time.time()
    o = argparse.Namespace(look=args.look, **LOOKS[args.look])
    picture, count = repaint(args.passes, args.painting, o)
    impasto.save(picture, args.out)
    print(f"{args.out}: {count} facets in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
