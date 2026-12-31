"""Repaint a finished painting of a room in separate dabs of paint.

    impasto.py rooms/lounge rooms/lounge/styles/a-loose-oil.png out.png
    impasto.py rooms/lounge rooms/lounge/styles/e-gouache.png out.png --look turner

The looks are "flowing", "short" and "broad" for thick strokes in rows, "monet"
for small touches of pale colour, "turner" for glowing mist, "gauguin" for flat,
strong colours on rough canvas, "modigliani" for scrubbed earth colours with
thin, swelling lines, "matisse" for flat, pure colours with leaves on the walls,
"starry" for blue and gold swirls with rings around the lamps, and "arles" for
clear colours in long, even strokes. Any setting can be changed on top of a look.

The image model grinds thick strokes down to fine grain, whatever it is told.
So it paints the objects and their colours, and this lays the strokes over
them: big dabs first, then small ones where the painting has small things, then
the outlines, and light on the ridges. A dab ends where the face of the object
under it ends, so everything stays where the room has it.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

# Name: (default, what it does)
SETTINGS = {
    "dab": (17, "width of the big dabs, in pixels"),
    "length": (4.6, "their length, in widths"),
    "cover": (1.5, "how many of them, compared with what just covers the room"),
    "curl": (0.75, "how far the rows of dabs sway"),
    "tilt": (0.5, "how far they lean from the lines of the walls, in radians"),
    "hug": (0.85, "how closely they follow the borders of things: 0 to 1"),
    "spread": (9, "how far each strays from its row, in degrees"),
    "vivid": (1.7, "colour strength compared with the painting"),
    "noise": (11, "difference in colour between dabs"),
    "contrast": (0.13, "and in brightness"),
    "accent": (0.22, "share of dabs in one of the accent colours"),
    "strength": (0.75, "and how pure that colour is"),
    "detail": (17, "how small a detail must stand out to get smaller dabs"),
    "relief": (0.8, "how strongly the ridges catch the light"),
    "rim": (0.35, "how dark the lower edge of a dab is"),
    "contour": (4.5, "width of the outlines, in pixels; 0 for none"),
    "ceiling": (255, "brightest paint allowed: 0 to 255"),
    "faint": (1, "how strong the outlines are: 0 to 1"),
    "opacity": (0.96, "how much of the paint below a dab hides"),
    "loose": (0, "how far dabs stray over the edges of things, in pixels"),
    "small": (0.3, "thinnest dab, compared with the big ones"),
    "mist": (0, "how much glowing mist lies over the room: 0 to 1"),
    "veil": (0, "how many see-through strokes sweep over everything at the end"),
    "soften": (0, "how far the edges of things melt, in pixels"),
    "shadow": (0, "how much darker corners and the ground under things are"),
    "flat": (0, "how far each face goes to a single colour: 0 to 1"),
    "line": (0, "width of smooth, swelling outlines, in pixels; 0 for none"),
    "weave": (0, "how strongly the canvas shows through"),
    "vortex": (0, "how far the dabs turn around the glow: 0 to 1"),
    "halo": (0, "how strong the rings around lamps and windows are: 0 to 1"),
    "swirls": (0, "how many large swirls there are on the walls and the floor"),
    "pure": (0, "how far each piece of furniture goes to an accent colour: 0 to 1"),
    "leaves": (0, "how strongly the leaves on walls and rugs show: 0 to 1"),
}

# What each look changes: settings, and the texts further down.
LOOKS = {
    "flowing": {},
    "short": dict(dab=14, length=3.4, curl=0.5, vivid=1.35),
    "broad": dict(dab=24, length=3.6, curl=0.6, vivid=1.35, relief=0.9, accent=0.2, strength=0.7),
    "monet": dict(
        grade="monet",
        accents="#e88fb4,#7f97ea,#f4d06a,#74c9a2",
        ink="#5a52a6",
        dab=10,
        length=2.8,
        cover=2,
        curl=0.35,
        tilt=0.2,
        hug=0.6,
        spread=17,
        vivid=1.75,
        noise=8,
        contrast=0.06,
        accent=0.24,
        strength=0.32,
        detail=6,
        small=0.3 * 9 / 17,
        relief=0.4,
        rim=0.08,
        contour=2.2,
        faint=0.6,
        loose=0.8,
        soften=1.2,
        shadow=1,
        ceiling=196,
    ),
    "turner": dict(
        grade="turner",
        accents="#fff2c4,#b8321c,#7f95a8,#f2b84a",
        dab=32,
        length=4.5,
        cover=2.4,
        curl=0.5,
        hug=0.3,
        spread=14,
        vivid=1.2,
        noise=8,
        contrast=0.06,
        accent=0.1,
        strength=0.4,
        detail=8,
        small=0.3 * 8 / 17,
        relief=0.28,
        rim=0.03,
        contour=0,
        opacity=0.5,
        loose=0.8,
        soften=3.5,
        shadow=0.9,
        ceiling=205,
        mist=0.95,
        veil=3,
        vortex=0.75,
    ),
    "gauguin": dict(
        grade="gauguin",
        accents="#f2b21c,#e0567f,#2e8f6a,#3b4fa8",
        ink="#13244a",
        dab=12,
        length=5,
        cover=1.8,
        curl=0.3,
        tilt=0.15,
        hug=0.5,
        spread=5,
        vivid=1.5,
        noise=6,
        contrast=0.045,
        accent=0.05,
        strength=0.4,
        detail=9,
        small=0.2,
        relief=0.2,
        rim=0.05,
        contour=0,
        opacity=0.8,
        flat=0.6,
        line=6,
        weave=0.035,
        shadow=0.7,
        ceiling=200,
    ),
    "modigliani": dict(
        grade="modigliani",
        accents="#b5482a,#d9a05b,#5f7f86,#3a2a26",
        ink="#24130f",
        dab=15,
        length=2.3,
        cover=2,
        curl=0.8,
        tilt=0.7,
        hug=0.7,
        spread=32,
        vivid=1.1,
        noise=6,
        contrast=0.085,
        accent=0.08,
        strength=0.4,
        detail=8,
        small=0.17,
        relief=0.34,
        rim=0.06,
        contour=0,
        opacity=0.62,
        flat=0.45,
        line=4.6,
        weave=0.025,
        shadow=1,
        soften=0.8,
        ceiling=200,
    ),
    "matisse": dict(
        grade="matisse",
        accents="#f6c22e,#f29ab0,#1f8a78,#f4ead2,#8a4fa0,#2b5fc0,#f58a2c",
        ink="#151a34",
        dab=22,
        length=3.4,
        cover=1.8,
        curl=0.5,
        tilt=0.3,
        hug=0.5,
        spread=16,
        vivid=1.5,
        noise=4,
        contrast=0.055,
        accent=0,
        detail=9,
        small=0.18,
        relief=0.12,
        rim=0.03,
        contour=0,
        opacity=0.6,
        flat=0.88,
        line=5.5,
        weave=0.015,
        shadow=0.45,
        leaves=1,
        pure=0.85,
        ceiling=200,
    ),
    "starry": dict(
        grade="starry",
        accents="#f8d23c,#2450c4,#62b79c,#dfe6c0",
        ink="#0d1640",
        dab=9.5,
        length=4.6,
        cover=1.9,
        curl=1.1,
        tilt=0.35,
        hug=0.55,
        spread=6,
        vivid=1.5,
        noise=9,
        contrast=0.14,
        accent=0.12,
        strength=0.6,
        detail=13,
        small=0.5,
        relief=0.7,
        rim=0.28,
        contour=4,
        shadow=0.7,
        halo=1,
        swirls=9,
        ceiling=205,
    ),
    "arles": dict(
        grade="arles",
        accents="#e8b83a,#6f9ec4,#7fae6a,#d9703a",
        ink="#1c3040",
        dab=11,
        length=7,
        cover=1.8,
        curl=0.06,
        tilt=0,
        hug=0.35,
        spread=3,
        vivid=1.6,
        noise=6,
        contrast=0.085,
        accent=0.07,
        strength=0.4,
        detail=11,
        small=0.3,
        relief=0.55,
        rim=0.16,
        contour=0,
        opacity=0.92,
        flat=0.6,
        line=5.5,
        shadow=0.7,
        ceiling=205,
    ),
}
TEXTS = {
    "grade": ("none", "change of palette: none, or the name of a look that has one"),
    "accents": ("#e8b83a,#2f63b8,#5f8f3c,#d9702c", "the accent colours"),
    "ink": ("#16204a", "colour of the outlines"),
    "glow": (None, "where the mist glows, across and down: 0.5,0.3 is the back corner"),
}
# The mist glows at the window, or where the back walls meet.
GLOW = {"lounge": "0.37,0.29", "printshop": "0.5,0.32", "glasshouse": "0.5,0.28"}

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
S = 2  # painted at twice the size, then scaled down


def blur(a, r):
    """Gaussian blur of an array, as three box blurs."""
    a = np.asarray(a, dtype=np.float32)
    k = max(1, round((np.sqrt(4 * r * r + 1) - 1) / 2))
    for _ in range(3):
        for axis in (0, 1):
            wide = [(0, 0), (0, 0)]
            wide[axis] = (k + 1, k)
            c = np.cumsum(np.pad(a, wide, mode="edge"), axis=axis, dtype=np.float64)
            n = a.shape[axis]
            hi, lo = np.arange(n) + 2 * k + 1, np.arange(n)
            a = ((c.take(hi, axis) - c.take(lo, axis)) / (2 * k + 1)).astype(np.float32)
    return a


def twice(a):
    """An array at the size that the dabs are painted at."""
    return np.repeat(np.repeat(a, S, 0), S, 1)


def can_save(out, painting, overwrite):
    """Stop, before any work is done, if the new painting can't be saved."""
    if os.path.splitext(out)[1].lower() not in (".png", ".jpg", ".jpeg", ".webp"):
        sys.exit(f"error: {out}: the name of the new painting must end in .png, .jpg or .webp")
    if not os.path.isfile(painting):
        sys.exit(f"error: there is no painting {painting}")
    if not os.path.isdir(os.path.dirname(out) or "."):
        sys.exit(f"error: there is no folder {os.path.dirname(out)}")
    if os.path.exists(out):
        if os.path.samefile(out, painting):
            sys.exit(f"error: {out} is the painting to start from; give the new one another name")
        if not overwrite:
            sys.exit(f"error: {out} exists already; --overwrite paints it again")


def save(picture, out):
    """Save under another name first, so that a run that stops leaves no half file."""
    name, ending = os.path.splitext(out)
    picture.save(f"{name}.part{ending}")
    os.replace(f"{name}.part{ending}", out)


def load(painting, size):
    """A painting at the size of the room's passes."""
    picture = Image.open(painting).convert("RGB")
    if abs(picture.width / picture.height * size[1] / size[0] - 1) > 0.01:
        shapes = f"{picture.width}x{picture.height}, not {size[0]}x{size[1]}"
        sys.exit(f"error: {painting} has another shape than the room's passes: {shapes}")
    return picture.resize(size, Image.LANCZOS)


def rgb(code):
    return np.array([int(code[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.float32)


def borders(a):
    """Pixels where a map of numbers changes."""
    b = np.zeros(a.shape, bool)
    b[:, 1:] |= a[:, 1:] != a[:, :-1]
    b[1:] |= a[1:] != a[:-1]
    return b


def codes_of(picture):
    """The colours of a picture as one number per pixel."""
    rgb = np.asarray(Image.open(picture).convert("RGB")).astype(np.int32)
    return rgb @ np.array([65536, 256, 1])


def things_of(passes, ids):
    """`ids`, but with a number of its own for each material of an object."""
    if not os.path.exists(f"{passes}/materials.png"):
        return ids
    both = ids.astype(np.int64) << 24 | codes_of(f"{passes}/materials.png")
    _, things = np.unique(both, return_inverse=True)
    return things.reshape(ids.shape).astype(np.int32) * (ids > 0)


def repaint(passes, painting, o, seed=3, pieces=None, lean=None):
    rng = np.random.default_rng(seed)
    W, H = Image.open(f"{passes}/ids.png").size
    src = painting if isinstance(painting, Image.Image) else load(painting, (W, H))
    fine = np.asarray(src.filter(ImageFilter.GaussianBlur(1.2)), dtype=np.float32)
    calm = src.filter(ImageFilter.MedianFilter(9)).filter(ImageFilter.GaussianBlur(2.5))
    calm = np.asarray(calm, dtype=np.float32)
    ids = codes_of(f"{passes}/ids.png")
    things = things_of(passes, ids)
    n = np.asarray(Image.open(f"{passes}/normals.png").convert("RGB")).astype(np.float32) - 127.5
    side = np.abs(n).argmax(-1)
    parts = things * 3 + side
    with open(f"{passes}/scene.json") as f:
        info = json.load(f)
    right, up = info["camera"]["right"], info["camera"]["up"]
    along = [np.arctan2(-up[k], right[k]) for k in range(3)]
    # The direction the dabs take: along each face, swaying, and around things.
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sway = np.sin(xx / 150 + 1.3 * np.sin(yy / 120)) + np.cos(yy / 105 + 1.2 * np.sin(xx / 165))
    face = np.choose(side, [along[1] + o.tilt, along[0] - o.tilt, along[0] * 0.35])
    angle = face + o.curl * sway
    cx, cy = np.cos(2 * angle), np.sin(2 * angle)
    edge = np.zeros((H, W), bool)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:, :] |= ids[1:, :] != ids[:-1, :]
    tx, ty, near = tangents_from_edges(edge, 15)
    cx = cx * (1 - near * o.hug) + tx * near * o.hug
    cy = cy * (1 - near * o.hug) + ty * near * o.hug
    field = np.arctan2(cy, cx) / 2

    def vivid(c):
        g = (c @ LUMA)[..., None]
        return g + (c - g) * o.vivid

    calm, fine = vivid(calm), vivid(fine)
    if o.shadow:
        # The plain, evenly lit render is darker where little light gets in.
        even = Image.open(f"{passes}/colour-even.png").convert("RGB")
        even = np.asarray(even.filter(ImageFilter.GaussianBlur(3)), np.float32) @ LUMA
        dim = np.ones((H, W), np.float32)
        for code in np.unique(parts):
            m = parts == code
            if m.sum() > 400:
                dim[m] = np.clip(even[m] / max(np.quantile(even[m], 0.8), 1), 0.3, 1.1)
        dim = (1 - o.shadow * (1 - dim))[..., None]
        calm, fine = calm * dim, fine * dim
    if o.flat:
        # Only the painted detail within a face goes: another object keeps its own colour.
        codes, where = np.unique(parts, return_inverse=True)
        where = where.reshape(parts.shape)
        count = np.bincount(where.ravel())
        mean = [np.bincount(where.ravel(), calm[..., c].ravel()) / count for c in range(3)]
        mean = np.stack(mean, -1).astype(np.float32)[where]
        calm, fine = calm + (mean - calm) * o.flat, fine + (mean - fine) * o.flat * 0.6
    if o.grade != "none":
        calm, fine = (GRADES[o.grade](c) for c in (calm, fine))
    if o.pure:
        # Every small thing in a colour of its own, as light or dark as it was.
        codes, first, counts = np.unique(things, return_index=True, return_counts=True)
        tones = [rgb(c) for c in o.accents.split(",")]
        order = np.random.default_rng(seed + 6).permutation(len(tones))
        # Snow stays white, water wet, and what is behind the windows far away.
        names = {int(k[1:], 16): v for k, v in info["ids"]["objects"].items()}
        keep = ("Snow", "Outside", "Passage", "Puddle", "Water", "CryptWater", "Lily")
        small = [
            c
            for c, object_, n in zip(codes.tolist(), ids.ravel()[first].tolist(), counts)
            if 500 < n < 0.03 * W * H and not names.get(object_, keep[0]).startswith(keep)
        ]
        for k, code in enumerate(small):
            m = things == code
            level = np.clip((calm[m] @ LUMA) / max(np.median(calm[m] @ LUMA), 1), 0.45, 1.3)
            level = level * np.array([0.84, 1.0, 1.1])[side[m]]
            for c in (calm, fine):
                c[m] += (tones[order[k % len(tones)]] * level[:, None] - c[m]) * o.pure
    if o.leaves:
        # Dabs stop at the edge of a leaf as if it were a thing of its own.
        leaf, tint = foliage(ids, side, info, np.random.default_rng(seed + 4))
        paint = tint * (dim if o.shadow else 1)
        calm, fine = (mix(c, paint, leaf * o.leaves) for c in (calm, fine))
        parts = parts + (leaf > 0.5) * (parts.max() + 1)
    tone = calm
    if o.mist:
        veil, tone = mist(W, H, ids, o, np.random.default_rng(seed + 1))
        calm = calm + (tone - calm) * veil
        fine = fine + (tone - fine) * veil * 0.85
    if o.ceiling < 255:
        calm, fine = below(calm, o.ceiling), below(fine, o.ceiling)
    if o.vortex:
        gx0, gy0 = (float(v) for v in o.glow.split(","))
        turn = np.arctan2(yy - gy0 * H, (xx - gx0 * W)) + np.pi / 2 + 0.35 * sway
        field = (
            np.arctan2(
                np.sin(2 * field) * (1 - o.vortex) + np.sin(2 * turn) * o.vortex,
                np.cos(2 * field) * (1 - o.vortex) + np.cos(2 * turn) * o.vortex,
            )
            / 2
        )
    if o.halo or o.swirls:
        codes, counts = np.unique(ids, return_counts=True)
        big = np.isin(ids, codes[counts > 0.03 * W * H])
        gx0, gy0 = (float(v) for v in o.glow.split(","))
        rings = [(x, y, 0.17 * H, o.halo, HALO) for x, y in lamps(passes, info, W, H)]
        rings.append((gx0 * W, gy0 * H, 0.2 * H, o.halo * 0.7, HALO))
        r4 = np.random.default_rng(seed + 5)
        ys, xs = np.nonzero(big)
        for _ in range(int(o.swirls)):
            k = r4.integers(len(xs))
            rings.append((xs[k], ys[k], r4.uniform(60, 120), 0.34, SWIRL))
        dx, dy = np.cos(2 * field), np.sin(2 * field)
        for x, y, r, strength, tones in rings:
            d = np.hypot(xx - x, yy - y)
            near = np.exp(-((d / r) ** 2)) * np.where(big, 1, 0.35)
            # Strokes run around it, winding slowly inwards.
            turn = np.arctan2(yy - y, xx - x) + np.pi / 2 + 0.22
            share = np.clip(near * 1.8, 0, 1)
            dx = dx * (1 - share) + np.cos(2 * turn) * share
            dy = dy * (1 - share) + np.sin(2 * turn) * share
            ring = np.stack([rgb(t) for t in tones])[(d / (o.dab * 1.7)).astype(int) % len(tones)]
            calm = mix(calm, ring, near * strength * 0.85)
            fine = mix(fine, ring, near * strength * 0.6)
        field = np.arctan2(dy, dx) / 2
    if o.loose:
        r2 = np.random.default_rng(seed + 2)
        dx, dy = (blur(r2.normal(0, 1, (H, W)), 4) for _ in range(2))
        dx, dy = dx / dx.std() * o.loose, dy / dy.std() * o.loose
        jj = np.clip((yy + dy).round().astype(int), 0, H - 1)
        ii = np.clip((xx + dx).round().astype(int), 0, W - 1)
        moved = parts[jj, ii]
        parts = np.where((ids == 0) | (ids[jj, ii] == 0), parts, moved)
    accents = [rgb(c) for c in o.accents.split(",")]

    if pieces is not None:  # the caller's own pieces, each with its own direction
        parts, field = pieces, lean
    big_parts = twice(parts)
    col = twice(calm).astype(np.float32)
    outside = ids == 0
    height = np.zeros((H * S, W * S), np.float32)
    streaks = [np.convolve(rng.normal(0, 1, 96), np.ones(3) / 3, "same") for _ in range(40)]
    codes, counts = np.unique(parts, return_counts=True)
    area = dict(zip(codes.tolist(), counts.tolist()))

    def dab(x, y, a, length, thick, bend, paint, code, body, allowed=None):
        x, y, L, T = x * S, y * S, length * S / 2, thick * S / 2
        r = int(L + T + 2)
        x0, y0, x1, y1 = (
            int(max(0, x - r)),
            int(max(0, y - r)),
            int(min(W * S, x + r)),
            int(min(H * S, y + r)),
        )
        if x1 - x0 < 2 or y1 - y0 < 2:
            return
        v, u = np.ogrid[y0:y1, x0:x1]
        u, v = u - x, v - y
        s, t = u * np.cos(a) + v * np.sin(a), -u * np.sin(a) + v * np.cos(a)
        t = t - bend * (s * s) / L  # a gentle arc
        w = t / T
        k = s / L
        streak = streaks[rng.integers(len(streaks))]
        i = np.clip(((w + 1.2) * 38).astype(np.int32), 0, 95)
        rough = streak[i]
        ends = 1 - np.clip((np.abs(k) - 0.82 - 0.09 * rough) / 0.16, 0, 1)
        sides = 1 - np.clip((np.abs(w) - 0.84) / 0.18, 0, 1)
        cover = ends * sides
        if code is not None:
            cover = cover * (big_parts[y0:y1, x0:x1] == code)
        if allowed is not None:
            cover = cover * allowed[y0:y1, x0:x1]
        cover = cover[..., None]
        shade = 1 + 0.07 * rough[..., None]
        here = col[y0:y1, x0:x1]
        here += (paint * shade - here) * cover * o.opacity
        # Paint piles up along both sides and where the brush lifts off.
        ridge = body * (
            0.75
            + 0.5 * np.abs(np.clip(w, -1, 1)) ** 3
            + 0.18 * rough
            + 0.35 * np.clip(k, 0, 1) ** 3
        )
        hh = height[y0:y1, x0:x1]
        hh += (ridge + 0.15 * hh - hh) * cover[..., 0]
        rim = np.clip(1 - np.abs(np.abs(w) - 0.98) / 0.2, 0, 1) * ends
        if code is not None:
            rim = rim * (big_parts[y0:y1, x0:x1] == code)
        here *= 1 - o.rim * body * (rim * (t > 0))[..., None]

    def colour(c, spread):
        if rng.random() < o.accent * spread:
            pure = accents[rng.integers(len(accents))]
            level = np.clip((c @ LUMA) / (pure @ LUMA), 0.35, 1.5)
            # Pale paint takes only a tint of it, or snow turns to confetti.
            pale = np.clip((c.min() - 70) / 110, 0, 1)
            share = o.strength * (1 - 0.68 * pale)
            c = c * (1 - share) + pure * level * share
        return np.clip(
            c * rng.normal(1, o.contrast * spread) + rng.normal(0, o.noise * spread, 3), 0, 255
        )

    made = 0
    for layer, (scale, cover) in enumerate(((1.0, o.cover), (0.55, 1.5), (0.32, 1.8))):
        thick = o.dab * scale
        length = thick * o.length
        cell_u, cell_v = length * 0.8, thick * 0.8
        cell = np.sqrt(cell_u * cell_v / cover)
        gx, gy = np.meshgrid(np.arange(0, W, cell), np.arange(0, H, cell))
        order = rng.permutation(gx.size)
        xs = np.clip(gx.ravel()[order] + rng.uniform(0, cell, gx.size), 0, W - 1)
        ys = np.clip(gy.ravel()[order] + rng.uniform(0, cell, gx.size), 0, H - 1)
        ix, iy = xs.astype(int), ys.astype(int)
        if layer:
            smooth = np.stack([blur(calm[..., c], thick) for c in range(3)], -1)
            small = blur(np.abs(fine - smooth).mean(-1), thick / 2)
        for x, y, i, j in zip(xs, ys, ix, iy):
            code = int(parts[j, i])
            if outside[j, i]:
                continue
            size = area[code]
            fits = np.sqrt(size) / 5.5  # dabs no larger than a small thing can carry
            if layer == 0 and fits < thick * 0.45:
                continue
            if layer and not (
                small[j, i] > o.detail or (fits < thick / scale * 0.45 and layer == 1)
            ):
                continue
            t = min(thick, max(fits, o.dab * o.small)) * rng.uniform(0.8, 1.25)
            base = calm[j, i] if layer == 0 else fine[j, i]
            a = field[j, i] + np.deg2rad(rng.normal(0, o.spread))
            size, bend = t * o.length * rng.uniform(0.7, 1.3), rng.normal(0, 0.14)
            paint = colour(base, 1 if layer == 0 else 0.6)
            dab(x, y, a, size, t, bend, paint, code, 0.7 * scale**0.5 + 0.2 if layer else 1.0)
            made += 1
    if o.soften:
        band = np.clip(blur(edge, o.soften) * o.soften * 1.6, 0, 1)
        small = col.reshape(H, S, W, S, 3).mean((1, 3))
        melted = np.stack([blur(small[..., c], o.soften * 0.8) for c in range(3)], -1)
        inside = np.clip(blur(~outside, 2) * 2 - 1, 0, 1)
        col += (twice(melted) - col) * twice(band * inside)[..., None] * 0.85
    if o.veil:
        amount = veil[..., 0] if o.mist else np.full((H, W), 0.4)
        room = twice(~outside).astype(np.int64)
        for _ in range(int(o.veil * 420)):
            x, y = rng.integers(0, W), rng.integers(0, H)
            if outside[y, x] or rng.random() > amount[y, x] * 1.1:
                continue
            t = o.dab * rng.uniform(0.25, 0.8)
            keep, o.opacity = o.opacity, rng.uniform(0.06, 0.24)
            paint = np.clip(
                below(tone[y, x][None], o.ceiling)[0] * rng.normal(1.02, 0.05)
                + rng.normal(0, 6, 3),
                0,
                255,
            )
            dab(
                x,
                y,
                field[y, x] + rng.normal(0, 0.2),
                t * rng.uniform(3, 7),
                t,
                rng.normal(0, 0.2),
                paint,
                None,
                0.5,
                room,
            )
            o.opacity = keep
            made += 1
    if o.contour:
        lines = Image.open(f"{passes}/edges.png").convert("RGBA").getchannel("A")
        lines = np.asarray(lines, dtype=np.float32) / 255
        lx, ly, _ = tangents_from_edges(lines > 0.4, 3)
        a = np.arctan2(ly, lx) / 2
        ys, xs = np.nonzero((lines > 0.4) & (blur(outside, 1) <= 0.6))
        pick = rng.permutation(len(xs))[: int(len(xs) * 0.16)]
        ink = rgb(o.ink)
        crowd = np.clip(blur(lines > 0.4, 14) / 0.32, 0, 1)
        allowed = blur(lines > 0.4, 2.2) > 0.12
        allowed = twice(allowed).astype(np.int64)
        tiny = fine_parts(passes)
        for q in pick:
            x, y = xs[q], ys[q]
            if tiny[y, x] > 0.5 and (7 * x + 13 * y) % 10 > 2:
                continue  # a few lines are enough
            c = crowd[y, x]
            if rng.random() < 0.55 * c * c:
                continue
            px, py = x + rng.normal(0, 0.5), y + rng.normal(0, 0.5)
            size = rng.uniform(16, 34) * (1 - 0.6 * c)
            t = o.contour * (1 - 0.5 * c) * rng.uniform(0.75, 1.25)
            paint = np.clip(ink * rng.uniform(0.7, 1.5) + rng.normal(0, 7, 3), 0, 255)
            keep, o.opacity = o.opacity, o.opacity * o.faint
            dab(px, py, a[y, x], size, t, 0, paint, None, 0.6 * o.faint, allowed)
            o.opacity = keep
            made += 1
    # Light from the upper left catches the ridges.
    gy, gx = np.gradient(blur(height, 1.0))
    slope = (gx * 0.6 + gy * 0.8) * o.relief * 3
    lit = 1 + np.clip(slope, -0.45, 0.45)
    out = col * lit[..., None] + 26 * o.relief * np.clip(slope - 0.18, 0, 0.5)[..., None] * 2
    around = twice(outside)
    out[around] = twice(np.asarray(src, dtype=np.float32))[around]
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    if o.line or o.weave:
        rng = np.random.default_rng(seed + 3)
        out = np.asarray(img, dtype=np.float32)
        if o.line:
            wobble = blur(rng.normal(0, 1, (H, W)), 12)
            wobble = np.clip(wobble / wobble.std(), -2, 2)
            out = mix(out, rgb(o.ink), outline(passes, o.line, 1.6 * wobble) * 0.94)
        if o.weave:
            out = out * (1 + o.weave * canvas(H, W, rng))[..., None]
        out[outside] = np.asarray(src, dtype=np.float32)[outside]
        img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return img, made


def fine_parts(passes):
    """1 on foliage and other things too small for an outline around each piece."""
    with open(f"{passes}/scene.json") as f:
        info = json.load(f)["ids"]
    fine = [int(k[1:], 16) for k, v in info["objects"].items() if v in info.get("fine", [])]
    mask = np.isin(codes_of(f"{passes}/ids.png"), fine).astype(np.uint8) * 255
    return np.asarray(Image.fromarray(mask).filter(ImageFilter.MaxFilter(5)), np.float32) / 255


def outline(passes, width, wobble):
    """How dark the outlines of things are, thinner where they crowd."""
    edges = Image.open(f"{passes}/edges.png").convert("RGBA").getchannel("A")
    edges = np.asarray(edges, np.float32) / 255
    edges = edges * (1 - 0.8 * fine_parts(passes))
    d = blur(edges, width * 0.34) * width * 0.62 * (1 + 0.22 * wobble) - 0.12
    return np.clip(d, 0, 1) * (1 - 0.45 * np.clip(blur(edges, 12) / 0.4, 0, 1))


def canvas(H, W, rng):
    """The threads of a rough canvas, from -2 to 2."""
    total = 0
    for axis in (0, 1):
        # Uneven threads: noise that is long one way and thin the other.
        n = rng.normal(0, 1, (H, W))
        c = np.cumsum(np.pad(n, [(0, 0), (8, 8)] if axis else [(8, 8), (0, 0)], "wrap"), axis)
        n = c[:, 16:] - c[:, :-16] if axis else c[16:] - c[:-16]
        n = (n + np.roll(n, 1, 1 - axis)) / 2
        total = total + n / n.std()
    return np.clip(total / 1.4, -2, 2).astype(np.float32)


def below(c, top):
    """Keep pale paint under a ceiling, or the sunlight of the viewer burns it out."""
    level = np.maximum(c @ LUMA, 1)
    start = top * 0.72
    soft = start + (top - start) * (1 - np.exp(-np.maximum(level - start, 0) / (top - start)))
    return (c * (np.where(level > start, soft, level) / level)[..., None]).astype(np.float32)


def mix(a, b, t):
    """From colour a to colour b, by a share for each pixel."""
    return a + (b - a) * np.asarray(t, dtype=np.float32)[..., None]


def monet(c):
    """Pale and clear: violet in the shadows, warm light on top."""
    level = np.clip(c @ LUMA / 255, 0, 1)
    c = 60 + c * 0.96
    c = mix(c, rgb("#5f5cc0"), 0.55 * (1 - level) ** 1.9)
    c = mix(c, rgb("#fff0c0"), 0.5 * np.clip(level * 1.3, 0, 1) ** 2)
    # Whole patches lean to rose, lilac, mint or gold, as if the air had colour.
    tints = (("#ff9fbe", 0.42), ("#97a4ff", 0.42), ("#94e0ba", 0.34), ("#ffe092", 0.40))
    return patches(c, tints, 46)


def patches(c, tints, radius, where=1.0, seed=11, clear=False):
    """Lean whole patches to one tint or another, each by its share.

    The patches fade out, unless they are to have clear edges.
    """
    rng = np.random.default_rng(seed)
    for tint, share in tints:
        n = blur(rng.normal(0, 1, c.shape[:2]), radius)
        n = n / n.std()
        n = np.clip((n - 0.62) / 0.1, 0, 1) if clear else np.clip(n - 0.25, 0, 1.4) / 1.4
        bright = np.clip((c @ LUMA) / (rgb(tint) @ LUMA), 0.45, 1.25)[..., None]
        if clear:  # closer to the tint's own brightness, or gold turns to olive
            bright = bright**0.5
        c = c + (rgb(tint) * bright - c) * (n * share * where)[..., None]
    return c.astype(np.float32)


def warmth(c):
    """1 for warm colours, 0 for cool ones."""
    return np.clip((c[..., 0] - c[..., 2]) / 90 + 0.5, 0, 1).astype(np.float32)


def leafy(c, graded, stops):
    """Let what is green stay green, in shades of its own."""
    green = np.clip((c[..., 1] - np.maximum(c[..., 0], c[..., 2])) / 26 - 0.35, 0, 1)
    return mix(graded, ramp(np.clip(c @ LUMA / 255 * 1.5, 0, 1), stops), green * 0.85)


def gauguin(c):
    """Strong, unnatural colour in clear shapes: vermilion, pink and gold, blue and emerald."""
    level, warm = np.clip(c @ LUMA / 255, 0, 1), warmth(c)
    c = mix(c * 1.12 + 16, rgb("#1d2a6b"), 0.55 * (1 - level) ** 2.4)
    hot = (("#ee4a30", 0.5), ("#f8bd2a", 0.72), ("#f08aa4", 0.75), ("#f8bd2a", 0.5))
    cold = (("#1f9a78", 0.66), ("#2f58c4", 0.66), ("#8a68c8", 0.62), ("#7fbf55", 0.5))
    c = patches(c, hot, 44, warm**1.5, clear=True)
    return patches(c, cold, 50, (1 - warm) ** 1.5, 12, clear=True)


def modigliani(c):
    """Terracotta and ochre against grey-green, rubbed and uneven like old plaster."""
    level = np.clip(c @ LUMA / 255 * 1.3, 0, 1)
    warm = ramp(level, ["#26120e", "#6e2c1b", "#ad5630", "#d39a62", "#efdcb4"])
    cool = ramp(level, ["#161d20", "#3a5054", "#6c837f", "#a8b09c", "#e6dfc6"])
    c = mix(mix(cool, warm, warmth(c)), c, np.full(level.shape, 0.3)).astype(np.float32)
    c = patches(c, (("#c0532e", 0.40), ("#5d7f88", 0.42), ("#e2b472", 0.44)), 70)
    return patches(c, (("#4a322c", 0.30), ("#f0dab0", 0.36), ("#8a9a84", 0.26)), 22, seed=13)


def matisse(c):
    """Pure colours side by side: vermilion, orange and gold, cobalt, turquoise and pink."""
    level, warm = np.clip(c @ LUMA / 255 * 1.12, 0, 1), warmth(c)
    hot = ramp(level, ["#5a1226", "#c4261f", "#e8502a", "#f59c2c", "#fde2a4"])
    cold = ramp(level, ["#141c50", "#1f4aa8", "#2c86c4", "#4fb6a8", "#f4d2d6"])
    return mix(cold, hot, np.clip((warm - 0.5) * 2.4 + 0.5, 0, 1)).astype(np.float32)


def starry(c):
    """Prussian and cobalt blue against chrome yellow."""
    level = np.clip(c @ LUMA / 255 * 1.1, 0, 1)
    warm = ramp(level, ["#15183c", "#5d4426", "#c58a22", "#f4c838", "#fff3b4"])
    cool = ramp(level, ["#0a1238", "#1c3c94", "#3a74c8", "#7fb2d8", "#e6eec6"])
    graded = mix(mix(cool, warm, warmth(c)), c, np.full(level.shape, 0.16))
    c = leafy(c, graded, ["#0c2430", "#1f5a48", "#4f9458", "#a8c050", "#eef0a8"])
    return patches(
        c.astype(np.float32), (("#2f6fd0", 0.42), ("#5fb0a4", 0.36), ("#f0c040", 0.3)), 34
    )


def arles(c):
    """Pale blue walls, red-brown boards and butter-yellow wood."""
    level = np.clip(c @ LUMA / 255 * 1.18, 0, 1)
    warm = ramp(level, ["#3c1d14", "#a04c2a", "#d8913a", "#f2c94c", "#fcf1bc"])
    cool = ramp(level, ["#1c3450", "#4a7cae", "#86b2d6", "#b6d4e0", "#f0f4de"])
    graded = mix(mix(cool, warm, warmth(c)), c, np.full(level.shape, 0.18))
    c = leafy(c, graded, ["#1c3024", "#3a6a3c", "#74a048", "#b8cc64", "#f0f0b0"])
    return c.astype(np.float32)


# The colours of the rings around a lamp and in a swirl, from the inside out.
HALO = ("#fff6c0", "#fbd84a", "#f5a62c", "#fbe27a", "#8cc6a4", "#f3c23a", "#4f8ed0")
SWIRL = ("#dfeccc", "#6fa8dc", "#2a5cc0", "#a4cfd8", "#1d3f9c")


def lamps(passes, info, W, H):
    """Where the lamps and fires in the room are in the picture."""
    try:
        with open(f"{passes}/lights.json") as f:
            layers = json.load(f)["layers"]
    except FileNotFoundError:
        return []
    camera = info["camera"]
    if "frame_top_left" not in camera or camera["projection"] != "ortho":
        return []
    corner, right, up = (np.array(camera[k]) for k in ("frame_top_left", "right", "up"))
    scale = W / np.linalg.norm(np.array(camera["frame_top_right"]) - corner)
    # Light that comes in by the doors has its lamps in the next room.
    found = [lamp["at"] for x in layers if x["name"] != "doors" for lamp in x.get("lamps", [])]
    return [
        ((p - corner) @ right * scale, -(p - corner) @ up * scale) for p in map(np.array, found)
    ]


LEAF = 1.15  # metres from one leaf to the next


def foliage(ids, side, info, rng):
    """Large cut-out leaves on walls and rugs: where they are, and their colours."""
    H, W = ids.shape
    camera = info["camera"]
    scale = max(W, H) / camera["ortho_scale"]
    names = {int(k[1:], 16): v for k, v in info["ids"]["objects"].items()}
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    leaf, tint = np.zeros((H, W), np.float32), np.zeros((H, W, 3), np.float32)
    tones = {
        "WallNorth": ("#16307c", "#f7f0dc", "#f4b52c"),
        "WallWest": ("#f7f0dc", "#e8452c", "#1f8a78"),
        "Rug": ("#f7d34a", "#f7f0dc", "#e8452c"),
    }
    for code, name in names.items():
        if name not in tones:
            continue
        thing = ids == code
        facing = np.bincount(side[thing], minlength=3).argmax()
        a, b = (k for k in range(3) if k != facing)
        # Metres along both edges of the surface, for every pixel.
        axes = [[camera["right"][k] * scale, -camera["up"][k] * scale] for k in (a, b)]
        back = np.linalg.inv(np.array(axes).T)
        u, v = back[0, 0] * xx + back[0, 1] * yy, back[1, 0] * xx + back[1, 1] * yy
        i, j = np.floor(u / LEAF).astype(int), np.floor(v / LEAF).astype(int)
        shift = rng.uniform(-0.07, 0.07, (2, 64, 64))
        turn, bent = rng.uniform(-0.9, 0.9, (64, 64)), rng.uniform(-0.5, 0.5, (64, 64))
        pick = rng.integers(0, len(tones[name]), (64, 64))
        i, j = i % 64, j % 64
        p, q = (u / LEAF) % 1 - 0.5 + shift[0][i, j], (v / LEAF) % 1 - 0.5 + shift[1][i, j]
        t = turn[i, j] + (np.pi / 4) * np.where((i + j) % 2, 1, -1)
        p, q = p * np.cos(t) + q * np.sin(t), -p * np.sin(t) + q * np.cos(t)
        p = p + bent[i, j] * (q * q - 0.08)
        # A stem with rounded fingers on both sides, shorter towards its ends.
        along = np.clip(q / 0.44, -1, 1)
        fingers = np.abs(np.sin((q + 0.5 - 0.55 * np.abs(p)) * np.pi * 4.0)) ** 0.55
        reach = 0.34 * np.sqrt(1 - along**2) * (0.14 + 0.86 * fingers)
        inside = (np.abs(p) < reach) & (np.abs(along) < 1) & thing & (side == facing)
        leaf[inside] = 1
        colours = np.stack([rgb(c) for c in tones[name]])
        tint[inside] = colours[pick[i, j][inside]]
    return leaf, tint


def ramp(level, stops):
    """Colours for brightnesses from 0 to 1, between the stops."""
    at = np.linspace(0, 1, len(stops))
    return np.stack([np.interp(level, at, [rgb(s)[k] for s in stops]) for k in range(3)], -1)


def turner(c):
    """Warm colours turn to umber, amber and cream, cool ones to blue-grey."""
    level = np.clip(c @ LUMA / 255 * 1.15, 0, 1)
    warm = ramp(level, ["#2a1712", "#8a4420", "#d08a38", "#f0c870", "#fdf3d2"])
    cool = ramp(level, ["#1f2630", "#4d6272", "#8fa09c", "#d2cfae", "#fbf4da"])
    w = np.clip((c[..., 0] - c[..., 2]) / 90 + 0.5, 0, 1)
    return mix(mix(cool, warm, w), c, np.full(level.shape, 0.22)).astype(np.float32)


GRADES = {
    "monet": monet,
    "turner": turner,
    "gauguin": gauguin,
    "modigliani": modigliani,
    "matisse": matisse,
    "starry": starry,
    "arles": arles,
}


def mist(W, H, ids, o, rng):
    """How much mist hides each pixel, and its colour."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    gx, gy = (float(v) for v in o.glow.split(","))
    d = np.hypot((xx - gx * W), (yy - gy * H) * 1.15) / H
    cloud = np.zeros((H, W), np.float32)
    for r, a in ((130, 1.0), (60, 0.6), (26, 0.32)):
        n = blur(rng.normal(0, 1, (H, W)), r)
        cloud += a * n / n.std()
    cloud = np.clip(0.5 + 0.28 * cloud, 0, 1)
    glow = np.exp(-((d / 0.33) ** 2))
    amount = np.clip(
        0.78 * glow + 0.42 * cloud * np.clip(d / 0.4, 0.3, 1) + 1.15 * np.clip(d - 0.5, 0, 0.55),
        0,
        0.9,
    )
    # Things stand out of the mist more than bare walls and floor do.
    codes, counts = np.unique(ids, return_counts=True)
    big = np.isin(ids, codes[counts > 0.03 * W * H])
    amount = amount * np.where(big, 1, 0.3)
    # From white heat at the glow through gold to smoke, some of it blue.
    heat = np.clip(1.1 * glow + 0.34 * (cloud - 0.5) + 0.2 - 0.25 * np.clip(d - 0.45, 0, 0.6), 0, 1)
    tone = ramp(heat, ["#2c2226", "#7a4327", "#d58f38", "#f8d480", "#fffbe6"])
    other = blur(rng.normal(0, 1, (H, W)), 90)
    cold = np.clip(0.35 + 0.5 * other / other.std(), 0, 1) * np.clip(1 - heat * 1.5, 0, 1)
    tone = mix(tone, rgb("#4e6478"), cold)
    return (blur(amount, 1.5) * o.mist)[..., None], tone.astype(np.float32)


def tangents_from_edges(edge, r):
    """Direction along nearby edges as a doubled angle, and how close they are."""
    e = blur(edge.astype(np.float32), max(1.0, r / 4))
    gy, gx = np.gradient(e)
    jxx, jyy, jxy = blur(gx * gx, r / 2), blur(gy * gy, r / 2), blur(gx * gy, r / 2)
    a = np.arctan2(2 * jxy, jxx - jyy) + np.pi  # doubled angle, turned from across to along
    near = blur(edge.astype(np.float32), r / 1.5)
    return np.cos(a), np.sin(a), np.clip(near * r * 0.9, 0, 1)


def settings(look="flowing", **changes):
    """All settings of a look, with changes on top."""
    o = {name: value for name, (value, _) in {**SETTINGS, **TEXTS}.items()}
    return argparse.Namespace(**{**o, **LOOKS[look], **changes})


def main():
    parser = argparse.ArgumentParser(description="Repaint a painting of a room in dabs of paint.")
    parser.add_argument("passes", help="the room's folder, written by rooms.py")
    parser.add_argument("painting", help="a finished, evenly lit painting of it")
    parser.add_argument("out", help="the new painting")
    parser.add_argument("--look", choices=LOOKS, default="flowing")
    parser.add_argument("--overwrite", action="store_true", help="replace a finished painting")
    for name, (value, text) in SETTINGS.items():
        parser.add_argument(f"--{name}", type=float, help=f"{text} ({value} in flowing)")
    for name, (_, text) in TEXTS.items():
        choices = ("none", *GRADES) if name == "grade" else None
        parser.add_argument(f"--{name}", choices=choices, help=text)
    args = vars(parser.parse_args())
    passes, painting, out, look = (args.pop(k) for k in ("passes", "painting", "out", "look"))
    can_save(out, painting, args.pop("overwrite"))
    o = settings(look, **{k: v for k, v in args.items() if v is not None})
    o.glow = o.glow or GLOW.get(os.path.basename(os.path.normpath(passes)), "0.5,0.3")
    if len(o.glow.split(",")) != 2:
        parser.error("--glow takes two numbers, such as 0.5,0.3")
    for name in ("dab", "length", "cover"):
        if getattr(o, name) <= 0:
            parser.error(f"--{name} must be more than 0")
    start = time.time()
    picture, made = repaint(passes, painting, o)
    save(picture, out)
    print(f"{out}: {made} dabs in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
