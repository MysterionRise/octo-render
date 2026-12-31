"""Export the reference passes for a painted room from a Blender blockout.

The painted-room test: render a blockout room from one locked camera, paint
over the colour pass, and check that the painting still lines up with the
geometry. A renderer can then composite 3D characters into the painting with
the depth pass, relight them to match it, and drop their shadows onto it.

Run it with Blender (tested with 5.3.1; written for 4.2 or newer):

    blender --background room.blend --python tools/painted-room/export_passes.py -- --out room-passes
    blender --background --python tools/painted-room/export_passes.py -- --demo-room --out room-passes

or with the `bpy` module from PyPI (Python 3.11):

    python tools/painted-room/export_passes.py --demo-room --out room-passes

Check a finished painting against the passes (no rendering):

    python tools/painted-room/export_passes.py --out room-passes --overlay painting.png

Outputs, all at the render resolution with row 0 at the top:

    colour.png      Cycles render: the base the painter paints over (RGBA, sRGB)
    depth.png       16-bit grey view depth; see scene.json for the encoding
    normals.png     world-space surface normals, (n * 0.5 + 0.5) * 255
    shadow.png      sun visibility: 255 lit, 0 in shadow or facing away
    ids.png         one flat colour per object; scene.json maps colours to names
    materials.png   the same for materials
    edges.png       guide lines (object outlines and creases), black on transparent
    outlines.png    object outlines only, the mask the overlay check scores against
    blockout.obj    the blockout geometry, Y up (obj = blender x, z, -y)
    scene.json      camera, sun, encodings, and the outline-match baseline

Depth, normals, shadow and ids come from one ray per pixel centre, cast
through the same camera frame Cycles renders, so they are exact and not
anti-aliased. Formats are described in tools/painted-room/README.md.
"""

import argparse
import colorsys
import json
import math
import os
import struct
import sys
import time
import traceback
import zlib

import bpy
import numpy as np
from mathutils import Vector

FORMAT = "octo-render painted-room passes v1"
CAMERA_NAME = "PaintCam"
SUN_NAME = "PaintSun"


# --- Arguments ---------------------------------------------------------------


def script_args():
    """Arguments after `--` under Blender; all arguments under plain Python."""
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    if os.path.basename(sys.argv[0]).endswith(".py"):
        return sys.argv[1:]
    return []


def run(main):
    """Run a script's `main`. Blender ends with exit code 0 after an error in a
    script, so say it here."""
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="export_passes.py",
        description="Export painted-room reference passes from a Blender blockout.",
    )
    parser.add_argument("--out", default="painted-room-out", help="output folder")
    parser.add_argument(
        "--demo-room",
        action="store_true",
        help="replace the scene with the sample blockout room, camera and sun",
    )
    parser.add_argument("--camera", help="camera object [default: scene camera]")
    parser.add_argument("--sun", help="sun lamp for the shadow pass [default: first sun]")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument(
        "--projection",
        choices=["ortho", "persp"],
        help="override the camera projection (the demo room defaults to ortho)",
    )
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples for colour.png")
    parser.add_argument(
        "--skip-colour", action="store_true", help="skip the Cycles render (data passes only)"
    )
    parser.add_argument(
        "--overlay",
        metavar="PAINTING",
        help="compare a finished painting with the passes in --out; writes overlay.png",
    )
    parser.add_argument(
        "--even",
        action="store_true",
        help="with --overlay: the painting should be evenly lit, without the sun's shadows",
    )
    args = parser.parse_args(argv)
    if args.even and not args.overlay:
        parser.error("--even only works with --overlay")
    return args


# --- PNG ----------------------------------------------------------------------


def write_png(path, pixels):
    """Write a uint8 or uint16 array (H, W) or (H, W, C), row 0 at the top.

    Written by hand so data passes are stored exactly: Blender's image saving
    applies colour management, which would bend depth and normals.
    """
    arr = np.ascontiguousarray(pixels)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    height, width, channels = arr.shape
    colour_type = {1: 0, 2: 4, 3: 2, 4: 6}[channels]
    if arr.dtype == np.uint16:
        bit_depth, data = 16, arr.astype(">u2")
    elif arr.dtype == np.uint8:
        bit_depth, data = 8, arr
    else:
        raise TypeError(f"write_png needs uint8 or uint16, got {arr.dtype}")
    rows = np.ascontiguousarray(data).reshape(height, -1).view(np.uint8)
    raw = np.zeros((height, rows.shape[1] + 1), dtype=np.uint8)  # filter byte 0
    raw[:, 1:] = rows

    def chunk(tag, body):
        return (
            struct.pack(">I", len(body))
            + tag
            + body
            + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, bit_depth, colour_type, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", header))
        f.write(chunk(b"IDAT", zlib.compress(raw.tobytes(), 6)))
        f.write(chunk(b"IEND", b""))


def read_image_rgb(path):
    """Load an image with Blender as float RGB in 0..1, row 0 at the top.

    Pixels are read as stored (no colour conversion); transparent pixels are
    composited over black.
    """
    image = bpy.data.images.load(os.path.abspath(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        width, height = image.size
        flat = np.empty(width * height * 4, dtype=np.float32)
        image.pixels.foreach_get(flat)
    finally:
        bpy.data.images.remove(image)
    rgba = flat.reshape(height, width, 4)[::-1]
    return rgba[:, :, :3] * rgba[:, :, 3:4]


# --- Demo room ----------------------------------------------------------------


def clear_scene(scene):
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def material(name, rgb):
    mat = bpy.data.materials.new(name)
    if bpy.app.version < (5, 0, 0):
        mat.use_nodes = True  # always on, and deprecated, from Blender 5
    mat.diffuse_color = (*rgb, 1.0)
    tree = getattr(mat, "node_tree", None)
    if tree is not None:
        for node in tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                node.inputs["Base Color"].default_value = (*rgb, 1.0)
                node.inputs["Roughness"].default_value = 0.85
    return mat


def add_mesh(scene, name, vertices, faces, mat):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def add_box(scene, name, centre, size, mat, rotation_z=0.0):
    """Axis-aligned box (optionally turned about Z), outward counter-clockwise faces."""
    cx, cy, cz = centre
    hx, hy, hz = (s / 2 for s in size)
    c, s = math.cos(rotation_z), math.sin(rotation_z)
    vertices = []
    for z in (-hz, hz):
        for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            vertices.append((cx + x * c - y * s, cy + x * s + y * c, cz + z))
    faces = [
        (0, 3, 2, 1),  # bottom
        (4, 5, 6, 7),  # top
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    return add_mesh(scene, name, vertices, faces, mat)


def add_cylinder(scene, name, centre, radius, height, mat, segments=32):
    cx, cy, z0 = centre
    vertices = []
    for z in (z0, z0 + height):
        for i in range(segments):
            a = 2 * math.pi * i / segments
            vertices.append((cx + radius * math.cos(a), cy + radius * math.sin(a), z))
    faces = [tuple(reversed(range(segments))), tuple(range(segments, 2 * segments))]
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, segments + j, segments + i))
    return add_mesh(scene, name, vertices, faces, mat)


def add_wall(scene, name, along, across, height, openings, mat, axis="x"):
    """A wall with rectangular holes cut through it, as one closed mesh.

    The wall runs along X (or Y, with axis="y") over the range `along`, and is
    as thick as the range `across`. Each opening is (from, to, bottom, top).

    Boxes butted together would look the same, but each one would get its own
    outline: guide lines, and pixels the overlay check scores, where the wall
    has no visible edge. Quads on a shared grid keep the mesh closed and safe
    for OBJ loaders that split polygons into fans.
    """
    us = sorted({*along, *(u for o in openings for u in o[:2])})
    zs = sorted({0.0, height, *(z for o in openings for z in o[2:])})
    vertices = [(u, t, z) for t in across for z in zs for u in us]

    def v(i, j, back):
        return back * len(us) * len(zs) + j * len(us) + i

    def is_open(i, j):
        u, z = (us[i] + us[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
        return any(o[0] < u < o[1] and o[2] < z < o[3] for o in openings)

    cells = {(i, j) for i in range(len(us) - 1) for j in range(len(zs) - 1) if not is_open(i, j)}
    faces = []
    for i, j in sorted(cells):
        corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
        faces.append(tuple(v(*c, 0) for c in corners))
        faces.append(tuple(v(*c, 1) for c in reversed(corners)))
        # Close every side of the cell that has no neighbour.
        for k, neighbour in enumerate(((i, j - 1), (i + 1, j), (i, j + 1), (i - 1, j))):
            if neighbour not in cells:
                a, b = corners[k], corners[(k + 1) % 4]
                faces.append((v(*b, 0), v(*a, 0), v(*a, 1), v(*b, 1)))
    if axis == "y":
        # Swapping X and Y mirrors the wall, which turns its faces inside out.
        vertices = [(t, u, z) for u, t, z in vertices]
        faces = [tuple(reversed(f)) for f in faces]
    return add_mesh(scene, name, vertices, faces, mat)


def look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def build_demo_room(scene):
    """An 8 x 8 m corner room: two walls with a doorway, a pillar, a table,
    crates and a bench, a high orthographic camera and a low evening sun."""
    clear_scene(scene)
    floor = material("Floor", (0.32, 0.27, 0.22))
    wall = material("Wall", (0.55, 0.52, 0.45))
    wood = material("Wood", (0.36, 0.22, 0.12))
    stone = material("Stone", (0.45, 0.45, 0.47))

    add_box(scene, "Floor", (0, 0, -0.05), (8, 8, 0.1), floor)
    # North wall (y = 4) with a 1.2 m doorway, 2.2 m high, between x = 0.5 and 1.7.
    add_wall(scene, "WallNorth", (-4, 4), (4.0, 4.2), 3, [(0.5, 1.7, 0, 2.2)], wall)
    # West wall (x = -4).
    add_box(scene, "WallWest", (-4.1, 0.1, 1.5), (0.2, 8.2, 3), wall)
    # A pillar in the middle: the first 3D-character test hides behind it.
    add_cylinder(scene, "Pillar", (0.4, 0.6, 0), 0.3, 3, stone)
    # Table with four legs.
    add_box(scene, "TableTop", (-1.9, 2.0, 0.75), (1.6, 0.9, 0.06), wood)
    for i, (dx, dy) in enumerate(((-0.72, -0.38), (0.72, -0.38), (0.72, 0.38), (-0.72, 0.38))):
        add_box(scene, f"TableLeg{i}", (-1.9 + dx, 2.0 + dy, 0.36), (0.06, 0.06, 0.72), wood)
    # Crates, one stacked and turned.
    add_box(scene, "Crate0", (2.4, 2.6, 0.3), (0.6, 0.6, 0.6), wood)
    add_box(scene, "Crate1", (3.1, 2.0, 0.3), (0.6, 0.6, 0.6), wood)
    add_box(scene, "Crate2", (2.45, 2.55, 0.9), (0.6, 0.6, 0.6), wood, rotation_z=0.26)
    add_box(scene, "Bench", (-3.6, -1.0, 0.225), (0.4, 1.4, 0.45), wood)

    cam_data = bpy.data.cameras.new(CAMERA_NAME)
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = 14.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 100.0
    cam = bpy.data.objects.new(CAMERA_NAME, cam_data)
    scene.collection.objects.link(cam)
    cam.location = (11.0, -11.0, 12.0)
    look_at(cam, (-0.5, 1.0, 2.1))
    scene.camera = cam

    sun_data = bpy.data.lights.new(SUN_NAME, type="SUN")
    sun_data.energy = 4.0
    sun_data.angle = math.radians(1.0)
    sun = bpy.data.objects.new(SUN_NAME, sun_data)
    scene.collection.objects.link(sun)
    # Light from the front right, low: long shadows across the floor.
    sun.rotation_euler = Vector((0.75, -0.45, 0.48)).to_track_quat("Z", "Y").to_euler()


# --- Camera rays --------------------------------------------------------------


def find_camera(scene, name):
    cam = bpy.data.objects.get(name) if name else scene.camera
    if cam is None or cam.type != "CAMERA":
        sys.exit(f"error: no camera {'named ' + repr(name) if name else 'set on the scene'}")
    return cam


def find_sun(scene, name):
    if name:
        sun = bpy.data.objects.get(name)
        if sun is None or sun.type != "LIGHT" or sun.data.type != "SUN":
            sys.exit(f"error: no sun lamp named {name!r}")
        return sun
    suns = sorted(
        (o for o in scene.objects if o.type == "LIGHT" and o.data.type == "SUN"),
        key=lambda o: o.name,
    )
    if not suns:
        sys.exit("error: the scene has no sun lamp; add one or pass --sun")
    return suns[0]


def camera_axes(cam):
    m = cam.matrix_world
    right = (m.to_3x3() @ Vector((1, 0, 0))).normalized()
    up = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
    forward = (m.to_3x3() @ Vector((0, 0, -1))).normalized()
    return right, up, forward


def frame_corners(scene, cam):
    """World-space top-left, top-right and bottom-left corners of the frame.

    For a perspective camera these lie on a plane in front of the eye; for an
    orthographic camera on the camera plane itself.
    """
    tr, br, bl, tl = cam.data.view_frame(scene=scene)
    if cam.data.type == "ORTHO":
        tr, bl, tl = (Vector((v.x, v.y, 0.0)) for v in (tr, bl, tl))
    m = cam.matrix_world
    return m @ tl, m @ tr, m @ bl


def warn_viewport_render_differences(scene):
    """The rays see the viewport evaluation; Cycles renders the render one."""
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        if obj.hide_render != obj.hide_viewport:
            print(f"warning: {obj.name} is hidden in only one of viewport and render")
        for mod in obj.modifiers:
            if mod.show_viewport != mod.show_render:
                print(f"warning: {obj.name}: modifier {mod.name} differs in viewport and render")
            levels = (getattr(mod, "levels", None), getattr(mod, "render_levels", None))
            if None not in levels and levels[0] != levels[1]:
                print(
                    f"warning: {obj.name}: modifier {mod.name} has different viewport and render levels"
                )


def cast_passes(scene, cam, sun, width, height):
    """One ray per pixel centre through the camera frame Cycles renders."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ortho = cam.data.type == "ORTHO"
    eye = cam.matrix_world.translation.copy()
    _, _, forward = camera_axes(cam)
    tl, tr, bl = frame_corners(scene, cam)
    step_x = (tr - tl) / width
    step_y = (bl - tl) / height
    near, far = cam.data.clip_start, cam.data.clip_end
    to_light = (sun.matrix_world.to_3x3() @ Vector((0, 0, 1))).normalized()
    # Offset for shadow rays, relative to the scene's size.
    bias = 1e-4 * max(1.0, (tr - bl).length)

    depth = np.full((height, width), np.inf, dtype=np.float32)
    normal = np.zeros((height, width, 3), dtype=np.float32)
    lit = np.zeros((height, width), dtype=np.uint8)
    object_index = np.full((height, width), -1, dtype=np.int32)
    material_index = np.full((height, width), -1, dtype=np.int32)
    names, materials, faces = {}, {}, {}

    ray_cast = scene.ray_cast
    for y in range(height):
        row_start = tl + step_y * (y + 0.5) + step_x * 0.5
        for x in range(width):
            point = row_start + step_x * x
            if ortho:
                direction = forward
                origin = point + forward * near
                reach = far - near
            else:
                direction = (point - eye).normalized()
                cos_angle = direction.dot(forward)
                origin = eye + direction * (near / cos_angle)
                reach = (far - near) / cos_angle
            hit, location, n, face, obj, _ = ray_cast(depsgraph, origin, direction, distance=reach)
            if not hit:
                continue
            if n.dot(direction) > 0:
                n = -n
            depth[y, x] = (location - eye).dot(forward)
            normal[y, x] = n
            idx = names.setdefault(obj.name, len(names))
            object_index[y, x] = idx
            if obj.name not in faces:
                faces[obj.name] = face_materials(obj.evaluated_get(depsgraph), materials)
            known = faces[obj.name]
            # What geometry nodes make has more faces than the object itself.
            material_index[y, x] = known[face] if face < len(known) else known[0]
            if n.dot(to_light) > 0:
                start = location + n * bias
                while True:
                    blocked, there, _, _, by, _ = ray_cast(depsgraph, start, to_light)
                    if not blocked or not by.get("glass"):
                        break
                    start = there + to_light * bias
                lit[y, x] = 0 if blocked else 255
    return depth, normal, lit, object_index, list(names), material_index, list(materials), to_light


def face_materials(obj, known):
    """The number of the material of every face, by `known`, which it adds to."""
    slots = [slot.material.name if slot.material else "" for slot in obj.material_slots] or [""]
    numbers = [known.setdefault(name, len(known)) for name in slots]
    # Curves and texts have no polygons, nor has a mesh saved in Edit Mode.
    polygons = getattr(obj.data, "polygons", ())
    return [numbers[min(p.material_index, len(numbers) - 1)] for p in polygons] or numbers[:1]


# --- Derived images -------------------------------------------------------------


def id_colours(names):
    """A stable, distinct colour per object name (sorted, golden-ratio hues)."""
    colours, used = {}, set()
    for i, name in enumerate(sorted(names)):
        hue = (i * 0.618033988749895) % 1.0
        while True:
            r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.95)
            colour = (round(r * 255), round(g * 255), round(b * 255))
            if colour not in used:
                break
            hue = (hue + 0.0011) % 1.0  # many objects: keep every colour unique
        used.add(colour)
        colours[name] = colour
    return colours


def write_materials(path, material_index, materials):
    """Save which material is where. Returns the names by their colours."""
    colours = id_colours(materials)
    palette = np.array([colours[n] for n in materials] + [(0, 0, 0)], dtype=np.uint8)
    write_png(path, palette[material_index])
    return {"#%02x%02x%02x" % colours[n]: n for n in sorted(materials)}


def outline_mask(depth, object_index):
    """Pixels on an object outline: an object boundary, or a depth jump of
    more than 2% within one object (a part in front of another part)."""
    mask = np.zeros(depth.shape, dtype=bool)
    hit = np.isfinite(depth)
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = [slice(None), slice(None)]
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        boundary = object_index[a] != object_index[b]
        both = hit[a] & hit[b]
        with np.errstate(invalid="ignore"):
            jump = both & (np.abs(depth[a] - depth[b]) > 0.02 * np.minimum(depth[a], depth[b]))
        edge = boundary | jump
        # Mark the nearer pixel of each pair: the outline belongs to the occluder.
        nearer_a = np.where(hit[a], depth[a], np.inf) <= np.where(hit[b], depth[b], np.inf)
        mask[a] |= edge & nearer_a
        mask[b] |= edge & ~nearer_a
    return mask


def crease_mask(normal, object_index, degrees=25.0):
    mask = np.zeros(object_index.shape, dtype=bool)
    limit = math.cos(math.radians(degrees))
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = [slice(None), slice(None)]
        a[axis], b[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        same = (object_index[a] == object_index[b]) & (object_index[a] >= 0)
        crease = same & (np.sum(normal[a] * normal[b], axis=-1) < limit)
        mask[a] |= crease
    return mask


def gradient_magnitude(rgb):
    lum = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    grad = np.zeros(lum.shape, dtype=np.float32)
    dx = np.abs(lum[:, 1:] - lum[:, :-1])
    dy = np.abs(lum[1:, :] - lum[:-1, :])
    grad[:, 1:] = np.maximum(grad[:, 1:], dx)
    grad[:, :-1] = np.maximum(grad[:, :-1], dx)
    grad[1:, :] = np.maximum(grad[1:, :], dy)
    grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    return grad


def dilate(mask, radius):
    out = mask.copy()
    for _ in range(radius):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def strong_edges(rgb, radius=2):
    """Pixels within `radius` of one of the image's strongest 15% gradients.

    A threshold relative to the image keeps soft, painterly edges: blurring
    lowers every gradient, but an edge stays among the strongest where it is.
    """
    grad = gradient_magnitude(rgb)
    threshold = max(float(np.percentile(grad, 85)), 0.005)
    return dilate(grad > threshold, radius)


def outline_match(rgb, outlines):
    """Share of outline pixels with a visible edge in `rgb` within 2 px, and
    the same share against outlines moved 4 to 6 px: the score a painting gets
    by chance, from edges that happen to lie near the outlines."""
    if outlines.sum() == 0:
        return 1.0, 0.0
    strong = strong_edges(rgb)
    score = float((strong & outlines).sum() / outlines.sum())
    shifts = ((6, 4), (-6, -4), (4, -6), (-4, 6))
    chance = np.mean(
        [
            (strong & np.roll(outlines, shift, axis=(1, 0))).sum() / outlines.sum()
            for shift in shifts
        ]
    )
    return score, float(chance)


def shadow_match(rgb, normals, shadow, ids):
    """Brightness of the painting inside the sun's shadows on the floor, over
    the lit floor right next to them: 1.0 means no shadow is painted there.

    The floor is the object with the most upward-facing pixels. Returns None
    when it has too little cast shadow to judge.
    """
    up = normals[:, :, 2] > 0.95  # 8-bit normals: 1.0 is straight up
    codes = (np.round(ids * 255).astype(np.int64) * (65536, 256, 1)).sum(-1)
    found, counts = np.unique(codes[up & (codes > 0)], return_counts=True)
    if len(found) == 0:
        return None
    floor = up & (codes == found[counts.argmax()])
    shaded = floor & (shadow < 0.5)
    core = shaded & ~dilate(~shaded, 4)  # leave out soft edges
    beside = floor & ~shaded & ~dilate(shaded, 4) & dilate(shaded, 40)
    if core.sum() < 200 or beside.sum() < 200:
        return None
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    return float(np.median(luminance[core]) / max(np.median(luminance[beside]), 1e-3))


# --- Export ---------------------------------------------------------------------


def render_colour(scene, cam, path, samples):
    scene.camera = cam
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)


def export_obj(path):
    """All geometry but the glass, which lets light through: an object with a
    custom property called `glass`."""
    # Every type of object: curves and collection instances are geometry too.
    for obj in bpy.context.view_layer.objects:
        obj.select_set(not obj.get("glass"))
    try:
        bpy.ops.wm.obj_export(
            filepath=os.path.abspath(path),
            export_selected_objects=True,
            export_materials=False,
            export_uv=False,
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
        return True
    except (AttributeError, RuntimeError, TypeError) as err:
        print(f"warning: blockout.obj not written: {err}")
        return False


def matrix_rows(m):
    return [[round(v, 6) for v in row] for row in m]


def export(args):
    scene = bpy.context.scene
    if args.demo_room:
        build_demo_room(scene)
    cam = find_camera(scene, args.camera)
    sun = find_sun(scene, args.sun)
    if args.projection:
        cam.data.type = "ORTHO" if args.projection == "ortho" else "PERSP"
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    os.makedirs(args.out, exist_ok=True)
    out = lambda name: os.path.join(args.out, name)  # noqa: E731

    warn_viewport_render_differences(scene)
    started = time.time()
    passes = cast_passes(scene, cam, sun, args.width, args.height)
    depth, normal, lit, object_index, names, material_index, materials, to_light = passes
    print(f"cast {args.width}x{args.height} rays in {time.time() - started:.1f} s")
    hit = np.isfinite(depth)
    if not hit.any():
        sys.exit("error: the camera sees no geometry")

    # Written again last, so that an export that stops half-way cannot be used.
    if os.path.exists(out("scene.json")):
        os.remove(out("scene.json"))

    near, far = float(depth[hit].min()), float(depth[hit].max())
    span = max(far - near, 1e-6)
    depth16 = np.zeros(depth.shape, dtype=np.uint16)
    depth16[hit] = 1 + np.round((depth[hit] - near) / span * 65534).astype(np.uint16)
    write_png(out("depth.png"), depth16)

    normals8 = np.full(normal.shape, 128, dtype=np.uint8)
    normals8[hit] = np.clip(np.round((normal[hit] * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)
    write_png(out("normals.png"), normals8)
    write_png(out("shadow.png"), lit)

    colours = id_colours(names)
    palette = np.array([colours[n] for n in names] + [(0, 0, 0)], dtype=np.uint8)
    write_png(out("ids.png"), palette[object_index])  # index -1 picks the last entry
    material_colours = write_materials(out("materials.png"), material_index, materials)

    outlines = outline_mask(depth, object_index)
    lines = outlines | crease_mask(normal, object_index)
    edges = np.zeros(depth.shape + (4,), dtype=np.uint8)
    edges[lines, 3] = 255
    write_png(out("edges.png"), edges)
    write_png(out("outlines.png"), (outlines * 255).astype(np.uint8))

    baseline = None
    if not args.skip_colour:
        started = time.time()
        render_colour(scene, cam, out("colour.png"), args.samples)
        print(f"rendered colour.png in {time.time() - started:.1f} s")
        baseline, _ = outline_match(read_image_rgb(out("colour.png")), outlines)
    obj_written = export_obj(out("blockout.obj"))

    right, up, forward = camera_axes(cam)
    tl, tr, bl = frame_corners(scene, cam)
    data = cam.data
    fov_x = fov_y = None
    if data.type != "ORTHO":
        # The frame centre is the midpoint of its diagonal.
        distance = ((tr + bl) / 2 - cam.matrix_world.translation).dot(forward)
        fov_x = round(math.degrees(2 * math.atan((tr - tl).length / 2 / distance)), 6)
        fov_y = round(math.degrees(2 * math.atan((bl - tl).length / 2 / distance)), 6)
    info = {
        "format": FORMAT,
        "blender_version": bpy.app.version_string,
        "resolution": [args.width, args.height],
        "pixel_rows": "row 0 is the top of the image",
        "axes": "Blender world: right-handed, Z up, metres. blockout.obj is Y up: obj = (x, z, -y).",
        "camera": {
            "name": cam.name,
            "projection": "ortho" if data.type == "ORTHO" else "persp",
            "ortho_scale": round(data.ortho_scale, 6),
            "lens_mm": round(data.lens, 6),
            "sensor_width_mm": round(data.sensor_width, 6),
            "sensor_fit": data.sensor_fit,
            "fov_x_deg": fov_x,
            "fov_y_deg": fov_y,
            "clip_start": round(data.clip_start, 6),
            "clip_end": round(data.clip_end, 6),
            "matrix_world": matrix_rows(cam.matrix_world),
            "location": [round(v, 6) for v in cam.matrix_world.translation],
            "right": [round(v, 6) for v in right],
            "up": [round(v, 6) for v in up],
            "forward": [round(v, 6) for v in forward],
            "frame_top_left": [round(v, 6) for v in tl],
            "frame_top_right": [round(v, 6) for v in tr],
            "frame_bottom_left": [round(v, 6) for v in bl],
            "frame_note": "Pixel (x, y) is sampled at frame_top_left + (x + 0.5) / width * "
            "(top_right - top_left) + (y + 0.5) / height * (bottom_left - top_left). "
            "Orthographic rays run along forward from that point; perspective rays run "
            "from location through it.",
        },
        "sun": {"name": sun.name, "direction_to_light": [round(v, 6) for v in to_light]},
        "depth": {
            "file": "depth.png",
            "encoding": "16-bit grey. 0 = no geometry. v in 1..65535 is view depth "
            "near + (v - 1) / 65534 * (far - near), in metres along forward from the camera.",
            "near": round(near, 6),
            "far": round(far, 6),
        },
        "normals": {
            "file": "normals.png",
            "encoding": "8-bit RGB world-space face normal n, stored as (n * 0.5 + 0.5) * 255, "
            "turned toward the camera. (128, 128, 128) = no geometry.",
        },
        "shadow": {
            "file": "shadow.png",
            "encoding": "8-bit grey. 255 = the sun reaches the point; 0 = shadowed, facing "
            "away from the sun, or no geometry.",
        },
        "ids": {
            "file": "ids.png",
            "encoding": "8-bit RGB flat colour per object; (0, 0, 0) = no geometry.",
            "objects": {"#%02x%02x%02x" % colours[n]: n for n in sorted(names)},
            # Foliage and the like, which the painting scripts give no outlines.
            "fine": [n for n in sorted(names) if bpy.data.objects[n].get("fine")],
        },
        "materials": {
            "file": "materials.png",
            "encoding": "8-bit RGB flat colour per material; (0, 0, 0) = no geometry.",
            "materials": material_colours,
        },
        "edges": {
            "file": "edges.png",
            "encoding": "RGBA guide lines: object outlines, depth jumps over 2%, and creases "
            "over 25 degrees, black and opaque on a transparent background.",
        },
        "outlines": {
            "file": "outlines.png",
            "encoding": "8-bit grey mask of object outlines only (255), used by the overlay check.",
        },
        "colour": {"file": "colour.png", "view_transform": scene.view_settings.view_transform}
        if not args.skip_colour
        else None,
        "blockout": "blockout.obj" if obj_written else None,
        "outline_match_baseline": None if baseline is None else round(baseline, 4),
    }
    with open(out("scene.json"), "w") as f:
        json.dump(info, f, indent=2)
        f.write("\n")
    print(f"wrote passes to {os.path.abspath(args.out)}")
    if baseline is not None:
        print(f"colour.png outline match: {baseline:.1%}")


def overlay(args):
    """Draw the outlines over a painting and score how well they line up."""
    with open(os.path.join(args.out, "scene.json")) as f:
        info = json.load(f)
    width, height = info["resolution"]
    painting = read_image_rgb(args.overlay)
    if painting.shape[:2] != (height, width):
        sys.exit(
            f"error: the painting is {painting.shape[1]}x{painting.shape[0]}, "
            f"the passes are {width}x{height}; paint on the full canvas without resizing"
        )
    outlines = read_image_rgb(os.path.join(args.out, "outlines.png"))[:, :, 0] > 0.5
    score, chance = outline_match(painting, outlines)
    image = np.clip(np.round(painting * 255), 0, 255).astype(np.uint8)
    image[outlines] = (255, 0, 255)
    path = os.path.join(args.out, "overlay.png")
    write_png(path, image)
    normals, shadow, ids = (
        read_image_rgb(os.path.join(args.out, f"{name}.png"))
        for name in ("normals", "shadow", "ids")
    )
    shade = shadow_match(painting, normals, shadow[:, :, 0], ids)
    baseline = info.get("outline_match_baseline")
    print(f"wrote {os.path.abspath(path)}")
    print(f"painting outline match: {score:.1%} (chance level {chance:.1%})")
    if baseline is not None:
        print(f"colour.png outline match: {baseline:.1%}")
    if shade is None:
        print("floor shadows: too little cast shadow in this room to check")
    else:
        print(f"floor shadows: {shade:.2f} of the brightness of the lit floor beside them")
    if score < 0.90:
        print("verdict: outlines have drifted; magenta lines in overlay.png show where")
        return False
    if score - chance < 0.15:
        print("verdict: edges too soft or too busy to confirm alignment; check overlay.png by eye")
        return False
    if args.even:
        if shade is not None and shade < 0.85:
            print("verdict: outlines line up, but the sun's shadows are painted in")
            return False
    elif shade is not None and shade > 0.80:
        print("verdict: outlines line up, but floor shadows are missing or fall elsewhere")
        return False
    print("verdict: lines up")
    return True


def main():
    args = parse_args(script_args())
    if args.overlay:
        if not overlay(args):
            sys.exit(1)
    else:
        export(args)


if __name__ == "__main__":
    run(main)
