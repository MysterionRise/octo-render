"""Three connected rooms, each with its own light and weather.

    lounge       a clear evening: low sun through the window, a lamp, a stove
    printshop    a rainy night: a lamp over the press, a leak in the roof
    glasshouse   a snowy morning: cold light through glazed walls

The lounge's right-hand door leads to the print shop and its left-hand door to
the glasshouse. Both rooms are entered over a strip of floor at their open
front, so all three fit together as one building seen from one direction.

    blender --background --python tools/painted-room/rooms.py -- --room lounge --out rooms/lounge

The other options are those of export_passes.py, which writes the passes, except
--demo-room. The script also writes the room's light in layers; see
export_light. With --overlay it checks a painting of the room instead.
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import tessellate_polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_passes as kit  # noqa: E402

HEIGHT = 2.9
WALL = 0.2
# All rooms share one camera angle, and those indoors one scale, so a figure is
# the same size in each of them.
FORWARD = Vector((-0.594444, 0.62029, -0.511739)).normalized()
ORTHO_SCALE = 14.0
# How far below the floor the ground outside the windows lies.
GROUND = -0.2

COLOURS = {
    "teal plaster": (0.13, 0.34, 0.32),
    "rust boards": (0.46, 0.17, 0.08),
    "boards": (0.36, 0.22, 0.13),
    "concrete": (0.30, 0.31, 0.33),
    "blue concrete": (0.19, 0.22, 0.33),
    "flagstones": (0.40, 0.37, 0.52),
    "brick": (0.42, 0.20, 0.14),
    "wood": (0.33, 0.18, 0.09),
    "pale wood": (0.55, 0.40, 0.24),
    "dark wood": (0.14, 0.08, 0.05),
    "iron": (0.09, 0.09, 0.10),
    "steel": (0.38, 0.40, 0.43),
    "brass": (0.60, 0.40, 0.12),
    "stone": (0.42, 0.42, 0.45),
    "red cloth": (0.42, 0.08, 0.07),
    "green cloth": (0.10, 0.24, 0.18),
    "blue cloth": (0.10, 0.16, 0.32),
    "violet cloth": (0.17, 0.09, 0.30),
    "ochre": (0.62, 0.42, 0.10),
    "paper": (0.80, 0.76, 0.64),
    "terracotta": (0.55, 0.24, 0.13),
    "leaf": (0.12, 0.30, 0.10),
    "pale leaf": (0.32, 0.42, 0.18),
    "soil": (0.09, 0.06, 0.04),
    "white paint": (0.70, 0.74, 0.72),
    "sage paint": (0.17, 0.30, 0.25),
    "snow": (0.85, 0.88, 0.92),
    "street": (0.10, 0.11, 0.14),
    "water": (0.05, 0.08, 0.12),
    "glass": (0.12, 0.26, 0.20),
    "cobbles": (0.29, 0.28, 0.36),
    "sea": (0.05, 0.14, 0.18),
    "roofing": (0.13, 0.15, 0.21),
    "slate": (0.18, 0.21, 0.30),
    "limestone": (0.50, 0.46, 0.38),
    "moss": (0.20, 0.27, 0.11),
    "gravel": (0.22, 0.19, 0.18),
    "copper": (0.18, 0.40, 0.34),
    "sail": (0.52, 0.19, 0.08),
    "red paint": (0.50, 0.09, 0.06),
    "blue paint": (0.09, 0.22, 0.38),
    "green paint": (0.08, 0.25, 0.19),
    "cream paint": (0.70, 0.61, 0.42),
    "coal": (0.05, 0.05, 0.06),
    "blossom": (0.75, 0.40, 0.48),
    "red glass": (0.80, 0.07, 0.05),
    "blue glass": (0.06, 0.18, 0.80),
    "gold glass": (0.90, 0.58, 0.08),
    "green glass": (0.08, 0.50, 0.24),
    "violet glass": (0.45, 0.12, 0.62),
}
_materials = {}
# How unsteadily a light layer burns, as a share of its brightness.
FLICKER = {"stove": 0.16, "lamp": 0.02}


def mat(name, glow=0.0, layer=None, hue=(1.0, 0.62, 0.25)):
    """`glow` makes it shine by that much, as part of a light layer."""
    key = (name, glow, layer, hue)
    if key not in _materials:
        made = kit.material(name, COLOURS[name])
        if glow:
            for node in made.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    node.inputs["Emission Color"].default_value = (*hue, 1.0)
                    node.inputs["Emission Strength"].default_value = glow
            made["glow"], made["layer"] = glow, layer
        _materials[key] = made
    return _materials[key]


def stained_glass(name):
    """A pane that shines where the sun is behind it, and colours its light."""
    made = mat(name, glow=1.6, layer="sun", hue=COLOURS[name])
    tree = made.node_tree
    if "Transparent BSDF" not in tree.nodes:
        shown = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
        output = next(n for n in tree.nodes if n.type == "OUTPUT_MATERIAL")
        through = tree.nodes.new("ShaderNodeBsdfTransparent")
        through.inputs["Color"].default_value = (*COLOURS[name], 1.0)
        mix = tree.nodes.new("ShaderNodeMixShader")
        path = tree.nodes.new("ShaderNodeLightPath")
        tree.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
        tree.links.new(through.outputs[0], mix.inputs[1])
        tree.links.new(shown.outputs[0], mix.inputs[2])
        tree.links.new(mix.outputs[0], output.inputs["Surface"])
    return made


class Prop:
    """One object made of several closed parts, so it gets a single outline.

    Parts are placed relative to the prop's own origin on the floor, before it
    is turned (degrees, anticlockwise from above) and moved into the room.
    """

    def __init__(self, name, at=(0, 0), turn=0.0, z=0.0):
        self.name = name
        self.origin = Vector((*at, z))
        self.turn = math.radians(turn)
        self.vertices, self.faces, self.slots, self.materials = [], [], [], []

    def _part(self, vertices, faces, material):
        if material not in self.materials:
            self.materials.append(material)
        first = len(self.vertices)
        self.vertices += [Vector(v) for v in vertices]
        self.faces += [tuple(first + i for i in f) for f in faces]
        self.slots += [self.materials.index(material)] * len(faces)
        return self

    def box(self, centre, size, material, turn=0.0, lean=0.0):
        """`turn` is about Z and `lean` about X, both around the box's centre."""
        hx, hy, hz = (s / 2 for s in size)
        ct, st = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        cl, sl = math.cos(math.radians(lean)), math.sin(math.radians(lean))
        vertices = []
        for z in (-hz, hz):
            for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
                y1, z1 = y * cl - z * sl, y * sl + z * cl
                vertices.append(
                    (centre[0] + x * ct - y1 * st, centre[1] + x * st + y1 * ct, centre[2] + z1)
                )
        faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return self._part(vertices, faces, material)

    def sheet(self, centre, size, material):
        """A flat rectangle that lies on the floor and has no visible edge."""
        x, y, z = centre
        hx, hy = size[0] / 2, size[1] / 2
        corners = [
            (x - hx, y - hy, z),
            (x + hx, y - hy, z),
            (x + hx, y + hy, z),
            (x - hx, y + hy, z),
        ]
        return self._part(corners, [(0, 1, 2, 3)], material)

    def tube(self, start, end, radius, material, end_radius=None, segments=16):
        """A cylinder, or a cone if `end_radius` differs, between two points."""
        start, end = Vector(start), Vector(end)
        axis = (end - start).normalized()
        side = axis.cross(Vector((1, 0, 0) if abs(axis.x) < 0.9 else (0, 1, 0))).normalized()
        up = axis.cross(side)
        vertices = []
        for centre, r in ((start, radius), (end, radius if end_radius is None else end_radius)):
            for i in range(segments):
                a = 2 * math.pi * i / segments
                vertices.append(centre + side * (r * math.cos(a)) + up * (r * math.sin(a)))
        faces = [tuple(reversed(range(segments))), tuple(range(segments, 2 * segments))]
        for i in range(segments):
            j = (i + 1) % segments
            faces.append((i, j, segments + j, segments + i))
        return self._part(vertices, faces, material)

    def leaf(self, base, tip, width, material):
        """A long, thin, closed diamond: a leaf, a cactus rib or a twig."""
        base, tip = Vector(base), Vector(tip)
        axis = (tip - base).normalized()
        side = axis.cross(Vector((0, 0, 1)))
        side = side.normalized() if side.length > 1e-3 else Vector((1, 0, 0))
        up = side.cross(axis)
        middle = base.lerp(tip, 0.4)
        flat, thick = side * width / 2, up * width / 8
        ring = [middle + flat, middle + thick, middle - flat, middle - thick]
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            faces += [(0, 2 + i, 2 + j), (1, 2 + j, 2 + i)]
        return self._part([base, tip, *ring], faces, material)

    def solid(self, vertices, faces, material):
        """A closed shape whose faces all wind the same way round."""
        volume = 0.0
        for face in faces:
            a = Vector(vertices[face[0]])
            for i in range(1, len(face) - 1):
                volume += a.dot(Vector(vertices[face[i]]).cross(Vector(vertices[face[i + 1]])))
        if volume < 0:
            faces = [tuple(reversed(f)) for f in faces]
        return self._part(vertices, faces, material)

    def plate(self, outline, low, high, material, holes=(), plane="xy"):
        """A flat shape with holes, as thick as from `low` to `high`.

        `plane` names the two axes the outline is drawn in. The third is the
        one it is thick along: a wall in "xz" reaches from y = low to y = high.
        """
        place = {
            "xy": lambda a, b, c: (a, b, c),
            "xz": lambda a, b, c: (a, c, b),
            "yz": lambda a, b, c: (c, a, b),
        }[plane]

        def area(ring):
            return sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(ring, [*ring[1:], ring[0]]))

        rings = [list(outline) if area(outline) > 0 else list(reversed(outline))]
        rings += [list(h) if area(h) < 0 else list(reversed(h)) for h in holes]
        flat = [p for ring in rings for p in ring]
        n = len(flat)
        faces = []
        for t in tessellate_polygon([[Vector((*p, 0)) for p in ring] for ring in rings]):
            if area([flat[i] for i in t]) < 0:
                t = tuple(reversed(t))
            faces += [tuple(n + i for i in t), tuple(reversed(t))]
        first = 0
        for ring in rings:
            for i in range(len(ring)):
                a, b = first + i, first + (i + 1) % len(ring)
                faces.append((a, b, n + b, n + a))
            first += len(ring)
        vertices = [place(*p, c) for c in (low, high) for p in flat]
        return self.solid(vertices, faces, material)

    def build(self, scene):
        c, s = math.cos(self.turn), math.sin(self.turn)
        placed = [
            self.origin + Vector((v.x * c - v.y * s, v.x * s + v.y * c, v.z)) for v in self.vertices
        ]
        obj = kit.add_mesh(scene, self.name, placed, self.faces, self.materials[0])
        for extra in self.materials[1:]:
            obj.data.materials.append(extra)
        for polygon, slot in zip(obj.data.polygons, self.slots):
            polygon.material_index = slot
        return obj


# --- The shell of a room -----------------------------------------------------------


class Room:
    """A floor and two back walls, centred on the origin. A place outdoors has
    no `floor` here and brings its own."""

    def __init__(self, scene, width, depth, floor=None):
        kit.clear_scene(scene)
        _materials.clear()
        self.scene = scene
        self.x, self.y = width / 2, depth / 2
        if floor:
            self.box("Floor", (0, 0, -0.05), (width, depth, 0.1), floor)
        self.north, self.west = [], []
        self.moods = []
        self.doors = []
        self.weather = []
        self.water = []  # names of the objects that are water

    def prop(self, name, at=(0, 0), turn=0.0, z=0.0):
        return Prop(name, at, turn, z)

    def box(self, name, centre, size, material):
        return kit.add_box(self.scene, name, centre, size, mat(material))

    def walls(self, material, north=(), west=(), thickness=WALL):
        """Openings are (from, to, bottom, top) along each wall."""
        self.north, self.west, self.thickness = list(north), list(west), thickness
        x, y = self.x, self.y
        kit.add_wall(
            self.scene, "WallNorth", (-x, x), (y, y + thickness), HEIGHT, self.north, mat(material)
        )
        kit.add_wall(
            self.scene,
            "WallWest",
            (-y, y + thickness),
            (-x - thickness, -x),
            HEIGHT,
            self.west,
            mat(material),
            axis="y",
        )

    def window_bars(self, name, wall, opening, columns, rows, material, width=0.05):
        """A frame around a window, with bars that divide it into panes."""
        u0, u1, z0, z1 = opening
        middle = self.thickness / 2
        prop = self.prop(name)

        def bar(u, z, du, dz):
            if wall == "north":
                prop.box((u, self.y + middle, z), (du, 0.07, dz), mat(material))
            else:
                prop.box((-self.x - middle, u, z), (0.07, du, dz), mat(material))

        for i in range(columns + 1):
            u = u0 + width / 2 + (u1 - u0 - width) * i / columns
            bar(u, (z0 + z1) / 2, width, z1 - z0)
        for i in range(rows + 1):
            z = z0 + width / 2 + (z1 - z0 - width) * i / rows
            bar((u0 + u1) / 2, z, u1 - u0, width)
        prop.build(self.scene)

    def outside(self, name, material, z=GROUND):
        """The ground seen through the windows, and only there.

        The camera looks down, so a window shows the ground outside and never
        the sky. Each opening is projected onto the ground along the view.
        """
        vertices, faces = [], []

        def project(p):
            return p + FORWARD * ((z - p.z) / FORWARD.z)

        margin = 0.12
        for wall, openings in (("north", self.north), ("west", self.west)):
            openings = [o for o in openings if o[2] > 0]
            if not openings:
                continue
            u0, u1 = min(o[0] for o in openings) - margin, max(o[1] for o in openings) + margin
            z0, z1 = min(o[2] for o in openings) - margin, max(o[3] for o in openings) + margin
            corners = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
            if wall == "north":
                points = [Vector((u, self.y, h)) for u, h in corners]
            else:
                points = [Vector((-self.x, u, h)) for u, h in corners]
            first = len(vertices)
            projected = [project(p) for p in points]
            normal = (projected[1] - projected[0]).cross(projected[2] - projected[0])
            order = (0, 1, 2, 3) if normal.z > 0 else (3, 2, 1, 0)
            vertices += projected
            faces.append(tuple(first + i for i in order))
        kit.add_mesh(self.scene, name, vertices, faces, mat(material))

    def passage(self, wall, door, floor, material, depth=1.5):
        """A short stretch of corridor behind a door: floor and a low back wall.

        Both follow the view through the door, so the room's own wall hides
        them everywhere else. Returns a place for a lamp out of sight.
        """
        height, slab = 1.35, 0.1
        if wall == "north":
            slant = FORWARD.x / FORWARD.y
            place = lambda out, u, z: (u, self.y + out, z)  # noqa: E731
            ends = (door[0] - 0.15, self.x - 0.1)
        else:
            slant = FORWARD.y / FORWARD.x
            place = lambda out, u, z: (-self.x - out, u, z)  # noqa: E731
            slant = -slant
            ends = (-self.y + 0.1, door[1] + 0.15)
        far = [u + slant * depth for u in ends]

        def prism(name, outline, z0, z1, mat_name):
            """Extrude an outline of (out, along) points from z0 to z1."""
            n = len(outline)
            points = [place(o, u, z) for z in (z0, z1) for o, u in outline]
            area = sum(
                points[i][0] * points[(i + 1) % n][1] - points[(i + 1) % n][0] * points[i][1]
                for i in range(n)
            )
            faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
            faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
            if area < 0:
                faces = [tuple(reversed(f)) for f in faces]
            kit.add_mesh(self.scene, name, points, faces, mat(mat_name))

        side = wall.capitalize()
        edges = [(0, ends[0]), (0, ends[1]), (depth, far[1]), (depth, far[0])]
        prism(f"PassageFloor{side}", edges, -slab, 0.0, floor)
        back = [(depth, far[0]), (depth, far[1]), (depth + 0.05, far[1]), (depth + 0.05, far[0])]
        prism(f"PassageWall{side}", back, -slab, height, material)
        return place(depth * 0.55, (door[0] + door[1]) / 2 + slant * 1.1, 1.2)

    def threshold(self, edge, along, floor):
        """The strip of floor at an open edge where a figure walks in."""
        u0, u1 = along
        if edge == "south":
            centre, size = ((u0 + u1) / 2, -self.y - 0.35, -0.05), (u1 - u0, 0.7, 0.1)
        else:
            side = 1 if edge == "east" else -1
            centre, size = (side * (self.x + 0.35), (u0 + u1) / 2, -0.05), (0.7, u1 - u0, 0.1)
        self.box("Threshold", centre, size, floor)

    # Light

    def sun(self, to_light, energy, colour, angle=1.0):
        data = bpy.data.lights.new(kit.SUN_NAME, type="SUN")
        data.energy, data.color, data.angle = energy, colour, math.radians(angle)
        sun = bpy.data.objects.new(kit.SUN_NAME, data)
        sun["layer"] = "sun"
        self.scene.collection.objects.link(sun)
        sun.rotation_euler = Vector(to_light).to_track_quat("Z", "Y").to_euler()

    def lamp(self, name, layer, at, watts, colour=(1.0, 0.62, 0.28), radius=0.08):
        data = bpy.data.lights.new(name, type="POINT")
        data.energy, data.color, data.shadow_soft_size = watts, colour, radius
        lamp = bpy.data.objects.new(name, data)
        lamp["layer"] = layer
        self.scene.collection.objects.link(lamp)
        lamp.location = at

    def sky(self, colour, strength):
        world = bpy.data.worlds.new("Sky")
        if bpy.app.version < (5, 0, 0):
            world.use_nodes = True
        background = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
        background.inputs["Color"].default_value = (*colour, 1.0)
        background.inputs["Strength"].default_value = strength
        self.scene.world = world
        # Small bright lamps leave specks that a painter would paint.
        self.scene.cycles.sample_clamp_indirect = 1.0
        self.scene.cycles.caustics_reflective = False
        self.scene.cycles.caustics_refractive = False

    def mood(self, name, air=None, **weights):
        """A setting of the lights: how strong each layer is, as one number or
        as red, green and blue. Layers that are not named stay as rendered.
        `air` sets haze, fog, dust, rain and snow, each from 0 to 1."""
        self.moods.append((name, weights, air or {}))

    def falls(self, kind, low, high):
        """Where rain or snow falls, or a "drip" from `high` down to `low`."""
        self.weather.append({"falls": kind, "low": low, "high": high})

    def falls_outside(self, kind, *walls, depth=2.4):
        """Rain or snow behind the walls, to be seen through their windows.

        The view goes on past the back corner behind either wall, so the space
        behind the corner is filled too, once.
        """
        near = self.thickness + 0.05
        if "north" in walls:
            low, high = (-self.x - depth, self.y + near), (self.x, self.y + depth)
            self.falls(kind, (*low, GROUND), (*high, HEIGHT))
        if "west" in walls:
            corner = near if "north" in walls else depth
            low, high = (-self.x - depth, -self.y), (-self.x - near, self.y + corner)
            self.falls(kind, (*low, GROUND), (*high, HEIGHT))

    def door(self, to, at, out, width=1.1, by=()):
        """A figure that crosses the line at `at` in the direction `out` goes to
        the room called `to`, and arrives at the door there that leads back. A
        click on one of the objects called `by` leads there too."""
        self.doors.append({"to": to, "at": at, "out": out, "width": width, "by": list(by)})

    def camera(self, scale=ORTHO_SCALE):
        """Centre the room, thresholds included, in a view `scale` metres wide."""
        data = bpy.data.cameras.new(kit.CAMERA_NAME)
        data.type, data.ortho_scale = "ORTHO", scale
        data.clip_start, data.clip_end = 0.1, 100.0
        cam = bpy.data.objects.new(kit.CAMERA_NAME, data)
        self.scene.collection.objects.link(cam)
        kit.look_at(cam, FORWARD)
        bpy.context.view_layer.update()
        right, up, forward = kit.camera_axes(cam)
        shown = [
            Vector(v.co)
            for obj in self.scene.objects
            if obj.type == "MESH" and not obj.name.startswith(("Passage", "Outside"))
            for v in obj.data.vertices
        ]
        us, vs = [p.dot(right) for p in shown], [p.dot(up) for p in shown]
        width, height = max(us) - min(us), max(vs) - min(vs)
        # Blender's scale is that of the longer side.
        across, down = self.scene.render.resolution_x, self.scene.render.resolution_y
        view = [scale * side / max(across, down) for side in (across, down)]
        print(f"room fills {width / view[0]:.0%} x {height / view[1]:.0%} of the picture")
        if width > view[0] or height > view[1]:
            sys.exit("error: the room does not fit in the picture")
        middle = right * (max(us) + min(us)) / 2 + up * (max(vs) + min(vs)) / 2
        cam.location = middle - forward * 20.0
        self.scene.camera = cam


# --- Furniture shared by the rooms ----------------------------------------------------


def chair(room, name, at, turn, wood="wood"):
    """Faces -Y before it is turned."""
    w = mat(wood)
    prop = room.prop(name, at, turn).box((0, 0, 0.45), (0.44, 0.44, 0.05), w)
    for x in (-0.19, 0.19):
        prop.box((x, -0.19, 0.215), (0.05, 0.05, 0.43), w)
        prop.box((x, 0.19, 0.48), (0.05, 0.05, 0.96), w)
    prop.box((0, 0.19, 0.86), (0.33, 0.03, 0.18), w).box((0, 0.19, 0.62), (0.33, 0.03, 0.08), w)
    prop.build(room.scene)


def shelves(room, name, at, turn, size, rows, material, seed, stock):
    """Open shelves whose back is at +Y before turning, filled with blocks."""
    wide, deep, high = size
    m = mat(material)
    prop = room.prop(name, at, turn)
    prop.box((0, deep / 2 - 0.015, high / 2), (wide, 0.03, high), m)
    for x in (-wide / 2 + 0.02, wide / 2 - 0.02):
        prop.box((x, 0, high / 2), (0.04, deep, high), m)
    step = (high - 0.04) / rows
    for i in range(rows + 1):
        prop.box((0, 0, 0.02 + i * step), (wide - 0.08, deep, 0.04), m)
    prop.build(room.scene)
    pick = random.Random(seed)
    goods = room.prop(f"{name}Goods", at, turn)
    for i in range(rows):
        x = -wide / 2 + 0.08
        while x < wide / 2 - 0.16:
            w = pick.uniform(0.07, 0.24)
            w = min(w, wide / 2 - 0.06 - x)
            h = step * pick.uniform(0.45, 0.82)
            if pick.random() < 0.82:
                base = 0.04 + i * step
                goods.box(
                    (x + w / 2, -0.01, base + h / 2),
                    (w - 0.008, deep * 0.7, h),
                    mat(pick.choice(stock)),
                )
            x += w
    goods.build(room.scene)


def crate(room, name, at, size, turn=0.0, z=0.0):
    w = mat("pale wood")
    prop = room.prop(name, at, turn, z).box(
        (0, 0, size / 2), (size * 0.94,) * 2 + (size * 0.96,), w
    )
    for x in (-1, 1):
        for y in (-1, 1):
            prop.box((x * size * 0.45, y * size * 0.45, size / 2), (size * 0.1,) * 2 + (size,), w)
    prop.build(room.scene)


def spill(room, name, at, size, material, seed):
    """A thin, ragged patch of snow or water, low enough to walk over."""
    pick = random.Random(seed)
    rim = []
    for k in range(20):
        a = 2 * math.pi * k / 20
        r = pick.uniform(0.72, 1.12)
        rim.append((at[0] + size[0] * r * math.cos(a), at[1] + size[1] * r * math.sin(a), 0.01))
    faces = [(20, k, (k + 1) % 20) for k in range(20)]
    kit.add_mesh(room.scene, name, [*rim, (*at, 0.012)], faces, mat(material))
    if material in ("water", "sea"):
        room.water.append(name)


def picture(room, name, wall, u, z, size, material):
    """A framed canvas hanging flat on a wall."""
    wide, high = size
    prop = room.prop(name)
    for s, d, m in (((wide, high), 0.04, "dark wood"), ((wide - 0.1, high - 0.1), 0.055, material)):
        if wall == "north":
            prop.box((u, room.y - d / 2, z), (s[0], d, s[1]), mat(m))
        else:
            prop.box((-room.x + d / 2, u, z), (d, s[0], s[1]), mat(m))
    prop.build(room.scene)


# --- The rooms ------------------------------------------------------------------------


def lounge(scene):
    room = Room(scene, 7.0, 6.0, "rust boards")
    window, glass_door = (-0.1, 1.9, 0.9, 2.25), (-2.45, -1.35, 0, 2.1)
    press_door = (1.75, 2.85, 0, 2.1)
    room.walls("teal plaster", north=[press_door], west=[glass_door, window])
    room.window_bars("WindowFrame", "west", window, 3, 2, "dark wood")
    room.outside("OutsideYard", "stone")
    to_press = room.passage("north", press_door, "concrete", "brick")
    to_glass = room.passage("west", glass_door, "stone", "white paint")

    rug = room.prop("Rug", (-0.35, -0.45), 5)
    for (wide, deep), z, cloth in (
        ((2.9, 2.0), 0.010, "violet cloth"),
        ((2.5, 1.6), 0.012, "ochre"),
        ((2.3, 1.4), 0.014, "violet cloth"),
    ):
        rug.sheet((0, 0, z), (wide, deep), mat(cloth))
    rug.build(scene)

    sofa = room.prop("Sofa", (-3.02, 0.9))
    cloth = mat("ochre")
    sofa.box((-0.02, 0, 0.23), (0.8, 1.9, 0.32), cloth).box(
        (-0.32, 0, 0.55), (0.2, 1.8, 0.52), cloth
    )
    for y in (-0.92, 0.92):
        sofa.box((0, y, 0.34), (0.86, 0.17, 0.56), cloth)
    for y in (-0.42, 0.42):
        sofa.box((0.09, y, 0.45), (0.62, 0.81, 0.14), cloth)
    sofa.build(scene)

    iron = mat("iron")
    stove = room.prop("Stove", (-2.95, 2.45))
    stove.tube((0, 0, 0.12), (0, 0, 0.95), 0.28, iron, 0.25).tube(
        (0, 0, 0.95), (0, 0, 1.0), 0.3, iron
    )
    for a in range(3):
        x, y = 0.2 * math.cos(a * 2.1), 0.2 * math.sin(a * 2.1)
        stove.box((x, y, 0.06), (0.05, 0.05, 0.12), iron)
    stove.tube((0, 0.1, 1.0), (0, 0.1, HEIGHT), 0.065, iron)
    stove.build(scene)
    room.prop("StoveDoor", (-2.95, 2.45)).box(
        (0.17, -0.225, 0.45), (0.24, 0.05, 0.26), mat("ochre", glow=6.0, layer="stove"), turn=37
    ).build(scene)

    shelves(
        room, "Bookcase", (-1.6, 2.8), 0, (1.5, 0.36, 2.05), 5, "dark wood", 4,
        ["red cloth", "green cloth", "blue cloth", "ochre", "paper", "brick"],
    )  # fmt: skip

    wood, brass = mat("wood"), mat("brass")
    chest = room.prop("Sideboard", (0.45, 2.74)).box((0, 0, 0.46), (1.3, 0.46, 0.72), wood)
    chest.box((0, 0, 0.84), (1.38, 0.5, 0.04), wood)
    for x in (-0.57, 0.57):
        chest.box((x, 0, 0.05), (0.08, 0.4, 0.1), wood)
    for x in (-0.33, 0.33):
        chest.box((x, -0.235, 0.46), (0.58, 0.02, 0.6), wood).box(
            (x * 0.35, -0.255, 0.48), (0.04, 0.03, 0.12), brass
        )
    chest.build(scene)
    radio = room.prop("Radio", (0.72, 2.74), z=0.86).box(
        (0, 0, 0.16), (0.46, 0.24, 0.32), mat("pale wood")
    )
    radio.box((-0.08, -0.125, 0.17), (0.24, 0.02, 0.2), mat("ochre"))
    radio.tube((0.15, -0.12, 0.2), (0.15, -0.15, 0.2), 0.035, brass).build(scene)
    room.prop("Vase", (0.1, 2.74), z=0.86).tube(
        (0, 0, 0), (0, 0, 0.16), 0.05, mat("blue cloth"), 0.09
    ).tube((0, 0, 0.16), (0, 0, 0.28), 0.09, mat("blue cloth"), 0.04).build(scene)
    picture(room, "PictureLarge", "north", 0.45, 1.82, (1.0, 0.72), "blue cloth")
    picture(room, "PictureSmall", "west", -0.72, 1.72, (0.5, 0.66), "ochre")

    # The column stands right of the rug: a figure passes behind it on the way
    # from one door to the other.
    stone = mat("stone")
    room.prop("Column", (1.3, 0.75)).box((0, 0, 1.46), (0.3, 0.3, 2.5), stone).box(
        (0, 0, 0.12), (0.42, 0.42, 0.24), stone
    ).box((0, 0, 2.8), (0.42, 0.42, 0.2), stone).build(scene)

    table = room.prop("Table", (2.15, -1.35))
    table.tube((0, 0, 0.71), (0, 0, 0.76), 0.55, wood, segments=28).tube(
        (0, 0, 0.06), (0, 0, 0.71), 0.06, wood
    )
    for a in (0, 60, 120):
        table.box((0, 0, 0.035), (0.8, 0.09, 0.07), wood, turn=a)
    table.build(scene)
    room.prop("Bottle", (2.3, -1.2), z=0.76).tube((0, 0, 0), (0, 0, 0.2), 0.045, mat("glass")).tube(
        (0, 0, 0.2), (0, 0, 0.32), 0.045, mat("glass"), 0.016
    ).build(scene)
    room.prop("Papers", (2.0, -1.5), 20, z=0.76).box(
        (0, 0, 0.012), (0.3, 0.22, 0.024), mat("paper")
    ).box((0.06, 0.05, 0.03), (0.3, 0.22, 0.012), mat("paper"), turn=24).build(scene)
    chair(room, "ChairLeft", (1.32, -1.75), 118)
    chair(room, "ChairRight", (2.72, -0.72), -48)

    arm = room.prop("Armchair", (-0.75, 1.15), 152)
    red = mat("red cloth")
    arm.box((0, 0.01, 0.26), (0.7, 0.72, 0.36), red).box(
        (0, 0.31, 0.66), (0.68, 0.18, 0.62), red, lean=-8
    )
    for x in (-0.33, 0.33):
        arm.box((x, -0.02, 0.33), (0.15, 0.78, 0.52), red)
    arm.build(scene)

    lamp = room.prop("FloorLamp", (-3.1, -0.45)).tube((0, 0, 0), (0, 0, 0.04), 0.17, iron)
    lamp.tube((0, 0, 0.04), (0, 0, 1.5), 0.018, brass).build(scene)
    room.prop("FloorLampShade", (-3.1, -0.45), z=1.4).tube(
        (0, 0, 0), (0, 0, 0.3), 0.24, mat("paper", glow=2.0, layer="lamp"), 0.13, segments=20
    ).build(scene)

    room.prop("Suitcase", (-0.95, -2.35), 12).box(
        (0, 0, 0.22), (0.72, 0.24, 0.44), mat("brick")
    ).box((0, 0, 0.46), (0.18, 0.04, 0.05), mat("dark wood")).build(scene)
    room.prop("Books", (-1.62, -2.3), 30).box(
        (0, 0, 0.05), (0.34, 0.26, 0.1), mat("green cloth")
    ).box((0.01, 0, 0.14), (0.3, 0.24, 0.08), mat("ochre"), turn=14).box(
        (0, 0.01, 0.21), (0.28, 0.2, 0.06), mat("red cloth"), turn=-9
    ).build(scene)

    room.sun((-0.86, 0.30, 0.33), 34.0, (1.0, 0.42, 0.14))
    room.sky((0.36, 0.33, 0.62), 0.85)
    room.lamp("LampFloor", "lamp", (-3.1, -0.45, 1.3), 34)
    room.lamp("LampStove", "stove", (-2.6, 2.0, 0.45), 12, (1.0, 0.4, 0.12))
    room.lamp("LampToPress", "doors", to_press, 22)
    room.lamp("LampToGlasshouse", "doors", to_glass, 30, (0.6, 0.8, 1.0))
    room.door("printshop", (2.3, 3.1), (0, 1))
    room.door("glasshouse", (-3.6, -1.9), (-1, 0))
    room.falls_outside("rain", "west")
    room.mood("Evening", dict(haze=1.0, dust=1.0), lamp=0.8)
    room.mood(
        "Night", dict(haze=0.6), sun=0, sky=(0.07, 0.10, 0.14), lamp=1.6, stove=1.7, doors=0.15
    )
    room.mood("Grey day", dict(rain=0.8), sun=0, sky=(2.4, 2.3, 2.1), lamp=0, stove=0, doors=0.8)
    room.camera()
    return room


def printshop(scene):
    room = Room(scene, 6.6, 6.0, "blue concrete")
    window = (-1.95, 0.35, 1.15, 2.3)
    room.walls("brick", north=[window])
    room.window_bars("WindowFrame", "north", window, 4, 2, "iron")
    room.outside("OutsideStreet", "street")
    room.threshold("south", (1.45, 2.55), "boards")

    wood, pale, iron = mat("wood"), mat("pale wood"), mat("iron")
    steel, brass, paper = mat("steel"), mat("brass"), mat("paper")

    bench = room.prop("Bench", (-0.8, 2.64)).box((0, 0, 0.87), (2.7, 0.68, 0.07), wood)
    for x in (-1.25, 0, 1.25):
        for y in (-0.27, 0.27):
            bench.box((x, y, 0.42), (0.09, 0.09, 0.84), wood)
    bench.box((0, 0, 0.25), (2.55, 0.55, 0.04), wood).build(scene)
    jars = room.prop("Jars", (-1.75, 2.72), z=0.905)
    for x, y, r, h, m in ((0, 0, 0.07, 0.2, "glass"), (0.18, 0.08, 0.06, 0.15, "brick"),
                          (0.34, -0.03, 0.08, 0.23, "blue cloth")):  # fmt: skip
        jars.tube((x, y, 0), (x, y, h), r, mat(m))
    jars.build(scene)
    room.prop("Vice", (0.2, 2.45), z=0.905).box((0, 0, 0.07), (0.16, 0.24, 0.14), iron).box(
        (0, -0.2, 0.1), (0.2, 0.06, 0.14), iron
    ).tube((-0.12, -0.26, 0.08), (0.12, -0.26, 0.08), 0.012, steel).build(scene)
    room.prop("PaperStackBench", (-0.75, 2.62), 8, z=0.905).box(
        (0, 0, 0.07), (0.5, 0.36, 0.14), paper
    ).build(scene)

    # The press: two side frames, a bed, two rollers and a flywheel.
    press = room.prop("Press", (-0.95, 0.25), 8)
    for y in (-0.5, 0.5):
        press.box((0, y, 0.42), (1.5, 0.1, 0.84), iron).box((0.1, y, 1.1), (0.5, 0.1, 0.6), iron)
        press.box((-0.6, y, 0.04), (0.35, 0.18, 0.08), iron).box(
            (0.6, y, 0.04), (0.35, 0.18, 0.08), iron
        )
    press.box((-0.05, 0, 0.74), (1.75, 0.9, 0.08), steel)
    press.tube((0.1, -0.45, 1.0), (0.1, 0.45, 1.0), 0.2, steel, segments=24)
    press.tube((0.1, -0.45, 1.32), (0.1, 0.45, 1.32), 0.1, brass, segments=20)
    press.box((0.1, 0, 1.44), (0.5, 1.1, 0.08), iron)
    press.build(scene)
    wheel = room.prop("PressWheel", (-0.95, 0.25), 8)
    wheel.tube((0.1, -0.56, 1.0), (0.1, -0.66, 1.0), 0.1, brass)
    for i in range(24):
        a, b = 2 * math.pi * i / 24, 2 * math.pi * (i + 1) / 24
        wheel.tube(
            (0.1 + 0.5 * math.cos(a), -0.63, 1.0 + 0.5 * math.sin(a)),
            (0.1 + 0.5 * math.cos(b), -0.63, 1.0 + 0.5 * math.sin(b)),
            0.04, brass, segments=8,
        )  # fmt: skip
    for i in range(3):
        a = math.pi * i / 3 + 0.3
        d = Vector((math.cos(a), 0, math.sin(a))) * 0.5
        wheel.tube(
            Vector((0.1, -0.63, 1.0)) - d, Vector((0.1, -0.63, 1.0)) + d, 0.022, brass, segments=8
        )
    wheel.build(scene)
    room.prop("PressSheet", (-0.95, 0.25), 8).box(
        (-0.55, 0, 0.785), (0.55, 0.7, 0.012), paper
    ).build(scene)

    # A post carries a beam from the left wall; the lamp and drying sheets hang
    # from it.
    post = room.prop("PostAndBeam").box((1.15, 0.25, 1.3), (0.2, 0.2, 2.6), wood)
    post.box((-0.975, 0.25, 2.68), (4.65, 0.2, 0.18), wood)
    post.box((0.82, 0.25, 2.38), (0.09, 0.12, 0.7), wood)
    post.build(scene)
    room.prop("LampCord", (-0.85, 0.25)).tube(
        (0, 0, 2.15), (0, 0, 2.59), 0.012, iron, segments=8
    ).build(scene)
    room.prop("LampShade", (-0.85, 0.25), z=1.95).tube(
        (0, 0, 0), (0, 0, 0.2), 0.3, mat("green cloth"), 0.07, segments=24
    ).build(scene)
    room.prop("LampBulb", (-0.85, 0.25), z=1.9).tube(
        (0, 0, 0), (0, 0, 0.1), 0.06, mat("paper", glow=8.0, layer="lamp")
    ).build(scene)

    shelves(
        room, "TypeCase", (-3.08, 0.55), 90, (1.7, 0.4, 1.25), 6, "wood", 9,
        ["dark wood", "pale wood", "iron", "steel"],
    )  # fmt: skip
    line = room.prop("DryingLine").tube(
        (-3.05, -2.7, 2.2), (-3.05, -0.75, 2.2), 0.012, iron, segments=8
    )
    for i, y in enumerate((-2.4, -1.85, -1.3)):
        line.box((-3.05, y, 1.87), (0.012, 0.42, 0.62), paper, turn=(-4, 3, -2)[i])
    line.build(scene)

    room.prop("Pallet", (2.35, 1.35), -4).box((0, 0, 0.06), (1.2, 0.95, 0.12), pale).build(scene)
    room.prop("PaperStackTall", (2.1, 1.45), -4, z=0.12).box(
        (0, 0, 0.42), (0.55, 0.7, 0.84), paper
    ).build(scene)
    room.prop("PaperStackLow", (2.68, 1.4), 3, z=0.12).box(
        (0, 0, 0.2), (0.5, 0.68, 0.4), mat("ochre")
    ).build(scene)
    crate(room, "CrateLarge", (2.75, 2.5), 0.7, 6)
    crate(room, "CrateSmall", (2.7, 2.52), 0.45, -14, z=0.7)
    ladder = room.prop("Ladder", (1.45, 2.62))
    for x in (-0.2, 0.2):
        ladder.tube((x, -0.42, 0.02), (x, 0.36, 2.5), 0.025, pale, segments=8)
    for i in range(7):
        t = (i + 0.7) / 7.6
        y, z = -0.42 + 0.78 * t, 0.02 + 2.48 * t
        ladder.tube((-0.2, y, z), (0.2, y, z), 0.018, pale, segments=8)
    ladder.build(scene)

    drums = room.prop("InkDrums", (-2.75, -2.45))
    for x, y, m in ((0, 0, "iron"), (0.52, -0.1, "blue cloth")):
        drums.tube((x, y, 0), (x, y, 0.62), 0.23, mat(m), segments=20)
        for z in (0.2, 0.42):
            drums.tube((x, y, z), (x, y, z + 0.025), 0.245, mat(m), segments=20)
    drums.build(scene)
    spill(room, "Puddle", (1.45, -1.2), (0.78, 0.5), "water", 5)
    room.prop("Bucket", (1.5, -1.15)).tube(
        (0, 0, 0.004), (0, 0, 0.3), 0.12, steel, 0.165, segments=20
    ).build(scene)
    room.water.append("BucketWater")
    room.prop("BucketWater", (1.5, -1.15), z=0.3).tube(
        (0, 0, 0), (0, 0, 0.004), 0.145, mat("water")
    ).build(scene)
    chair(room, "Chair", (-0.6, -1.85), 165)

    room.sun((-0.16, 0.86, 0.38), 2.2, (0.35, 0.55, 1.0))
    room.sky((0.10, 0.17, 0.38), 0.45)
    room.lamp("LampPress", "lamp", (-0.85, 0.25, 1.82), 130)
    room.lamp("LampDoor", "doors", (2.0, -3.9, 1.6), 25)
    room.door("lounge", (2.0, -3.2), (0, -1))
    room.door("rooftop", (1.35, 1.7), (0, 1), width=0.7, by=["Ladder"])
    room.falls_outside("rain", "north")
    room.falls("drip", (1.5, -1.15, 0.304), (1.5, -1.15, HEIGHT))
    room.mood("Night", dict(rain=1.0, haze=0.7))
    room.mood("Moonlight", dict(haze=1.0, dust=0.6), lamp=0, doors=0, sky=1.4, sun=2.0)
    room.mood("Grey day", dict(rain=0.7), lamp=0, doors=0, sun=0, sky=(9.0, 6.5, 3.6))
    room.camera()
    return room


def glasshouse(scene):
    room = Room(scene, 6.4, 6.4, "flagstones")
    rows = ((0.62, 1.68), (1.76, 2.78))

    def panes(from_u, to_u, count):
        step = (to_u - from_u) / count
        return [
            (from_u + i * step + 0.04, from_u + (i + 1) * step - 0.04, *row)
            for i in range(count)
            for row in rows
        ]

    room.walls(
        "sage paint", north=panes(-3.14, 3.14, 6), west=panes(-3.14, 3.14, 6), thickness=0.12
    )
    room.outside("OutsideSnow", "snow")
    room.threshold("east", (-2.45, -1.35), "stone")

    wood, clay, soil = mat("pale wood"), mat("terracotta"), mat("soil")
    leaf, pale_leaf = mat("leaf"), mat("pale leaf")
    pick = random.Random(12)

    # Raised beds along both glazed walls.
    for name, at, turn, length in (
        ("BedNorth", (0.35, 2.78), 0, 4.6),
        ("BedWest", (-2.78, -0.5), 90, 4.2),
    ):
        bed = room.prop(name, at, turn)
        for y in (-0.33, 0.33):
            bed.box((0, y, 0.22), (length, 0.06, 0.44), mat("brick"))
        for x in (-length / 2 + 0.03, length / 2 - 0.03):
            bed.box((x, 0, 0.22), (0.06, 0.6, 0.44), mat("brick"))
        bed.box((0, 0, 0.19), (length - 0.1, 0.62, 0.36), soil).build(scene)
        count = int(length / 0.62)
        for i in range(count):
            x = -length / 2 + (i + 0.5) * length / count
            plant = room.prop(f"{name}Plant{i}", at, turn)
            tall, kind = pick.uniform(0.6, 1.15), pick.randrange(3)
            blades = 13 if kind else 9
            for k in range(blades):
                a = 2 * math.pi * k / blades + pick.uniform(-0.2, 0.2)
                out = tall * (0.2 if kind == 0 else pick.uniform(0.35, 0.6))
                plant.leaf(
                    (x, 0, 0.34),
                    (
                        x + out * math.cos(a),
                        0.55 * out * math.sin(a),
                        0.37 + tall * pick.uniform(0.75, 1.05),
                    ),
                    0.13 if kind == 0 else 0.2,
                    leaf if kind != 2 else pale_leaf,
                )
            plant.build(scene)

    # A palm in a tub, just off the middle: the tall thing to walk behind.
    at = (0.95, 0.05)
    room.prop("PalmTub", at).tube((0, 0, 0), (0, 0, 0.5), 0.34, clay, 0.44, segments=24).tube(
        (0, 0, 0.5), (0, 0, 0.56), 0.48, clay, segments=24
    ).build(scene)
    trunk = room.prop("PalmTrunk", at)
    points = [Vector((0.02 * i * math.sin(i), 0.05 * i / 6, 0.5 + 0.27 * i)) for i in range(7)]
    for i, (a, b) in enumerate(zip(points, points[1:])):
        trunk.tube(a, b, 0.085 - 0.005 * i, wood, 0.1 - 0.005 * i, segments=12)
    trunk.build(scene)
    crown = room.prop("PalmCrown", at)
    top = points[-1]
    for k in range(14):
        a = 2 * math.pi * k / 14 + pick.uniform(-0.15, 0.15)
        reach, rise = pick.uniform(0.5, 0.62), pick.uniform(0.18, 0.42)
        elbow = top + Vector((reach * math.cos(a), reach * math.sin(a), rise))
        crown.leaf(top, elbow, 0.15, leaf)
        crown.leaf(
            elbow - (elbow - top) * 0.25,
            elbow + Vector((0.42 * math.cos(a), 0.42 * math.sin(a), -0.34)),
            0.26,
            leaf if k % 3 else pale_leaf,
        )
    crown.build(scene)

    # A bench with pots.
    table = room.prop("PottingBench", (2.35, 1.35), 90).box((0, 0, 0.8), (1.7, 0.62, 0.06), wood)
    for x in (-0.78, 0.78):
        for y in (-0.25, 0.25):
            table.box((x, y, 0.385), (0.07, 0.07, 0.77), wood)
    table.box((0, 0, 0.22), (1.55, 0.5, 0.04), wood).build(scene)
    for i, (y, r, h) in enumerate(((0.8, 0.12, 0.2), (1.2, 0.09, 0.15), (1.95, 0.14, 0.24))):
        pot = room.prop(f"Pot{i}", (2.35, y), z=0.83).tube((0, 0, 0), (0, 0, h), r * 0.72, clay, r)
        if i != 1:
            for k in range(7):
                a = 2 * math.pi * k / 7
                pot.leaf(
                    (0, 0, h - 0.02),
                    (0.2 * math.cos(a), 0.2 * math.sin(a), h + 0.3),
                    0.08,
                    pale_leaf,
                )
        pot.build(scene)
    can = room.prop("WateringCan", (0.9, -1.9), 35).tube(
        (0, 0, 0), (0, 0, 0.26), 0.13, mat("steel"), 0.12
    )
    can.tube((0.1, 0, 0.08), (0.36, 0, 0.3), 0.022, mat("steel"), segments=8)
    can.box((-0.17, 0, 0.17), (0.03, 0.03, 0.2), mat("steel")).box(
        (-0.13, 0, 0.27), (0.1, 0.03, 0.03), mat("steel")
    )
    can.build(scene)

    # A cactus, a garden chair and sacks of soil.
    cactus = room.prop("Cactus", (-2.62, 2.45), 44).tube((0, 0, 0), (0, 0, 0.42), 0.24, clay, 0.32)
    cactus.tube((0, 0, 0.4), (0, 0, 2.05), 0.15, leaf, 0.12, segments=10)
    for side, z, reach in ((1, 1.0, 0.36), (-1, 1.25, 0.32)):
        cactus.tube((side * 0.05, 0, z), (side * reach, 0, z + 0.05), 0.075, leaf, segments=8)
        cactus.tube((side * reach, 0, z), (side * reach, 0, z + 0.5), 0.08, leaf, 0.06, segments=8)
    cactus.build(scene)
    chair(room, "GardenChair", (-0.95, -0.9), 205, "white paint")
    sacks = room.prop("Sacks", (-1.9, -2.75), 6).box((0, 0, 0.1), (0.8, 0.46, 0.2), mat("ochre"))
    sacks.box((0.05, 0.02, 0.29), (0.76, 0.44, 0.18), mat("ochre"), turn=9).build(scene)

    # Snow has come in through the open roof and lies in thin drifts.
    spill(room, "SnowDriftFront", (-0.15, -2.3), (0.95, 0.55), "snow", 1)
    spill(room, "SnowDriftBack", (0.1, 1.5), (0.78, 0.46), "snow", 2)
    spill(room, "SnowDriftSmall", (1.95, -0.85), (0.44, 0.27), "snow", 3)

    room.sun((-0.42, 0.60, 0.50), 6.0, (1.0, 0.93, 0.82), angle=2.0)
    room.sky((0.55, 0.70, 0.95), 0.42)
    room.door("lounge", (3.4, -1.9), (1, 0))
    room.falls("snow", (-room.x, -room.y, 0), (room.x, room.y, HEIGHT))
    room.falls_outside("snow", "north", "west")
    room.mood("Morning", dict(snow=0.25, haze=0.8, dust=0.4))
    room.mood("Snowfall", dict(snow=1.0), sun=0.1, sky=1.7)
    room.mood("Dusk", dict(snow=0.4, haze=0.7), sun=(0.55, 0.16, 0.07), sky=(0.30, 0.34, 0.62))
    room.camera()
    return room


def background_of(scene):
    return next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")


def light_only(scene, layer):
    """Leave on only the lights of one layer, or none of them."""
    for obj in scene.objects:
        if obj.type == "LIGHT":
            obj.hide_render = obj["layer"] != layer
    for made in _materials.values():
        if "glow" in made:
            for node in made.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    on = made["layer"] == layer
                    node.inputs["Emission Strength"].default_value = made["glow"] if on else 0.0


def render_linear(scene, samples):
    """The view as linear light, row 0 at the top, and where it shows anything."""
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "layer.exr")
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "16"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(path)
    width, height = image.size
    pixels = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    bpy.data.images.remove(image)
    shutil.rmtree(folder)
    pixels = pixels.reshape(height, width, 4)[::-1]
    return pixels[..., :3], pixels[..., 3]


def describe_light(room, peaks):
    """What a viewer needs to mix the layers and to light a figure with them.

    Light is measured against the even light: 1.0 is as bright as that. A sun
    of strength E gives E / pi on a surface facing it, and a lamp of P watts
    gives P / (4 pi^2 d^2) at d metres.
    """
    layers = []
    for name, peak in peaks.items():
        lights = [o for o in room.scene.objects if o.type == "LIGHT" and o["layer"] == name]
        layer = {"name": name, "file": f"light-{name}.png", "peak": round(peak, 5)}
        layer["flicker"] = FLICKER.get(name, 0.0)
        for light in lights:
            colour, energy = light.data.color, light.data.energy
            if light.data.type == "SUN":
                layer["sun"] = [round(c * energy / math.pi, 5) for c in colour]
            else:
                lamp = {
                    "at": [round(v, 4) for v in light.location],
                    "strength": [round(c * energy / (4 * math.pi**2), 5) for c in colour],
                }
                layer.setdefault("lamps", []).append(lamp)
        layers.append(layer)

    def rgb(weight):
        return list(weight) if isinstance(weight, tuple) else [weight] * 3

    moods = []
    for name, weights, air in room.moods:
        if unknown := set(weights) - set(peaks):
            sys.exit(f"error: mood {name!r} sets unknown light layers: {sorted(unknown)}")
        weights = {k: rgb(weights.get(k, 1.0)) for k in peaks}
        moods.append({"name": name, "weights": weights, "air": air})
    return {"layers": layers, "moods": moods}


def export_light(room, args):
    """Write the room under even light, and each of its lights on its own.

    colour-even.png has no sun or lamps in it. light-NAME.png says how much
    more of each colour a light gives than the even light does, so a viewer can
    multiply an evenly lit painting by any mix of the layers. The values are
    linear, and 65535 stands for the layer's `peak` in lights.json.
    """
    scene = room.scene
    out = lambda name: os.path.join(args.out, name)  # noqa: E731
    background = background_of(scene)
    colour, strength = background.inputs["Color"], background.inputs["Strength"]
    sky = tuple(colour.default_value), strength.default_value
    layers = {obj["layer"] for obj in scene.objects if obj.type == "LIGHT"}

    light_only(scene, None)
    colour.default_value, strength.default_value = (1.0, 1.0, 1.0, 1.0), 1.0
    kit.render_colour(scene, scene.camera, out("colour-even.png"), args.samples)
    even, shown = render_linear(scene, args.samples)
    peaks = {}
    for layer in ["sky", *sorted(layers)]:
        light_only(scene, layer)
        colour.default_value = sky[0]
        strength.default_value = sky[1] if layer == "sky" else 0.0
        light, _ = render_linear(scene, args.samples)
        ratio = np.where(shown[..., None] > 0.5, light / np.maximum(even, 1e-3), 0.0)
        # A few pixels of a lamp itself are far brighter than all it lights.
        peak = max(float(np.percentile(ratio, 99.9)), 1e-3)
        scaled = np.clip(np.round(ratio / peak * 65535), 0, 65535).astype(np.uint16)
        kit.write_png(out(f"light-{layer}.png"), scaled)
        peaks[layer] = peak
        print(f"light layer {layer}: peak {peak:.2f}")
    with open(out("lights.json"), "w") as f:
        json.dump(describe_light(room, peaks), f, indent=2)
        f.write("\n")


ROOMS = {
    "lounge": ("Lounge", lounge),
    "printshop": ("Print shop", printshop),
    "glasshouse": ("Glasshouse", glasshouse),
}


def describe_room(room, title):
    """What a viewer needs to know about the room besides its passes."""
    inside = {"low": (-room.x, -room.y, 0), "high": (room.x, room.y, HEIGHT)}
    return {
        "title": title,
        "doors": room.doors,
        "inside": inside,
        "weather": room.weather,
        "water": room.water,
    }


def remove_old_light(folder):
    """An export that stops half-way must not pass for a complete one, with new
    passes next to the light of an older room."""
    for name in os.listdir(folder) if os.path.isdir(folder) else ():
        ours = name in ("room.json", "lights.json", "colour-even.png")
        if ours or (name.startswith("light-") and name.endswith(".png")):
            os.remove(os.path.join(folder, name))


def main(rooms=ROOMS):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--room", choices=rooms, required=True)
    ours, rest = parser.parse_known_args(kit.script_args())
    args = kit.parse_args(rest)
    if args.demo_room:
        sys.exit("error: --demo-room is an option of export_passes.py")
    if args.overlay:
        sys.exit(0 if kit.overlay(args) else 1)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    title, build = rooms[ours.room]
    room = build(scene)
    remove_old_light(args.out)
    kit.export(args)
    with open(os.path.join(args.out, "room.json"), "w") as f:
        json.dump(describe_room(room, title), f, indent=2)
        f.write("\n")
    if not args.skip_colour:
        export_light(room, args)


if __name__ == "__main__":
    kit.run(main)
