"""Four more places for the figure to walk to, most of them outdoors.

    quay       a harbour at dusk: a jetty, a fishing boat, a beacon in the mist
    rooftop    a flat roof on a rainy night: a water tank, a skylight, puddles
    station    a platform in the fog, early: a steam train under an iron canopy
    abbey      a flooded ruin: sunbeams through stained glass, water lilies

A ladder in the print shop leads up to the rooftop, a fire escape down to the
quay. From there a road leads to the station and a boat to the abbey.

    blender --background --python tools/painted-room/places.py -- --room quay --out rooms/quay

Everything else works as in rooms.py.
"""

import math
import os
import random
import sys

from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_passes as kit  # noqa: E402
from rooms import Room, chair, crate, main, mat, spill, stained_glass  # noqa: E402

OUTDOORS = 17.0  # metres that the picture is wide


# --- Shapes -------------------------------------------------------------------------


def arch(u0, u1, low, spring, top, steps=7):
    """The outline of a window with a pointed top."""
    wide = u1 - u0
    rise = (top - spring) / math.sin(math.radians(60))
    left = []
    for i in range(steps + 1):
        a = math.radians(60) * i / steps
        left.append((u1 - wide * math.cos(a), spring + rise * math.sin(a)))
    right = [(u0 + u1 - u, v) for u, v in reversed(left[:-1])]
    return [(u0, low), *left, *right, (u1, low)]


def circle(u, v, radius, steps=28):
    turns = [2 * math.pi * i / steps for i in range(steps)]
    return [(u + radius * math.cos(a), v + radius * math.sin(a)) for a in turns]


def clipped(outline, u0, u1, v0, v1):
    """The part of a convex outline inside a rectangle."""
    for axis, limit, keep in ((0, u0, 1), (0, u1, -1), (1, v0, 1), (1, v1, -1)):
        kept = []
        for p, q in zip(outline, [*outline[1:], outline[0]]):
            a, b = keep * (p[axis] - limit), keep * (q[axis] - limit)
            if a >= 0:
                kept.append(p)
            if (a > 0 > b) or (a < 0 < b):
                t = a / (a - b)
                kept.append(tuple(p[i] + (q[i] - p[i]) * t for i in (0, 1)))
        outline = kept
    clean = [p for i, p in enumerate(outline) if math.dist(p, outline[i - 1]) > 1e-4]
    return clean if len(clean) > 2 else []


def leaded(room, name, plane, at, outline, columns, rows, colours, seed):
    """A window of stained glass, in panes of about the same size."""
    pick = random.Random(seed)
    us, vs = [p[0] for p in outline], [p[1] for p in outline]
    u0, v0 = min(us), min(vs)
    du, dv = (max(us) - u0) / columns, (max(vs) - v0) / rows
    panes, lead = room.prop(f"{name}Glass"), room.prop(f"{name}Lead")
    last = None
    for i in range(columns):
        for j in range(rows):
            colour = pick.choice([c for c in colours if c != last])
            last = colour
            cell = clipped(outline, u0 + i * du, u0 + (i + 1) * du, v0 + j * dv, v0 + (j + 1) * dv)
            if cell:
                panes.plate(cell, at - 0.01, at + 0.01, stained_glass(colour), plane=plane)
    bar = 0.022
    for i in range(1, columns):
        u = u0 + i * du
        strip = clipped(outline, u - bar, u + bar, v0, v0 + rows * dv)
        lead.plate(strip, at - 0.03, at + 0.03, mat("iron"), plane=plane)
    for j in range(1, rows):
        v = v0 + j * dv
        strip = clipped(outline, u0, u0 + columns * du, v - bar, v + bar)
        lead.plate(strip, at - 0.03, at + 0.03, mat("iron"), plane=plane)
    panes.build(room.scene)["glass"] = 1
    lead.build(room.scene)


def hull(prop, length, beam, depth, sheer, material, floor, wall=0.05, stations=15):
    """An open boat along X with its bow at +X. Its rim is `depth` above its
    keel in the middle, and higher by `sheer` at the bow."""
    rings = []
    for i in range(stations):
        s = 2 * i / (stations - 1) - 1
        full = 1 - max(s, 0) ** 2.6 if s > 0 else 1 - 0.45 * abs(s) ** 3
        half = max(beam / 2 * full, 0.03)
        rim = depth + sheer * (abs(s) ** 2.2) * (1.0 if s > 0 else 0.35)
        keel = 0.55 * depth * max(s, 0) ** 4
        x = s * length / 2
        inner = max(half - wall, 0.01)
        low = max(floor, keel + 0.04)
        rings.append(
            [
                (x, -half, rim),
                (x, -half * 0.78, keel + 0.35 * depth),
                (x, 0, keel),
                (x, half * 0.78, keel + 0.35 * depth),
                (x, half, rim),
                (x, inner, rim),
                (x, inner * 0.8, low),
                (x, -inner * 0.8, low),
                (x, -inner, rim),
            ]
        )
    n = len(rings[0])
    vertices = [p for ring in rings for p in ring]
    faces = []
    for i in range(stations - 1):
        for k in range(n):
            m = (k + 1) % n
            faces.append((i * n + k, i * n + m, (i + 1) * n + m, (i + 1) * n + k))
    faces += [tuple(reversed(range(n))), tuple((stations - 1) * n + k for k in range(n))]
    return prop.solid(vertices, faces, material)


def ring(prop, centre, radius, thick, material, axis="z", steps=20):
    """A wheel rim or a coil of rope."""
    turn = {
        "z": lambda a: Vector((math.cos(a), math.sin(a), 0)),
        "y": lambda a: Vector((math.cos(a), 0, math.sin(a))),
        "x": lambda a: Vector((0, math.cos(a), math.sin(a))),
    }[axis]
    for i in range(steps):
        a, b = (2 * math.pi * k / steps for k in (i, i + 1))
        prop.tube(
            Vector(centre) + turn(a) * radius,
            Vector(centre) + turn(b) * radius,
            thick,
            material,
            segments=8,
        )
    return prop


def rowing_boat(room, name, at, turn, z, material="blue paint"):
    wood = mat("pale wood")
    boat = room.prop(name, at, turn, z)
    hull(boat, 2.5, 1.0, 0.42, 0.14, mat(material), 0.1)
    for x in (-0.75, 0.05, 0.6):
        boat.box((x, 0, 0.3), (0.2, 0.86 - 0.35 * max(x, 0), 0.035), wood)
    for side in (-1, 1):
        boat.tube((-0.7, side * 0.2, 0.36), (0.95, side * 0.1, 0.45), 0.02, wood, segments=8)
    boat.build(room.scene)


def barrel(room, name, at, material="wood", z=0.0):
    prop = room.prop(name, at, z=z)
    for z0, z1, r0, r1 in ((0, 0.4, 0.24, 0.29), (0.4, 0.8, 0.29, 0.24)):
        prop.tube((0, 0, z0), (0, 0, z1), r0, mat(material), r1, segments=18)
    for z0 in (0.12, 0.62):
        prop.tube((0, 0, z0), (0, 0, z0 + 0.05), 0.283, mat("iron"), segments=18)
    prop.build(room.scene)


# --- A harbour at dusk --------------------------------------------------------------


def quay(scene):
    room = Room(scene, 13.0, 8.0)
    room.box("Quay", (2.65, 0, -0.3), (7.7, 8.0, 0.6), "cobbles")
    room.box("Sea", (-3.85, 0.6, -0.55), (5.3, 9.2, 0.1), "sea")
    room.water.append("Sea")
    wood, pale, iron, brass = (mat(n) for n in ("wood", "pale wood", "iron", "brass"))
    room.prop("Coping").box((-1.03, 0, -0.1425), (0.38, 8.03, 0.315), mat("stone")).build(scene)

    jetty = room.prop("Jetty").box((-3.55, 1.65, -0.06), (4.7, 1.5, 0.12), pale)
    for x in (-5.8, -4.3, -2.8):
        for y in (0.88, 2.42):
            jetty.tube((x, y, -0.6), (x, y, 0.42), 0.085, wood, segments=12)
    jetty.box((-3.55, 0.53, -0.03), (1.05, 0.74, 0.06), pale).build(scene)

    # A fishing boat with its bow to the open sea.
    boat = room.prop("FishingBoat", (-3.75, -0.85), 180, z=-0.62)
    hull(boat, 4.5, 1.75, 0.72, 0.35, mat("blue paint"), 0.3, wall=0.07)
    white, red = mat("cream paint"), mat("red paint")
    boat.box((-0.95, 0, 0.98), (1.05, 0.95, 1.4), white)
    boat.box((-0.95, 0, 1.72), (1.3, 1.15, 0.08), red)
    boat.box((-0.41, 0, 1.3), (0.03, 0.7, 0.36), mat("gold glass", 2.2, "windows"))
    boat.box((-0.95, 0.485, 1.3), (0.6, 0.03, 0.36), mat("gold glass", 2.2, "windows"))
    boat.tube((0.35, 0, 0.3), (0.35, 0, 3.75), 0.05, wood, 0.035, segments=12)
    boat.tube((0.35, 0, 1.35), (-1.65, 0, 2.3), 0.035, wood, segments=10)
    boat.tube((0.3, 0, 1.47), (-1.5, 0, 2.34), 0.1, mat("sail"), 0.07, segments=12)
    boat.tube((0.35, 0, 3.65), (2.15, 0, 1.05), 0.013, iron, segments=6)
    boat.tube((0.35, 0, 3.65), (-1.62, 0, 2.3), 0.013, iron, segments=6)
    boat.build(scene)
    catch = room.prop("Catch", (-4.75, -0.8), 12, z=-0.3)
    catch.box((0, 0, 0.13), (0.5, 0.4, 0.26), pale).box((0.12, 0.42, 0.1), (0.4, 0.32, 0.2), wood)
    catch.build(scene)
    rowing_boat(room, "RowingBoat", (-2.85, 3.15), 188, -0.66, "red paint")

    # The harbour light stands on rocks.
    pick = random.Random(3)
    rocks = room.prop("Rocks", (-5.45, 3.1), z=-0.7)
    for _ in range(15):
        a, r = pick.uniform(0, 2 * math.pi), pick.uniform(0.15, 0.72)
        size = pick.uniform(0.28, 0.52)
        rocks.box(
            (r * math.cos(a), r * math.sin(a), 0.2), (size, size * 0.8, pick.uniform(0.4, 0.8)),
            mat("stone"), turn=pick.uniform(0, 90), lean=pick.uniform(-15, 15),
        )  # fmt: skip
    rocks.build(scene)
    beacon = room.prop("Beacon", (-5.45, 3.1))
    for z0, z1, r0, r1, m in (
        (-0.3, 0.35, 0.36, 0.32, "cream paint"),
        (0.35, 0.95, 0.32, 0.28, "red paint"),
        (0.95, 1.5, 0.28, 0.25, "cream paint"),
        (1.5, 1.58, 0.36, 0.36, "iron"),
        (1.98, 2.28, 0.27, 0.03, "red paint"),
    ):
        beacon.tube((0, 0, z0), (0, 0, z1), r0, mat(m), r1, segments=18)
    beacon.build(scene)
    room.prop("BeaconLight", (-5.45, 3.1)).tube(
        (0, 0, 1.58), (0, 0, 1.98), 0.17, mat("red paint", 14.0, "beacon", (1.0, 0.20, 0.07))
    ).build(scene)
    room.lamp("LampBeacon", "beacon", (-5.05, 2.75, 1.8), 60, (1.0, 0.22, 0.08), 0.15)

    # The warehouse, with the way up to the roofs.
    door, shop = (2.3, 3.4, 0, 2.1), (4.25, 5.85, 0.95, 2.0)
    room.north, room.thickness = [door], 0.2
    gable = [(1.2, 0), (door[0], 0), (door[0], door[3]), (door[1], door[3]), (door[1], 0),
             (6.5, 0), (6.5, 2.95), (3.85, 4.2), (1.2, 2.95)]  # fmt: skip
    pane = [(shop[0], shop[2]), (shop[1], shop[2]), (shop[1], shop[3]), (shop[0], shop[3])]
    front = room.prop("Warehouse").plate(
        gable, 4.0, 4.2, mat("brick"), holes=[pane, circle(3.85, 3.3, 0.36, 20)], plane="xz"
    )
    front.box((6.4, 4.7, 1.475), (0.2, 1.0, 2.95), mat("brick")).build(scene)
    roof = [(0.95, 2.82), (3.85, 4.19), (6.75, 2.82), (6.75, 2.97), (3.85, 4.34), (0.95, 2.97)]
    room.prop("WarehouseRoof").plate(roof, 3.75, 5.2, mat("slate"), plane="xz").build(scene)
    glow = mat("gold glass", 2.6, "windows")
    room.prop("WarehouseWindows").box((5.05, 4.12, 1.475), (1.6, 0.03, 1.05), glow).tube(
        (3.85, 4.1, 3.3), (3.85, 4.13, 3.3), 0.36, glow, segments=20
    ).build(scene)
    room.window_bars("WarehouseBars", "north", shop, 4, 2, "dark wood")
    inside = room.passage("north", door, "boards", "teal plaster", depth=1.05)
    room.lamp("LampInside", "windows", inside, 45)
    sign = room.prop("HoistBeam").box((3.85, 3.72, 2.62), (0.12, 0.75, 0.12), wood)
    sign.tube((3.85, 3.45, 1.95), (3.85, 3.45, 2.56), 0.012, iron, segments=6)
    sign.tube((3.85, 3.45, 1.85), (3.85, 3.45, 1.95), 0.05, iron, segments=10).build(scene)

    lamp = room.prop("QuayLamp", (0.35, -1.25))
    lamp.tube((0, 0, 0), (0, 0, 0.3), 0.12, iron, 0.07).tube((0, 0, 0.3), (0, 0, 2.6), 0.045, iron)
    lamp.tube((0, 0, 2.6), (0, 0, 2.66), 0.17, iron).tube(
        (0, 0, 2.98), (0, 0, 3.16), 0.21, iron, 0.04
    )
    lamp.build(scene)
    room.prop("QuayLampGlass", (0.35, -1.25)).tube(
        (0, 0, 2.66), (0, 0, 2.98), 0.13, mat("paper", 11.0, "lamp"), 0.16
    ).build(scene)
    room.lamp("LampQuay", "lamp", (0.35, -1.25, 2.55), 170)

    for i, y in enumerate((-2.7, 3.35)):
        room.prop(f"Bollard{i}", (-0.75, y)).tube((0, 0, 0), (0, 0, 0.36), 0.13, iron, 0.1).tube(
            (0, 0, 0.36), (0, 0, 0.46), 0.18, iron, 0.15
        ).build(scene)
    rope = room.prop("Rope", (0.15, -3.1))
    for i in range(4):
        ring(rope, (0, 0, 0.045 + i * 0.07), 0.3 - 0.03 * i, 0.042, mat("ochre"))
    rope.build(scene)
    crate(room, "CrateLarge", (5.75, 3.3), 0.8, 4)
    crate(room, "CrateSmall", (5.7, 3.28), 0.5, -16, z=0.8)
    crate(room, "CrateFish", (5.95, 2.45), 0.55, 20)
    barrel(room, "BarrelA", (1.35, 3.55))
    barrel(room, "BarrelB", (0.72, 3.3), "red paint")
    barrel(room, "BarrelC", (4.75, 3.6))

    rack = room.prop("NetRack", (4.9, -0.95), 12)
    for x in (-0.95, 0.95):
        rack.tube((x, -0.3, 0), (x, 0, 1.8), 0.035, pale, segments=8)
        rack.tube((x, 0.3, 0), (x, 0, 1.8), 0.035, pale, segments=8)
    rack.tube((-1.1, 0, 1.8), (1.1, 0, 1.8), 0.035, pale, segments=8).build(scene)
    net = room.prop("Net", (4.9, -0.95), 12)
    sag = [(-0.9, 1.76), (0.9, 1.76), (0.86, 0.75), (0.5, 0.5), (0.1, 0.72), (-0.35, 0.42),
           (-0.8, 0.7)]  # fmt: skip
    net.plate(sag, -0.03, 0.03, mat("copper"), plane="xz")
    for x, z in ((0.86, 0.75), (0.5, 0.5), (0.1, 0.72), (-0.35, 0.42), (-0.8, 0.7)):
        net.box((x, 0, z), (0.1, 0.1, 0.1), mat("sail"))
    net.build(scene)
    pots = room.prop("LobsterPots", (3.6, -3.35), 8)
    for x, z in ((-0.42, 0), (0.42, 0), (0, 0.42)):
        half = [(-0.36, z), (0.36, z), (0.36, z + 0.2), (0.2, z + 0.4), (-0.2, z + 0.4),
                (-0.36, z + 0.2)]  # fmt: skip
        pots.plate([(u + x, v) for u, v in half], -0.27, 0.27, mat("pale wood"), plane="xz")
        for y in (-0.275, 0, 0.275):
            hoop = [(u * 1.05 + x, z + (v - z) * 1.03) for u, v in half]
            pots.plate(hoop, y - 0.02, y + 0.02, wood, plane="xz")
    pots.build(scene)
    anchor = room.prop("Anchor", (2.15, -2.3), 30)
    anchor.tube((-0.5, 0, 0.1), (0.55, 0, 0.12), 0.04, iron, segments=10)
    for side in (-1, 1):
        anchor.tube((-0.5, 0, 0.1), (-0.25, side * 0.42, 0.1), 0.045, iron, 0.02, segments=10)
    anchor.tube((0.4, -0.3, 0.12), (0.4, 0.3, 0.12), 0.028, iron, segments=8)
    ring(anchor, (0.64, 0, 0.12), 0.08, 0.02, iron, steps=12).build(scene)

    spill(room, "PuddleLamp", (1.75, 0.35), (0.95, 0.55), "water", 5)
    spill(room, "PuddleDoor", (3.45, 1.75), (0.6, 0.36), "water", 8)
    spill(room, "PuddleEdge", (1.1, -2.95), (0.5, 0.3), "water", 11)

    room.threshold("east", (-2.65, -1.55), "cobbles")
    room.sun((-0.86, -0.24, 0.30), 5.5, (1.0, 0.42, 0.16), angle=1.5)
    room.sky((0.34, 0.32, 0.62), 0.5)
    room.door("rooftop", (2.85, 4.2), (0, 1))
    room.door("station", (6.7, -2.1), (1, 0))
    room.door("abbey", (-3.55, 0.6), (0, -1), width=1.0, by=["FishingBoat", "Catch"])
    room.falls("rain", (-room.x, -room.y, 0), (room.x, room.y, 3.4))
    room.mood("Dusk", dict(haze=0.6, fog=0.12), lamp=0.8, windows=0.8)
    room.mood(
        "Mist", dict(haze=1.0, fog=0.8), sun=(0.10, 0.10, 0.16), sky=(1.0, 1.25, 1.0), lamp=1.2
    )
    room.mood("Rainy night", dict(rain=0.9, haze=0.8), sun=0, sky=0.35)
    room.camera(18.2)
    return room


# --- A roof on a rainy night ----------------------------------------------------------


def rooftop(scene):
    room = Room(scene, 9.2, 7.2)
    room.box("Roof", (0, 0, -0.05), (9.2, 7.2, 0.1), "roofing")
    room.box("House", (0, 0, -0.55), (9.2, 7.2, 0.9), "brick")
    iron, steel, wood = mat("iron"), mat("steel"), mat("wood")
    brick, stone = mat("brick"), mat("stone")
    kerb = room.prop("Parapet")
    for x0, x1, y0, y1, high in (
        (-4.6, -4.4, -3.4, 3.4, 0.42),
        (-4.6, 4.6, 3.4, 3.6, 0.42),
        (-4.6, 4.6, -3.6, -3.4, 0.2),
        (4.4, 4.6, -3.4, -2.3, 0.2),
        (4.4, 4.6, -1.2, 3.4, 0.2),
    ):
        middle, size = ((x0 + x1) / 2, (y0 + y1) / 2), (x1 - x0, y1 - y0)
        kerb.box((*middle, high / 2), (*size, high), brick)
        kerb.box((*middle, high + 0.025), (*size, 0.05), stone)
    kerb.build(scene)

    # The head of the stairs, up from the print shop.
    hut = room.prop("StairHead")
    front = [(2.3, 0), (2.72, 0), (2.72, 2.0), (3.93, 2.0), (3.93, 0), (4.3, 0), (4.3, 2.4),
             (2.3, 2.4)]  # fmt: skip
    hut.plate(front, 1.85, 2.0, brick, plane="xz")
    hut.box((4.225, 2.7, 1.2), (0.15, 1.4, 2.4), brick)
    hut.box((2.375, 2.7, 1.2), (0.15, 1.4, 2.4), mat("teal plaster"))
    hut.box((3.3, 3.32, 1.2), (1.98, 0.14, 2.38), mat("teal plaster")).build(scene)
    room.prop("StairHeadRoof").box(
        (3.3, 2.6, 2.46), (2.3, 1.85, 0.12), mat("copper"), lean=-3
    ).build(scene)
    room.lamp("LampStairs", "doors", (3.32, 2.75, 1.85), 60)
    vane = room.prop("Vane", (3.9, 3.05), z=2.5).tube((0, 0, 0), (0, 0, 1.0), 0.022, iron)
    vane.tube((-0.36, 0, 0.72), (0.36, 0, 0.72), 0.015, iron, segments=8)
    vane.tube((0, -0.3, 0.6), (0, 0.3, 0.6), 0.015, iron, segments=8)
    bird = [(-0.3, 0.98), (-0.16, 1.02), (0.05, 0.98), (0.14, 1.2), (0.26, 1.16), (0.18, 0.95),
            (0.02, 0.84), (-0.16, 0.88), (-0.34, 1.16)]  # fmt: skip
    vane.plate(bird, -0.015, 0.015, mat("brass"), plane="xz").build(scene)

    # The water tank.
    legs = room.prop("TankLegs", (-2.85, 1.85), 12)
    for x in (-0.62, 0.62):
        for y in (-0.62, 0.62):
            legs.tube((x * 1.1, y * 1.1, 0), (x, y, 1.35), 0.05, iron, segments=8)
    for a, b in (((-0.66, -0.66), (0.62, -0.62)), ((0.66, -0.66), (0.62, 0.62))):
        legs.tube((*a, 0.15), (*b, 1.3), 0.02, iron, segments=6)
        legs.tube((*b, 0.15), (*a, 1.3), 0.02, iron, segments=6)
    legs.box((0, 0, 1.39), (1.75, 1.75, 0.08), iron).build(scene)
    tank = room.prop("Tank", (-2.85, 1.85)).tube(
        (0, 0, 1.43), (0, 0, 2.95), 0.86, wood, 0.8, segments=28
    )
    for z in (1.6, 2.0, 2.4, 2.8):
        tank.tube((0, 0, z), (0, 0, z + 0.05), 0.87 - 0.04 * (z - 1.43), iron, segments=28)
    tank.build(scene)
    room.prop("TankRoof", (-2.85, 1.85)).tube(
        (0, 0, 2.95), (0, 0, 3.5), 0.95, mat("copper"), 0.04, segments=28
    ).build(scene)

    # The skylight of the print shop.
    light = room.prop("Skylight", (0.55, -0.75), 0)
    light.box((0, 0, 0.16), (2.1, 1.4, 0.32), iron)
    for i in range(6):
        x = -0.98 + i * 0.392
        for side in (-1, 1):
            light.tube((x, side * 0.64, 0.33), (x, 0, 0.8), 0.022, iron, segments=6)
    light.tube((-1.0, 0, 0.81), (1.0, 0, 0.81), 0.03, iron, segments=8).build(scene)
    room.prop("SkylightGlass", (0.55, -0.75)).plate(
        [(-0.63, 0.32), (0.63, 0.32), (0, 0.79)], -0.97, 0.97,
        mat("gold glass", 5.0, "skylight"), plane="yz",
    ).build(scene)  # fmt: skip
    room.lamp("LampSkylight", "skylight", (0.55, -0.75, 1.25), 70, radius=0.3)

    stack = room.prop("Chimney", (-0.35, 2.95)).box((0, 0, 0.75), (1.15, 0.55, 1.5), brick)
    stack.box((0, 0, 1.54), (1.27, 0.67, 0.1), stone)
    for x in (-0.36, 0, 0.36):
        stack.tube((x, 0, 1.59), (x, 0, 2.0), 0.13, mat("terracotta"), 0.1)
    stack.build(scene)
    duct = room.prop("Duct", (-1.65, -2.75)).box((0, 0, 0.38), (1.5, 0.66, 0.5), steel)
    for x in (-0.6, 0.6):
        duct.box((x, 0, 0.065), (0.12, 0.6, 0.13), iron)
    duct.tube((0.75, 0, 0.42), (1.0, 0, 0.42), 0.27, steel, segments=20)
    duct.tube((-0.45, 0, 0.6), (-0.45, 0, 1.15), 0.13, steel)
    duct.tube((-0.45, 0, 1.22), (-0.45, 0, 1.34), 0.24, steel, 0.03).build(scene)

    line = room.prop("WashingLine")
    for y in (-2.35, 0.35):
        line.tube((-3.55, y, 0), (-3.55, y, 2.05), 0.035, wood, segments=8)
        line.tube((-3.55, y - 0.25, 1.95), (-3.55, y + 0.25, 1.95), 0.025, wood, segments=8)
    line.tube((-3.55, -2.35, 1.97), (-3.55, 0.35, 1.97), 0.01, iron, segments=6).build(scene)
    wash = room.prop("Washing")
    for y, wide, high, m in (
        (-1.72, 0.8, 1.1, "paper"),
        (-0.86, 0.62, 0.75, "red cloth"),
        (-0.12, 0.6, 1.0, "blue cloth"),
    ):
        hem = [(y - wide / 2, 1.96), (y + wide / 2, 1.96), (y + wide * 0.46, 1.96 - high),
               (y, 1.99 - high), (y - wide * 0.52, 1.94 - high)]  # fmt: skip
        wash.plate(hem, -3.565, -3.535, mat(m), plane="yz")
    wash.build(scene)

    # Someone was watching the stars before the rain came.
    chair(room, "RoofChair", (-1.35, -0.75), 140, "red paint")
    scope = room.prop("Telescope", (-1.95, -0.3), 125)
    for i in range(3):
        a = 2 * math.pi * i / 3
        foot = (0.36 * math.cos(a), 0.36 * math.sin(a), 0)
        scope.tube(foot, (0, 0, 1.05), 0.02, wood, segments=8)
    scope.tube((-0.34, 0, 0.98), (0.34, 0, 1.32), 0.06, mat("brass"), 0.075)
    scope.tube((-0.46, 0, 0.92), (-0.34, 0, 0.98), 0.035, iron).build(scene)
    brolly = room.prop("Umbrella", (3.1, -2.75), 24)
    brolly.tube((0, 0, 0.55), (0.3, 0, 0.84), 0.62, mat("red cloth"), 0.02, segments=10)
    brolly.tube((-0.36, 0, 0.2), (0.38, 0, 0.92), 0.015, wood, segments=8).build(scene)

    # The neighbours.
    west = room.prop("HouseWest").plate(
        [(-6.7, -1.0), (-5.35, -1.0), (-5.35, -0.45), (-6.02, 0.3), (-6.7, -0.45)],
        -3.6, 3.6, mat("slate"), plane="xz",
    )  # fmt: skip
    west.box((-6.02, 1.0, 0.45), (0.5, 0.7, 1.1), brick)
    for y in (0.82, 1.18):
        west.tube((-6.02, y, 1.0), (-6.02, y, 1.3), 0.1, mat("terracotta"))
    west.box((-5.62, -1.5, -0.1), (0.5, 0.9, 0.6), mat("cream paint"))
    west.box((-5.66, -1.5, 0.24), (0.66, 1.06, 0.08), mat("slate")).build(scene)
    glow = mat("gold glass", 3.0, "windows")
    room.prop("DormerWindow").box((-5.365, -1.5, -0.08), (0.02, 0.6, 0.36), glow).build(scene)
    north = room.prop("HouseNorth").box((-1.5, 5.3, 0.05), (6.2, 0.8, 2.1), mat("blue concrete"))
    north.box((-1.5, 5.3, 1.13), (6.4, 1.0, 0.1), stone).build(scene)
    lit = room.prop("NorthWindows")
    dark = room.prop("NorthWindowsDark")
    for i, x in enumerate((-4.05, -3.05, -2.05, -1.05, -0.05, 0.95)):
        which, m = (dark, mat("street")) if i in (1, 4) else (lit, glow)
        which.box((x, 4.89, 0.42), (0.5, 0.03, 0.72), m)
    lit.build(scene)
    dark.build(scene)
    room.lamp("LampNeighbours", "windows", (-2.2, 4.3, 0.75), 35, radius=0.3)

    room.threshold("east", (-2.3, -1.2), "iron")
    rail = room.prop("FireEscape")
    for y in (-2.27, -1.23):
        for x in (4.7, 5.25):
            rail.tube((x, y, 0), (x, y, 0.95), 0.022, iron, segments=8)
        rail.tube((4.62, y, 0.95), (5.28, y, 0.95), 0.022, iron, segments=8)
        rail.tube((4.62, y, 0.5), (5.28, y, 0.5), 0.015, iron, segments=8)
    rail.build(scene)

    spill(room, "PuddleFront", (0.1, -2.35), (0.85, 0.5), "water", 5)
    spill(room, "PuddleRight", (2.75, -1.35), (0.95, 0.55), "water", 8)
    spill(room, "PuddleBack", (0.65, 1.55), (0.85, 0.45), "water", 11)
    spill(room, "PuddleTank", (-1.75, 0.45), (0.5, 0.32), "water", 14)

    room.sun((-0.36, 0.42, 0.83), 1.5, (0.35, 0.55, 1.0), angle=1.0)
    room.sky((0.11, 0.18, 0.40), 0.5)
    room.door("printshop", (3.32, 2.35), (0, 1), width=1.2)
    room.door("quay", (4.8, -1.75), (1, 0), by=["FireEscape"])
    room.falls("rain", (-room.x, -room.y, 0), (room.x, room.y, 3.4))
    room.mood("Rain", dict(rain=1.0, haze=0.7))
    room.mood("Moonlight", dict(haze=0.6), sky=1.5, sun=2.4, windows=0.5)
    room.mood("Grey dawn", dict(rain=0.4, haze=0.5), sun=0, sky=(7.0, 4.8, 3.0), doors=0.4,
              skylight=0.35, windows=0.2)  # fmt: skip
    room.camera(OUTDOORS)
    return room


# --- A station in the fog ----------------------------------------------------------------


def station(scene):
    room = Room(scene, 11.2, 6.8)
    track, bed = 1.9, -0.7
    room.box("Platform", (0, -1.5, -0.425), (11.2, 3.8, 0.85), "flagstones")
    room.box("TrackBed", (0, track, bed - 0.075), (11.2, 3.0, 0.15), "gravel")
    room.prop("PlatformEdge").box((0, 0.27, 0), (11.2, 0.26, 0.03), mat("cream paint")).build(scene)
    iron, steel, brass, wood = (mat(n) for n in ("iron", "steel", "brass", "wood"))
    rails = room.prop("Rails")
    for i in range(19):
        rails.box((-5.4 + i * 0.6, track, bed + 0.04), (0.24, 2.3, 0.08), wood)
    for y in (track - 0.72, track + 0.72):
        rails.box((0, y, bed + 0.13), (11.2, 0.07, 0.11), steel)
    rails.build(scene)
    on_rail = bed + 0.185

    # The last carriage, with one door open.
    paint, trim = mat("green paint"), mat("cream paint")
    south = track - 1.02
    car = room.prop("Carriage")
    openings = [(-5.05, -4.4), (-4.15, -3.5), (-3.25, -2.6)]
    side = [(-5.5, -0.12), (-2.05, -0.12), (-2.05, 1.55), (-1.4, 1.55), (-1.4, -0.12),
            (-1.05, -0.12), (-1.05, 1.75), (-5.5, 1.75)]  # fmt: skip
    holes = [[(a, 0.75), (b, 0.75), (b, 1.42), (a, 1.42)] for a, b in openings]
    car.plate(side, south, south + 0.08, paint, holes=holes, plane="xz")
    car.box((-3.275, track + 0.98, 0.815), (4.45, 0.08, 1.87), trim)
    car.box((-3.275, track, -0.16), (4.45, 2.04, 0.1), wood)
    for x in (-5.46, -1.09):
        car.box((x, track, 0.815), (0.08, 1.9, 1.87), paint)
    car.box((-3.78, south - 0.012, 0.62), (3.44, 0.03, 0.05), trim)
    for x in (-4.75, -4.05, -2.45, -1.75):
        for y in (track - 0.72, track + 0.72):
            car.tube((x, y - 0.05, on_rail + 0.26), (x, y + 0.05, on_rail + 0.26), 0.26, iron)
    car.build(scene)
    for i, (a, b) in enumerate(openings):
        seat = room.prop(f"Seat{i}").box(
            ((a + b) / 2, track + 0.35, 0.35), (0.3, 1.0, 0.9), mat("red cloth")
        )
        seat.build(scene)
    bow = [(-1.13, 1.7), (1.13, 1.7)]
    bow += [(1.13 * math.cos(a), 1.75 + 0.42 * math.sin(a)) for a in
            (math.pi * i / 10 for i in range(11))]  # fmt: skip
    room.prop("CarriageRoof").plate(
        [(track + u, v) for u, v in bow], -5.6, -0.95, mat("slate"), plane="yz"
    ).build(scene)
    for i, x in enumerate((-4.3, -2.2)):
        room.lamp(f"LampCarriage{i}", "windows", (x, track - 0.35, 1.5), 90)

    # The engine and its tender.
    engine = room.prop("Engine")
    engine.box((-0.2, track, 0.32), (1.25, 1.8, 0.95), iron)
    engine.box((-0.2, track, -0.2), (1.35, 1.6, 0.12), mat("red paint"))
    engine.box((3.15, track, 0.1), (4.1, 1.9, 0.09), iron)
    engine.box((3.3, track, -0.12), (3.9, 0.9, 0.34), iron)
    boiler = 0.92
    engine.tube((1.9, track, boiler), (4.45, track, boiler), 0.62, mat("green paint"), segments=28)
    engine.tube((4.45, track, boiler), (5.05, track, boiler), 0.66, iron, segments=28)
    engine.tube((5.05, track, boiler), (5.1, track, boiler), 0.52, iron, segments=28)
    for x in (2.05, 2.85, 3.65, 4.42):
        engine.tube((x, track, boiler), (x + 0.06, track, boiler), 0.64, brass, segments=28)
    engine.tube((4.72, track, 1.5), (4.72, track, 2.1), 0.15, iron, 0.2)
    engine.tube((4.72, track, 2.1), (4.72, track, 2.16), 0.24, iron)
    engine.tube((3.4, track, 1.4), (3.4, track, 1.72), 0.24, brass).tube(
        (3.4, track, 1.72), (3.4, track, 1.86), 0.24, brass, 0.08
    )
    engine.tube((2.5, track, 1.45), (2.5, track, 1.75), 0.1, brass, 0.07)
    cab = [(1.0, 0.14), (1.95, 0.14), (1.95, 1.95), (0.85, 1.95), (0.85, 1.0), (1.0, 0.85)]
    look_out = [(1.15, 1.05), (1.72, 1.05), (1.72, 1.65), (1.15, 1.65)]
    for y in (track - 0.92, track + 0.84):
        engine.plate(cab, y, y + 0.08, mat("green paint"), holes=[look_out], plane="xz")
    engine.box((1.9, track, 1.05), (0.08, 1.7, 1.8), mat("green paint"))
    engine.box((1.36, track, 2.0), (1.3, 2.1, 0.09), iron)
    for x, r in ((2.35, 0.5), (3.42, 0.5), (4.35, 0.3), (4.98, 0.3), (-0.55, 0.33), (0.2, 0.33)):
        for y in (track - 0.72, track + 0.72):
            engine.tube((x, y - 0.06, on_rail + r), (x, y + 0.06, on_rail + r), r, iron,
                        segments=24)  # fmt: skip
            front = y - 0.075 if y < track else y + 0.06
            engine.tube((x, front, on_rail + r), (x, front + 0.015, on_rail + r), r * 0.82,
                        mat("red paint"), segments=24)  # fmt: skip
            engine.tube((x, front - 0.02, on_rail + r), (x, front + 0.03, on_rail + r), r * 0.2,
                        steel)  # fmt: skip
    engine.box((3.05, track - 0.86, on_rail + 0.36), (1.75, 0.05, 0.09), steel)
    engine.box((4.35, track - 0.86, 0.0), (0.75, 0.3, 0.32), iron)
    engine.box((5.28, track, -0.08), (0.12, 2.0, 0.26), mat("red paint"))
    for y in (track - 0.65, track + 0.65):
        engine.tube((5.34, y, -0.06), (5.5, y, -0.06), 0.06, steel).tube(
            (5.5, y, -0.06), (5.54, y, -0.06), 0.15, steel
        )
    engine.build(scene)
    coal, pick = room.prop("Coal"), random.Random(2)
    for _ in range(26):
        size = pick.uniform(0.18, 0.34)
        coal.box(
            (pick.uniform(-0.62, 0.24), track + pick.uniform(-0.65, 0.65), 0.82),
            (size, size * 0.8, size), mat("coal"), pick.uniform(0, 90), pick.uniform(-30, 30),
        )  # fmt: skip
    coal.build(scene)
    room.prop("HeadLampCase").tube((4.98, track, 1.72), (5.2, track, 1.72), 0.15, brass).build(
        scene
    )
    room.prop("HeadLamp").tube(
        (5.2, track, 1.72), (5.22, track, 1.72), 0.12, mat("paper", 18.0, "headlamp")
    ).build(scene)
    room.lamp("LampHead", "headlamp", (5.5, track - 0.05, 1.72), 70, (1.0, 0.78, 0.45))
    room.lamp("LampFire", "fire", (1.45, track - 0.1, 0.75), 28, (1.0, 0.32, 0.08))

    # The canopy is cut open like the rooms: only its iron frame is left.
    canopy, line = room.prop("Canopy"), -1.45
    for x in (-4.4, -1.4, 1.6, 4.6):
        canopy.tube((x, line, 0), (x, line, 0.4), 0.13, iron, 0.09)
        canopy.tube((x, line, 0.4), (x, line, 2.85), 0.06, iron)
        canopy.tube((x, line, 2.1), (x, line, 2.2), 0.1, iron)
        canopy.box((x, line, 2.92), (0.08, 3.2, 0.1), iron)
        for way in (-1, 1):
            last = None
            for i in range(8):
                a = math.radians(90 * i / 7)
                point = (x, line + way * 1.1 * (1 - math.cos(a)), 2.1 + 0.77 * math.sin(a))
                if last:
                    canopy.tube(last, point, 0.022, iron, segments=6)
                last = point
    canopy.box((0.1, line, 2.92), (9.4, 0.1, 0.12), iron)
    for way in (-1.6, 1.6):
        canopy.box((0.1, line + way, 2.94), (9.4, 0.06, 0.16), mat("cream paint"))
    canopy.build(scene)
    for i, x in enumerate((-2.9, 3.1)):
        room.prop(f"LampRod{i}", (x, line)).tube((0, 0, 2.5), (0, 0, 2.87), 0.015, iron).tube(
            (0, 0, 2.42), (0, 0, 2.5), 0.16, iron, 0.04
        ).build(scene)
        globe = room.prop(f"LampGlobe{i}", (x, line))
        for z0, z1, r0, r1 in ((2.12, 2.2, 0.07, 0.15), (2.2, 2.32, 0.15, 0.15),
                               (2.32, 2.42, 0.15, 0.09)):  # fmt: skip
            globe.tube((0, 0, z0), (0, 0, z1), r0, mat("paper", 9.0, "lamp"), r1)
        globe.build(scene)
        room.lamp(f"LampPlatform{i}", "lamp", (x, line, 2.02), 95, (1.0, 0.68, 0.36))
    clock = room.prop("Clock", (0.1, line)).tube((0, 0, 2.6), (0, 0, 2.87), 0.02, iron)
    clock.tube((0, -0.09, 2.27), (0, 0.09, 2.27), 0.36, iron, segments=28).build(scene)
    room.prop("ClockFace", (0.1, line)).tube(
        (0, -0.1, 2.27), (0, -0.095, 2.27), 0.31, mat("paper", 1.6, "lamp"), segments=28
    ).build(scene)
    hands = room.prop("ClockHands", (0.1, line)).box((0.05, -0.108, 2.33), (0.03, 0.01, 0.2), iron,
                                                     lean=0)  # fmt: skip
    hands.box((-0.09, -0.108, 2.27), (0.24, 0.01, 0.025), iron).build(scene)

    for i, (x, turn) in enumerate(((-2.9, 0), (3.1, 0))):
        bench = room.prop(f"Bench{i}", (x, -2.75), turn + 180)
        for y in (-0.16, 0, 0.16):
            bench.box((0, y, 0.45), (1.7, 0.13, 0.04), wood)
        for z in (0.66, 0.84):
            bench.box((0, 0.27, z), (1.7, 0.03, 0.13), wood)
        for u in (-0.7, 0.7):
            bench.box((u, 0, 0.215), (0.06, 0.42, 0.43), iron)
            bench.box((u, 0.24, 0.65), (0.06, 0.04, 0.5), iron)
        bench.build(scene)
    cart = room.prop("LuggageCart", (0.45, -2.6), 14).box((0, 0, 0.36), (1.3, 0.75, 0.07), wood)
    for x in (-0.42, 0.42):
        for y in (-0.36, 0.36):
            cart.tube((x, y - 0.03, 0.17), (x, y + 0.03, 0.17), 0.17, iron)
    cart.tube((0.62, 0, 0.4), (1.0, 0, 0.95), 0.025, iron, segments=8)
    cart.tube((1.0, -0.2, 0.95), (1.0, 0.2, 0.95), 0.025, iron, segments=8).build(scene)
    bags = room.prop("Luggage", (0.45, -2.6), 14, z=0.395)
    bags.box((-0.25, 0, 0.17), (0.7, 0.5, 0.34), mat("sail")).box(
        (-0.27, 0, 0.46), (0.55, 0.4, 0.24), mat("blue cloth"), turn=7
    )
    bags.box((0.36, 0.04, 0.22), (0.3, 0.52, 0.44), mat("ochre")).build(scene)
    churns = room.prop("MilkChurns", (4.95, -0.35))
    for x, y in ((0, 0), (-0.42, 0.06)):
        churns.tube((x, y, 0), (x, y, 0.5), 0.17, steel).tube(
            (x, y, 0.5), (x, y, 0.64), 0.17, steel, 0.09
        )
        churns.tube((x, y, 0.64), (x, y, 0.74), 0.12, steel)
    churns.build(scene)
    board = room.prop("NoticeBoard", (-4.75, -2.95), 180)
    for x in (-0.5, 0.5):
        board.box((x, 0, 0.85), (0.07, 0.07, 1.7), wood)
    board.box((0, 0, 1.25), (1.1, 0.06, 0.8), mat("green paint")).build(scene)

    signal = room.prop("Signal", (5.45, 3.2), z=bed).tube((0, 0, 0), (0, 0, 3.6), 0.06, iron)
    signal.box((-0.42, -0.06, 3.35), (0.85, 0.04, 0.2), mat("red paint"))
    signal.box((-0.68, -0.085, 3.35), (0.12, 0.02, 0.2), mat("cream paint")).build(scene)
    room.prop("SignalLight", (5.45, 3.2), z=bed).tube(
        (0, -0.16, 3.05), (0, -0.05, 3.05), 0.09, mat("red paint", 16.0, "signal", (1.0, 0.1, 0.04))
    ).build(scene)
    room.lamp("LampSignal", "signal", (5.4, 2.85, 2.35), 14, (1.0, 0.12, 0.05))

    spill(room, "PuddlePlatform", (1.75, -0.55), (0.75, 0.34), "water", 5)
    spill(room, "PuddleBench", (-1.6, -2.15), (0.5, 0.28), "water", 8)
    room.threshold("west", (-1.35, -0.25), "flagstones")
    room.sun((0.46, -0.66, 0.42), 2.0, (1.0, 0.80, 0.58), angle=4.0)
    room.sky((0.60, 0.68, 0.82), 0.6)
    room.door("quay", (-5.8, -0.8), (-1, 0))
    room.falls("rain", (-room.x, -room.y, 0), (room.x, room.y, 3.2))
    room.mood("Fog", dict(haze=0.8, fog=0.55), sun=0.12, lamp=0.6, windows=0.6)
    room.mood(
        "First sun",
        dict(haze=0.4, fog=0.12),
        sun=(2.0, 1.4, 0.8),
        sky=(0.7, 0.68, 0.8),
        lamp=0,
        windows=0.2,
    )
    room.mood(
        "Night train",
        dict(haze=0.6, fog=0.25),
        sun=0,
        sky=(0.10, 0.15, 0.34),
        lamp=0.3,
        windows=0.45,
    )
    room.camera(OUTDOORS)
    return room


# --- A drowned abbey ------------------------------------------------------------------------


def abbey(scene):
    room = Room(scene, 8.2, 6.8)
    x, y = room.x, room.y
    stone, lime = mat("stone"), mat("limestone")
    shore = [(0.6, -y), (0.35, -2.75), (1.05, -2.35), (1.0, -1.05), (1.95, -0.85), (1.9, -0.05),
             (2.9, 0.15), (3.05, 0.9), (x, 1.1)]  # fmt: skip
    crypt = [(-2.3, -1.55), (-2.05, -2.1), (-1.4, -2.25), (-0.85, -1.9), (-0.8, -1.35),
             (-1.3, -1.0), (-1.95, -1.05)]  # fmt: skip
    floor = [(-x, -y), *shore, (x, y), (-x, y)]
    room.prop("Floor").plate(floor, -0.5, 0.0, mat("flagstones"), holes=[crypt]).build(scene)
    room.prop("Water").plate([*shore, (x, -y)], -0.5, -0.2, mat("sea")).build(scene)
    room.prop("CryptWater").plate(crypt, -0.5, -0.24, mat("sea")).build(scene)
    room.water += ["Water", "CryptWater"]

    # Two walls, broken off at the top, with what is left of their windows.
    rose = circle(0.1, 2.95, 1.05)
    lancets = [arch(u - 0.52, u + 0.52, 0.95, 2.75, 3.65) for u in (-2.75, -0.95)]
    open_arch = arch(0.4, 1.35, 0.95, 2.0, 2.75)
    west_lancet = arch(2.0, 2.85, 1.1, 2.6, 3.4)
    west_open = arch(-2.75, -1.95, 1.0, 1.7, 2.3)
    west_top = [(3.7, 4.55), (2.9, 4.6), (2.55, 4.35), (1.5, 4.5), (0.9, 4.3), (-0.3, 4.45),
                (-1.1, 4.1), (-1.35, 3.5), (-1.9, 3.3), (-2.3, 2.75), (-3.05, 2.6),
                (-y, 1.7)]  # fmt: skip
    north_top = [(-x - 0.3, 4.55), (-3.3, 4.5), (-2.1, 4.2), (-1.7, 4.4), (-0.4, 4.15), (0.0, 3.5),
                 (0.7, 3.3), (1.7, 3.05), (1.95, 2.3), (2.6, 2.0), (2.95, 1.2), (3.6, 1.05),
                 (x, 0.55)]  # fmt: skip
    room.prop("WallWest").plate(
        [(-y, 0), (y + 0.3, 0), *west_top], -x - 0.3, -x, lime,
        holes=[rose, west_lancet, west_open], plane="yz",
    ).build(scene)  # fmt: skip
    room.prop("WallNorth").plate(
        [(x, 0), (-x - 0.3, 0), *north_top], y, y + 0.3, lime,
        holes=[*lancets, open_arch], plane="xz",
    ).build(scene)  # fmt: skip
    cool = ["blue glass", "violet glass", "green glass", "red glass"]
    warm = ["gold glass", "red glass", "blue glass"]
    leaded(room, "RoseWindow", "yz", -x - 0.15, rose, 6, 6, [*warm, "violet glass"], 7)
    leaded(room, "WestLancet", "yz", -x - 0.15, west_lancet, 2, 6, cool, 3)
    leaded(room, "NorthLancetA", "xz", y + 0.15, lancets[0], 3, 7, warm, 5)
    leaded(room, "NorthLancetB", "xz", y + 0.15, lancets[1], 3, 7, cool, 9)
    tracery = room.prop("RoseTracery")
    for i in range(8):
        a = math.pi * i / 4
        tip = (-x - 0.1, 0.1 + 1.05 * math.cos(a), 2.95 + 1.05 * math.sin(a))
        hub = (-x - 0.1, 0.1 + 0.34 * math.cos(a), 2.95 + 0.34 * math.sin(a))
        tracery.tube(hub, tip, 0.045, lime, segments=8)
    ring(tracery, (-x - 0.1, 0.1, 2.95), 0.34, 0.05, lime, "x")
    ring(tracery, (-x - 0.02, 0.1, 2.95), 1.1, 0.07, lime, "x", 28).build(scene)
    room.north = [(0.4, 1.35, 0.95, 2.75)]
    room.west = [(-2.75, -1.95, 1.0, 2.3)]
    room.outside("OutsideGrass", "moss")

    def column(name, at, high, whole=True):
        prop = room.prop(name, at).box((0, 0, 0.11), (0.78, 0.78, 0.22), lime)
        prop.tube((0, 0, 0.22), (0, 0, 0.36), 0.36, lime, 0.29, segments=20)
        prop.tube((0, 0, 0.36), (0, 0, high), 0.26, lime, 0.24, segments=20)
        if whole:
            prop.tube((0, 0, high), (0, 0, high + 0.25), 0.25, lime, 0.4, segments=20)
            prop.box((0, 0, high + 0.33), (0.84, 0.84, 0.16), lime)
        else:
            prop.tube((0.03, 0.02, high), (0.09, 0.05, high + 0.3), 0.2, lime, 0.06, segments=7)
        prop.build(scene)

    column("ColumnBack", (-1.75, 1.15), 3.1)
    column("ColumnRight", (0.95, 1.05), 2.5, whole=False)
    column("ColumnFront", (-0.3, -2.75), 1.15, whole=False)
    ruin = room.prop("Drums", (-0.35, -0.35), 28)
    ruin.tube((-0.1, 0, 0.25), (0.62, 0, 0.25), 0.25, lime, segments=20)
    ruin.box((-0.55, 0.32, 0.13), (0.45, 0.34, 0.26), lime, turn=20).build(scene)
    sunk = room.prop("SunkenColumn", (3.62, -1.35), 78, z=-0.24)
    sunk.tube((-0.7, 0, 0.12), (0.75, 0, 0.26), 0.25, lime, segments=20)
    sunk.tube((0.75, 0, 0.26), (0.95, 0, 0.28), 0.25, lime, 0.38, segments=20).build(scene)

    altar = room.prop("Altar", (-2.95, 2.55)).box((0, 0, 0.06), (1.95, 1.25, 0.12), lime)
    altar.box((0, 0.12, 0.52), (1.25, 0.55, 0.8), stone).box(
        (0, 0.12, 0.96), (1.45, 0.72, 0.09), lime
    )
    altar.build(scene)
    cloth = room.prop("AltarCloth", (-2.95, 2.55)).box((0, 0.12, 1.008), (0.5, 0.74, 0.012),
                                                       mat("red cloth"))  # fmt: skip
    cloth.box((0, -0.246, 0.8), (0.5, 0.012, 0.42), mat("red cloth")).build(scene)
    wax, flames = room.prop("Candles"), room.prop("Flames")
    for at, z, high in (
        ((-3.5, 2.62), 1.005, 0.32), ((-3.32, 2.78), 1.005, 0.2), ((-2.55, 2.78), 1.005, 0.26),
        ((-2.38, 2.6), 1.005, 0.38), ((-3.72, 1.62), 0, 0.42), ((-3.5, 1.45), 0, 0.26),
        ((-3.76, 1.32), 0, 0.18), ((-2.2, 1.75), 0, 0.34), ((-2.02, 1.9), 0, 0.2),
    ):  # fmt: skip
        wax.tube((*at, z), (*at, z + high), 0.035, mat("paper"), segments=10)
        flames.tube((*at, z + high + 0.01), (*at, z + high + 0.1), 0.022,
                    mat("ochre", 30.0, "candles"), 0.004, segments=8)  # fmt: skip
    wax.build(scene)["fine"] = 1
    flames.build(scene)["fine"] = 1
    room.lamp("LampAltar", "candles", (-2.95, 2.2, 1.55), 45, (1.0, 0.55, 0.2), 0.15)
    room.lamp("LampCandles", "candles", (-3.4, 1.3, 0.65), 16, (1.0, 0.55, 0.2), 0.1)

    saint = room.prop("Statue", (-3.6, -0.85), -68).box((0, 0, 0.25), (0.62, 0.62, 0.5), lime)
    saint.tube((0, 0, 0.5), (0, 0, 1.45), 0.27, stone, 0.17).tube(
        (0, 0, 1.45), (0, 0, 1.62), 0.2, stone, 0.07
    )
    saint.tube((0, 0, 1.62), (0, 0, 1.7), 0.07, stone, 0.1).tube(
        (0, 0, 1.7), (0, 0, 1.86), 0.1, stone, 0.06
    )
    for side in (-1, 1):
        saint.tube((side * 0.18, 0, 1.45), (side * 0.12, -0.24, 1.15), 0.06, stone, 0.05)
        saint.tube((side * 0.12, -0.24, 1.15), (0, -0.28, 1.36), 0.05, stone, 0.035)
    saint.build(scene)

    # A tree has grown through the floor, and ivy over the wall.
    pick = random.Random(21)
    bark = mat("dark wood")
    trunk, crown = room.prop("Tree"), room.prop("TreeLeaves")
    fork = Vector((2.75, 2.35, 1.35))
    trunk.tube((3.05, 2.25, 0), (2.95, 2.25, 0.65), 0.17, bark, 0.12).tube(
        (2.95, 2.25, 0.65), fork, 0.12, bark, 0.1
    )
    for end in ((1.95, 2.55, 2.35), (2.75, 1.75, 2.6), (3.45, 2.65, 2.4), (2.65, 2.75, 2.85)):
        end = Vector(end)
        trunk.tube(fork, end, 0.075, bark, 0.025, segments=10)
        for _ in range(26):
            base = fork.lerp(end, pick.uniform(0.55, 1.12))
            base += Vector([pick.gauss(0, 0.17) for _ in range(3)])
            way = Vector((pick.uniform(-1, 1), pick.uniform(-1, 1), pick.uniform(-0.6, 0.5)))
            m = mat("blossom" if pick.random() < 0.7 else "pale leaf")
            crown.leaf(base, base + way.normalized() * pick.uniform(0.2, 0.32), 0.17, m)
    trunk.build(scene)
    crown.build(scene)["fine"] = 1
    ivy = room.prop("Ivy")
    for _ in range(150):
        u = pick.uniform(1.45, 3.9)
        top = 3.0 - 0.95 * max(u - 1.4, 0) + 0.1
        v = pick.uniform(max(0.1, top - 1.5), max(top, 0.4))
        base = Vector((u, y - 0.03, v))
        ivy.leaf(base, base + Vector((pick.uniform(-0.12, 0.12), -0.05, -0.17)), 0.13,
                 mat(pick.choice(["leaf", "moss"])))  # fmt: skip
    for _ in range(90):
        u = pick.uniform(-3.35, -1.5)
        v = pick.uniform(1.3, 3.2) - 0.55 * max(-1.9 - u, 0)
        if -2.85 < u < -1.85 and v < 2.35:
            continue
        base = Vector((-x + 0.03, u, v))
        ivy.leaf(base, base + Vector((0.05, pick.uniform(-0.12, 0.12), -0.17)), 0.13,
                 mat(pick.choice(["leaf", "moss"])))  # fmt: skip
    ivy.build(scene)["fine"] = 1

    # Water lilies, and the boat to the harbour.
    pads, flowers = room.prop("LilyPads"), room.prop("LilyFlowers")
    for i, (u, v, z) in enumerate((
        (3.3, -0.05, -0.2), (3.0, -0.25, -0.2), (3.8, 0.25, -0.2), (3.45, 0.42, -0.2),
        (1.25, -2.95, -0.2), (1.6, -3.1, -0.2), (0.95, -3.15, -0.2), (3.6, -2.75, -0.2),
        (3.3, -3.1, -0.2), (-1.85, -1.6, -0.24), (-1.55, -1.85, -0.24), (-1.2, -1.45, -0.24),
    )):  # fmt: skip
        r = 0.13 + 0.05 * ((i * 7) % 4) / 3
        pads.tube((u, v, z), (u, v, z + 0.014), r, mat("leaf"), segments=12)
        if i % 2 == 0:
            for k in range(7):
                a = 2 * math.pi * k / 7
                tip = (u + 0.1 * math.cos(a), v + 0.1 * math.sin(a), z + 0.11)
                flowers.leaf((u, v, z + 0.015), tip, 0.06, mat("blossom"))
    pads.build(scene)
    flowers.build(scene)["fine"] = 1
    room.box("Landing", (1.5, -1.65, -0.032), (1.1, 0.9, 0.08), "pale wood")
    rowing_boat(room, "RowingBoat", (2.62, -1.5), 97, -0.36, "red paint")

    room.sun((-0.66, 0.42, 0.62), 12.0, (1.0, 0.84, 0.60), angle=0.6)
    room.sky((0.42, 0.55, 0.72), 0.32)
    room.door("quay", (1.5, -1.65), (1, 0), width=0.8, by=["RowingBoat"])
    room.falls("rain", (-x, -y, 0), (x, y, 4.4))
    room.falls("snow", (-x, -y, 0), (x, y, 4.4))
    room.mood("Morning light", dict(haze=1.0, dust=0.8), candles=0.6)
    room.mood("Rain", dict(rain=1.0, haze=0.5), sun=0, sky=(1.5, 1.7, 1.9))
    room.mood("Candlelight", dict(haze=0.9), sun=(0.10, 0.16, 0.34), sky=(0.22, 0.3, 0.55),
              candles=1.5)  # fmt: skip
    room.camera(19.0)
    return room


PLACES = {
    "quay": ("Harbour quay", quay),
    "rooftop": ("Rooftop", rooftop),
    "station": ("Station", station),
    "abbey": ("Drowned abbey", abbey),
}

if __name__ == "__main__":
    kit.run(lambda: main(PLACES))
