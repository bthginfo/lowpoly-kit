"""Kit: nature. Trees, rocks, bushes, grass, mushrooms."""
import math
from lpk.geo import Mesh, merge, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset, lerp


@asset("pine", "nature", ["tree", "conifer"], [
    {"seed": 1, "height": 3.2, "tiers": 3, "suffix": "small"},
    {"seed": 2, "height": 4.5, "tiers": 4, "suffix": "medium"},
    {"seed": 3, "height": 6.0, "tiers": 5, "suffix": "tall"},
])
def pine(rng, height=4.5, tiers=4):
    trunk_h = height * 0.22
    parts = [cylinder(0.16, 0.08, trunk_h + 0.4, 6, C.BARK).jitter(rng, 0.015)]
    crown = height - trunk_h
    th = crown / tiers * 1.7
    for i in range(tiers):
        t = i / max(tiers - 1, 1)
        r = lerp(height * 0.27, height * 0.13, t) * rng.uniform(0.92, 1.08)
        y = trunk_h + t * (crown - th)
        cone = cylinder(r, 0, th, 7, C.LEAF_DARK).jitter(rng, r * 0.07, (1, 0.25, 1))
        parts.append(cone.rot("y", rng.uniform(0, 360)).move(y=y))
    return merge(*parts), {"shape": "cylinder", "radius": 0.16, "height": height}


@asset("oak", "nature", ["tree", "deciduous"], [
    {"seed": 4, "height": 3.6, "suffix": "a"},
    {"seed": 5, "height": 4.4, "suffix": "b"},
    {"seed": 6, "height": 5.2, "suffix": "c"},
])
def oak(rng, height=4.4):
    trunk = cylinder(0.24, 0.13, height * 0.55, 6, C.BARK).jitter(rng, 0.02)
    parts = [trunk]
    for side in (-1, 1):
        b = cylinder(0.09, 0.05, height * 0.25, 5, C.BARK).rot("z", side * rng.uniform(30, 45))
        parts.append(b.rot("y", rng.uniform(0, 180)).move(y=height * 0.35))
    cy = height * 0.66
    n = int(rng.integers(4, 6))
    for k in range(n):
        r = height * rng.uniform(0.17, 0.24)
        a = 2 * math.pi * k / n + rng.uniform(-0.3, 0.3)
        d = height * 0.16 if k else 0
        blob = icosphere(r, 1, C.LEAF).scale(1, 0.85, 1).jitter(rng, r * 0.09)
        y = cy + rng.uniform(-0.05, 0.12) * height + (height * 0.08 if k == 0 else 0)
        parts.append(blob.move(math.cos(a) * d, y, math.sin(a) * d))
    m = merge(*parts)
    leaf_faces = m.c != C.BARK
    nrm = m.face_normals()
    m.c[leaf_faces] = C.LEAF
    m.c[leaf_faces & (nrm[:, 1] > 0.45)] = C.LEAF_LIGHT
    m.c[leaf_faces & (nrm[:, 1] < -0.5)] = C.LEAF_DARK
    return m.ground(), {"shape": "cylinder", "radius": 0.24, "height": height}


def _rock(rng, size):
    r = size / 2
    m = icosphere(r, 1).scale(1, rng.uniform(0.55, 0.8), rng.uniform(0.75, 1.0))
    m = m.jitter(rng, r * 0.16).rot("y", rng.uniform(0, 360))
    m = m.paint(lambda n, c: C.STONE_LIGHT if n[1] > 0.55 else (C.STONE_DARK if n[1] < -0.2 else C.STONE))
    return m.ground(sink=size * 0.06)


@asset("rock", "nature", ["rock", "stone"], [
    {"seed": 7, "size": 0.5, "suffix": "small"},
    {"seed": 8, "size": 1.0, "suffix": "medium"},
    {"seed": 9, "size": 1.8, "suffix": "large"},
])
def rock(rng, size=1.0):
    return _rock(rng, size)


@asset("rock_cluster", "nature", ["rock", "stone", "group"], [
    {"seed": 10, "suffix": "a"}, {"seed": 11, "suffix": "b"},
])
def rock_cluster(rng):
    parts = [_rock(rng, 1.2)]
    for k in range(int(rng.integers(3, 5))):
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.6, 0.9)
        parts.append(_rock(rng, rng.uniform(0.3, 0.6)).move(math.cos(a) * d, 0, math.sin(a) * d))
    return merge(*parts)


@asset("bush", "nature", ["bush", "plant"], [
    {"seed": 12, "suffix": "a"}, {"seed": 13, "suffix": "b"}, {"seed": 14, "suffix": "c"},
])
def bush(rng):
    parts = []
    for k in range(int(rng.integers(3, 5))):
        r = rng.uniform(0.32, 0.48)
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0, 0.35) if k else 0
        parts.append(icosphere(r, 1).scale(1, 0.78, 1).jitter(rng, r * 0.1)
                     .move(math.cos(a) * d, r * 0.55, math.sin(a) * d))
    m = merge(*parts)
    m = m.paint(lambda n, c: C.LEAF_LIGHT if n[1] > 0.5 else (C.LEAF_DARK if n[1] < -0.3 else C.LEAF))
    return m.ground(sink=0.04)


@asset("grass", "nature", ["grass", "plant", "decal"], [
    {"seed": 15, "suffix": "a"}, {"seed": 16, "suffix": "b"},
])
def grass(rng):
    parts = []
    for _ in range(int(rng.integers(6, 9))):
        h = rng.uniform(0.25, 0.45)
        blade = cylinder(0.035, 0, h, 3, C.GRASS).rot("x", rng.uniform(-22, 22)).rot("z", rng.uniform(-22, 22))
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0, 0.12)
        parts.append(blade.rot("y", rng.uniform(0, 360)).move(math.cos(a) * d, 0, math.sin(a) * d))
    return merge(*parts), None


def _mushroom(rng, s):
    stem = lathe([(0.055, 0), (0.045, 0.16), (0.04, 0.2)], 8, C.CREAM)
    cap = lathe([(0.035, 0.17), (0.16, 0.18), (0.155, 0.23), (0.1, 0.29), (0, 0.315)], 8, C.RED)
    cap = cap.paint(lambda n, c: C.CREAM if n[1] < -0.3 else None)
    spots = []
    for k in range(5):
        a = 2 * math.pi * k / 5 + rng.uniform(-0.3, 0.3)
        spots.append(icosphere(0.022, 0, C.SNOW).scale(1, 0.5, 1).move(math.cos(a) * 0.11, 0.27, math.sin(a) * 0.11))
    m = merge(stem, cap.jitter(rng, 0.006), *spots)
    return m.rot("z", rng.uniform(-8, 8)).scale(s)


@asset("mushroom", "nature", ["mushroom", "plant"], [
    {"seed": 17, "count": 1, "suffix": "single"}, {"seed": 18, "count": 3, "suffix": "group"},
])
def mushroom(rng, count=1):
    parts = [_mushroom(rng, 1.0)]
    for k in range(count - 1):
        a = rng.uniform(0, 2 * math.pi)
        parts.append(_mushroom(rng, rng.uniform(0.55, 0.75)).move(math.cos(a) * 0.2, 0, math.sin(a) * 0.2))
    return merge(*parts), None
