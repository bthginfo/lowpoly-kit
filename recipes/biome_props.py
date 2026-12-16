"""Kit: biome props. Same palette slots as everything else, so a prop spawned with a biome
palette (e.g. rocks in the desert) takes that biome's colors automatically."""
import math
import numpy as np
from lpk.geo import Mesh, merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk.terrain import WATER_Y, BED_Y


def ribbed(m, a=C.CACTUS, b=C.CACTUS_DARK, n=7):
    """Alternate colors by face direction around Y (cactus ribs)."""
    def f(nrm, c):
        if abs(nrm[1]) > 0.85:
            return a
        k = int(((math.atan2(nrm[2], nrm[0]) + math.pi) / (2 * math.pi)) * n * 2)
        return a if k % 2 else b
    return m.paint(f)


def dome(r, seg, color):
    return lathe([(r, 0), (r * 0.92, r * 0.45), (r * 0.6, r * 0.85), (0, r)], seg, color)


# --------------------------------------------------------------------- desert
@asset("cactus", "biome", ["cactus", "plant", "desert"], [
    {"seed": 700, "arms": 2, "height": 2.1, "suffix": "tall"}, {"seed": 701, "arms": 1, "height": 1.5, "suffix": "small"},
], name="Kaktus")
def cactus(rng, arms=2, height=2.0):
    r = 0.17
    parts = [cylinder(r, r * 0.95, height, 8, C.CACTUS), dome(r * 0.95, 8, C.CACTUS).move(y=height)]
    for k in range(arms):
        side = 1 if k == 0 else -1
        y = height * rng.uniform(0.38, 0.55)
        ar = r * 0.68
        stub_len = rng.uniform(0.28, 0.36)
        stub = cylinder(ar, ar, stub_len, 8, C.CACTUS).rot("z", -90 * side).move(y=y)
        up_h = rng.uniform(0.45, 0.75)
        up = cylinder(ar, ar * 0.95, up_h, 8, C.CACTUS).move(side * (stub_len + r * 0.3), y - ar * 0.2, 0)
        cap = dome(ar * 0.95, 8, C.CACTUS).move(side * (stub_len + r * 0.3), y - ar * 0.2 + up_h, 0)
        elbow = icosphere(ar * 1.02, 1, C.CACTUS).move(side * (stub_len + r * 0.3), y, 0)
        parts += [stub, up, cap, elbow]
    m = ribbed(merge(*parts)).rot("y", rng.uniform(0, 360))
    return m, {"shape": "cylinder", "radius": 0.2, "height": height}


@asset("cactus_round", "biome", ["cactus", "plant", "desert"], [{"seed": 702, "suffix": ""}], name="Kugelkaktus")
def cactus_round(rng):
    parts = []
    for k in range(int(rng.integers(2, 4))):
        r = rng.uniform(0.16, 0.26) * (1 if k == 0 else 0.7)
        body = lathe([(r * 0.8, 0), (r, r * 0.5), (r * 0.9, r * 1.1), (r * 0.5, r * 1.45), (0, r * 1.55)], 10, C.CACTUS)
        a = rng.uniform(0, 2 * math.pi); d = 0 if k == 0 else rng.uniform(0.25, 0.35)
        parts.append(ribbed(body, n=10).move(math.cos(a) * d, 0, math.sin(a) * d))
        if k == 0:
            for i in range(5):
                pet = cylinder(0.035, 0, 0.07, 3, C.FLOWER_YELLOW).rot("z", 60).rot("y", i * 72)
                parts.append(pet.move(0, r * 1.5, 0))
    return merge(*parts), None


@asset("palm", "biome", ["tree", "palm", "desert", "ocean"], [
    {"seed": 710, "height": 3.6, "suffix": "a"}, {"seed": 711, "height": 4.4, "suffix": "b"},
], name="Palme")
def palm(rng, height=4.0):
    parts, n = [], 8
    bend = rng.uniform(0.6, 1.0)
    pts = [(bend * (i / n) ** 2, height * i / n) for i in range(n + 1)]
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        L = math.hypot(x1 - x0, y1 - y0)
        ang = math.degrees(math.atan2(x1 - x0, y1 - y0))
        r0 = 0.15 - 0.05 * i / n
        seg = cylinder(r0, r0 * 0.88, L * 1.04, 6, C.BARK if i % 2 else C.WOOD).rot("z", -ang)
        parts.append(seg.move(x0, y0, 0))
    tx, ty = pts[-1]
    for k in range(9):
        a = 360 * k / 9 + rng.uniform(-12, 12)
        frond = []
        py, pz = 0.0, 0.0
        tilt = rng.uniform(-18, -5)            # starts slightly upward, then droops
        n_seg = 5
        for j in range(n_seg):
            L = 0.34
            w = 0.34 * (1 - j / n_seg) + 0.06
            leaf = box(w, 0.025, L, C.LEAF if j % 2 else C.LEAF_DARK).move(y=-0.0125, z=L / 2).rot("x", tilt)
            frond.append(leaf.move(0, py, pz))
            pz += L * math.cos(math.radians(tilt)); py -= L * math.sin(math.radians(tilt))
            tilt += rng.uniform(13, 19)
        parts.append(merge(*frond).rot("y", a).move(tx, ty, 0))
    for k in range(3):
        a = 2 * math.pi * k / 3
        parts.append(icosphere(0.08, 0, C.BARK).move(tx + math.cos(a) * 0.13, ty - 0.1, math.sin(a) * 0.13))
    m = merge(*parts).rot("y", rng.uniform(0, 360))
    return m, {"shape": "cylinder", "radius": 0.18, "height": height}


@asset("dune", "biome", ["sand", "dune", "desert", "ocean"], [
    {"seed": 720, "suffix": "a"}, {"seed": 721, "suffix": "b"},
], name="Düne")
def dune(rng):
    m = icosphere(1.0, 2).jitter(rng, 0.05)
    m = m.scale(rng.uniform(1.8, 2.3), rng.uniform(0.45, 0.6), rng.uniform(1.1, 1.4))
    m.v[:, 0] += 0.35 * np.clip(m.v[:, 1], 0, None)            # leeward slope
    m.v[:, 1] = np.maximum(m.v[:, 1] - 0.12, -0.05)
    m = m.paint(lambda n, c: C.SAND if n[1] > 0.75 else (C.GROUND_DARK if n[0] > 0.3 else C.GROUND))
    return m.rot("y", rng.uniform(0, 360)), None


# -------------------------------------------------------------------- savanna
@asset("acacia", "biome", ["tree", "savanna"], [
    {"seed": 730, "height": 3.4, "suffix": "a"}, {"seed": 731, "height": 4.0, "suffix": "b"},
], name="Akazie")
def acacia(rng, height=3.6):
    lean = rng.uniform(4, 10)
    parts = [cylinder(0.16, 0.1, height * 0.6, 6, C.BARK).rot("z", lean)]
    top = (-math.sin(math.radians(lean)) * height * 0.6, height * 0.6)
    crowns = []
    for side in (-1, 1):
        L = height * 0.42
        ang = side * rng.uniform(28, 40)
        br = cylinder(0.08, 0.05, L, 5, C.BARK).rot("z", ang).move(top[0], top[1] - 0.05, 0)
        parts.append(br)
        crowns.append((top[0] - math.sin(math.radians(ang)) * L, top[1] + math.cos(math.radians(ang)) * L))
    for cx, cy in crowns + [((crowns[0][0] + crowns[1][0]) / 2, max(c[1] for c in crowns) + 0.1)]:
        r = height * rng.uniform(0.3, 0.38)
        blob = icosphere(r, 1, C.LEAF).scale(1, 0.32, 0.9).jitter(rng, r * 0.08)
        parts.append(blob.move(cx, cy, rng.uniform(-0.2, 0.2)))
    m = merge(*parts)
    m = m.paint(lambda n, c: (C.LEAF_LIGHT if n[1] > 0.6 else (C.LEAF_DARK if n[1] < -0.4 else None)) if c[1] > height * 0.6 else None)
    return m.rot("y", rng.uniform(0, 360)), {"shape": "cylinder", "radius": 0.16, "height": height}


# --------------------------------------------------------------------- forest
@asset("fern", "biome", ["plant", "fern", "forest", "swamp"], [{"seed": 740, "suffix": "a"}, {"seed": 741, "suffix": "b"}],
       name="Farn")
def fern(rng):
    parts = []
    for k in range(int(rng.integers(6, 9))):
        a = 360 * k / 8 + rng.uniform(-15, 15)
        frond, y, x, w = [], 0.02, 0.0, 0.16
        for j in range(4):
            L = 0.17
            tilt = -35 + j * 22
            seg = box(w, 0.02, L, C.LEAF if j % 2 else C.GRASS).rot("x", tilt)
            frond.append(seg.move(0, y, x))
            x += L * math.cos(math.radians(tilt)); y -= L * math.sin(math.radians(tilt)); w *= 0.72
        parts.append(merge(*frond).rot("y", a))
    return merge(*parts), None


@asset("stump", "biome", ["tree", "stump", "forest"], [{"seed": 750, "suffix": ""}], name="Baumstumpf")
def stump(rng):
    body = lathe([(0.34, 0), (0.29, 0.12), (0.27, 0.38)], 8, C.BARK).jitter(rng, 0.015, (1, 0, 1))
    body = body.paint(lambda n, c: C.WOOD_LIGHT if n[1] > 0.9 else None)
    ring = cylinder(0.17, 0.17, 0.005, 8, C.WOOD).move(y=0.381)
    roots = [box(0.1, 0.1, 0.32, C.BARK).move(z=0.18).rot("x", 20).rot("y", 90 * k + rng.uniform(-20, 20))
             for k in range(4)]
    return merge(body, ring, *roots), {"shape": "cylinder", "radius": 0.34, "height": 0.4}


@asset("log", "biome", ["tree", "log", "forest"], [{"seed": 760, "suffix": ""}], name="Baumstamm")
def log(rng):
    m = cylinder(0.22, 0.2, 2.0, 8, C.BARK).jitter(rng, 0.015).rot("z", 90).move(1.0, 0.2, 0)
    m = m.paint(lambda n, c: C.WOOD_LIGHT if abs(n[0]) > 0.9 else (C.CLIFF_MOSS if n[1] > 0.7 and c[0] < 0.2 else None))
    stub = cylinder(0.06, 0.04, 0.35, 5, C.BARK).rot("x", -55).move(0.4, 0.3, 0.1)
    return merge(m, stub).rot("y", rng.uniform(0, 360)), "aabb"


@asset("dead_tree", "biome", ["tree", "dead", "swamp", "volcanic", "snow"], [
    {"seed": 770, "height": 3.2, "suffix": "a"}, {"seed": 771, "height": 2.4, "suffix": "b"},
], name="Toter Baum")
def dead_tree(rng, height=3.0):
    parts = [cylinder(0.17, 0.05, height, 6, C.BARK).jitter(rng, 0.02)]
    for k in range(int(rng.integers(3, 6))):
        y = height * rng.uniform(0.35, 0.85)
        L = height * rng.uniform(0.25, 0.4)
        a = rng.uniform(0, 360); tilt = rng.uniform(35, 65)
        br = cylinder(0.05, 0.015, L, 4, C.BARK).rot("z", tilt).rot("y", a)
        parts.append(br.move(y=y))
        tw = cylinder(0.025, 0.008, L * 0.5, 3, C.BARK).rot("z", tilt - 30).rot("y", a + 30)
        top = br.v[br.v[:, 1].argmax()]
        parts.append(tw.move(top[0] * 0.7, y + top[1] * 0.7, top[2] * 0.7))
    return merge(*parts), {"shape": "cylinder", "radius": 0.17, "height": height}


# ------------------------------------------------------------------- mountain
@asset("rock_spire", "biome", ["rock", "mountain", "peak"], [
    {"seed": 780, "height": 3.5, "snow": False, "suffix": "a"}, {"seed": 781, "height": 4.8, "snow": True, "suffix": "snowy"},
], name="Felsnadel")
def rock_spire(rng, height=4.0, snow=False):
    parts = []
    for k in range(3):
        h = height * (1 if k == 0 else rng.uniform(0.4, 0.6))
        r = h * 0.28
        c = lathe([(r, 0), (r * 0.75, h * 0.35), (r * 0.42, h * 0.7), (0, h)], 6, C.STONE).jitter(rng, r * 0.14)
        a = rng.uniform(0, 2 * math.pi); d = 0 if k == 0 else height * 0.22
        parts.append(c.rot("y", rng.uniform(0, 60)).move(math.cos(a) * d, -0.1, math.sin(a) * d))
    m = merge(*parts)
    def col(n, c):
        if snow and c[1] > height * 0.68 and n[1] > -0.2:
            return C.SNOW
        if n[1] > 0.55:
            return C.STONE_LIGHT
        return C.STONE_DARK if (n[0] + n[2]) < -0.4 else C.STONE
    return m.paint(col), "aabb"


@asset("scree", "biome", ["rock", "mountain", "stone"], [{"seed": 790, "suffix": ""}], name="Geröll")
def scree(rng):
    parts = []
    for _ in range(int(rng.integers(9, 14))):
        r = rng.uniform(0.07, 0.17)
        st = icosphere(r, 0).jitter(rng, r * 0.25).scale(1, rng.uniform(0.5, 0.8), 1)
        a = rng.uniform(0, 2 * math.pi); d = math.sqrt(rng.uniform(0, 1)) * 0.6
        st = st.paint(lambda n, c: C.STONE_LIGHT if n[1] > 0.6 else C.STONE)
        parts.append(st.ground(sink=r * 0.2).move(math.cos(a) * d, 0, math.sin(a) * d))
    return merge(*parts), None


# ------------------------------------------------------------------- volcanic
@asset("basalt", "biome", ["rock", "volcanic", "columns"], [{"seed": 800, "suffix": ""}], name="Basaltsäulen")
def basalt(rng):
    parts = []
    r = 0.22
    cells = [(0, 0), (1, 0), (-1, 0), (0.5, 0.87), (-0.5, 0.87), (0.5, -0.87), (-0.5, -0.87)]
    for k, (cx, cz) in enumerate(cells):
        h = rng.uniform(0.6, 1.6) * (1.25 if k == 0 else 1)
        col = cylinder(r, r, h, 6, C.STONE_DARK, phase=math.pi / 6)
        col = col.paint(lambda n, c: C.STONE_LIGHT if n[1] > 0.9 else (C.STONE if n[0] > 0.3 else None))
        parts.append(col.move(cx * r * 1.75, -0.05, cz * r * 1.75))
    return merge(*parts), "aabb"


@asset("lava_rock", "biome", ["rock", "volcanic", "lava", "light"], [{"seed": 810, "suffix": "a"}, {"seed": 811, "suffix": "b"}],
       name="Lavafels")
def lava_rock(rng):
    r = rng.uniform(0.45, 0.6)
    m = icosphere(r, 1).scale(1, rng.uniform(0.55, 0.75), 1).jitter(rng, r * 0.18)
    m = m.paint(lambda n, c: C.LAVA if math.sin(c[0] * 17 + c[2] * 11) * math.cos(c[1] * 13 - c[0] * 5) > 0.55
                else (C.STONE_DARK if n[1] < 0.5 else C.STONE))
    return m.ground(sink=r * 0.1), "aabb"


# ----------------------------------------------------------------------- snow
@asset("ice_crystals", "biome", ["ice", "crystal", "snow"], [{"seed": 820, "suffix": ""}], name="Eiskristalle")
def ice_crystals(rng):
    parts = []
    for k in range(int(rng.integers(5, 8))):
        r = rng.uniform(0.07, 0.14); h = rng.uniform(0.35, 0.9) * (1.4 if k == 0 else 1)
        cr = merge(cylinder(r, r, h, 6, C.ICE), cylinder(r, 0, r * 2, 6, C.ICE).move(y=h))
        cr = cr.paint(lambda n, c: C.ICE_DARK if n[0] < -0.2 else None)
        tilt = 0 if k == 0 else rng.uniform(15, 40)
        parts.append(cr.rot("z", tilt).rot("y", rng.uniform(0, 360)).move(y=-0.05))
    return merge(*parts), "aabb"


@asset("pine_snowy", "biome", ["tree", "conifer", "snow"], [
    {"seed": 830, "height": 3.6, "tiers": 3, "suffix": "small"}, {"seed": 831, "height": 5.2, "tiers": 4, "suffix": "tall"},
], name="Verschneite Kiefer")
def pine_snowy(rng, height=4.5, tiers=4):
    trunk_h = height * 0.22
    parts = [cylinder(0.16, 0.08, trunk_h + 0.4, 6, C.BARK)]
    crown = height - trunk_h
    th = crown / tiers * 1.7
    for i in range(tiers):
        t = i / max(tiers - 1, 1)
        r = (height * 0.27 + (height * 0.13 - height * 0.27) * t) * rng.uniform(0.92, 1.08)
        y = trunk_h + t * (crown - th)
        rot = rng.uniform(0, 360)
        cone = cylinder(r, 0, th, 7, C.LEAF_DARK).rot("y", rot)
        cap = cylinder(r * 0.6 * 1.07, 0, th * 0.6 * 1.02, 7, C.SNOW).rot("y", rot).move(y=th * 0.4)
        parts += [cone.move(y=y), cap.move(y=y)]
    return merge(*parts), {"shape": "cylinder", "radius": 0.16, "height": height}


# ---------------------------------------------------------------------- ocean
@asset("coral", "biome", ["coral", "ocean", "underwater"], [
    {"seed": 840, "style": "branch", "suffix": "branch"}, {"seed": 841, "style": "brain", "suffix": "brain"},
], name="Koralle")
def coral(rng, style="branch"):
    """Sits on the lake/sea bed of a water tile (geometry starts at BED_Y)."""
    parts = []
    if style == "brain":
        for k in range(3):
            r = rng.uniform(0.14, 0.22) * (1.3 if k == 0 else 1)
            a = rng.uniform(0, 2 * math.pi); d = 0 if k == 0 else 0.28
            b = icosphere(r, 2).scale(1, 0.75, 1).jitter(rng, r * 0.05)
            b = b.paint(lambda n, c: C.CORAL if math.sin(c[0] * 40 + c[2] * 25) > 0 else C.CORAL_LIGHT)
            parts.append(b.move(math.cos(a) * d, BED_Y + r * 0.45, math.sin(a) * d))
    else:
        def branch(x, y, z, ang, az, L, r, depth):
            b = cylinder(r, r * 0.7, L, 5, C.CORAL if depth % 2 else C.CORAL_LIGHT).rot("z", ang).rot("y", az)
            parts.append(b.move(x, y, z))
            tip = b.v[b.v[:, 1].argmax()]
            if depth < 2:
                for s in (-1, 1):
                    branch(x + tip[0], y + tip[1], z + tip[2], ang + s * rng.uniform(20, 35), az + rng.uniform(-40, 40),
                           L * 0.7, r * 0.7, depth + 1)
        for k in range(3):
            branch(rng.uniform(-0.1, 0.1), BED_Y - 0.02, rng.uniform(-0.1, 0.1), rng.uniform(-15, 15), 120 * k, 0.22, 0.04, 0)
        blob = icosphere(0.14, 1, C.CORAL_LIGHT).scale(1, 0.7, 1).jitter(rng, 0.02).move(0.3, BED_Y + 0.05, 0.1)
        parts.append(blob)
    return merge(*parts), None


@asset("kelp", "biome", ["plant", "ocean", "underwater"], [{"seed": 850, "suffix": ""}], name="Seetang")
def kelp(rng):
    parts = []
    for k in range(int(rng.integers(5, 8))):
        x, z = rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)
        y, sway = BED_Y - 0.02, rng.uniform(0, 6)
        top = WATER_Y - rng.uniform(0.02, 0.12)
        n = 4
        for j in range(n):
            L = (top - (BED_Y - 0.02)) / n
            leaf = box(0.07, L * 1.08, 0.015, C.KELP if j % 2 else C.LEAF_DARK).rot("z", math.sin(sway + j) * 18)
            parts.append(leaf.move(x + math.sin(sway + j) * 0.05, y, z))
            y += L
    return merge(*parts), None
