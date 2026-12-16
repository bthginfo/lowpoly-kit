"""Kit: biome props. Same palette slots as everything else, so a prop spawned with a biome
palette (e.g. rocks in the desert) takes that biome's colors automatically."""
import math
import numpy as np
from lpk.geo import Mesh, merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk.terrain import WATER_Y, BED_Y
from recipes.nature import _limb, _skirt, _trunk, _tuft, _pebbles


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
    parts = [lathe([(r * 1.05, 0), (r, 0.12), (r * 0.97, height)], 10, C.CACTUS), dome(r * 0.97, 10, C.CACTUS).move(y=height)]
    limbs = [((0, 0, 0), (0, height, 0), r)]
    for k in range(arms):
        side = 1 if k == 0 else -1
        y = height * rng.uniform(0.38, 0.55)
        ar = r * 0.68
        stub_len = rng.uniform(0.28, 0.36)
        stub = cylinder(ar, ar, stub_len, 10, C.CACTUS).rot("z", -90 * side).move(y=y)
        up_h = rng.uniform(0.45, 0.75)
        x = side * (stub_len + r * 0.3)
        up = cylinder(ar, ar * 0.95, up_h, 10, C.CACTUS).move(x, y - ar * 0.2, 0)
        cap = dome(ar * 0.95, 10, C.CACTUS).move(x, y - ar * 0.2 + up_h, 0)
        elbow = icosphere(ar * 1.02, 1, C.CACTUS).move(x, y, 0)
        parts += [stub, up, cap, elbow]
        limbs.append(((x, y, 0), (x, y + up_h, 0), ar))
        if rng.random() < 0.7:                                         # a flower on the arm
            parts += _flower(rng, (x, y - ar * 0.2 + up_h + ar * 0.85, 0), 0.06)
    m = ribbed(merge(*parts), n=10)
    spines = []
    for (x0, y0, z0), (x1, y1, z1), rr in limbs:                       # spine tufts along the ribs
        for j in range(int((y1 - y0) / 0.16)):
            yy = y0 + 0.12 + j * 0.16
            for k in range(5):
                a = 2 * math.pi * (k + (j % 2) * 0.5) / 5
                p = np.array((x0 + math.cos(a) * rr * 1.02, yy, z0 + math.sin(a) * rr * 1.02))
                spines.append(lathe([(0.008, 0), (0.0, 0.04)], 3, C.CREAM).rot("z", -90).rot("y", -math.degrees(a)).move(*p))
    parts = [m] + spines + _flower(rng, (0, height + r * 0.9, 0), 0.08)
    return merge(*parts).rot("y", rng.uniform(0, 360)), {"shape": "cylinder", "radius": 0.2, "height": height}


def _flower(rng, at, s, color=None):
    color = color or (C.FLOWER_PURPLE if rng.random() < 0.4 else C.RED)
    out = []
    for i in range(5):
        pet = icosphere(s * 0.55, 0, color).scale(1, 0.35, 0.6).move(s * 0.55, 0, 0).rot("y", i * 72 + rng.uniform(-8, 8))
        out.append(pet.rot("z", 0).move(*at))
    out.append(icosphere(s * 0.35, 0, C.FLOWER_YELLOW).move(at[0], at[1] + s * 0.12, at[2]))
    return out

@asset("cactus_round", "biome", ["cactus", "plant", "desert"], [{"seed": 702, "suffix": ""}], name="Kugelkaktus")
def cactus_round(rng):
    parts = []
    for k in range(int(rng.integers(3, 5))):
        r = rng.uniform(0.16, 0.26) * (1 if k == 0 else 0.62)
        body = lathe([(r * 0.8, 0), (r, r * 0.5), (r * 0.9, r * 1.1), (r * 0.5, r * 1.45), (0, r * 1.55)], 12, C.CACTUS)
        a = rng.uniform(0, 2 * math.pi); d = 0 if k == 0 else rng.uniform(0.24, 0.34)
        b = ribbed(body, n=12).move(math.cos(a) * d, 0, math.sin(a) * d)
        parts.append(b)
        for j in range(12):                                            # spine dots on the ribs
            aa = 2 * math.pi * j / 12
            for h in (0.55, 1.05):
                rr = r * (0.99 if h < 1 else 0.88)
                parts.append(icosphere(0.012, 0, C.CREAM).move(math.cos(a) * d + math.cos(aa) * rr, r * h, math.sin(a) * d + math.sin(aa) * rr))
        if k == 0 or rng.random() < 0.4:
            parts += _flower(rng, (math.cos(a) * d, r * 1.55, math.sin(a) * d), 0.06 if k else 0.08, C.FLOWER_YELLOW if k == 0 else None)
    parts += _pebbles(rng, 5, 0.45, 0.04)
    return merge(*parts), None

@asset("palm", "biome", ["tree", "palm", "desert", "ocean"], [
    {"seed": 710, "height": 3.6, "suffix": "a"}, {"seed": 711, "height": 4.4, "suffix": "b"},
], name="Palme")
def palm(rng, height=4.0):
    parts, n = [], 10
    bend = rng.uniform(0.6, 1.0)
    pts = [(bend * (i / n) ** 2, height * i / n) for i in range(n + 1)]
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        r0 = 0.16 - 0.06 * i / n
        parts.append(_limb((x0, y0, 0), (x1, y1 + 0.02, 0), r0, r0 * 0.86, C.BARK if i % 2 else C.WOOD, 7))
        parts.append(_limb((x0, y0 - 0.005, 0), (x0 + (x1 - x0) * 0.12, y0 + (y1 - y0) * 0.12, 0), r0 * 1.08, r0 * 1.04, C.SOIL_DARK, 7))
    parts.append(icosphere(0.24, 0, C.BARK).scale(1.2, 0.5, 1.2).move(0, 0.04, 0))           # root flare
    tx, ty = pts[-1]
    for k in range(10):
        a = 360 * k / 10 + rng.uniform(-12, 12)
        frond = []
        py, pz = 0.0, 0.0
        tilt = rng.uniform(-28, -8)                                  # starts upward, then droops
        n_seg = 6
        for j in range(n_seg):
            L = 0.3
            nxt_tilt = tilt + rng.uniform(11, 16)
            frond.append(_limb((0, py, pz), (0, py - L * math.sin(math.radians(tilt)), pz + L * math.cos(math.radians(tilt))), 0.018, 0.012, C.WOOD_LIGHT, 3))
            w = 0.36 * math.sin(math.pi * (j + 0.6) / (n_seg + 0.4)) + 0.05
            for side in (-1, 1):                                     # leaflets hanging off the rachis
                leaf = Mesh([(0, 0, 0), (side * w, -0.06 - j * 0.015, L * 0.35), (side * w * 0.8, -0.09 - j * 0.02, L * 0.95), (0, 0, L)],
                            [(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2)], [C.LEAF if (j + (side > 0)) % 2 else C.LEAF_DARK] * 4)
                frond.append(leaf.rot("x", tilt).move(0, py, pz))
            pz += L * math.cos(math.radians(tilt)); py -= L * math.sin(math.radians(tilt))
            tilt = nxt_tilt
        parts.append(merge(*frond).rot("y", a).move(tx, ty, 0))
    for k in range(4):
        a = 2 * math.pi * k / 4 + rng.uniform(-0.3, 0.3)
        parts.append(icosphere(0.09, 1, C.SOIL if k % 2 else C.LEAF_DARK).scale(1, 1.15, 1).move(tx + math.cos(a) * 0.14, ty - 0.12, math.sin(a) * 0.14))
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
    parts = _trunk(rng, 0.17, 0.11, height * 0.5, roots=3)
    fork = np.array((rng.uniform(-0.1, 0.1), height * 0.5, rng.uniform(-0.1, 0.1)))
    tops = []
    for k in range(int(rng.integers(3, 5))):
        a = 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / 4
        L = height * rng.uniform(0.3, 0.42)
        end = fork + (math.cos(a) * L * 0.75, L * 0.65, math.sin(a) * L * 0.75)
        parts.append(_limb(fork - (0, 0.1, 0), end, 0.09, 0.04, C.BARK))
        mid = fork + (end - fork) * 0.55
        tw = mid + (math.cos(a + 0.9) * 0.4, 0.3, math.sin(a + 0.9) * 0.4)
        parts.append(_limb(mid, tw, 0.04, 0.02, C.BARK, 4))
        tops += [end, tw]
    ytop = max(t[1] for t in tops)
    for t in tops:                                                    # flat layered canopy pads
        r = height * rng.uniform(0.2, 0.28)
        y = ytop - rng.uniform(0, 0.25)
        for layer in range(2):
            rr = r * (1 - layer * 0.35)
            pad = icosphere(rr, 1, C.LEAF).scale(1, 0.26, 1).jitter(rng, rr * 0.08).rot("y", rng.uniform(0, 360))
            parts.append(pad.move(t[0], y + layer * rr * 0.22, t[2]))
        parts.append(_limb(t, (t[0], y, t[2]), 0.025, 0.02, C.BARK, 3))
    m = merge(*parts)
    m = m.paint(lambda n, c: (C.LEAF_LIGHT if n[1] > 0.6 else (C.LEAF_DARK if n[1] < -0.4 else None)) if c[1] > height * 0.6 and m is not None else None)
    m.c[(m.c != C.BARK) & (m.c != C.LEAF) & (m.c != C.LEAF_LIGHT) & (m.c != C.LEAF_DARK)] = C.BARK
    return m.rot("y", rng.uniform(0, 360)), {"shape": "cylinder", "radius": 0.16, "height": height}



# --------------------------------------------------------------------- forest
@asset("fern", "biome", ["plant", "fern", "forest", "swamp"], [{"seed": 740, "suffix": "a"}, {"seed": 741, "suffix": "b"}],
       name="Farn")
def fern(rng):
    parts = []
    nf = int(rng.integers(7, 10))
    for k in range(nf):
        a = 360 * k / nf + rng.uniform(-15, 15)
        frond = []
        L = rng.uniform(0.5, 0.7); n = 7
        pts = []
        for j in range(n + 1):
            t = j / n
            pts.append(np.array((0, 0.02 + math.sin(t * math.pi * 0.85) * L * 0.55 - t * t * L * 0.15, t * L)))
        for j in range(n):
            frond.append(_limb(pts[j], pts[j + 1], 0.012, 0.009, C.LEAF_DARK, 3))
            w = 0.13 * (1 - j / n) + 0.03
            for side in (-1, 1):
                p = pts[j] + (pts[j + 1] - pts[j]) * 0.3
                tip = p + (side * w, -0.02, w * 0.5)
                leaf = Mesh([p, tip, pts[j + 1]], [(0, 1, 2), (0, 2, 1)], [C.LEAF if (j % 2) else C.GRASS] * 2)
                frond.append(leaf)
        parts.append(merge(*frond).rot("y", a))
    parts.append(icosphere(0.05, 0, C.SOIL_DARK).scale(1, 0.5, 1))
    return merge(*parts), None

@asset("stump", "biome", ["tree", "stump", "forest"], [{"seed": 750, "suffix": ""}], name="Baumstumpf")
def stump(rng):
    body = lathe([(0.36, 0), (0.3, 0.1), (0.28, 0.3), (0.27, 0.4)], 10, C.BARK).jitter(rng, 0.015, (1, 0, 1))
    body = body.paint(lambda n, c: C.WOOD_LIGHT if n[1] > 0.9 else None)
    rings = [cylinder(r, r, 0.004, 10, C.WOOD if k % 2 == 0 else C.WOOD_LIGHT).move(y=0.4 + k * 0.001) for k, r in enumerate((0.2, 0.13, 0.06))]
    parts = [body] + rings
    parts += _trunk(rng, 0.27, 0.27, 0.1, roots=5)[1:]
    for k in range(3):                                                  # bracket fungi
        a = rng.uniform(0, 2 * math.pi); y = rng.uniform(0.12, 0.3)
        parts.append(lathe([(0.0, 0), (0.08, 0.005), (0.07, 0.025), (0.0, 0.03)], 7, C.CREAM).scale(1, 1, 0.6)
                     .rot("y", -math.degrees(a)).move(math.cos(a) * 0.3, y, math.sin(a) * 0.3))
    for k in range(4):                                                  # moss on the cut
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.15, 0.24)
        parts.append(icosphere(0.05, 0, C.CLIFF_MOSS).scale(1, 0.35, 1).move(math.cos(a) * d, 0.4, math.sin(a) * d))
    parts.append(lathe([(0.0, 0), (0.06, 0.003), (0.0, 0.006)], 6, C.WOOD).move(0.05, 0.4, 0.04))  # axe notch
    parts += _tuft(rng, (0.38, 0, 0.1), 5, 0.2) + _tuft(rng, (-0.3, 0, -0.3), 4, 0.18)
    return merge(*parts), {"shape": "cylinder", "radius": 0.34, "height": 0.4}

@asset("log", "biome", ["tree", "log", "forest"], [{"seed": 760, "suffix": ""}], name="Baumstamm")
def log(rng):
    body = cylinder(0.22, 0.2, 2.0, 9, C.BARK).jitter(rng, 0.015).rot("z", 90).move(1.0, 0.2, 0)
    body = body.paint(lambda n, c: C.WOOD_LIGHT if abs(n[0]) > 0.9 else (C.CLIFF_MOSS if n[1] > 0.6 and -0.6 < c[0] < 0.3 else None))
    parts = [body]
    for x, r0 in ((-1.0, 0.22), (1.0, 0.2)):                            # growth rings on the ends
        for k, r in enumerate((r0 * 0.65, r0 * 0.35)):
            parts.append(cylinder(r, r, 0.004, 9, C.WOOD).rot("z", 90).move(x + (0.002 if x > 0 else -0.006), 0.2, 0))
    parts.append(_limb((0.4, 0.3, 0.1), (0.55, 0.55, 0.35), 0.06, 0.03, C.BARK))
    parts.append(_limb((-0.3, 0.25, -0.15), (-0.45, 0.42, -0.42), 0.045, 0.02, C.BARK, 4))
    for k in range(4):                                                  # bracket fungi along the side
        x = rng.uniform(-0.8, 0.8)
        parts.append(lathe([(0.0, 0), (0.07, 0.004), (0.06, 0.02), (0.0, 0.025)], 7, C.CREAM if k % 2 else C.SOIL).scale(1, 1, 0.55)
                     .move(x, 0.18 + rng.uniform(-0.05, 0.05), 0.2))
    parts += _tuft(rng, (0.9, 0, -0.25), 5) + _tuft(rng, (-0.6, 0, 0.27), 4)
    parts.append(icosphere(0.05, 0, C.RED).scale(1, 0.5, 1).move(-0.2, 0.42, 0.0))
    return merge(*parts).rot("y", rng.uniform(0, 360)), "aabb"

@asset("dead_tree", "biome", ["tree", "dead", "swamp", "volcanic", "snow"], [
    {"seed": 770, "height": 3.2, "suffix": "a"}, {"seed": 771, "height": 2.4, "suffix": "b"},
], name="Toter Baum")
def dead_tree(rng, height=3.0):
    parts = _trunk(rng, 0.17, 0.06, height * 0.7, roots=4)
    tip = np.array((rng.uniform(-0.15, 0.15), height * 0.95, rng.uniform(-0.15, 0.15)))
    parts.append(_limb((0, height * 0.68, 0), tip, 0.07, 0.015, C.BARK, 5))

    def branch(p, d, L, r, depth):
        end = p + d * L
        parts.append(_limb(p, end, r, r * 0.55, C.BARK, 4 if depth else 5))
        if depth < 2:
            for s in (-1, 1):
                nd = d + np.array((rng.uniform(-0.6, 0.6), rng.uniform(0.1, 0.5) * s * 0.5 + 0.2, rng.uniform(-0.6, 0.6)))
                nd /= np.linalg.norm(nd)
                branch(end, nd, L * rng.uniform(0.5, 0.7), r * 0.55, depth + 1)

    for k in range(int(rng.integers(3, 5))):
        y = height * rng.uniform(0.35, 0.8)
        a = rng.uniform(0, 2 * math.pi)
        d = np.array((math.cos(a), rng.uniform(0.4, 0.9), math.sin(a))); d /= np.linalg.norm(d)
        branch(np.array((0, y, 0)), d, height * rng.uniform(0.22, 0.32), 0.06, 0)
    if rng.random() < 0.6:                                                # a hollow knot
        parts.append(icosphere(0.06, 0, C.TRIM_DARK).scale(0.6, 1.2, 0.3).move(0, height * 0.35, 0.15))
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
    trunk_h = height * 0.2
    parts = _trunk(rng, 0.15, 0.06, height * 0.8, roots=3)
    crown = height - trunk_h
    tiers += 1
    for i in range(tiers):
        t = i / max(tiers - 1, 1)
        r = (height * 0.29 + (height * 0.1 - height * 0.29) * t ** 0.9) * rng.uniform(0.93, 1.07)
        th = crown / tiers * 1.55
        y = trunk_h + t * (crown - th * 0.9)
        rot = rng.uniform(0, 360)
        sk = _skirt(rng, r, th, r * 0.28, 7 if r > 0.6 else 6, C.LEAF_DARK, C.LEAF_DARK)
        nrm = sk.face_normals()
        top = nrm[:, 1] > 0.2
        k = rng.uniform(0.62, 0.78)
        cap = sk.copy(); cap.f = cap.f[top]; cap.c = np.full(top.sum(), C.SNOW)
        cap.v = (cap.v - (0, th, 0)) * k + (0, th + 0.03, 0)
        parts += [sk.rot("y", rot).move(y=y), cap.rot("y", rot).move(y=y)]
    parts.append(lathe([(0.05, 0), (0.0, height * 0.09)], 4, C.SNOW).move(0, height * 0.97, 0))
    parts += [icosphere(0.08, 0, C.SNOW).scale(1.4, 0.35, 1.4).move(math.cos(a) * 0.35, 0.02, math.sin(a) * 0.35) for a in (0.5, 2.6, 4.4)]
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
