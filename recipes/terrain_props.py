"""Kit: terrain props that sit on terrain tiles (same grid, water level and palette)."""
import math
import numpy as np
from lpk import crag, flora
from lpk.geo import Mesh, merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk.terrain import WATER_Y

LEAVES = (C.LEAF_LIGHT, C.GRASS, C.LEAF)


def _blade(rng, x, z, h, w, a, lean, y=0.0, tones=LEAVES):
    u = np.array((math.cos(a), 0, math.sin(a))); p = np.array((x, y, z))
    return flora.shard([p, p + u * lean * 0.35 + (0, h * 0.6, 0), p + u * lean + (0, h, 0)], w, w * 0.5, u + (0, 0.35, 0), tones, cuts=(0.0, 0.5), belly=0.3)


@asset("flowers", "terrain", ["flower", "plant", "decal"], [
    {"seed": 500, "colors": "yellow", "suffix": "yellow"},
    {"seed": 501, "colors": "white", "suffix": "white"},
    {"seed": 502, "colors": "purple", "suffix": "purple"},
    {"seed": 503, "colors": "mixed", "suffix": "mixed"},
], name="Blumen")
def flowers(rng, colors="mixed"):
    """A small bed: thick stems with chunky blossoms of cut petals, broad leaves at the foot."""
    pal = {"yellow": [C.FLOWER_YELLOW], "white": [C.FLOWER_WHITE], "purple": [C.FLOWER_PURPLE],
           "mixed": [C.FLOWER_YELLOW, C.FLOWER_WHITE, C.FLOWER_PURPLE]}[colors]
    parts, spots = [], []
    for _ in range(200):
        if len(spots) == 9:
            break
        a = rng.uniform(0, 2 * math.pi); d = math.sqrt(rng.uniform(0, 1)) * 0.4; p = (math.cos(a) * d, math.sin(a) * d)
        if all(math.dist(p, q) > 0.17 for q in spots):
            spots.append(p)
    for k, (x, z) in enumerate(spots):
        h = rng.uniform(0.16, 0.32); col = pal[k % len(pal)]; a = rng.uniform(0, 2 * math.pi); s = rng.uniform(0.85, 1.2)
        lean = np.array((math.cos(a), 0, math.sin(a))) * rng.uniform(0.02, 0.06)
        foot = np.array((x, 0.0, z)); top = foot + lean + (0, h, 0)
        parts.append(flora.shard([foot, foot + lean * 0.4 + (0, h * 0.5, 0), top + (0, 0.012, 0)], 0.016, 0.014, (1, 0, 0), (C.GRASS, C.GRASS, C.LEAF), cuts=(0.0, 0.6), belly=0.5))
        n = 6 if col != C.FLOWER_PURPLE else 5; face = np.array((lean[0] * 3, 1.0, lean[2] * 3)); face /= np.linalg.norm(face)
        for i in range(n):                                       # petals: a shallow cup
            t = a + i * 2 * math.pi / n; u = np.array((math.cos(t), 0, math.sin(t))); u = u - face * (u @ face); u /= np.linalg.norm(u)
            parts.append(flora.shard([top + u * 0.008, top + u * 0.045 * s + face * 0.016 * s, top + u * 0.082 * s + face * 0.02 * s], 0.03 * s, 0.016 * s, face, (col, col, col), cuts=(0.0, 0.6), belly=0.65))
        parts.append(icosphere(0.022 * s, 0, C.FLOWER_YELLOW if col != C.FLOWER_YELLOW else C.WOOD).scale(1, 0.7, 1).move(*(top + face * 0.014)))
        for j in range(2):
            parts.append(_blade(rng, x, z, rng.uniform(0.07, 0.13), 0.026, a + 1.4 + j * 3.1, 0.08, tones=LEAVES if j else (C.GRASS, C.LEAF, C.LEAF_DARK)))
    for _ in range(5):
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.1, 0.42)
        parts.append(_blade(rng, math.cos(a) * d, math.sin(a) * d, rng.uniform(0.14, 0.24), 0.02, rng.uniform(0, 6.28), 0.05))
    return merge(*parts), None


@asset("reeds", "terrain", ["reed", "plant", "shore"], [
    {"seed": 510, "suffix": "a"}, {"seed": 511, "suffix": "b"},
], name="Schilf")
def reeds(rng):
    """Base at y = -0.35: works in shallow water near the shore and on land."""
    parts = []
    for k in range(int(rng.integers(11, 15))):
        a = 2.4 * k + rng.uniform(-0.3, 0.3); d = 0.04 + 0.27 * math.sqrt(k / 14)
        x, z = math.cos(a) * d, math.sin(a) * d; h = rng.uniform(0.7, 1.2)
        parts.append(_blade(rng, x, z, h, 0.036, a, rng.uniform(0.08, 0.26), -0.35, (C.GRASS, C.REED, C.LEAF) if k % 3 else LEAVES))
        if k % 3 == 0:                                           # cattail
            sh = h * rng.uniform(1.0, 1.15); l = np.array((math.cos(a), 0, math.sin(a))) * 0.05; foot = np.array((x, -0.35, z)); top = foot + l + (0, sh, 0)
            parts.append(flora.shard([foot, foot + l * 0.5 + (0, sh * 0.5, 0), top + (0, 0.13, 0)], 0.013, 0.012, (1, 0, 0), (C.REED,) * 3, cuts=(0.0, 0.7), belly=0.6))
            parts.append(lathe([(0.0, -0.1), (0.032, -0.085), (0.038, 0.0), (0.03, 0.075), (0.0, 0.09)], 6, C.SOIL_DARK).paint(lambda n, c: C.BARK if n[1] > 0.1 else None).move(*(top - (0, 0.06, 0))))
    return merge(*parts), None


@asset("lilypads", "terrain", ["water", "plant", "decal"], [
    {"seed": 520, "flower": True, "suffix": "flower"}, {"seed": 521, "flower": False, "suffix": "plain"},
], name="Seerosen")
def lilypads(rng, flower=True):
    """Floats at water level (place on a water tile at its y)."""
    parts, y, spots = [], WATER_Y + 0.004, [(0.0, 0.0, 0.2)]
    for _ in range(200):
        if len(spots) == 5:
            break
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.25, 0.62); r = rng.uniform(0.11, 0.21); p = (math.cos(a) * d, math.sin(a) * d)
        if all(math.dist(p, q[:2]) > r + q[2] - 0.01 for q in spots):
            spots.append((*p, r))
    for k, (x, z, r) in enumerate(spots):                        # thick pads with a notch, veined by their planes, rim turned up
        t0 = rng.uniform(0, 6.28); n = 9; tones = (C.LEAF_LIGHT, C.GRASS) if k % 2 else (C.GRASS, C.LEAF)
        V = [(x, y + 0.012, z), (x, y - 0.012, z)]; F, Cc = [], []
        for i in range(n):
            t = t0 + 0.24 + (2 * math.pi - 0.48) * i / (n - 1); q = r * rng.uniform(0.93, 1.05)
            V += [(x + math.cos(t) * q, y + 0.026, z + math.sin(t) * q), (x + math.cos(t) * q * 0.9, y - 0.012, z + math.sin(t) * q * 0.9)]
        for i in range(n - 1):
            a, b = 2 + 2 * i, 4 + 2 * i
            F += [(0, b, a), (1, a + 1, b + 1), (a, b, b + 1), (a, b + 1, a + 1)]; Cc += [tones[i % 2], C.LEAF_DARK, C.LEAF, C.LEAF]
        e = 2 * n
        F += [(0, 2, 3), (0, 3, 1), (0, e + 1, e), (0, 1, e + 1)]; Cc += [C.LEAF] * 4
        parts.append(Mesh(V, F, Cc))
    if flower:
        for ring, (n, l, up, w) in enumerate(((7, 0.11, 0.035, 0.036), (5, 0.07, 0.07, 0.03))):
            for i in range(n):
                t = 2 * math.pi * (i + ring * 0.5) / n; u = np.array((math.cos(t), 0, math.sin(t))); c = np.array((0.02, y + 0.02, 0.01))
                parts.append(flora.shard([c + u * 0.012, c + u * l * 0.6 + (0, up * 0.5, 0), c + u * l + (0, up, 0)], w, 0.018, (0, 1, 0) - u * 0.4, (C.FLOWER_WHITE, C.FLOWER_WHITE, C.CREAM) if ring else (C.FLOWER_WHITE, C.CREAM, C.CREAM), cuts=(0.0, 0.55), belly=0.6))
        parts.append(icosphere(0.028, 0, C.FLOWER_YELLOW).move(0.02, y + 0.06, 0.01))
    return merge(*parts), None


@asset("bridge", "terrain", ["bridge", "path", "wood"], [
    {"seed": 530, "suffix": ""},
], name="Brücke")
def bridge(rng):
    """Spans one water tile north-south, resting 0.3 m on the land tiles at both ends."""
    half, width, rise = 1.3, 1.2, 0.28
    parts = []
    n = 13
    def arch(z):
        return 0.05 + rise * (1 - (z / half) ** 2)
    for k in range(n):
        z = -half + (k + 0.5) * (2 * half / n)
        y = arch(z)
        tilt = math.degrees(math.atan(-2 * rise * z / half ** 2))
        plank = box(width + rng.uniform(-0.04, 0.04), 0.075, 2 * half / n - 0.022,
                    C.WOOD_LIGHT if k % 3 else C.WOOD).move(y=-0.05).rot("y", rng.uniform(-1.6, 1.6)).rot("x", tilt)
        parts.append(plank.move(rng.uniform(-0.02, 0.02), y, z))
    for sx in (-1, 1):
        # side beams follow the arch in segments
        for k in range(6):
            z0, z1 = -half + k * (2 * half / 6), -half + (k + 1) * (2 * half / 6)
            y0, y1 = arch(z0) - 0.07, arch(z1) - 0.07
            L = math.hypot(z1 - z0, y1 - y0)
            ang = math.degrees(math.atan2(y1 - y0, z1 - z0))
            beam = box(0.13, 0.13, L + 0.02, C.WOOD).move(y=-0.05).rot("x", -ang)
            parts.append(beam.move(sx * (width / 2 - 0.05), (y0 + y1) / 2, (z0 + z1) / 2))
        # posts and rail
        posts = [-1.05, 0.0, 1.05]
        tops = []
        for z in posts:
            y = arch(z)
            post = box(0.13, 0.66, 0.13, C.BARK).move(sx * (width / 2 + 0.03), y - 0.12, z)
            parts.append(box(0.17, 0.05, 0.17, C.WOOD).move(sx * (width / 2 + 0.03), y + 0.54, z))
            parts.append(box(0.15, 0.06, 0.15, C.CREAM).move(sx * (width / 2 + 0.03), y + 0.24, z))
            parts.append(post); tops.append((z, y + 0.5))
        for (z0, y0), (z1, y1) in zip(tops[:-1], tops[1:]):
            L = math.hypot(z1 - z0, y1 - y0)
            ang = math.degrees(math.atan2(y1 - y0, z1 - z0))
            rail = box(0.09, 0.09, L + 0.06, C.WOOD).move(y=-0.045).rot("x", -ang)
            parts.append(rail.move(sx * (width / 2 + 0.03), (y0 + y1) / 2, (z0 + z1) / 2))
    m = merge(*parts)
    return {"parts": [(m, "palette")], "collider": {"shape": "mesh"}}


@asset("stepping_stones", "terrain", ["stone", "water", "path"], [
    {"seed": 540, "suffix": ""},
], name="Trittsteine")
def stepping_stones(rng):
    """Flat hewn stones across a water tile north-south; tops just above the water line."""
    parts = []
    for z in (-0.95, -0.3, 0.35, 0.95):
        r = rng.uniform(0.25, 0.31); x = rng.uniform(-0.12, 0.12); a0 = rng.uniform(0, 6.28); pts = []; top = WATER_Y + 0.07
        for q, y in ((0.84, top), (1.05, top - 0.07), (0.9, top - 0.24)):
            pts += [(x + math.cos(a0 + i * 0.898 + q) * r * q * rng.uniform(0.92, 1.06), y, z + math.sin(a0 + i * 0.898 + q) * r * q * rng.uniform(0.82, 0.96)) for i in range(7)]
        parts.append(crag.hull(pts, lambda n, c: np.where(n[:, 1] > 0.8, C.STONE_LIGHT, np.where((n[:, 0] + n[:, 2]) > 0.5, C.STONE, C.STONE_DARK))))
        parts += [_blade(rng, x + math.cos(a) * r * 0.9, z + math.sin(a) * r * 0.8, rng.uniform(0.07, 0.12), 0.02, a, 0.05, WATER_Y - 0.02) for a in rng.uniform(0, 6.28, 2)]
    return merge(*parts)
