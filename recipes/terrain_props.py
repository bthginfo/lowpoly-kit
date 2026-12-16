"""Kit: terrain props that sit on terrain tiles (same grid, water level and palette)."""
import math
from lpk.geo import merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk.terrain import WATER_Y


@asset("flowers", "terrain", ["flower", "plant", "decal"], [
    {"seed": 500, "colors": "yellow", "suffix": "yellow"},
    {"seed": 501, "colors": "white", "suffix": "white"},
    {"seed": 502, "colors": "purple", "suffix": "purple"},
    {"seed": 503, "colors": "mixed", "suffix": "mixed"},
], name="Blumen")
def flowers(rng, colors="mixed"):
    pal = {"yellow": [C.FLOWER_YELLOW], "white": [C.FLOWER_WHITE], "purple": [C.FLOWER_PURPLE],
           "mixed": [C.FLOWER_YELLOW, C.FLOWER_WHITE, C.FLOWER_PURPLE]}[colors]
    parts = []
    for k in range(int(rng.integers(10, 15))):
        a = rng.uniform(0, 2 * math.pi); d = math.sqrt(rng.uniform(0, 1)) * 0.4
        x, z = math.cos(a) * d, math.sin(a) * d
        h = rng.uniform(0.14, 0.3)
        stem = cylinder(0.012, 0.008, h, 3, C.GRASS).rot("x", rng.uniform(-12, 12)).rot("z", rng.uniform(-12, 12))
        top = stem.v[stem.v[:, 1].argmax()] + (x, 0, z)
        col = pal[int(rng.integers(len(pal)))]
        np_ = 5 if col != C.FLOWER_PURPLE else 4
        s_ = rng.uniform(0.8, 1.2)
        tilt = rng.uniform(10, 30)
        for i in range(np_):                                     # petals
            pet = icosphere(0.03 * s_, 0, col).scale(1.25, 0.32, 0.75).move(0.032 * s_, 0, 0).rot("z", tilt).rot("y", i * 360 / np_)
            parts.append(pet.move(*top))
        parts.append(icosphere(0.02 * s_, 0, C.FLOWER_YELLOW if col != C.FLOWER_YELLOW else C.WOOD).move(top[0], top[1] + 0.012, top[2]))
        for j in range(2):                                       # leaves
            parts.append(cylinder(0.028, 0, 0.1, 3, C.GRASS if j else C.LEAF).scale(1, 1, 0.4).rot("z", 55 + j * 10)
                         .rot("y", rng.uniform(0, 360)).move(x, h * (0.2 + 0.2 * j), z))
        parts.append(stem.move(x, 0, z))
    for _ in range(3):                                           # a few grass blades
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.1, 0.4)
        parts.append(cylinder(0.022, 0, rng.uniform(0.18, 0.3), 3, C.GRASS).rot("x", rng.uniform(-20, 20)).move(math.cos(a) * d, 0, math.sin(a) * d))
    return merge(*parts), None


@asset("reeds", "terrain", ["reed", "plant", "shore"], [
    {"seed": 510, "suffix": "a"}, {"seed": 511, "suffix": "b"},
], name="Schilf")
def reeds(rng):
    """Base at y = -0.35: works in shallow water near the shore and on land."""
    parts = []
    for k in range(int(rng.integers(9, 14))):
        a = rng.uniform(0, 2 * math.pi); d = math.sqrt(rng.uniform(0, 1)) * 0.3
        h = rng.uniform(0.75, 1.25)
        blade = cylinder(0.03, 0, h, 3, C.REED if k % 3 else C.GRASS)
        blade = blade.rot("x", rng.uniform(-12, 12)).rot("z", rng.uniform(-12, 12)).rot("y", rng.uniform(0, 360))
        parts.append(blade.move(math.cos(a) * d, -0.35, math.sin(a) * d))
        if k % 4 == 0:
            stalk_h = h * 1.05
            stalk = cylinder(0.01, 0.01, stalk_h, 3, C.REED).move(math.cos(a) * d, -0.35, math.sin(a) * d)
            head = cylinder(0.035, 0.03, 0.16, 5, C.SOIL_DARK).move(math.cos(a) * d, -0.35 + stalk_h - 0.05, math.sin(a) * d)
            parts += [stalk, head]
    return merge(*parts), None


@asset("lilypads", "terrain", ["water", "plant", "decal"], [
    {"seed": 520, "flower": True, "suffix": "flower"}, {"seed": 521, "flower": False, "suffix": "plain"},
], name="Seerosen")
def lilypads(rng, flower=True):
    """Floats at water level (place on a water tile at its y)."""
    parts = []
    y = WATER_Y + 0.006
    for k in range(int(rng.integers(3, 5))):
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.15, 0.55) if k else 0
        r = rng.uniform(0.14, 0.22)
        pad = cylinder(r, r, 0.012, 9, C.LEAF if k % 2 else C.LEAF_LIGHT).rot("y", rng.uniform(0, 360))
        parts.append(pad.move(math.cos(a) * d, y, math.sin(a) * d))
    if flower:
        petals = []
        for i in range(6):
            p = cylinder(0.045, 0, 0.09, 3, C.FLOWER_WHITE).rot("z", 55).rot("y", i * 60)
            petals.append(p)
        core = icosphere(0.03, 0, C.FLOWER_YELLOW).move(y=0.03)
        parts.append(merge(*petals, core).move(0, y + 0.012, 0))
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
        plank = box(width + rng.uniform(-0.04, 0.04), 0.05, 2 * half / n - 0.025,
                    C.WOOD_LIGHT if k % 3 else C.WOOD).move(y=-0.025).rot("x", tilt)
        parts.append(plank.move(rng.uniform(-0.02, 0.02), y, z))
    for sx in (-1, 1):
        # side beams follow the arch in segments
        for k in range(6):
            z0, z1 = -half + k * (2 * half / 6), -half + (k + 1) * (2 * half / 6)
            y0, y1 = arch(z0) - 0.07, arch(z1) - 0.07
            L = math.hypot(z1 - z0, y1 - y0)
            ang = math.degrees(math.atan2(y1 - y0, z1 - z0))
            beam = box(0.1, 0.1, L + 0.02, C.WOOD).move(y=-0.05).rot("x", -ang)
            parts.append(beam.move(sx * (width / 2 - 0.05), (y0 + y1) / 2, (z0 + z1) / 2))
        # posts and rail
        posts = [-1.05, 0.0, 1.05]
        tops = []
        for z in posts:
            y = arch(z)
            post = box(0.09, 0.62, 0.09, C.BARK).move(sx * (width / 2 + 0.02), y - 0.12, z)
            parts.append(post); tops.append((z, y + 0.5))
        for (z0, y0), (z1, y1) in zip(tops[:-1], tops[1:]):
            L = math.hypot(z1 - z0, y1 - y0)
            ang = math.degrees(math.atan2(y1 - y0, z1 - z0))
            rail = box(0.07, 0.07, L + 0.06, C.WOOD).move(y=-0.035).rot("x", -ang)
            parts.append(rail.move(sx * (width / 2 + 0.02), (y0 + y1) / 2, (z0 + z1) / 2))
    m = merge(*parts)
    return {"parts": [(m, "palette")], "collider": {"shape": "mesh"}}


@asset("stepping_stones", "terrain", ["stone", "water", "path"], [
    {"seed": 540, "suffix": ""},
], name="Trittsteine")
def stepping_stones(rng):
    """Flat stones across a water tile north-south; tops just above the water line."""
    parts = []
    for k, z in enumerate((-0.95, -0.3, 0.35, 0.95)):
        r = rng.uniform(0.24, 0.3)
        st = icosphere(r, 1).scale(1, 0.45, rng.uniform(0.8, 1.0)).jitter(rng, r * 0.1)
        st = st.paint(lambda n, c: C.STONE_LIGHT if n[1] > 0.6 else (C.STONE_DARK if n[1] < -0.1 else C.STONE))
        top = st.v[:, 1].max()
        parts.append(st.rot("y", rng.uniform(0, 360)).move(rng.uniform(-0.12, 0.12), WATER_Y + 0.07 - top, z))
    return merge(*parts)
