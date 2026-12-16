"""Kits: furniture (interiors of every region) and dungeon props. Origin = base centre,
front towards +Z. Spawn them with a room theme or building style palette: wood comes from the
shared wood slots, paint, cloth and accents from the palette set."""
import math
import numpy as np

from lpk.geo import Mesh, merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk.walls import slab, prism, beam
from lpk.walls_world import pole, paper_lantern, lattice, amphora
from lpk.building import _rod


def _leg(x, z, h, r=0.03, col=C.WOOD):
    return slab(x - r, x + r, 0, h, z - r, z + r, col)


def _cushion(x, y, z, w, d, h, col):
    return box(w, h, d, col).move(x, y, z)


def _fire(x, y, z, s=1.0):
    return [lathe([(0.0, 0), (0.12 * s, 0.05 * s), (0.1 * s, 0.2 * s), (0.0, 0.42 * s)], 6, C.FIRE).move(x, y, z),
            lathe([(0.0, 0), (0.07 * s, 0.04 * s), (0.05 * s, 0.14 * s), (0.0, 0.27 * s)], 5, C.FIRE_CORE).move(x, y, z)]


def _book_row(x0, x1, y, z, rng, depth=0.2):
    parts, x = [], x0
    cols = (C.CLOTH, C.ACCENT, C.ACCENT_DARK, C.CREAM, C.TRIM_DARK, C.LEAF_DARK, C.RED)
    while x < x1 - 0.03:
        w = rng.uniform(0.03, 0.06); h = rng.uniform(0.18, 0.28)
        lean = rng.random() < 0.1
        b = slab(x, x + w, y, y + h, z - depth / 2, z + depth / 2, cols[int(rng.integers(len(cols)))])
        parts.append(b.rot("z", -12).move(x * 0.0, 0, 0) if lean else b)
        x += w + 0.004
    return parts


# ------------------------------------------------------------------ furniture
@asset("bed", "furniture", ["furniture", "bed"], [{"seed": 1500, "suffix": ""}], name="Bett")
def bed(rng):
    p = [_leg(x, z, 0.35, 0.04) for x in (-0.45, 0.45) for z in (-0.95, 0.95)]
    p.append(slab(-0.5, 0.5, 0.25, 0.38, -1.0, 1.0, C.WOOD))
    p.append(slab(-0.52, 0.52, 0.0, 1.0, -1.05, -0.95, C.WOOD))                     # headboard
    p.append(slab(-0.44, 0.44, 0.55, 0.9, -1.07, -1.05, C.WOOD_LIGHT))
    p.append(slab(-0.52, 0.52, 0.0, 0.6, 0.95, 1.03, C.WOOD))
    p.append(_cushion(0, 0.38, 0.0, 0.94, 1.9, 0.14, C.CREAM))                     # mattress
    p.append(_cushion(0, 0.52, -0.72, 0.6, 0.3, 0.12, C.PAPER))                    # pillow
    p.append(slab(-0.5, 0.5, 0.44, 0.56, -0.35, 0.98, C.CLOTH))                    # quilt
    for k in range(5):
        p.append(slab(-0.505, 0.505, 0.47, 0.565, -0.3 + k * 0.26, -0.27 + k * 0.26, C.CREAM))
    p.append(slab(-0.5, 0.5, 0.2, 0.56, 0.96, 0.98, C.CLOTH))
    return merge(*p), "aabb"


@asset("bed_double", "furniture", ["furniture", "bed"], [{"seed": 1501, "suffix": ""}], name="Doppelbett")
def bed_double(rng):
    p = [_leg(x, z, 0.35, 0.05) for x in (-0.75, 0.75) for z in (-0.95, 0.95)]
    p.append(slab(-0.8, 0.8, 0.25, 0.38, -1.0, 1.0, C.WOOD))
    for x in (-0.8, 0.8):                                                             # bedposts with finials
        p.append(cylinder(0.05, 0.05, 1.4, 6, C.WOOD).move(x, 0, -1.0))
        p.append(icosphere(0.07, 0, C.WOOD_LIGHT).move(x, 1.45, -1.0))
    p.append(slab(-0.8, 0.8, 0.4, 1.15, -1.04, -0.98, C.WOOD))
    p.append(prism([(-0.6, 1.15), (0.6, 1.15), (0, 1.35)], -1.04, -0.98, C.WOOD))
    p.append(_cushion(0, 0.38, 0.0, 1.5, 1.9, 0.14, C.CREAM))
    for x in (-0.38, 0.38):
        p.append(_cushion(x, 0.52, -0.72, 0.6, 0.3, 0.13, C.PAPER))
    p.append(slab(-0.8, 0.8, 0.44, 0.57, -0.3, 0.98, C.CLOTH))
    p.append(slab(-0.81, 0.81, 0.5, 0.58, 0.55, 0.75, C.ACCENT))
    return merge(*p), "aabb"


@asset("table", "furniture", ["furniture", "table"], [{"seed": 1502, "suffix": ""}], name="Tisch")
def table(rng):
    p = [_leg(x, z, 0.72, 0.04) for x in (-0.7, 0.7) for z in (-0.4, 0.4)]
    p.append(slab(-0.8, 0.8, 0.72, 0.78, -0.48, 0.48, C.WOOD_LIGHT))
    for z in (-0.18, 0.0, 0.18):
        p.append(slab(-0.8, 0.8, 0.779, 0.782, z - 0.004, z + 0.004, C.WOOD))
    p.append(slab(-0.68, 0.68, 0.55, 0.6, -0.02, 0.02, C.WOOD))
    # place settings: plates, mugs, a loaf and a candle
    for x, z in ((-0.45, 0.25), (0.45, 0.25), (-0.45, -0.25), (0.45, -0.25)):
        p.append(cylinder(0.12, 0.1, 0.02, 10, C.CREAM).move(x, 0.78, z))
        p.append(cylinder(0.045, 0.045, 0.1, 7, C.TRIM_DARK if x < 0 else C.METAL).move(x + 0.17, 0.78, z * 0.6))
    p.append(icosphere(0.12, 1, C.WOOD_LIGHT).scale(1.5, 0.7, 1).move(0, 0.83, 0.05))
    p.append(cylinder(0.03, 0.03, 0.15, 6, C.CREAM).move(0.1, 0.78, -0.12))
    p += _fire(0.1, 0.93, -0.12, 0.3)
    return merge(*p), "aabb"


@asset("chair", "furniture", ["furniture", "seat"], [{"seed": 1503, "suffix": ""}], name="Stuhl")
def chair(rng):
    p = [_leg(x, z, 0.45, 0.025) for x in (-0.2, 0.2) for z in (-0.2, 0.2)]
    p.append(slab(-0.23, 0.23, 0.43, 0.48, -0.23, 0.23, C.WOOD_LIGHT))
    for x in (-0.2, 0.2):
        p.append(slab(x - 0.025, x + 0.025, 0.48, 0.95, -0.225, -0.175, C.WOOD))
    for y in (0.65, 0.85):
        p.append(slab(-0.2, 0.2, y, y + 0.06, -0.22, -0.18, C.WOOD))
    p.append(slab(-0.19, 0.19, 0.48, 0.52, -0.19, 0.19, C.CLOTH))
    return merge(*p), "aabb"


@asset("stool", "furniture", ["furniture", "seat"], [{"seed": 1504, "suffix": ""}], name="Hocker")
def stool(rng):
    p = [cylinder(0.18, 0.18, 0.06, 8, C.WOOD_LIGHT).move(0, 0.42, 0)]
    for k in range(3):
        a = 2 * math.pi * k / 3
        p.append(pole(math.cos(a) * 0.2, 0, math.sin(a) * 0.2, math.cos(a) * 0.1, 0.43, math.sin(a) * 0.1, 0.025, C.WOOD, 5))
    return merge(*p), "aabb"


@asset("wardrobe", "furniture", ["furniture", "storage"], [{"seed": 1505, "suffix": ""}], name="Schrank")
def wardrobe(rng):
    p = [slab(-0.55, 0.55, 0.08, 1.95, -0.3, 0.3, C.WOOD)]
    p.append(slab(-0.6, 0.6, 1.95, 2.05, -0.34, 0.34, C.WOOD_LIGHT))
    p.append(slab(-0.58, 0.58, 0.0, 0.1, -0.32, 0.32, C.WOOD_LIGHT))
    for x0, x1 in ((-0.52, -0.01), (0.01, 0.52)):
        p.append(slab(x0, x1, 0.14, 1.9, 0.3, 0.32, C.TRIM))
        p.append(slab(x0 + 0.06, x1 - 0.06, 0.25, 0.95, 0.32, 0.335, C.TRIM_DARK))
        p.append(slab(x0 + 0.06, x1 - 0.06, 1.05, 1.8, 0.32, 0.335, C.TRIM_DARK))
        hx = x1 - 0.05 if x0 < 0 else x0 + 0.05
        p.append(icosphere(0.025, 0, C.METAL).move(hx, 1.0, 0.35))
    p.append(prism([(-0.6, 2.05), (0.6, 2.05), (0, 2.22)], 0.3, 0.34, C.WOOD_LIGHT))
    return merge(*p), "aabb"


@asset("bookshelf", "furniture", ["furniture", "storage", "books"], [{"seed": 1506, "suffix": ""}], name="Bücherregal")
def bookshelf(rng):
    p = [slab(-0.6, 0.6, 0, 2.0, -0.2, -0.17, C.WOOD)]
    for x in (-0.6, 0.6):
        p.append(slab(x - 0.03, x + 0.03, 0, 2.05, -0.2, 0.15, C.WOOD))
    for y in (0.05, 0.5, 0.95, 1.4, 1.85):
        p.append(slab(-0.6, 0.6, y, y + 0.04, -0.2, 0.15, C.WOOD_LIGHT))
        if y < 1.8:
            p += _book_row(-0.55, 0.55 if rng.random() < 0.7 else 0.25, y + 0.04, -0.03, rng)
    p.append(icosphere(0.08, 1, C.CREAM).move(0.42, 1.03, 0.0))                     # skull ornament / globe
    p.append(lathe([(0.0, 0), (0.06, 0.01), (0.06, 0.12), (0.0, 0.12)], 7, C.ACCENT).move(0.4, 1.44, 0))
    return merge(*p), "aabb"


@asset("shelf_jars", "furniture", ["furniture", "storage", "kitchen"], [{"seed": 1507, "suffix": ""}], name="Vorratsregal")
def shelf_jars(rng):
    p = []
    for x in (-0.55, 0.55):
        p.append(slab(x - 0.03, x + 0.03, 0, 1.7, -0.2, 0.15, C.WOOD))
    for y in (0.1, 0.6, 1.1, 1.6):
        p.append(slab(-0.58, 0.58, y, y + 0.04, -0.2, 0.15, C.WOOD_LIGHT))
        x = -0.48
        while x < 0.45:
            kind = int(rng.integers(4))
            if kind == 0:
                p.append(lathe([(0.0, 0), (0.07, 0.0), (0.08, 0.12), (0.04, 0.2), (0.05, 0.23), (0.0, 0.23)], 7, C.ROOF_DARK).move(x, y + 0.04, 0))
            elif kind == 1:
                p.append(cylinder(0.06, 0.06, 0.16, 7, C.ICE).move(x, y + 0.04, 0))
                p.append(cylinder(0.062, 0.062, 0.03, 7, C.CLOTH).move(x, y + 0.2, 0))
                p.append(icosphere(0.04, 0, C.RED).move(x, y + 0.1, 0))
            elif kind == 2:
                p.append(icosphere(0.08, 1, C.LEAF_LIGHT).scale(1, 0.8, 1).move(x, y + 0.1, 0))
            else:
                p.append(slab(x - 0.08, x + 0.08, y + 0.04, y + 0.12, -0.08, 0.08, C.WOOD))
                for q in range(3):
                    p.append(icosphere(0.035, 0, C.FLOWER_YELLOW).move(x - 0.04 + q * 0.04, y + 0.13, 0))
            x += 0.2
    for k in range(3):                                                                # sausages hanging
        p.append(cylinder(0.03, 0.03, 0.25, 6, C.CLOTH).move(-0.3 + k * 0.25, 1.35, 0.12))
    return merge(*p), "aabb"


@asset("chest", "furniture", ["furniture", "storage", "chest"], [{"seed": 1508, "suffix": ""}, {"seed": 1509, "suffix": "open", "open": True}],
       name="Truhe")
def chest(rng, open=False):
    p = [slab(-0.45, 0.45, 0, 0.42, -0.28, 0.28, C.WOOD)]
    for x in (-0.38, 0.38):
        p.append(slab(x - 0.04, x + 0.04, 0, 0.44, -0.29, 0.29, C.METAL))
    if open:
        lid = []
        for k in range(5):
            a0, a1 = math.pi * k / 5, math.pi * (k + 1) / 5
            lid.append(beam(-0.28 + 0.28 * (1 - math.cos(a0)), 0.42 + 0.14 * math.sin(a0), -0.28 + 0.28 * (1 - math.cos(a1)),
                            0.42 + 0.14 * math.sin(a1), 0.04, 0.9, 0, C.WOOD).rot("y", 90))
        p += [m.rot("x", 75).move(0, 0.42 + 0.05, -0.28) for m in lid]
        p.append(slab(-0.42, 0.42, 0.3, 0.42, -0.25, 0.25, C.FLOWER_YELLOW))         # gold
        for _ in range(12):
            p.append(cylinder(0.04, 0.04, 0.012, 8, C.FLOWER_YELLOW).rot("x", rng.uniform(-30, 30)).move(rng.uniform(-0.35, 0.35), 0.43 + rng.uniform(0, 0.05), rng.uniform(-0.2, 0.2)))
        p.append(icosphere(0.05, 0, C.RED).move(0.1, 0.47, 0.05)); p.append(icosphere(0.05, 0, C.ACCENT).move(-0.15, 0.46, -0.05))
    else:
        for k in range(5):                                                            # rounded lid
            a0, a1 = math.pi * k / 5, math.pi * (k + 1) / 5
            p.append(slab(-0.45, 0.45, 0, 0.04, 0, 0, C.WOOD).move(0, 0, 0))
            p.append(beam(-0.28 * math.cos(a0), 0.42 + 0.14 * math.sin(a0), -0.28 * math.cos(a1), 0.42 + 0.14 * math.sin(a1), 0.04, 0.9, 0, C.WOOD).rot("y", 90))
        p.append(slab(-0.06, 0.06, 0.32, 0.46, 0.28, 0.31, C.FLOWER_YELLOW))
    return merge(*[q for q in p if len(q.f)]), "aabb"


@asset("fireplace", "furniture", ["furniture", "fire", "hearth"], [{"seed": 1510, "suffix": ""}], name="Kamin")
def fireplace(rng):
    p = [slab(-0.9, 0.9, 0, 1.3, -0.45, 0.0, C.STONE)]
    p.append(slab(-0.55, 0.55, 0.1, 0.95, -0.35, 0.01, C.SOIL_DARK))                # firebox
    for x in (-0.9, 0.55):
        for y in np.arange(0, 1.2, 0.25):
            p.append(slab(x, x + 0.35, y + 0.01, y + 0.24, -0.02, 0.03, C.STONE_LIGHT if int(y * 4) % 2 else C.STONE))
    p.append(slab(-1.0, 1.0, 1.25, 1.38, -0.5, 0.12, C.WOOD))                        # mantel
    p.append(slab(-0.6, 0.6, 1.3, 3.0, -0.45, -0.1, C.STONE))                         # chimney breast
    p.append(slab(-0.9, 0.9, 0, 0.08, 0, 0.45, C.STONE_DARK))                          # hearth stone
    for k in range(3):                                                                # logs and fire
        p.append(cylinder(0.06, 0.06, 0.6, 6, C.BARK).rot("z", 90).rot("y", -15 + k * 15).move(0.3, 0.16 + (k == 2) * 0.1, -0.18))
    p += _fire(-0.1, 0.12, -0.2, 1.1) + _fire(0.15, 0.12, -0.15, 0.8)
    p.append(cylinder(0.2, 0.17, 0.22, 8, C.METAL).move(-0.25, 0.45, -0.2))           # pot on a hook
    p.append(slab(-0.26, -0.24, 0.65, 0.95, -0.21, -0.19, C.METAL))
    for k, col in enumerate((C.CREAM, C.ACCENT, C.ROOF_DARK)):                         # mantel things
        p.append(lathe([(0.0, 0), (0.05, 0.0), (0.06, 0.1), (0.03, 0.18), (0.0, 0.18)], 7, col).move(-0.6 + k * 0.5, 1.38, -0.2))
    p.append(cylinder(0.03, 0.03, 0.2, 6, C.CREAM).move(0.75, 1.38, -0.15))
    p += _fire(0.75, 1.58, -0.15, 0.25)
    return merge(*p), "aabb"


@asset("kitchen_counter", "furniture", ["furniture", "kitchen"], [{"seed": 1511, "suffix": ""}], name="Küchenbank")
def kitchen_counter(rng):
    p = [slab(-0.9, 0.9, 0, 0.85, -0.3, 0.3, C.WOOD)]
    p.append(slab(-0.95, 0.95, 0.85, 0.92, -0.33, 0.33, C.WOOD_LIGHT))
    for x0 in (-0.85, -0.28, 0.29):
        p.append(slab(x0, x0 + 0.54, 0.1, 0.78, 0.3, 0.32, C.TRIM))
        p.append(icosphere(0.022, 0, C.METAL).move(x0 + 0.27, 0.7, 0.34))
    p.append(slab(-0.3, 0.2, 0.92, 0.95, -0.1, 0.2, C.WOOD))                           # cutting board
    for k, col in enumerate((C.RED, C.LEAF, C.FLOWER_YELLOW, C.CREAM)):
        p.append(icosphere(0.05, 0, col).move(-0.2 + k * 0.09, 0.98, 0.05))
    p.append(slab(-0.1, 0.1, 0.951, 0.955, -0.05, -0.03, C.METAL))
    p.append(lathe([(0.0, 0), (0.14, 0.0), (0.18, 0.15), (0.0, 0.15)], 8, C.METAL).move(0.55, 0.92, 0))
    p.append(lathe([(0.0, 0), (0.08, 0.0), (0.1, 0.18), (0.05, 0.28), (0.06, 0.3), (0.0, 0.3)], 7, C.ROOF_DARK).move(-0.7, 0.92, -0.1))
    for k in range(4):                                                                 # hanging utensils
        p.append(slab(-0.6 + k * 0.15, -0.59 + k * 0.15, 1.3, 1.6, -0.3, -0.29, C.METAL))
    p.append(slab(-0.7, 0.0, 1.6, 1.62, -0.32, -0.27, C.METAL))
    return merge(*p), "aabb"


@asset("bar_counter", "furniture", ["furniture", "tavern"], [{"seed": 1512, "suffix": ""}], name="Tresen")
def bar_counter(rng):
    p = [slab(-1.0, 1.0, 0, 1.05, -0.25, 0.25, C.WOOD)]
    p.append(slab(-1.05, 1.05, 1.05, 1.12, -0.32, 0.32, C.WOOD_LIGHT))
    for x in np.linspace(-0.9, 0.9, 7):
        p.append(slab(x - 0.06, x + 0.06, 0.1, 0.95, 0.25, 0.27, C.TRIM))
    p.append(slab(-1.0, 1.0, 0.05, 0.1, 0.25, 0.35, C.METAL))                          # foot rail
    for x in (-0.6, -0.1, 0.5):
        p.append(cylinder(0.045, 0.045, 0.14, 7, C.CREAM).move(x, 1.12, 0.1))
        p.append(cylinder(0.05, 0.05, 0.03, 7, C.FLOWER_WHITE).move(x, 1.26, 0.1))
    p.append(cylinder(0.16, 0.16, 0.36, 8, C.WOOD).rot("z", 90).move(0.85, 1.32, -0.1))   # keg
    p.append(slab(0.6, 0.66, 1.28, 1.34, -0.12, -0.08, C.METAL))
    return merge(*p), "aabb"


@asset("rug", "furniture", ["furniture", "rug"], [{"seed": 1513, "suffix": "long", "w": 1.6, "d": 2.6}, {"seed": 1514, "suffix": "round", "round": True}],
       name="Teppich")
def rug(rng, w=1.6, d=2.6, round=False):
    p = []
    if round:
        for k, (r, col) in enumerate(((1.0, C.CLOTH), (0.85, C.ACCENT), (0.7, C.CLOTH), (0.45, C.CREAM), (0.25, C.ACCENT_DARK))):
            p.append(cylinder(r, r, 0.012 + k * 0.002, 18, col))
    else:
        p.append(slab(-w / 2, w / 2, 0, 0.012, -d / 2, d / 2, C.CLOTH))
        p.append(slab(-w / 2 + 0.1, w / 2 - 0.1, 0, 0.014, -d / 2 + 0.1, d / 2 - 0.1, C.ACCENT))
        p.append(slab(-w / 2 + 0.18, w / 2 - 0.18, 0, 0.016, -d / 2 + 0.18, d / 2 - 0.18, C.CLOTH))
        for k in range(5):
            z = -d / 2 + 0.5 + k * (d - 1.0) / 4
            p.append(box(0.3, 0.004, 0.3, C.CREAM).rot("y", 45).move(0, 0.016, z))
        for z in (-d / 2, d / 2):
            for x in np.arange(-w / 2 + 0.05, w / 2, 0.08):
                p.append(slab(x - 0.012, x + 0.012, 0, 0.008, z - 0.07 * (z < 0), z + 0.07 * (z > 0), C.CREAM))
    return merge(*p), "aabb"


@asset("chandelier", "furniture", ["furniture", "light"], [{"seed": 1515, "suffix": ""}], name="Kronleuchter")
def chandelier(rng):
    """Origin at the ceiling (hangs down 1.2 m)."""
    p = [slab(-0.01, 0.01, -0.75, 0, -0.01, 0.01, C.METAL), cylinder(0.06, 0.04, 0.12, 6, C.METAL).move(0, -0.87, 0)]
    n = 8
    for k in range(n):                                          # iron ring of eight bars
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p.append(_rod(np.array([math.cos(a0) * 0.5, -0.85, math.sin(a0) * 0.5]), np.array([math.cos(a1) * 0.5, -0.85, math.sin(a1) * 0.5]), 0.03, C.WOOD, 4))
    for k in range(6):
        a = 2 * math.pi * k / 6
        x, z = math.cos(a) * 0.5, math.sin(a) * 0.5
        p.append(_rod(np.array([0, -0.12, 0]), np.array([x, -0.82, z]), 0.007, C.METAL, 3))
        p.append(cylinder(0.04, 0.04, 0.03, 6, C.METAL).move(x, -0.85, z))
        p.append(cylinder(0.025, 0.025, 0.12, 6, C.CREAM).move(x, -0.82, z))
        p += _fire(x, -0.7, z, 0.2)
    return merge(*p), None


@asset("candelabra", "furniture", ["furniture", "light"], [{"seed": 1516, "suffix": ""}], name="Kerzenständer")
def candelabra(rng):
    p = [lathe([(0.15, 0), (0.12, 0.04), (0.03, 0.08), (0.025, 1.2), (0.0, 1.2)], 8, C.METAL)]
    for k in range(-1, 2):
        x = k * 0.18
        p.append(slab(min(0, x), max(0, x) + 0.01, 1.15, 1.18, -0.01, 0.01, C.METAL))
        p.append(cylinder(0.035, 0.03, 0.04, 6, C.METAL).move(x, 1.18, 0))
        p.append(cylinder(0.025, 0.025, 0.18 - abs(k) * 0.04, 6, C.CREAM).move(x, 1.22, 0))
        p += _fire(x, 1.4 - abs(k) * 0.04, 0, 0.2)
    return merge(*p), "aabb"


@asset("armor_stand", "furniture", ["furniture", "hall"], [{"seed": 1517, "suffix": ""}], name="Rüstung")
def armor_stand(rng):
    p = [slab(-0.3, 0.3, 0, 0.08, -0.3, 0.3, C.WOOD), cylinder(0.03, 0.03, 1.3, 5, C.WOOD).move(0, 0.08, 0)]
    p.append(lathe([(0.12, 0), (0.24, 0.1), (0.26, 0.4), (0.2, 0.6), (0.1, 0.62), (0.0, 0.62)], 8, C.STONE_LIGHT).scale(1, 1, 0.7).move(0, 0.95, 0))
    for x in (-0.3, 0.3):
        p.append(icosphere(0.11, 1, C.STONE_LIGHT).scale(1, 0.7, 1).move(x, 1.52, 0))
        p.append(cylinder(0.06, 0.05, 0.5, 6, C.STONE).move(x * 1.05, 1.0, 0))
    p.append(lathe([(0.0, 0), (0.14, 0.02), (0.15, 0.2), (0.12, 0.3), (0.0, 0.33)], 8, C.STONE_LIGHT).move(0, 1.62, 0))
    p.append(slab(-0.1, 0.1, 1.73, 1.76, 0.1, 0.15, C.SOIL_DARK))
    p.append(lathe([(0.12, 0), (0.24, 0.1), (0.2, 0.5), (0.0, 0.5)], 8, C.STONE).scale(1, 1, 0.5).move(0, 0.45, 0))
    p.append(slab(-0.02, 0.02, 0.1, 1.9, 0.25, 0.29, C.METAL))                         # spear
    p.append(lathe([(0.05, 0), (0.0, 0.2)], 4, C.STONE_LIGHT).move(0, 1.9, 0.27))
    p.append(prism([(-0.22, 0.0), (0.22, 0.0), (0.22, 0.4), (0.0, 0.55), (-0.22, 0.4)], -0.03, 0.03, C.CLOTH).rot("y", 90).move(-0.35, 0.6, 0))
    return merge(*p), "aabb"


@asset("potted_plant", "furniture", ["furniture", "plant"], [{"seed": 1518, "suffix": ""}], name="Topfpflanze")
def potted_plant(rng):
    p = [lathe([(0.16, 0), (0.22, 0.35), (0.24, 0.38), (0.0, 0.38)], 9, C.ROOF_DARK)]
    p.append(cylinder(0.21, 0.21, 0.02, 9, C.SOIL).move(0, 0.34, 0))
    for k in range(9):
        a = 2 * math.pi * k / 9 + rng.uniform(-0.2, 0.2)
        L = rng.uniform(0.5, 0.9)
        tip = np.array([math.cos(a) * L * 0.6, 0.35 + L, math.sin(a) * L * 0.6])
        p.append(_rod(np.array([0, 0.36, 0]), tip, 0.012, C.LEAF_DARK, 4))
        leaf = icosphere(0.12, 0, C.LEAF if k % 2 else C.LEAF_LIGHT).scale(0.6, 0.15, 1.6)
        p.append(leaf.rot("y", -math.degrees(a) + 90).move(*tip))
    return merge(*p), {"shape": "cylinder", "radius": 0.24, "height": 1.3}


@asset("desk", "furniture", ["furniture", "table", "study"], [{"seed": 1519, "suffix": ""}], name="Schreibpult")
def desk(rng):
    p = [slab(-0.65, 0.65, 0.72, 0.77, -0.35, 0.35, C.WOOD_LIGHT)]
    p.append(slab(-0.62, -0.2, 0.0, 0.72, -0.32, 0.32, C.WOOD))
    for y in (0.08, 0.32, 0.55):
        p.append(slab(-0.58, -0.24, y, y + 0.18, 0.32, 0.34, C.TRIM))
        p.append(icosphere(0.02, 0, C.METAL).move(-0.41, y + 0.09, 0.35))
    p += [_leg(0.58, z, 0.72, 0.035) for z in (-0.3, 0.3)]
    p.append(slab(-0.3, 0.1, 0.77, 0.79, -0.2, 0.1, C.PAPER))                          # open book
    p.append(slab(-0.11, -0.09, 0.79, 0.8, -0.2, 0.1, C.TRIM_DARK))
    p.append(cylinder(0.04, 0.04, 0.07, 6, C.TRIM_DARK).move(0.25, 0.77, -0.15))         # ink + quill
    p.append(_rod(np.array([0.25, 0.83, -0.15]), np.array([0.32, 1.05, -0.05]), 0.01, C.CREAM, 4))
    p.append(cylinder(0.08, 0.08, 0.01, 8, C.PAPER).rot("z", 90).move(0.45, 0.85, 0.1))  # scroll
    p.append(cylinder(0.035, 0.035, 0.3, 6, C.PAPER).rot("z", 90).move(0.45, 0.81, 0.1))
    return merge(*p), "aabb"


@asset("bathtub", "furniture", ["furniture", "bath"], [{"seed": 1520, "suffix": ""}], name="Badezuber")
def bathtub(rng):
    p = [lathe([(0.0, 0), (0.55, 0.02), (0.6, 0.55), (0.62, 0.6), (0.55, 0.6), (0.52, 0.1), (0.0, 0.1)], 14, C.WOOD).scale(1, 1, 0.7)]
    for y in (0.12, 0.45):
        p.append(cylinder(0.6, 0.6, 0.04, 14, C.METAL).scale(1, 1, 0.7).move(0, y, 0))
    p.append(cylinder(0.52, 0.52, 0.02, 14, C.WATER).scale(1, 1, 0.7).move(0, 0.45, 0))
    for _ in range(6):
        p.append(icosphere(0.06, 0, C.FLOWER_WHITE).move(rng.uniform(-0.3, 0.3), 0.48, rng.uniform(-0.2, 0.2)))
    return merge(*p), "aabb"


# ------------------------------------------------------------ regional pieces
@asset("chabudai", "furniture", ["furniture", "asia", "table"], [{"seed": 1530, "suffix": ""}], name="Niedriger Tisch mit Kissen")
def chabudai(rng):
    p = [cylinder(0.5, 0.5, 0.05, 12, C.TRIM).move(0, 0.3, 0)]
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        p.append(_leg(math.cos(a) * 0.3, math.sin(a) * 0.3, 0.3, 0.03, C.TRIM_DARK))
    p.append(lathe([(0.0, 0), (0.06, 0.0), (0.08, 0.06), (0.06, 0.12), (0.02, 0.14), (0.0, 0.14)], 8, C.ACCENT_DARK).move(0, 0.35, 0))
    for x in (-0.2, 0.2):
        p.append(cylinder(0.04, 0.035, 0.06, 7, C.CREAM).move(x, 0.35, 0.15))
    for k in range(4):                                                                  # zabuton
        a = k * math.pi / 2
        x, z = math.cos(a) * 0.85, math.sin(a) * 0.85
        p.append(box(0.55, 0.08, 0.55, C.CLOTH).rot("y", -math.degrees(a)).move(x, 0, z))
        p.append(box(0.48, 0.005, 0.48, C.ACCENT).rot("y", -math.degrees(a)).move(x, 0.08, z))
    return merge(*p), "aabb"


@asset("futon", "furniture", ["furniture", "asia", "bed"], [{"seed": 1531, "suffix": ""}], name="Futon")
def futon(rng):
    p = [box(1.0, 0.1, 2.0, C.PAPER)]
    p.append(box(1.02, 0.08, 1.3, C.CLOTH).move(0, 0.1, 0.33))
    for k in range(4):
        p.append(box(1.03, 0.004, 0.08, C.ACCENT).move(0, 0.18, -0.1 + k * 0.3))
    p.append(box(0.5, 0.1, 0.25, C.CREAM).move(0, 0.1, -0.75))
    p.append(slab(0.6, 1.0, 0.0, 0.05, -0.4, 0.4, C.TRIM))                              # lantern tray
    p += paper_lantern(0.8, 0.45, 0.0, 0.1, 0.3)
    return merge(*p), "aabb"


@asset("folding_screen", "furniture", ["furniture", "asia", "screen"], [{"seed": 1532, "suffix": ""}], name="Paravent")
def folding_screen(rng):
    p = []
    for k in range(4):
        x0 = -1.0 + k * 0.5
        ang = 18 if k % 2 else -18
        panel = [slab(0, 0.5, 0.05, 1.7, -0.015, 0.015, C.PAPER), slab(0, 0.03, 0.0, 1.75, -0.025, 0.025, C.TRIM_DARK),
                 slab(0.47, 0.5, 0.0, 1.75, -0.025, 0.025, C.TRIM_DARK), slab(0, 0.5, 1.7, 1.75, -0.025, 0.025, C.TRIM_DARK),
                 slab(0, 0.5, 0.05, 0.1, -0.025, 0.025, C.TRIM_DARK)]
        panel.append(prism([(0.05, 0.6), (0.45, 0.6), (0.3, 1.1)], 0.015, 0.02, C.WALL_DARK))   # painted mountain
        panel.append(cylinder(0.08, 0.08, 0.005, 10, C.ACCENT).rot("x", 90).move(0.25, 1.35, 0.02) if k == 1 else Mesh())
        for _ in range(3):
            panel.append(icosphere(0.035, 0, C.CORAL).scale(1, 1, 0.2).move(rng.uniform(0.08, 0.42), rng.uniform(0.9, 1.5), 0.02))
        p += [m.rot("y", ang).move(x0, 0, 0) for m in panel if len(m.f)]
    return merge(*p), "aabb"


@asset("majlis", "furniture", ["furniture", "orient", "seat"], [{"seed": 1533, "suffix": ""}], name="Sitzecke")
def majlis(rng):
    p = []
    for k, (x, z, w, d) in enumerate(((0, -0.85, 2.0, 0.5), (-0.85, 0.15, 0.5, 1.5))):
        p.append(box(w, 0.2, d, C.CLOTH).move(x, 0, z))
        p.append(box(w - 0.04, 0.03, d - 0.04, C.ACCENT).move(x, 0.2, z))
    for x in np.linspace(-0.7, 0.8, 4):                                                 # bolster cushions
        p.append(cylinder(0.12, 0.12, 0.42, 8, (C.ACCENT, C.FLOWER_YELLOW, C.CLOTH, C.ACCENT_DARK)[int(rng.integers(4))]).rot("x", 90).move(x, 0.35, -1.0))
    p.append(cylinder(0.4, 0.4, 0.04, 12, C.FLOWER_YELLOW).move(0.2, 0.38, 0.2))         # brass tray table
    p.append(cylinder(0.3, 0.3, 0.38, 6, C.TRIM).move(0.2, 0, 0.2))
    p.append(lathe([(0.0, 0), (0.08, 0.0), (0.1, 0.08), (0.06, 0.16), (0.03, 0.2), (0.04, 0.26), (0.0, 0.27)], 8, C.METAL).move(0.1, 0.42, 0.15))
    p.append(_rod(np.array([0.18, 0.52, 0.15]), np.array([0.3, 0.6, 0.15]), 0.012, C.METAL, 4))
    for x in (0.35, 0.45):
        p.append(cylinder(0.035, 0.03, 0.08, 7, C.ICE).move(x, 0.42, 0.35))
    p.append(icosphere(0.12, 1, C.FLOWER_YELLOW).scale(1, 0.5, 1).move(0.1, 0.45, 0.4))
    return merge(*p), "aabb"


@asset("hookah", "furniture", ["furniture", "orient"], [{"seed": 1534, "suffix": ""}], name="Wasserpfeife")
def hookah(rng):
    p = [lathe([(0.0, 0), (0.12, 0.0), (0.17, 0.12), (0.15, 0.25), (0.05, 0.32), (0.03, 0.75), (0.07, 0.78), (0.05, 0.85), (0.08, 0.9), (0.0, 0.92)], 10, C.ACCENT)]
    p.append(cylinder(0.16, 0.16, 0.12, 10, C.ICE).move(0, 0.12, 0))
    p += _fire(0, 0.92, 0, 0.12)
    pts = [np.array([0.05, 0.6, 0]), np.array([0.3, 0.4, 0.1]), np.array([0.45, 0.15, 0.25]), np.array([0.5, 0.05, 0.45])]
    for a, b in zip(pts[:-1], pts[1:]):
        p.append(_rod(a, b, 0.015, C.CLOTH, 4))
    return merge(*p), "aabb"


@asset("sofa", "furniture", ["furniture", "modern", "seat"], [{"seed": 1540, "suffix": ""}], name="Sofa")
def sofa(rng):
    p = [box(2.0, 0.42, 0.9, C.CLOTH)]
    p.append(box(2.0, 0.5, 0.22, C.CLOTH).move(0, 0.4, -0.34))
    for x in (-0.9, 0.9):
        p.append(box(0.2, 0.25, 0.9, C.CLOTH).move(x, 0.42, 0))
    for x in (-0.4, 0.4):
        p.append(box(0.76, 0.12, 0.62, C.CLOTH).move(x, 0.42, 0.08))
    p.append(box(0.4, 0.35, 0.12, C.ACCENT).rot("z", 10).move(-0.6, 0.55, -0.18))
    p += [_leg(x, z, 0.08, 0.03, C.TRIM_DARK) for x in (-0.9, 0.9) for z in (-0.38, 0.38)]
    p = [m.move(0, 0.08, 0) if i < 7 else m for i, m in enumerate(p)]
    return merge(*p), "aabb"


@asset("coffee_table", "furniture", ["furniture", "modern", "table"], [{"seed": 1541, "suffix": ""}], name="Couchtisch")
def coffee_table(rng):
    p = [slab(-0.55, 0.55, 0.38, 0.42, -0.3, 0.3, C.ROOF), slab(-0.5, 0.5, 0.08, 0.11, -0.25, 0.25, C.ROOF_DARK)]
    p += [_leg(x, z, 0.38, 0.02, C.TRIM_DARK) for x in (-0.5, 0.5) for z in (-0.25, 0.25)]
    p.append(slab(-0.4, -0.1, 0.42, 0.45, -0.15, 0.1, C.ACCENT))
    p.append(cylinder(0.05, 0.045, 0.1, 8, C.CREAM).move(0.25, 0.42, 0.05))
    p.append(lathe([(0.0, 0), (0.06, 0.0), (0.07, 0.12), (0.0, 0.12)], 7, C.CREAM).move(0.05, 0.42, -0.1))
    p.append(icosphere(0.08, 1, C.LEAF).move(0.05, 0.6, -0.1))
    return merge(*p), "aabb"


@asset("floor_lamp", "furniture", ["furniture", "modern", "light"], [{"seed": 1542, "suffix": ""}], name="Stehlampe")
def floor_lamp(rng):
    p = [cylinder(0.18, 0.18, 0.03, 10, C.TRIM_DARK), cylinder(0.015, 0.015, 1.5, 5, C.METAL).move(0, 0.03, 0)]
    p.append(lathe([(0.1, 0), (0.22, 0.3), (0.0, 0.3)], 10, C.PAPER).move(0, 1.35, 0))
    p.append(cylinder(0.08, 0.08, 0.02, 8, C.LAMP).move(0, 1.36, 0))
    return merge(*p), {"shape": "cylinder", "radius": 0.22, "height": 1.7}


@asset("fridge", "furniture", ["furniture", "modern", "kitchen"], [{"seed": 1543, "suffix": ""}], name="Kühlschrank")
def fridge(rng):
    p = [slab(-0.32, 0.32, 0.02, 1.85, -0.32, 0.3, C.CREAM)]
    p.append(slab(-0.31, 0.31, 1.2, 1.22, 0.3, 0.31, C.WALL_DARK))
    for y0, y1 in ((0.6, 1.1), (1.35, 1.7)):
        p.append(slab(0.22, 0.25, y0, y1, 0.31, 0.36, C.METAL))
    for k, col in enumerate((C.ACCENT, C.RED, C.FLOWER_YELLOW)):
        p.append(slab(-0.2 + k * 0.12, -0.12 + k * 0.12, 1.45 + k * 0.05, 1.55 + k * 0.05, 0.31, 0.315, col))
    return merge(*p), "aabb"


# ===================================================================== dungeon
@asset("sarcophagus", "dungeon", ["dungeon", "tomb"], [{"seed": 1600, "suffix": ""}], name="Sarkophag")
def sarcophagus(rng):
    p = [slab(-0.55, 0.55, 0, 0.12, -1.15, 1.15, C.TRIM_DARK), slab(-0.48, 0.48, 0.12, 0.75, -1.05, 1.05, C.WALL)]
    for x in np.linspace(-0.35, 0.35, 4):
        p.append(slab(x - 0.06, x + 0.06, 0.2, 0.65, 1.05, 1.07, C.TRIM))
    for z in np.linspace(-0.8, 0.8, 6):
        for sx in (-1, 1):
            p.append(slab(sx * 0.48 - 0.01, sx * 0.48 + 0.01, 0.2, 0.65, z - 0.06, z + 0.06, C.TRIM))
    p.append(slab(-0.52, 0.52, 0.75, 0.85, -1.1, 1.1, C.TRIM))                         # lid with effigy
    body = lathe([(0.0, 0), (0.16, 0.0), (0.2, 0.5), (0.22, 1.0), (0.18, 1.4), (0.1, 1.5), (0.12, 1.65), (0.0, 1.72)], 8, C.WALL)
    p.append(body.scale(1, 1, 0.45).rot("x", -90).move(0, 0.85, 0.85))
    p.append(slab(-0.03, 0.03, 0.95, 0.98, -0.5, 0.6, C.TRIM_DARK))                    # sword on the chest
    p.append(slab(-0.12, 0.12, 0.95, 0.98, 0.25, 0.3, C.TRIM_DARK))
    p.append(slab(-0.3, 0.3, 0.0, 0.004, 1.15, 1.6, C.SOIL_DARK))
    return merge(*p), "aabb"


@asset("coffin", "dungeon", ["dungeon", "tomb"], [{"seed": 1601, "suffix": ""}, {"seed": 1602, "suffix": "open", "open": True}], name="Sarg")
def coffin(rng, open=False):
    poly = [(-0.25, -1.0), (0.25, -1.0), (0.38, 0.45), (0.3, 1.0), (-0.3, 1.0), (-0.38, 0.45)]
    lid = prism([(x, z) for x, z in poly], -0.05, 0.05, C.WOOD).rot("x", 90).move(0, 0.5, 0)
    box_ = prism([(x, z) for x, z in poly], 0, 0.45, C.TRIM_DARK).rot("x", 90).move(0, 0.45, 0)
    p = [box_]
    if open:
        p.append(lid.rot("z", 15).move(0.6, -0.35, 0.1))
        p.append(prism([(x * 0.85, z * 0.9) for x, z in poly], 0, 0.02, C.CLOTH).rot("x", 90).move(0, 0.43, 0))
        p.append(icosphere(0.1, 1, C.CREAM).move(0, 0.48, 0.7))
        for k in range(4):
            p.append(cylinder(0.018, 0.015, 0.3, 4, C.CREAM).rot("x", 90).move(-0.1 + k * 0.07, 0.47, 0.1 - k * 0.12))
    else:
        p.append(lid)
        p.append(slab(-0.03, 0.03, 0.55, 0.56, -0.2, 0.5, C.FLOWER_YELLOW))
        p.append(slab(-0.15, 0.15, 0.55, 0.56, 0.25, 0.31, C.FLOWER_YELLOW))
    return merge(*[q for q in p if len(q.f)]), "aabb"


@asset("bone_pile", "dungeon", ["dungeon", "bones"], [{"seed": 1603, "suffix": ""}], name="Knochenhaufen")
def bone_pile(rng):
    p = []
    for _ in range(22):
        L = rng.uniform(0.2, 0.4)
        b = [cylinder(0.02, 0.018, L, 4, C.CREAM), icosphere(0.035, 0, C.CREAM).move(0, 0, 0), icosphere(0.035, 0, C.CREAM).move(0, L, 0)]
        m = merge(*b).rot("z", rng.uniform(60, 120)).rot("y", rng.uniform(0, 180))
        r = math.sqrt(rng.uniform(0, 1)) * 0.45
        a = rng.uniform(0, 2 * math.pi)
        p.append(m.move(math.cos(a) * r, 0.03 + (0.45 - r) * 0.4 * rng.random(), math.sin(a) * r))
    for k in range(3):
        a = rng.uniform(0, 2 * math.pi)
        p.append(_skull().rot("y", rng.uniform(-60, 60)).move(math.cos(a) * 0.25, 0.08 + k * 0.05, math.sin(a) * 0.25))
    return merge(*p), "aabb"


def _skull():
    p = [icosphere(0.1, 1, C.CREAM).scale(1, 0.95, 1.15), slab(-0.06, 0.06, -0.09, -0.04, 0.02, 0.1, C.CREAM)]
    for x in (-0.04, 0.04):
        p.append(slab(x - 0.025, x + 0.025, -0.01, 0.03, 0.09, 0.115, C.SOIL_DARK))
    p.append(slab(-0.01, 0.01, -0.05, -0.02, 0.1, 0.12, C.SOIL_DARK))
    return merge(*p).move(0, 0.09, 0)


@asset("skull", "dungeon", ["dungeon", "bones"], [{"seed": 1604, "suffix": ""}], name="Schädel")
def skull(rng):
    return _skull(), "aabb"


@asset("cobweb", "dungeon", ["dungeon", "web"], [{"seed": 1605, "suffix": ""}], name="Spinnennetz")
def cobweb(rng):
    """For a room corner: origin in the corner at the ceiling, spans +X / +Z and downwards."""
    p = []
    rays = [(math.cos(a), math.sin(a)) for a in np.linspace(0, math.pi / 2, 5)]
    for cx, cz in rays:
        p.append(_rod(np.array([0, 0, 0]), np.array([cx * 0.7, -0.5 + 0.2 * (1 - abs(cx - cz)), cz * 0.7]), 0.004, C.FLOWER_WHITE, 3))
    for k in (0.3, 0.55, 0.8):
        pts = [np.array([cx * 0.7 * k, (-0.5 + 0.2 * (1 - abs(cx - cz))) * k - 0.04, cz * 0.7 * k]) for cx, cz in rays]
        for a, b in zip(pts[:-1], pts[1:]):
            p.append(_rod(a, b, 0.004, C.FLOWER_WHITE, 3))
    p.append(icosphere(0.04, 0, C.TRIM_DARK).move(0.3, -0.35, 0.25))                    # the spider
    for k in range(4):
        for s in (-1, 1):
            p.append(_rod(np.array([0.3, -0.35, 0.25]), np.array([0.3 + s * 0.06, -0.38, 0.25 - 0.04 + k * 0.025]), 0.005, C.TRIM_DARK, 3))
    return merge(*p), None


@asset("cage", "dungeon", ["dungeon", "prison"], [{"seed": 1606, "suffix": ""}], name="Käfig")
def cage(rng):
    p = [cylinder(0.5, 0.5, 0.06, 10, C.METAL), cylinder(0.5, 0.5, 0.06, 10, C.METAL).move(0, 1.5, 0)]
    for k in range(12):
        a = 2 * math.pi * k / 12
        p.append(cylinder(0.015, 0.015, 1.5, 4, C.METAL).move(math.cos(a) * 0.48, 0.03, math.sin(a) * 0.48))
    p.append(lathe([(0.5, 0), (0.0, 0.35)], 10, C.METAL).move(0, 1.56, 0))
    p.append(slab(-0.02, 0.02, 1.9, 2.4, -0.02, 0.02, C.METAL))
    p.append(_skull().move(0.1, 0.03, -0.1))
    return merge(*p), {"shape": "cylinder", "radius": 0.5, "height": 1.9}


@asset("gold_pile", "dungeon", ["dungeon", "treasure"], [{"seed": 1607, "suffix": ""}], name="Goldhaufen")
def gold_pile(rng):
    p = [lathe([(0.7, 0), (0.5, 0.18), (0.2, 0.35), (0.0, 0.4)], 12, C.FLOWER_YELLOW)]
    for _ in range(45):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(0, 0.75)
        y = max(0.0, 0.4 * (1 - r / 0.75)) + 0.01
        p.append(cylinder(0.045, 0.045, 0.012, 8, C.FLOWER_YELLOW).rot("x", rng.uniform(-40, 40)).move(math.cos(a) * r, y, math.sin(a) * r))
    for col, (x, z) in zip((C.RED, C.ACCENT, C.LEAF_LIGHT), ((0.2, 0.1), (-0.15, 0.2), (0.05, -0.25))):
        p.append(icosphere(0.06, 0, col).move(x, 0.3, z))
    p.append(lathe([(0.0, 0), (0.08, 0.0), (0.1, 0.06), (0.05, 0.14), (0.12, 0.25), (0.0, 0.26)], 8, C.FLOWER_YELLOW).move(-0.3, 0.12, -0.1))
    return merge(*p), "aabb"


@asset("altar", "dungeon", ["dungeon", "ritual"], [{"seed": 1608, "suffix": ""}], name="Altar")
def altar(rng):
    p = [slab(-0.9, 0.9, 0, 0.2, -0.6, 0.6, C.TRIM_DARK), slab(-0.75, 0.75, 0.2, 1.0, -0.45, 0.45, C.WALL),
         slab(-0.85, 0.85, 1.0, 1.12, -0.52, 0.52, C.TRIM)]
    for x in (-0.55, 0.55):
        p.append(slab(x - 0.08, x + 0.08, 0.25, 0.95, 0.45, 0.47, C.CLOTH))
    p.append(slab(-0.5, 0.5, 1.12, 1.14, -0.35, 0.35, C.CLOTH))
    p.append(lathe([(0.0, 0), (0.12, 0.0), (0.06, 0.08), (0.06, 0.2), (0.15, 0.3), (0.0, 0.32)], 9, C.FLOWER_YELLOW).move(0, 1.12, 0))
    for x in (-0.6, 0.6):
        p.append(cylinder(0.04, 0.04, 0.3, 6, C.CREAM).move(x, 1.12, -0.2))
        p += _fire(x, 1.42, -0.2, 0.25)
    p.append(icosphere(0.12, 1, C.ACCENT).move(0.3, 1.25, 0.05))
    return merge(*p), "aabb"


@asset("brazier", "dungeon", ["dungeon", "fire", "light"], [{"seed": 1609, "suffix": ""}], name="Feuerschale")
def brazier(rng):
    p = []
    for k in range(3):
        a = 2 * math.pi * k / 3
        p.append(pole(math.cos(a) * 0.3, 0, math.sin(a) * 0.3, math.cos(a) * 0.15, 0.75, math.sin(a) * 0.15, 0.025, C.METAL, 4))
    p.append(lathe([(0.0, 0), (0.15, 0.0), (0.35, 0.2), (0.38, 0.25), (0.0, 0.25)], 10, C.METAL).move(0, 0.75, 0))
    for _ in range(8):
        p.append(icosphere(0.06, 0, C.LAVA if rng.random() < 0.5 else C.SOIL_DARK).move(rng.uniform(-0.2, 0.2), 0.98, rng.uniform(-0.2, 0.2)))
    p += _fire(0, 0.98, 0, 1.2) + _fire(0.1, 0.98, 0.05, 0.8)
    return merge(*p), {"shape": "cylinder", "radius": 0.38, "height": 1.5}


@asset("lever", "dungeon", ["dungeon", "mechanism"], [{"seed": 1610, "suffix": ""}], name="Hebel")
def lever(rng):
    """Wall mounted: origin on the wall face at floor level, sticks out towards +Z."""
    p = [slab(-0.15, 0.15, 0.9, 1.3, 0, 0.06, C.METAL), slab(-0.08, 0.08, 1.05, 1.15, 0.06, 0.12, C.TRIM_DARK)]
    p.append(_rod(np.array([0, 1.1, 0.1]), np.array([0, 1.4, 0.3]), 0.025, C.METAL, 5))
    p.append(icosphere(0.05, 1, C.CLOTH).move(0, 1.42, 0.31))
    return merge(*p), None


@asset("gargoyle", "dungeon", ["dungeon", "statue"], [{"seed": 1611, "suffix": ""}], name="Wasserspeier-Statue")
def gargoyle(rng):
    p = [slab(-0.4, 0.4, 0, 0.5, -0.4, 0.4, C.TRIM_DARK), slab(-0.45, 0.45, 0.5, 0.58, -0.45, 0.45, C.TRIM)]
    body = lathe([(0.0, 0), (0.25, 0.0), (0.3, 0.3), (0.25, 0.6), (0.15, 0.75), (0.0, 0.78)], 7, C.WALL).scale(1, 1, 0.8)
    p.append(body.move(0, 0.58, -0.05))
    p.append(icosphere(0.18, 1, C.WALL).scale(1, 0.9, 1.2).move(0, 1.45, 0.1))
    for s in (-1, 1):
        p.append(lathe([(0.05, 0), (0.0, 0.25)], 4, C.WALL).rot("z", -s * 30).move(s * 0.1, 1.55, 0.05))       # horns
        wing = prism([(0, 0), (0.5, 0.2), (0.6, 0.7), (0.3, 0.5), (0.1, 0.6)], -0.02, 0.02, C.WALL_DARK)
        p.append(wing.rot("y", 20 * s + (180 if s < 0 else 0)).move(s * 0.2, 0.9, -0.15))
        p.append(icosphere(0.04, 0, C.LAVA).move(s * 0.06, 1.48, 0.3))                 # glowing eyes
        p.append(cylinder(0.06, 0.05, 0.45, 5, C.WALL).move(s * 0.15, 0.58, 0.15))      # legs
    p.append(slab(-0.08, 0.08, 1.3, 1.38, 0.2, 0.32, C.TRIM_DARK))
    return merge(*p), "aabb"


@asset("glow_mushrooms", "dungeon", ["dungeon", "cave", "light"], [{"seed": 1612, "suffix": ""}], name="Leuchtpilze")
def glow_mushrooms(rng):
    p = []
    for k in range(9):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(0, 0.35); s = rng.uniform(0.6, 1.4)
        x, z = math.cos(a) * r, math.sin(a) * r
        p.append(cylinder(0.03 * s, 0.025 * s, 0.25 * s, 5, C.CREAM).move(x, 0, z))
        p.append(lathe([(0.0, 0), (0.13 * s, 0.0), (0.1 * s, 0.06 * s), (0.0, 0.11 * s)], 8, C.LAMP if k % 3 else C.ACCENT).move(x, 0.24 * s, z))
        for q in range(2):
            p.append(icosphere(0.012, 0, C.CREAM).move(x + rng.uniform(-0.06, 0.06) * s, 0.3 * s, z + rng.uniform(-0.06, 0.06) * s))
    return merge(*p), "aabb"


@asset("stalagmites", "dungeon", ["dungeon", "cave", "rock"], [{"seed": 1613, "suffix": ""}], name="Stalagmiten")
def stalagmites(rng):
    p = []
    for k in range(5):
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(0, 0.45); h = rng.uniform(0.4, 1.4)
        prof = [(0.18 * h / 1.4 + 0.08, 0), (0.12 * h / 1.4 + 0.05, h * 0.4), (0.05, h * 0.8), (0.0, h)]
        p.append(lathe(prof, 6, (C.WALL, C.TRIM, C.WALL_DARK)[k % 3]).jitter(rng, 0.015).move(math.cos(a) * r, 0, math.sin(a) * r))
    return merge(*p), "aabb"


@asset("crystal_cluster", "dungeon", ["dungeon", "cave", "crystal"], [{"seed": 1614, "suffix": ""}], name="Kristalle")
def crystal_cluster(rng):
    p = [icosphere(0.3, 1, C.WALL_DARK).jitter(rng, 0.05).scale(1.3, 0.4, 1)]
    for k in range(8):
        h = rng.uniform(0.3, 0.9)
        c = lathe([(0.0, 0), (0.07, 0.03), (0.06, h * 0.8), (0.0, h)], 6, C.ACCENT if k % 3 else C.LAMP)
        p.append(c.rot("x", rng.uniform(-35, 35)).rot("z", rng.uniform(-35, 35)).move(rng.uniform(-0.25, 0.25), 0.05, rng.uniform(-0.2, 0.2)))
    return merge(*p), "aabb"


@asset("rat", "dungeon", ["dungeon", "critter"], [{"seed": 1615, "suffix": ""}], name="Ratte")
def rat(rng):
    p = [icosphere(0.07, 1, C.STONE_DARK).scale(0.8, 0.7, 1.4).move(0, 0.06, 0), icosphere(0.04, 1, C.STONE_DARK).scale(0.8, 0.8, 1.2).move(0, 0.07, 0.11)]
    p.append(icosphere(0.012, 0, C.CORAL).move(0, 0.06, 0.16))
    for s in (-1, 1):
        p.append(icosphere(0.018, 0, C.CORAL).scale(1, 1, 0.3).move(s * 0.025, 0.11, 0.09))
    p.append(_rod(np.array([0, 0.05, -0.09]), np.array([0.05, 0.02, -0.25]), 0.008, C.CORAL, 3))
    return merge(*p), None


@asset("slime_puddle", "dungeon", ["dungeon", "sewer"], [{"seed": 1616, "suffix": ""}], name="Schleimpfütze")
def slime_puddle(rng):
    p = [lathe([(0.6, 0), (0.0, 0.01)], 11, C.ACCENT_DARK).jitter(rng, 0.05, (1, 0, 1))]
    for _ in range(5):
        p.append(icosphere(rng.uniform(0.03, 0.06), 0, C.ACCENT).scale(1, 0.6, 1).move(rng.uniform(-0.3, 0.3), 0.02, rng.uniform(-0.3, 0.3)))
    return merge(*p), None


@asset("crate_stack", "dungeon", ["dungeon", "storage"], [{"seed": 1617, "suffix": ""}], name="Kistenstapel")
def crate_stack(rng):
    p = []
    for (x, y, z, s, r) in ((-0.3, 0, 0, 0.6, 0), (0.35, 0, 0.1, 0.55, 12), (0.0, 0.6, 0.0, 0.5, -8)):
        c = [slab(-s / 2, s / 2, 0, s, -s / 2, s / 2, C.WOOD)]
        for e in (-1, 1):
            c.append(slab(-s / 2 - 0.01, s / 2 + 0.01, 0, 0.06, e * s / 2 - 0.03, e * s / 2 + 0.01 * e, C.WOOD_LIGHT))
            c.append(slab(-s / 2 - 0.01, s / 2 + 0.01, s - 0.06, s, e * s / 2 - 0.03, e * s / 2 + 0.01 * e, C.WOOD_LIGHT))
        c.append(beam(-s / 2, 0.05, s / 2, s - 0.05, 0.06, s + 0.02, 0, C.WOOD_LIGHT))
        p.append(merge(*c).rot("y", r).move(x, y, z))
    return merge(*p), "aabb"
