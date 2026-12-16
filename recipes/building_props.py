"""Kit: building props (attach to walls and roofs)."""
import math
from lpk.geo import merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk.building import slab, WALL_T


@asset("chimney", "building", ["building", "roof", "chimney"], [{"seed": 900, "suffix": ""}], name="Schornstein")
def chimney(rng):
    """Base at y=0 reaches 2.2 m; place it on a roof (it sinks into the slope)."""
    parts = [slab(-0.28, 0.28, -0.6, 2.0, -0.28, 0.28, C.PLINTH), slab(-0.34, 0.34, 2.0, 2.18, -0.34, 0.34, C.STONE_DARK)]
    for k in range(5):
        y = -0.4 + k * 0.48
        parts.append(slab(-0.29, 0.29, y, y + 0.05, -0.29, 0.29, C.STONE))
    parts.append(slab(-0.2, 0.2, 2.0, 2.2, -0.2, 0.2, C.SOIL_DARK))
    return merge(*parts), "aabb"


@asset("wall_lantern", "building", ["building", "light", "lantern"], [{"seed": 901, "suffix": ""}], name="Wandlaterne")
def wall_lantern(rng):
    """Mount on a wall's outside face at y=2.2 m (origin = wall surface)."""
    out = -WALL_T / 2
    parts = [slab(-0.04, 0.04, 2.1, 2.5, out - 0.04, out, C.METAL),
             slab(-0.025, 0.025, 2.42, 2.47, out - 0.32, out - 0.04, C.METAL)]
    cx, cz = 0.0, out - 0.32
    parts += [slab(cx - 0.11, cx + 0.11, 2.1, 2.14, cz - 0.11, cz + 0.11, C.METAL),
              slab(cx - 0.08, cx + 0.08, 2.14, 2.36, cz - 0.08, cz + 0.08, C.LAMP),
              cylinder(0.15, 0.0, 0.14, 4, C.METAL, phase=math.pi / 4).move(cx, 2.36, cz),
              slab(-0.01, 0.01, 2.36, 2.43, cz - 0.01, cz + 0.01, C.METAL)]
    return merge(*parts), None


@asset("flower_box", "building", ["building", "flower", "window"], [{"seed": 902, "suffix": ""}], name="Blumenkasten")
def flower_box(rng):
    """Hangs under a window (origin = wall centre, y = 0 of the storey)."""
    out = -WALL_T / 2
    parts = [slab(-0.42, 0.42, 0.82, 0.98, out - 0.26, out - 0.06, C.TRIM_DARK)]
    for k in range(7):
        x = -0.36 + k * 0.12
        col = [C.FLOWER_YELLOW, C.RED, C.FLOWER_WHITE, C.FLOWER_PURPLE][k % 4]
        parts.append(icosphere(0.07, 1, C.LEAF).scale(1, 0.7, 1).move(x, 1.0, out - 0.16))
        parts.append(icosphere(0.04, 0, col).move(x + rng.uniform(-0.02, 0.02), 1.07, out - 0.18))
    return merge(*parts), None


# ------------------------------------------------------------------ village
from lpk.walls import beam as _beam, prism as _prism
from lpk.building import _rod as _rod3
import numpy as _np


def _wheel(r, w, color=C.WOOD, spokes=6):
    rim = cylinder(r, r, w, 12, C.TRIM_DARK).rot("z", 90).move(w / 2, 0, 0)
    hub = cylinder(r * 0.22, r * 0.22, w * 1.6, 8, C.METAL).rot("z", 90).move(w * 0.8, 0, 0)
    parts = [rim, hub]
    for k in range(spokes):
        a = 360 * k / spokes
        parts.append(box(w * 0.6, r * 1.9, 0.04, color).move(y=-r * 0.95).rot("x", a))
    return merge(*parts)


@asset("well", "village", ["village", "water", "well"], [{"seed": 910, "suffix": ""}], name="Brunnen")
def well(rng):
    parts = []
    for k in range(3):                                              # stone ring in courses
        r0 = 0.62
        for j in range(12):
            a = 360 * j / 12 + (15 if k % 2 else 0)
            st = slab(-0.17, 0.17, k * 0.22, k * 0.22 + 0.2, -r0 - 0.08, -r0 + 0.12,
                      [C.PLINTH, C.STONE, C.STONE_LIGHT][int(rng.integers(3))])
            parts.append(st.rot("y", a))
    parts.append(cylinder(0.6, 0.6, 0.66, 12, C.STONE_DARK))
    parts.append(cylinder(0.5, 0.5, 0.02, 12, C.WATER).move(y=0.45))
    for sx in (-1, 1):                                              # posts and little roof
        parts.append(slab(sx * 0.55 - 0.06, sx * 0.55 + 0.06, 0.6, 2.1, -0.06, 0.06, C.TRIM))
    parts.append(slab(-0.62, 0.62, 2.05, 2.15, -0.06, 0.06, C.TRIM))
    for sz in (-1, 1):
        parts.append(box(1.5, 0.06, 0.95, C.ROOF if sz > 0 else C.ROOF_DARK).rot("x", sz * 36).move(0, 2.26, sz * 0.36))
    parts.append(_rod3(_np.array([-0.78, 2.56, 0]), _np.array([0.78, 2.56, 0]), 0.06, C.ROOF_DARK))
    parts.append(cylinder(0.08, 0.08, 1.1, 8, C.WOOD).rot("z", 90).move(0.55, 1.65, 0))          # winch
    parts.append(slab(0.55, 0.6, 1.45, 1.75, -0.02, 0.02, C.METAL))
    parts.append(slab(0.6, 0.72, 1.45, 1.5, -0.02, 0.02, C.METAL))
    parts.append(slab(-0.01, 0.01, 1.0, 1.62, -0.01, 0.01, C.CREAM))                             # rope
    parts.append(lathe([(0.1, 0), (0.12, 0.18), (0.12, 0.2)], 8, C.WOOD).move(0, 0.82, 0))      # bucket
    parts.append(slab(-0.12, 0.12, 0.98, 1.0, -0.01, 0.01, C.METAL))
    for k in range(4):
        a = rng.uniform(0, 2 * math.pi)
        parts.append(icosphere(0.12, 1, C.LEAF if k % 2 else C.GRASS).scale(1, 0.6, 1).move(math.cos(a) * 0.8, 0.05, math.sin(a) * 0.8))
    return merge(*parts), {"shape": "cylinder", "radius": 0.75, "height": 2.6}


@asset("cart", "village", ["village", "cart", "wood"], [{"seed": 911, "load": "hay", "suffix": "hay"},
                                                       {"seed": 912, "load": "goods", "suffix": "goods"}], name="Karren")
def cart(rng, load="hay"):
    parts = [slab(-0.55, 0.55, 0.55, 0.62, -0.85, 0.85, C.WOOD)]
    for sx in (-1, 1):
        parts.append(slab(sx * 0.55 - 0.03, sx * 0.55 + 0.03, 0.62, 0.95, -0.85, 0.85, C.WOOD_LIGHT))
        for zz in _np.linspace(-0.8, 0.8, 5):
            parts.append(slab(sx * 0.55 - 0.035, sx * 0.55 + 0.035, 0.55, 1.0, zz - 0.03, zz + 0.03, C.TRIM))
        parts.append(_wheel(0.45, 0.08).move(sx * 0.62 if sx > 0 else sx * 0.62 - 0.08, 0.45, 0.15))
        parts.append(_beam(0, 0.6, 1.3, 0.35, 0.06, 0.06, 0, C.TRIM).rot("y", 90).move(sx * 0.35, 0, -0.85))
    parts.append(slab(-0.6, 0.6, 0.4, 0.48, 0.1, 0.2, C.METAL))
    if load == "hay":
        hay = icosphere(0.62, 1, C.FLOWER_YELLOW).scale(0.85, 0.55, 1.25).jitter(rng, 0.05)
        parts.append(hay.paint(lambda n, c: C.REED if n[1] < 0.3 else None).move(0, 0.95, 0))
        parts.append(_rod3(_np.array([-0.3, 1.1, -0.4]), _np.array([0.2, 1.6, 0.5]), 0.02, C.WOOD))   # pitchfork
    else:
        for k, (x, z) in enumerate(((-0.25, -0.45), (0.22, -0.4), (-0.2, 0.25), (0.25, 0.35))):
            if k < 2:
                parts.append(lathe([(0.17, 0), (0.2, 0.2), (0.17, 0.4)], 8, C.WOOD).move(x, 0.62, z))
            else:
                parts.append(slab(x - 0.2, x + 0.2, 0.62, 0.95, z - 0.18, z + 0.18, C.WOOD_LIGHT))
                for q in range(4):
                    parts.append(icosphere(0.07, 0, [C.RED, C.FLOWER_YELLOW][q % 2]).move(x - 0.1 + q * 0.07, 0.99, z))
    return merge(*parts), "aabb"


@asset("market_stall", "village", ["village", "market", "shop"], [{"seed": 913, "suffix": "fruit"}, {"seed": 914, "suffix": "cloth"}],
       name="Marktstand")
def market_stall(rng):
    parts = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(slab(sx * 0.8 - 0.05, sx * 0.8 + 0.05, 0, 2.0 if sz < 0 else 2.3, sz * 0.55 - 0.05, sz * 0.55 + 0.05, C.TRIM))
    parts.append(slab(-0.85, 0.85, 0.85, 0.95, -0.7, 0.2, C.WOOD_LIGHT))                     # counter
    parts.append(slab(-0.85, 0.85, 0.0, 0.85, -0.72, -0.66, C.WOOD))
    for k in range(8):                                                                       # striped canopy
        a, b = -0.95 + k * 0.2375, -0.95 + (k + 1) * 0.2375
        cl = box(b - a, 0.03, 1.5, C.RED if k % 2 else C.CREAM).rot("x", -11).move((a + b) / 2, 2.16, -0.05)
        parts.append(cl)
        parts.append(slab(a, b, 1.8, 1.96, -0.86, -0.83, C.RED if k % 2 else C.CREAM))
    for k in range(3):                                                                       # baskets of goods
        x = -0.55 + k * 0.55
        parts.append(lathe([(0.15, 0), (0.22, 0.12), (0.23, 0.14)], 9, C.WOOD).move(x, 0.95, -0.3))
        col = [C.RED, C.FLOWER_YELLOW, C.LEAF_LIGHT][k]
        for q in range(6):
            a = 2 * math.pi * q / 6
            parts.append(icosphere(0.06, 0, col).move(x + math.cos(a) * 0.1, 1.1, -0.3 + math.sin(a) * 0.1))
        parts.append(icosphere(0.06, 0, col).move(x, 1.15, -0.3))
    parts.append(slab(-0.3, 0.3, 1.65, 1.85, -0.9, -0.87, C.WOOD_LIGHT))                     # sign
    for k in range(2):
        parts.append(slab(-0.6 + k * 0.9, -0.3 + k * 0.9, 0, 0.35, 0.2, 0.5, C.WOOD))           # crates behind
    return merge(*parts), "aabb"


@asset("bench", "village", ["village", "bench", "wood"], [{"seed": 915, "suffix": ""}], name="Bank")
def bench(rng):
    parts = []
    for sx in (-1, 1):
        parts.append(slab(sx * 0.6 - 0.05, sx * 0.6 + 0.05, 0, 0.42, -0.18, 0.18, C.TRIM))
        parts.append(slab(sx * 0.6 - 0.05, sx * 0.6 + 0.05, 0.42, 0.9, 0.12, 0.2, C.TRIM))
    for k in range(3):
        parts.append(slab(-0.75, 0.75, 0.42, 0.47, -0.2 + k * 0.12, -0.1 + k * 0.12, C.WOOD_LIGHT if k % 2 else C.WOOD))
    for k in range(2):
        parts.append(slab(-0.75, 0.75, 0.6 + k * 0.17, 0.72 + k * 0.17, 0.14, 0.18, C.WOOD))
    return merge(*parts), "aabb"


@asset("woodpile", "village", ["village", "wood", "fire"], [{"seed": 916, "suffix": ""}], name="Holzstapel")
def woodpile(rng):
    parts = []
    r = 0.09
    for row in range(5):
        n = 7 - (row // 2)
        for k in range(n):
            x = -0.55 + (k + 0.5 * (row % 2)) * 2 * r * 1.02
            lg = cylinder(r * rng.uniform(0.85, 1.05), r, 0.75, 6, C.BARK, phase=rng.uniform(0, 1)).rot("x", 90)
            lg = lg.paint(lambda n_, c: C.WOOD_LIGHT if abs(n_[2]) > 0.9 else None)
            parts.append(lg.move(x, r + row * 2 * r * 0.9, -0.37))
    for sx in (-1, 1):
        parts.append(slab(sx * 0.72 - 0.04, sx * 0.72 + 0.04, 0, 1.25, -0.42, -0.34, C.TRIM))
    parts.append(box(1.6, 0.05, 1.0, C.ROOF_DARK).rot("x", 14).move(0, 1.25, 0))
    stump = cylinder(0.22, 0.2, 0.42, 8, C.BARK).paint(lambda n_, c: C.WOOD_LIGHT if n_[1] > 0.9 else None)
    parts.append(stump.move(0.6, 0, 0.6))
    parts.append(_rod3(_np.array([0.6, 0.42, 0.6]), _np.array([0.75, 0.85, 0.45]), 0.025, C.WOOD))     # axe handle
    parts.append(slab(0.55, 0.72, 0.38, 0.5, 0.58, 0.62, C.METAL))
    return merge(*parts), "aabb"


@asset("lamp_post", "village", ["village", "light", "lantern"], [{"seed": 917, "suffix": ""}], name="Laternenpfahl")
def lamp_post(rng):
    parts = [cylinder(0.16, 0.12, 0.3, 8, C.STONE_DARK), cylinder(0.045, 0.04, 2.6, 6, C.METAL).move(y=0.3)]
    parts.append(slab(-0.025, 0.025, 2.55, 2.6, -0.025, 0.4, C.METAL))
    cz = 0.4
    parts += [slab(-0.11, 0.11, 2.15, 2.19, cz - 0.11, cz + 0.11, C.METAL), slab(-0.08, 0.08, 2.19, 2.42, cz - 0.08, cz + 0.08, C.LAMP),
              cylinder(0.16, 0.0, 0.15, 4, C.METAL, phase=math.pi / 4).move(0, 2.42, cz),
              slab(-0.01, 0.01, 2.42, 2.55, cz - 0.01, cz + 0.01, C.METAL)]
    for a in (0, 90, 180, 270):
        parts.append(slab(-0.006, 0.006, 2.19, 2.42, -0.085, -0.075, C.METAL).rot("y", a).move(0, 0, cz))
    return merge(*parts), {"shape": "cylinder", "radius": 0.16, "height": 2.9}


@asset("hay_bale", "village", ["village", "farm", "hay"], [{"seed": 918, "suffix": ""}], name="Heuballen")
def hay_bale(rng):
    return merge(*_hay(rng)), "aabb"


def _hay(rng):
    parts = []
    bale = cylinder(0.45, 0.45, 0.9, 12, C.FLOWER_YELLOW).rot("z", 90).move(0.45, 0.45, 0)
    bale = bale.paint(lambda n, c: C.REED if abs(n[0]) > 0.9 else None)
    parts.append(bale.jitter(rng, 0.01))
    for x in (-0.25, 0.25):
        parts.append(cylinder(0.455, 0.455, 0.03, 12, C.WOOD).rot("z", 90).move(x + 0.015, 0.45, 0))
    for _ in range(5):
        a = rng.uniform(0, 2 * math.pi)
        parts.append(cylinder(0.012, 0, rng.uniform(0.12, 0.25), 3, C.FLOWER_YELLOW).rot("z", rng.uniform(40, 80))
                     .rot("y", math.degrees(a)).move(math.cos(a) * 0.5, 0.02, math.sin(a) * 0.55))
    return parts


@asset("ivy", "village", ["village", "plant", "wall"], [{"seed": 920, "suffix": "a"}, {"seed": 921, "suffix": "b"}], name="Efeu")
def ivy(rng):
    """Climbs a wall's outside face: origin = wall centre at storey floor, outside -Z."""
    from lpk.walls import OUT
    parts = []
    x = rng.uniform(-0.5, 0.5)
    y = 0.0
    for k in range(26):
        x += rng.uniform(-0.12, 0.12); y += rng.uniform(0.06, 0.13)
        if y > 2.7 or abs(x) > 0.8:
            break
        for q in range(3):
            lx, ly = x + rng.uniform(-0.15, 0.15), y + rng.uniform(-0.1, 0.1)
            leaf = icosphere(rng.uniform(0.05, 0.08), 0, [C.LEAF, C.LEAF_DARK, C.LEAF_LIGHT][int(rng.integers(3))])
            parts.append(leaf.scale(1, 1, 0.5).move(lx, ly, OUT - 0.035))
        if k % 3 == 0:
            parts.append(slab(x - 0.012, x + 0.012, y - 0.12, y, OUT - 0.02, OUT - 0.005, C.BARK))
    return merge(*parts), None


# ------------------------------------------------------------------ debris
@asset("rubble", "debris", ["debris", "ruin", "stone"], [{"seed": 930, "size": 1.0, "suffix": "large"},
                                                         {"seed": 931, "size": 0.6, "suffix": "small"}], name="Trümmerhaufen")
def rubble(rng, size=1.0):
    parts = []
    for _ in range(int(14 * size) + 6):
        a = rng.uniform(0, 2 * math.pi); d = math.sqrt(rng.uniform(0, 1)) * 0.75 * size
        r = rng.uniform(0.08, 0.2) * (1.15 - d / (size + 0.01) * 0.4)
        col = [C.STONE, C.PLINTH, C.WALL, C.STONE_DARK, C.WALL_DARK, C.ROOF][int(rng.integers(6))]
        if rng.random() < 0.35:
            p = box(r * 2.2, r * 0.9, r * 1.2, col).rot("y", rng.uniform(0, 180)).rot("z", rng.uniform(-20, 20))
        else:
            p = icosphere(r, 0, col).jitter(rng, r * 0.25)
        hgt = max(0.0, (1 - d / (0.8 * size)) * 0.45 * size)
        parts.append(p.move(math.cos(a) * d, hgt + r * 0.3, math.sin(a) * d))
    for _ in range(2):
        a = rng.uniform(0, 180)
        parts.append(_rod3(_np.array([-0.6 * size, 0.1, 0]), _np.array([0.6 * size, 0.45 * size, 0]), 0.05, C.TRIM_DARK).rot("y", a))
    return merge(*parts), "aabb"


@asset("charred_beams", "debris", ["debris", "ruin", "wood"], [{"seed": 932, "suffix": ""}], name="Verkohlte Balken")
def charred_beams(rng):
    parts = []
    for k in range(5):
        a = rng.uniform(0, 180)
        L = rng.uniform(1.0, 1.8)
        p0 = _np.array([-L / 2, 0.08 + k * 0.03, 0]); p1 = _np.array([L / 2, 0.08 + rng.uniform(0, 0.4), 0])
        parts.append(_rod3(p0, p1, 0.075, C.TRIM_DARK if k % 2 else C.SOIL_DARK).rot("y", a))
    for _ in range(4):
        parts.append(cylinder(rng.uniform(0.15, 0.3), 0.1, 0.03, 6, C.SOIL_DARK).move(rng.uniform(-0.5, 0.5), 0.0, rng.uniform(-0.5, 0.5)))
    return merge(*parts), "aabb"


@asset("roof_shards", "debris", ["debris", "ruin", "roof"], [{"seed": 933, "suffix": ""}], name="Ziegelscherben")
def roof_shards(rng):
    parts = []
    for _ in range(26):
        sh = box(rng.uniform(0.1, 0.22), 0.025, rng.uniform(0.08, 0.16), C.ROOF if rng.random() < 0.6 else C.ROOF_DARK)
        parts.append(sh.rot("x", rng.uniform(-15, 15)).rot("y", rng.uniform(0, 180))
                     .move(rng.uniform(-0.7, 0.7), rng.uniform(0.0, 0.06), rng.uniform(-0.7, 0.7)))
    return merge(*parts), None


@asset("broken_crate", "debris", ["debris", "crate"], [{"seed": 934, "suffix": ""}], name="Kaputte Kiste")
def broken_crate(rng):
    parts = [slab(-0.35, 0.35, 0, 0.05, -0.35, 0.35, C.WOOD)]
    for sx in (-1, 1):
        parts.append(slab(sx * 0.35 - 0.03, sx * 0.35 + 0.03, 0, rng.uniform(0.3, 0.6), -0.35, 0.35, C.WOOD_LIGHT))
    for _ in range(5):
        st = box(0.7, 0.04, 0.12, C.WOOD_LIGHT if rng.random() < 0.5 else C.WOOD)
        parts.append(st.rot("z", rng.uniform(-25, 25)).rot("y", rng.uniform(0, 180)).move(rng.uniform(-0.6, 0.6), 0.05, rng.uniform(-0.6, 0.6)))
    for _ in range(4):
        parts.append(icosphere(0.06, 0, C.RED).move(rng.uniform(-0.5, 0.5), 0.06, rng.uniform(-0.5, 0.5)))
    return merge(*parts), None
