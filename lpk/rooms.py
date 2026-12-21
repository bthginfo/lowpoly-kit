"""Room kit: interiors and dungeons on the same 2 m grid.

* Floors fill cells (top at y = 0), ceilings sit at y = 3.
* Walls stand on cell EDGES like building walls (rotation N 0, W 1, S 2, E 3), but their
  decorated face looks INTO the cell (+Z of the piece). 0.4 m thick, 1.6 m between pillars.
* Pillars (0.4 x 0.4) on corners where walls meet.
Pieces are modelled with the decorated face at -Z (so the building helpers can be reused) and
turned by 180 deg at the end.

Themes (palette sets in catalog.styles with kind "room"):
    cozy (Stube) hall (Burghalle) riad washitsu loft  |  crypt cave sewer temple
"""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh, merge, box, cylinder, icosphere, lathe
from .palette import C
from .walls import slab, prism, beam, stone_row, arch_poly, panel, free_spans, opening_top, plank_door, flower_pots
from .walls_world import lattice, fill, arch_band, pole, paper_lantern, amphora, _column, brick_rows, _shoji
from .building import _rod

THEMES = ("cozy", "hall", "riad", "washitsu", "loft", "crypt", "cave", "sewer", "temple")
H = 3.0
T = 0.2                      # half wall thickness
PL = 0.4                     # pillar size
X0, X1 = -0.8, 0.8
F = -T                       # decorated face (before the final 180 deg turn)
FLOOR, FLOOR_DARK = C.ROOF, C.ROOF_DARK
DOORS = {"cozy": (-0.5, 0.5, 0.0, 2.2, False), "hall": (-0.55, 0.55, 0.0, 1.9, True),
         "riad": (-0.5, 0.5, 0.0, 1.75, "pointed"), "washitsu": (-0.7, 0.7, 0.0, 2.1, False),
         "loft": (-0.5, 0.5, 0.0, 2.3, False), "crypt": (-0.55, 0.55, 0.0, 1.8, True),
         "cave": (-0.6, 0.6, 0.0, 2.3, False), "sewer": (-0.55, 0.55, 0.0, 1.75, True),
         "temple": (-0.55, 0.55, 0.0, 2.3, False)}


def _hash(*k):
    h = 2166136261
    for ch in repr(k).encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return (h & 0xFFFFFF) / float(0xFFFFFF)


def _core(ops, color=C.TRIM_DARK):
    """The wall mass behind the face, with the openings cut through it."""
    return panel(ops, 0, H, color, z0=F + 0.02, z1=T, x0=X0, x1=X1)


def _torch(x, y, z):
    """Wall torch in an iron bracket (flames glow)."""
    return [slab(x - 0.04, x + 0.04, y - 0.25, y + 0.05, z - 0.03, z, C.METAL),
            beam(x, y - 0.1, x, y + 0.02, 0.04, 0.04, 0, C.METAL).move(0, 0, z - 0.12),
            slab(x - 0.02, x + 0.02, y - 0.05, y, z - 0.22, z - 0.03, C.METAL),
            cylinder(0.05, 0.04, 0.32, 6, C.WOOD).rot("x", -12).move(x, y - 0.12, z - 0.22),
            cylinder(0.06, 0.06, 0.06, 6, C.CLOTH).move(x, y + 0.16, z - 0.2),
            lathe([(0.0, 0), (0.07, 0.04), (0.06, 0.14), (0.0, 0.3)], 6, C.FIRE).move(x, y + 0.2, z - 0.19),
            lathe([(0.0, 0), (0.04, 0.03), (0.03, 0.1), (0.0, 0.19)], 5, C.FIRE_CORE).move(x, y + 0.22, z - 0.2)]


def _cobweb(x, y, z, s=0.35, side=1):
    parts = []
    for a in (0, 30, 60, 90):
        r = math.radians(a)
        parts.append(beam(x, y, x + side * math.cos(r) * s, y - math.sin(r) * s, 0.006, 0.004, z, C.FLOWER_WHITE))
    for k in (0.35, 0.65, 0.9):
        pts = [(x + side * math.cos(math.radians(a)) * s * k, y - math.sin(math.radians(a)) * s * k) for a in (0, 30, 60, 90)]
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            parts.append(beam(ax, ay, bx, by, 0.005, 0.004, z, C.FLOWER_WHITE))
    return parts


def _rock_face(x0, x1, y0, y1, z, rng, colors, depth=0.12, n=None):
    """Lumpy rock surface: jittered low-poly boulders pressed into the wall face."""
    parts = []
    n = n or int((x1 - x0) * (y1 - y0) * 9)
    for _ in range(n):
        r = rng.uniform(0.18, 0.34)
        x, y = rng.uniform(x0 + 0.05, x1 - 0.05), rng.uniform(y0 + 0.05, y1 - 0.05)
        b = icosphere(r, 1, colors[int(rng.integers(len(colors)))]).jitter(rng, r * 0.25).scale(1, 0.8, 0.45)
        parts.append(b.move(x, y, z + r * 0.45 - rng.uniform(0.02, depth)))
    return parts


# =================================================================== walls
def _wall_cozy(kind, ops, rng):
    p = []
    p += panel(ops, 1.0, H - 0.012, C.WALL, z0=F, z1=F + 0.05, x0=X0, x1=X1)
    for a, b in free_spans([o for o in ops if o[2] < 1.0], X0, X1):            # wainscot
        p.append(slab(a, b, 0, 1.0, F - 0.03, F + 0.05, C.TRIM))
        for xx in np.arange(a + 0.2, b - 0.05, 0.2):
            p.append(slab(xx - 0.008, xx + 0.008, 0.1, 0.95, F - 0.036, F - 0.03, C.TRIM_DARK))
        p.append(slab(a, b, 0.95, 1.05, F - 0.06, F, C.TRIM_DARK))
        p.append(slab(a, b, 0, 0.1, F - 0.05, F, C.TRIM_DARK))
    p.append(slab(X0, X1, 2.75, H, F - 0.08, F + 0.05, C.TRIM))                 # beam
    for _ in range(2):                                                         # plaster washes
        x, y = rng.uniform(X0, X1 - 0.3), rng.uniform(1.2, 2.4)
        if not any(o[0] - 0.1 < x + 0.3 and x < o[1] + 0.1 and y < opening_top(o) + 0.1 for o in ops):
            p.append(slab(x, x + 0.3, y, y + 0.22, F - 0.004, F, C.WALL_DARK))
    if kind == "deco1":                                                        # window, curtains, plant
        o = ops[0]
        p.append(fill(o, -0.02, 0.02, C.ICE))
        p += lattice(o, F + 0.12, 0.35, 0.4, C.TRIM_DARK, w=0.03, d=0.03)
        p.append(slab(o[0] - 0.12, o[1] + 0.12, o[2] - 0.06, o[2], F - 0.18, F + 0.1, C.TRIM))
        p.append(slab(o[0] - 0.15, o[1] + 0.15, o[3] + 0.12, o[3] + 0.16, F - 0.12, F - 0.08, C.METAL))
        for side in (-1, 1):
            x = o[0] - 0.08 if side < 0 else o[1] - 0.12
            for k in range(3):
                p.append(slab(x + k * 0.07, x + k * 0.07 + 0.08, o[2] - 0.15, o[3] + 0.14, F - 0.12 + 0.01 * (k % 2), F - 0.09, C.CLOTH))
        p += flower_pots(o[0] + 0.1, o[1] - 0.1, o[2], F - 0.08, rng, n=2)
    elif kind == "deco2":                                                      # shelf with jars, hanging herbs
        p.append(slab(-0.6, 0.6, 1.62, 1.68, F - 0.28, F, C.TRIM))
        for xx in (-0.5, 0.5):
            p.append(prism([(0, 0), (0.22, 0), (0, -0.2)], -0.02, 0.02, C.TRIM_DARK).rot("y", 90).move(xx, 1.62, F))
        for k, x in enumerate(np.linspace(-0.5, 0.5, 6)):
            col = (C.ROOF_DARK, C.ACCENT, C.CREAM, C.CLOTH, C.ROOF_DARK, C.ACCENT_DARK)[k]
            if k % 3 == 2:
                p.append(cylinder(0.09, 0.09, 0.02, 8, C.CREAM).rot("x", -80).move(x, 1.78, F - 0.06))
            else:
                p.append(lathe([(0.0, 0), (0.06, 0.0), (0.07, 0.1), (0.04, 0.16), (0.045, 0.19), (0.0, 0.19)], 7, col).move(x, 1.68, F - 0.14))
        for x in (-0.45, -0.15, 0.2, 0.45):                                     # herbs drying from the beam
            p.append(slab(x - 0.004, x + 0.004, 2.35, 2.75, F - 0.12, F - 0.11, C.CREAM))
            p.append(icosphere(0.09, 0, C.LEAF_DARK if x < 0 else C.FLOWER_PURPLE).scale(0.7, 1.4, 0.7).move(x, 2.3, F - 0.12))
    elif kind == "door":
        o = ops[0]
        p += plank_door(o, 0.0)
        p += [slab(o[0] - 0.1, o[0], 0, o[3] + 0.1, F - 0.05, F + 0.05, C.TRIM),
              slab(o[1], o[1] + 0.1, 0, o[3] + 0.1, F - 0.05, F + 0.05, C.TRIM),
              slab(o[0] - 0.14, o[1] + 0.14, o[3], o[3] + 0.14, F - 0.07, F + 0.05, C.TRIM)]
    else:                                                                      # framed picture
        if rng.random() < 0.5:
            p.append(slab(-0.32, 0.32, 1.5, 2.1, F - 0.04, F, C.TRIM_DARK))
            p.append(slab(-0.27, 0.27, 1.55, 2.05, F - 0.045, F - 0.04, C.ACCENT))
            p.append(icosphere(0.12, 1, C.LEAF).scale(1.4, 0.8, 0.2).move(0.0, 1.7, F - 0.05))
            p.append(slab(-0.27, 0.27, 1.55, 1.68, F - 0.05, F - 0.045, C.GRASS))
    return p


def _ashlar(p, ops, rng, y0, y1, colors, rows=0.36, z=F, lmin=0.35, lmax=0.7, depth=(0.015, 0.04)):
    y = y0
    while y < y1 - 0.05:
        h = min(rows, y1 - y)
        block = [o for o in ops if o[2] - 0.05 < y + h and opening_top(o) + 0.08 > y]
        for a, b in free_spans(block, X0, X1, margin=0.06):
            p += stone_row(a, b, y, y + h, z, rng, colors, depth, lmin, lmax, 0.03)
        y += h


def _wall_hall(kind, ops, rng):
    p = panel(ops, 0, H - 0.012, C.WALL_DARK, z0=F, z1=F + 0.05, x0=X0, x1=X1)
    _ashlar(p, ops, rng, 0.35, H - 0.2, [C.WALL, C.WALL, C.TRIM])
    p.append(slab(X0, X1, 0, 0.35, F - 0.06, F, C.PLINTH))
    p.append(slab(X0, X1, H - 0.2, H, F - 0.08, F, C.TRIM))
    if kind == "deco1":
        p += _torch(0.0, 1.85, F)
        p.append(slab(-0.12, 0.12, 2.35, 2.55, F - 0.003, F, C.SOIL_DARK))         # soot
    elif kind == "deco2":                                                      # banner with emblem
        p.append(slab(-0.42, 0.42, 2.55, 2.6, F - 0.12, F - 0.04, C.METAL))
        p.append(slab(-0.38, 0.38, 0.95, 2.55, F - 0.09, F - 0.06, C.CLOTH))
        p.append(prism([(-0.38, 0.95), (0.38, 0.95), (0, 0.7)], F - 0.09, F - 0.06, C.CLOTH))
        p.append(slab(-0.3, 0.3, 2.35, 2.45, F - 0.095, F - 0.09, C.FLOWER_YELLOW))
        p.append(prism([(-0.2, 1.4), (0.2, 1.4), (0.2, 2.05), (0, 2.2), (-0.2, 2.05)], F - 0.1, F - 0.09, C.FLOWER_YELLOW))
        p.append(prism([(-0.12, 1.55), (0.12, 1.55), (0.12, 1.95), (0, 2.05), (-0.12, 1.95)], F - 0.105, F - 0.1, C.ACCENT_DARK))
    elif kind == "door":
        o = ops[0]
        p += plank_door(o, 0.0)
        for yy in (0.4, 1.2):
            p.append(slab(o[0], o[1], yy, yy + 0.06, -0.045, -0.03, C.METAL))
        p += arch_band(o, 0.0, 0.16, F - 0.04, 0.08, C.TRIM, seg=9)
        p += [slab(o[0] - 0.14, o[0], 0, o[3], F - 0.06, F + 0.02, C.TRIM), slab(o[1], o[1] + 0.14, 0, o[3], F - 0.06, F + 0.02, C.TRIM)]
    return p


def _wall_riad(kind, ops, rng):
    p = panel(ops, 1.15, H - 0.012, C.WALL, z0=F, z1=F + 0.05, x0=X0, x1=X1)
    for a, b in free_spans([o for o in ops if o[2] < 1.15], X0, X1):           # zellige wainscot
        p.append(slab(a, b, 0, 1.15, F - 0.02, F + 0.05, C.CREAM))
        cols = (C.ACCENT, C.CREAM, C.ACCENT_DARK, C.CREAM, C.CLOTH, C.CREAM)
        for j, y in enumerate(np.arange(0.08, 1.0, 0.13)):
            for i, x in enumerate(np.arange(a + 0.02, b - 0.1, 0.13)):
                c = cols[(i + j * 2) % len(cols)]
                if c != C.CREAM:
                    p.append(prism([(x + 0.065, y), (x + 0.12, y + 0.065), (x + 0.065, y + 0.12), (x + 0.01, y + 0.065)], F - 0.03, F - 0.02, c))
        p.append(slab(a, b, 1.05, 1.15, F - 0.04, F, C.ACCENT_DARK))
    for a, b in free_spans([o for o in ops if opening_top(o) > 2.45], X0, X1):  # carved plaster band
        p.append(slab(a, b, 2.45, 2.75, F - 0.03, F, C.WALL_DARK))
        for x in np.arange(a + 0.05, b - 0.05, 0.12):
            p.append(prism([(x, 2.5), (x + 0.1, 2.5), (x + 0.05, 2.7)], F - 0.04, F - 0.03, C.WALL))
    p.append(slab(X0, X1, H - 0.2, H, F - 0.06, F, C.TRIM))
    for o in ops:
        p += arch_band(o, 0.0, 0.08, F - 0.03, 0.03, C.ACCENT, alternate=C.CREAM, seg=12)
    if kind == "deco1":                                                        # niche with a brass lantern
        n = (-0.3, 0.3, 1.3, 1.95, "pointed")
        p.append(fill(n, F - 0.003, F, C.WALL_DARK))
        p += arch_band(n, 0.0, 0.06, F - 0.01, 0.02, C.ACCENT, alternate=C.ACCENT_DARK, seg=10)
        p.append(slab(-0.36, 0.36, 1.25, 1.31, F - 0.14, F, C.TRIM))
        p.append(lathe([(0.0, 0), (0.1, 0.03), (0.12, 0.15), (0.07, 0.27), (0.02, 0.34), (0.0, 0.36)], 8, C.LAMP).move(0, 1.31, F - 0.1))
        p.append(cylinder(0.11, 0.11, 0.04, 8, C.FLOWER_YELLOW).move(0, 1.31, F - 0.1))
    elif kind == "deco2":                                                      # mashrabiya window
        o = (-0.45, 0.45, 1.25, 2.0, "pointed")
        p.append(fill(o, F - 0.005, F + 0.0, C.ICE))
        p += lattice(o, F - 0.02, 0.07, 0.07, C.TRIM, w=0.02, d=0.02, diag=True)
        p += arch_band(o, 0.0, 0.08, F - 0.03, 0.03, C.ACCENT, alternate=C.CREAM, seg=12)
    elif kind == "door":                                                       # open arch with tied curtain
        o = ops[0]
        p.append(slab(o[0] + 0.02, o[0] + 0.22, 0.1, o[3], F - 0.05, F - 0.03, C.CLOTH))
        p.append(slab(o[0] + 0.0, o[0] + 0.24, 1.0, 1.06, F - 0.06, F - 0.03, C.FLOWER_YELLOW))
        p += [slab(o[0] - 0.12, o[0], 0, o[3], F - 0.05, F + 0.05, C.ACCENT_DARK), slab(o[1], o[1] + 0.12, 0, o[3], F - 0.05, F + 0.05, C.ACCENT_DARK)]
    return p


def _wall_washitsu(kind, ops, rng):
    p = panel(ops, 0, H - 0.012, C.WALL, z0=F, z1=F + 0.05, x0=X0, x1=X1)
    p.append(slab(X0, X1, 0, 0.08, F - 0.03, F, C.TRIM_DARK))
    for a, b in free_spans([o for o in ops if o[2] < 2.1 < o[3] + 0.2], X0, X1):     # nageshi rail
        p.append(slab(a, b, 2.1, 2.2, F - 0.05, F, C.TRIM))
    p.append(slab(X0, X1, H - 0.12, H, F - 0.05, F, C.TRIM))
    for x in (-0.3, 0.3):                                                      # posts dividing the panels
        if not any(o[0] - 0.05 < x < o[1] + 0.05 for o in ops):
            p.append(slab(x - 0.04, x + 0.04, 0, H, F - 0.03, F, C.TRIM))
    if kind == "deco1":                                                        # shoji window glowing with daylight
        o = (-0.65, 0.65, 0.9, 1.95, False)
        p += _shoji(o, F - 0.02, rng)
        p.append(slab(o[0] - 0.05, o[1] + 0.05, o[2] - 0.05, o[2], F - 0.12, F, C.TRIM))
    elif kind == "deco2":                                                      # tokonoma: alcove with scroll and ikebana
        p.append(slab(-0.7, 0.7, 0, 2.1, F - 0.005, F, C.WALL_DARK))
        p.append(slab(-0.7, 0.7, 0, 0.18, F - 0.5, F, C.TRIM))
        p.append(slab(-0.72, 0.72, 2.0, 2.1, F - 0.08, F, C.TRIM))
        p.append(slab(-0.2, 0.2, 0.75, 1.9, F - 0.012, F - 0.005, C.PAPER))
        p.append(slab(-0.22, 0.22, 1.9, 1.93, F - 0.03, F - 0.005, C.TRIM_DARK))
        for k in range(4):
            p.append(slab(-0.02 + 0.03 * (k % 2), 0.0 + 0.03 * (k % 2), 1.2 + k * 0.12, 1.3 + k * 0.12, F - 0.014, F - 0.012, C.TRIM_DARK))
        p.append(cylinder(0.11, 0.11, 0.02, 10, C.ACCENT).rot("x", -90).move(0.0, 1.65, F - 0.014))
        p.append(lathe([(0.0, 0), (0.08, 0.02), (0.1, 0.15), (0.04, 0.3), (0.05, 0.34), (0.0, 0.34)], 8, C.ACCENT_DARK).move(0.4, 0.18, F - 0.28))
        p.append(_rod(np.array([0.4, 0.5, F - 0.28]), np.array([0.25, 1.0, F - 0.3]), 0.012, C.BARK, 4))
        for q in range(5):
            p.append(icosphere(0.035, 0, C.FLOWER_WHITE if q % 2 else C.CORAL).move(0.38 - q * 0.04, 0.65 + q * 0.08, F - 0.29))
    elif kind == "door":                                                       # painted fusuma
        o = ops[0]
        for k in range(2):
            a, b = (o[0], 0.0) if k == 0 else (0.0, o[1])
            zz = 0.0 if k == 0 else -0.04
            p.append(slab(a, b, 0.02, o[3], zz - 0.02, zz + 0.02, C.DOOR))
            p += [slab(a, a + 0.03, 0.02, o[3], zz - 0.03, zz, C.TRIM_DARK), slab(b - 0.03, b, 0.02, o[3], zz - 0.03, zz, C.TRIM_DARK),
                  slab(a, b, o[3] - 0.03, o[3], zz - 0.03, zz, C.TRIM_DARK)]
            p.append(cylinder(0.035, 0.035, 0.01, 8, C.METAL).rot("x", -90).move(b - 0.12 if k == 0 else a + 0.12, 1.0, zz - 0.025))
            for q in range(3):                                                 # painted mountains and waves
                x = a + (b - a) * (0.2 + q * 0.3)
                p.append(prism([(x - 0.15, 0.9), (x + 0.15, 0.9), (x, 1.25 + 0.1 * (q % 2))], zz - 0.022, zz - 0.02, C.ACCENT if q % 2 else C.WALL_DARK))
        p.append(slab(o[0] - 0.06, o[1] + 0.06, o[3], o[3] + 0.1, F - 0.05, F, C.TRIM))
    return p


def _wall_loft(kind, ops, rng):
    p = panel(ops, 0, H - 0.012, C.WALL, z0=F, z1=F + 0.05, x0=X0, x1=X1)
    for a, b in free_spans([o for o in ops if o[2] < 0.1], X0, X1):
        p.append(slab(a, b, 0, 0.1, F - 0.02, F, C.WALL_DARK))                  # skirting
    if kind == "plain":
        p.append(slab(0.45, 0.55, 0.28, 0.38, F - 0.01, F, C.CREAM))            # socket
        p.append(slab(0.48, 0.52, 0.31, 0.35, F - 0.012, F - 0.01, C.TRIM_DARK))
    if kind == "deco1":                                                        # big window with blinds
        o = (-0.7, 0.7, 0.6, 2.6, False)
        p.append(fill(o, -0.01, 0.01, C.ICE))
        p += [slab(o[0], o[1], o[2] - 0.04, o[2], -0.06, 0.02, C.TRIM), slab(o[0], o[1], o[3], o[3] + 0.04, -0.06, 0.02, C.TRIM),
              slab(-0.02, 0.02, o[2], o[3], -0.05, 0.0, C.TRIM)]
        for yy in np.arange(o[3] - 0.9, o[3], 0.06):
            p.append(slab(o[0] + 0.03, o[1] - 0.03, yy, yy + 0.04, F - 0.05, F - 0.04, C.WALL_DARK))
        p.append(slab(o[0] - 0.05, o[1] + 0.05, o[2] - 0.05, o[2], F - 0.2, F, C.TRIM_DARK))
    elif kind == "deco2":                                                      # floating shelves + art
        for yy, items in ((1.25, 5), (1.75, 4)):
            p.append(slab(-0.65, 0.65, yy, yy + 0.04, F - 0.24, F, C.ROOF))
            for k in range(items):
                x = -0.55 + k * 0.25
                h = rng.uniform(0.18, 0.28)
                p.append(slab(x, x + 0.05, yy + 0.04, yy + 0.04 + h, F - 0.2, F - 0.04, (C.ACCENT, C.CLOTH, C.CREAM, C.TRIM, C.ACCENT_DARK)[k % 5]))
        p.append(lathe([(0.05, 0), (0.07, 0.14), (0.0, 0.14)], 7, C.CREAM).move(0.45, 1.79, F - 0.12))
        p.append(icosphere(0.1, 1, C.LEAF).move(0.45, 2.0, F - 0.12))
        p.append(slab(-0.4, 0.4, 2.15, 2.65, F - 0.03, F, C.TRIM_DARK))
        p.append(slab(-0.36, 0.36, 2.19, 2.61, F - 0.035, F - 0.03, C.CREAM))
        p.append(icosphere(0.12, 1, C.ACCENT).scale(1, 1, 0.1).move(-0.1, 2.4, F - 0.04))
        p.append(slab(0.05, 0.3, 2.25, 2.5, F - 0.04, F - 0.035, C.CLOTH))
    elif kind == "door":
        o = ops[0]
        p.append(slab(o[0] + 0.02, o[1] - 0.02, 0, o[3] - 0.02, -0.025, 0.025, C.DOOR))
        p.append(slab(o[1] - 0.2, o[1] - 0.08, 1.02, 1.05, -0.08, -0.025, C.METAL))
        p += [slab(o[0] - 0.05, o[0], 0, o[3] + 0.05, F - 0.02, F + 0.05, C.WALL_DARK),
              slab(o[1], o[1] + 0.05, 0, o[3] + 0.05, F - 0.02, F + 0.05, C.WALL_DARK),
              slab(o[0] - 0.05, o[1] + 0.05, o[3], o[3] + 0.05, F - 0.02, F + 0.05, C.WALL_DARK)]
        p.append(slab(o[1] + 0.12, o[1] + 0.2, 1.05, 1.15, F - 0.01, F, C.CREAM))
    return p


def _wall_crypt(kind, ops, rng):
    p = panel(ops, 0, H - 0.012, C.WALL_DARK, z0=F, z1=F + 0.05, x0=X0, x1=X1)
    _ashlar(p, ops, rng, 0.0, H, [C.WALL, C.WALL, C.TRIM, C.WALL_DARK], rows=0.42, lmin=0.4, lmax=0.75, depth=(0.02, 0.06))
    for _ in range(int(rng.integers(1, 3))):                                   # cracks and moss
        x = rng.uniform(-0.6, 0.5)
        if not any(o[0] - 0.1 < x < o[1] + 0.1 for o in ops):
            y = rng.uniform(0.6, 2.4)
            for k in range(3):
                nx_, ny_ = x + rng.uniform(-0.08, 0.1), y - rng.uniform(0.1, 0.2)
                p.append(beam(x, y, nx_, ny_, 0.016, 0.01, F - 0.06, C.TRIM_DARK)); x, y = nx_, ny_
    for _ in range(4):
        x = rng.uniform(X0 + 0.1, X1 - 0.1)
        p.append(icosphere(rng.uniform(0.05, 0.09), 0, C.ACCENT).scale(1.5, 0.5, 0.6).move(x, rng.choice([0.05, 0.42, 0.84]), F - 0.05))
    p += _cobweb(X1 - 0.02, H - 0.02, F - 0.06, 0.45, -1) if _hash(kind, "web") < 0.6 else []
    if kind == "deco1":                                                        # burial niches with skulls
        for yy in (0.55, 1.45):
            n = (-0.55, 0.55, yy, yy + 0.45, False)
            p.append(fill(n, F - 0.065, F - 0.055, C.TRIM_DARK))
            p.append(slab(-0.62, 0.62, yy - 0.06, yy, F - 0.12, F, C.TRIM))
            for x in (-0.25, 0.2):
                p.append(icosphere(0.1, 1, C.CREAM).scale(1, 0.95, 1.1).move(x, yy + 0.1, F - 0.1))
                p.append(slab(x - 0.05, x - 0.01, yy + 0.08, yy + 0.12, F - 0.2, F - 0.19, C.TRIM_DARK))
                p.append(slab(x + 0.01, x + 0.05, yy + 0.08, yy + 0.12, F - 0.2, F - 0.19, C.TRIM_DARK))
            for k in range(3):
                p.append(cylinder(0.02, 0.02, 0.3, 4, C.CREAM).rot("z", 90 + k * 15).move(-0.05 + k * 0.06, yy + 0.03, F - 0.15))
        p += _cobweb(-0.55, 1.9, F - 0.06, 0.3, 1)
    elif kind == "deco2":                                                      # torch and chains
        p += _torch(-0.35, 1.8, F - 0.04)
        for x in (0.25, 0.55):
            p.append(slab(x - 0.05, x + 0.05, 1.95, 2.05, F - 0.08, F - 0.03, C.METAL))
            for k in range(7):
                ring = cylinder(0.035, 0.035, 0.012, 6, C.METAL).rot("x" if k % 2 else "z", 90)
                p.append(ring.move(x, 1.9 - k * 0.08, F - 0.1))
            p.append(cylinder(0.07, 0.07, 0.05, 8, C.METAL).move(x, 1.3, F - 0.1))
    elif kind == "door":                                                       # iron gate in an arch
        o = ops[0]
        p += arch_band(o, 0.0, 0.18, F - 0.05, 0.1, C.TRIM, seg=9)
        for x in np.linspace(o[0] + 0.08, o[1] - 0.08, 8):
            p.append(slab(x - 0.018, x + 0.018, 0, _top(o, x), -0.02, 0.02, C.METAL))
        for yy in (0.3, 1.0, 1.6):
            p.append(slab(o[0], o[1], yy, yy + 0.05, -0.03, 0.03, C.METAL))
        p.append(slab(-0.05, 0.05, 0.9, 1.05, -0.06, -0.03, C.METAL))
    return p


def _top(o, x):
    from .walls_world import _top_at
    return _top_at(o, x)


def _wall_cave(kind, ops, rng):
    p = panel(ops, 0, H - 0.012, C.WALL_DARK, z0=F + 0.06, z1=F + 0.1, x0=X0, x1=X1)
    cols = [C.WALL, C.WALL_DARK, C.TRIM, C.WALL]
    for a, b in free_spans(ops, X0 - 0.2, X1 + 0.2, margin=0.12):
        p += _rock_face(a, b, -0.1, H + 0.1, F, rng, cols)
    for o in ops:                                                              # above the opening
        p += _rock_face(o[0], o[1], o[3] + 0.15, H + 0.1, F, rng, cols, n=5)
    for _ in range(3):                                                         # stalactites
        x = rng.uniform(X0, X1)
        p.append(cylinder(0.07, 0.0, rng.uniform(0.25, 0.5), 5, C.TRIM).rot("x", 180).move(x, H, F - rng.uniform(0.05, 0.25)))
    if kind == "deco1":                                                        # glowing crystal vein
        for k in range(7):
            x, y = rng.uniform(-0.55, 0.55), rng.uniform(0.3, 1.8)
            h = rng.uniform(0.2, 0.5)
            c = lathe([(0.0, 0), (0.06, 0.02), (0.05, h * 0.8), (0.0, h)], 5, C.ACCENT if k % 3 else C.LAMP)
            p.append(c.rot("x", -60 + rng.uniform(-20, 20)).rot("z", rng.uniform(-30, 30)).move(x, y, F - 0.12))
    elif kind == "deco2":                                                      # glowing mushrooms
        for k in range(8):
            x, y = rng.uniform(-0.6, 0.6), rng.choice([0.0, 0.0, 0.9, 1.4])
            s = rng.uniform(0.5, 1.0)
            p.append(cylinder(0.025 * s, 0.02 * s, 0.18 * s, 5, C.CREAM).move(x, y, F - 0.2))
            p.append(lathe([(0.0, 0), (0.1 * s, 0.0), (0.08 * s, 0.05 * s), (0.0, 0.09 * s)], 7, C.LAMP if k % 2 else C.ACCENT).move(x, y + 0.17 * s, F - 0.2))
    elif kind == "door":                                                       # mine support frame + planks
        o = ops[0]
        for x in (o[0] - 0.05, o[1] + 0.05):
            p.append(pole(x, 0, F - 0.1, x * 0.95, o[3] + 0.1, F - 0.1, 0.09, C.DOOR, 6))
        p.append(pole(o[0] - 0.25, o[3] + 0.12, F - 0.1, o[1] + 0.25, o[3] + 0.12, F - 0.1, 0.1, C.DOOR, 6))
        for x in (o[0] + 0.15, o[1] - 0.2):
            p.append(slab(x - 0.08, x + 0.08, o[3] - 0.3, o[3] + 0.05, F - 0.2, F - 0.18, C.TRIM_DARK))
        p.append(slab(o[1] + 0.1, o[1] + 0.13, 1.6, 1.62, F - 0.18, F - 0.1, C.METAL))
        p += paper_lantern(o[1] + 0.12, 1.62, F - 0.26, 0.06, 0.14, C.LAMP, C.METAL)
    return p


def _wall_sewer(kind, ops, rng):
    p = panel(ops, 0, H - 0.012, C.WALL_DARK, z0=F, z1=F + 0.05, x0=X0, x1=X1)

    def spans(ya, yb, m):
        block = [o for o in ops if o[2] - 0.02 < yb and opening_top(o) + 0.1 > ya]
        return free_spans(block, X0, X1, margin=m)
    p += brick_rows(spans, 0.4, H, F, rng, h=0.12, L=0.28)
    p.append(slab(X0, X1, 0, 0.4, F - 0.08, F, C.PLINTH))
    p.append(slab(X0, X1, 0.35, 0.4, F - 0.1, F, C.TRIM))
    for _ in range(5):                                                         # slime and stains
        x = rng.uniform(X0 + 0.1, X1 - 0.2)
        if not any(o[0] - 0.1 < x < o[1] + 0.1 for o in ops):
            p.append(slab(x, x + rng.uniform(0.08, 0.18), 0.4, rng.uniform(0.7, 1.4), F - 0.035, F - 0.025, C.ACCENT_DARK))
    if kind == "deco1":                                                        # outflow pipe with trickle
        p.append(cylinder(0.2, 0.2, 0.35, 10, C.METAL).rot("x", -90).move(0, 1.2, F))
        p.append(cylinder(0.16, 0.16, 0.36, 10, C.TRIM_DARK).rot("x", -90).move(0, 1.2, F - 0.005))
        p.append(cylinder(0.23, 0.23, 0.06, 10, C.METAL).rot("x", -90).move(0, 1.2, F - 0.3))
        p.append(slab(-0.08, 0.08, 0.02, 1.08, F - 0.4, F - 0.36, C.WATER))
        p.append(slab(-0.12, 0.12, 1.05, 1.08, F - 0.4, F - 0.3, C.WATER))
        p.append(slab(-0.3, 0.3, 0.0, 0.02, F - 0.7, F - 0.1, C.ACCENT_DARK))
    elif kind == "deco2":                                                      # iron ladder and wall lamp
        for x in (-0.22, 0.22):
            p.append(slab(x - 0.025, x + 0.025, 0.4, H, F - 0.2, F - 0.15, C.METAL))
        for yy in np.arange(0.6, H, 0.3):
            p.append(slab(-0.22, 0.22, yy, yy + 0.03, F - 0.19, F - 0.16, C.METAL))
            p.append(slab(-0.24, -0.2, yy, yy + 0.03, F - 0.16, F, C.METAL))
        p.append(slab(0.45, 0.6, 2.1, 2.35, F - 0.12, F, C.METAL))
        p.append(slab(0.47, 0.58, 2.13, 2.32, F - 0.13, F - 0.12, C.LAMP))
    elif kind == "door":                                                       # rusty grate door
        o = ops[0]
        p += arch_band(o, 0.0, 0.12, F - 0.03, 0.06, C.TRIM, seg=9)
        for x in np.linspace(o[0] + 0.06, o[1] - 0.06, 7):
            p.append(slab(x - 0.02, x + 0.02, 0, _top(o, x), -0.02, 0.02, C.DOOR))
        for yy in np.arange(0.3, o[3], 0.4):
            p.append(slab(o[0], o[1], yy, yy + 0.04, -0.03, 0.03, C.DOOR))
        p.append(slab(o[1] - 0.12, o[1] - 0.04, 1.0, 1.15, -0.05, -0.03, C.METAL))
    return p


def _glyph(kind, x, y, s, z, col):
    """One carved hieroglyph-like sign, about s x s, lower-left at (x, y)."""
    d = 0.008
    out = []
    if kind == "eye":
        out.append(prism([(x, y + s * 0.5), (x + s * 0.5, y + s * 0.75), (x + s, y + s * 0.5), (x + s * 0.5, y + s * 0.28)], z - d, z, col))
        out.append(cylinder(s * 0.12, s * 0.12, d * 1.5, 6, C.TRIM_DARK).rot("x", -90).move(x + s * 0.5, y + s * 0.52, z - d))
        out.append(beam(x + s * 0.45, y + s * 0.3, x + s * 0.35, y, s * 0.08, d, z - d / 2, col))
    elif kind == "ankh":
        out.append(slab(x + s * 0.42, x + s * 0.58, y, y + s * 0.6, z - d, z, col))
        out.append(slab(x + s * 0.15, x + s * 0.85, y + s * 0.5, y + s * 0.62, z - d, z, col))
        for k in range(6):
            a0, a1 = 2 * math.pi * k / 6, 2 * math.pi * (k + 1) / 6
            out.append(beam(x + s * 0.5 + math.cos(a0) * s * 0.17, y + s * 0.8 + math.sin(a0) * s * 0.17,
                            x + s * 0.5 + math.cos(a1) * s * 0.17, y + s * 0.8 + math.sin(a1) * s * 0.17, s * 0.08, d, z - d / 2, col))
    elif kind == "bird":
        out.append(prism([(x + s * 0.15, y + s * 0.25), (x + s * 0.75, y + s * 0.3), (x + s * 0.6, y + s * 0.65), (x + s * 0.3, y + s * 0.6)], z - d, z, col))
        out.append(prism([(x + s * 0.6, y + s * 0.62), (x + s * 0.85, y + s * 0.85), (x + s * 0.95, y + s * 0.75)], z - d, z, col))
        out.append(slab(x + s * 0.35, x + s * 0.42, y, y + s * 0.28, z - d, z, col))
        out.append(slab(x + s * 0.5, x + s * 0.57, y, y + s * 0.3, z - d, z, col))
    elif kind == "water":
        for k in range(4):
            out.append(beam(x + s * k * 0.25, y + s * 0.4, x + s * (k + 0.5) * 0.25, y + s * 0.6, s * 0.07, d, z - d / 2, col))
            out.append(beam(x + s * (k + 0.5) * 0.25, y + s * 0.6, x + s * (k + 1) * 0.25, y + s * 0.4, s * 0.07, d, z - d / 2, col))
    elif kind == "reed":
        out.append(slab(x + s * 0.45, x + s * 0.55, y, y + s * 0.85, z - d, z, col))
        out.append(prism([(x + s * 0.55, y + s * 0.85), (x + s * 0.85, y + s), (x + s * 0.55, y + s * 0.65)], z - d, z, col))
    else:                                                       # sun disc with rays
        out.append(cylinder(s * 0.25, s * 0.25, d, 8, col).rot("x", -90).move(x + s * 0.5, y + s * 0.55, z - d))
        for k in range(5):
            a = math.pi * (0.1 + 0.8 * k / 4)
            out.append(beam(x + s * 0.5 + math.cos(a) * s * 0.32, y + s * 0.55 + math.sin(a) * s * 0.32,
                            x + s * 0.5 + math.cos(a) * s * 0.48, y + s * 0.55 + math.sin(a) * s * 0.48, s * 0.06, d, z - d / 2, col))
    return out


def _glyphs(p, x0, x1, y0, y1, z, rng, color):
    """Relief panel: carved frame, columns of signs, one cartouche, a few painted signs."""
    p += [slab(x0 - 0.05, x1 + 0.05, y0 - 0.05, y0, z - 0.012, z, C.TRIM_DARK), slab(x0 - 0.05, x1 + 0.05, y1, y1 + 0.05, z - 0.012, z, C.TRIM_DARK),
          slab(x0 - 0.05, x0, y0, y1, z - 0.012, z, C.TRIM_DARK), slab(x1, x1 + 0.05, y0, y1, z - 0.012, z, C.TRIM_DARK)]
    kinds = ("eye", "ankh", "bird", "water", "reed", "sun")
    cols = int((x1 - x0) / 0.2)
    s = 0.15
    for c in range(cols):
        cx = x0 + 0.03 + c * (x1 - x0) / cols
        p.append(slab(cx + s + 0.02, cx + s + 0.03, y0 + 0.02, y1 - 0.02, z - 0.006, z, C.TRIM_DARK))      # column divider
        if c == cols // 2:                                                    # royal cartouche
            p.append(slab(cx - 0.01, cx + s + 0.01, y0 + 0.25, y1 - 0.25, z - 0.004, z, C.FLOWER_YELLOW))
            p.append(slab(cx - 0.03, cx + s + 0.03, y0 + 0.22, y0 + 0.25, z - 0.01, z, C.TRIM_DARK))
            for k, yy in enumerate(np.arange(y0 + 0.32, y1 - 0.4, 0.2)):
                p += _glyph(kinds[(k * 2 + 1) % len(kinds)], cx + 0.01, yy, s * 0.85, z - 0.004, C.ACCENT)
            continue
        for yy in np.arange(y0 + 0.05, y1 - s, s + 0.06):
            k = kinds[int(rng.integers(len(kinds)))]
            painted = rng.random() < 0.2
            p += _glyph(k, cx, yy, s, z, (C.ACCENT if rng.random() < 0.5 else C.CLOTH) if painted else color)


def _wall_temple(kind, ops, rng):
    p = panel(ops, 0, H - 0.012, C.WALL_DARK, z0=F, z1=F + 0.05, x0=X0, x1=X1)
    _ashlar(p, ops, rng, 0.0, H - 0.4, [C.WALL, C.WALL, C.TRIM], rows=0.55, lmin=0.5, lmax=0.85, depth=(0.01, 0.03))
    for a, b in free_spans([o for o in ops if opening_top(o) > H - 0.4], X0, X1):    # painted frieze
        p.append(slab(a, b, H - 0.4, H, F - 0.03, F, C.TRIM))
        p.append(slab(a, b, H - 0.36, H - 0.3, F - 0.035, F - 0.03, C.ACCENT))
        p.append(slab(a, b, H - 0.1, H - 0.05, F - 0.035, F - 0.03, C.CLOTH))
        for x in np.arange(a + 0.05, b - 0.1, 0.16):
            p.append(prism([(x, H - 0.28), (x + 0.12, H - 0.28), (x + 0.06, H - 0.13)], F - 0.035, F - 0.03, C.FLOWER_YELLOW))
    if kind in ("plain", "deco2"):
        _glyphs(p, -0.55, 0.55, 0.8, 2.3, F - 0.03, rng, C.TRIM_DARK)
    if kind == "deco1":                                                        # statue niche
        n = (-0.4, 0.4, 0.3, 2.3, False)
        p.append(fill(n, F - 0.06, F - 0.05, C.TRIM_DARK))
        p.append(slab(-0.25, 0.25, 0.3, 0.6, F - 0.3, F - 0.06, C.TRIM))
        body = lathe([(0.0, 0), (0.15, 0.0), (0.14, 0.7), (0.1, 0.95), (0.13, 1.05), (0.08, 1.3), (0.0, 1.32)], 6, C.FLOWER_YELLOW)
        p.append(body.scale(1, 1, 0.6).move(0, 0.6, F - 0.2))
        p.append(prism([(-0.18, 1.6), (0.18, 1.6), (0, 2.05)], F - 0.24, F - 0.16, C.ACCENT))   # headdress
        for x in (-0.13, 0.13):
            p.append(slab(x - 0.025, x + 0.025, 1.2, 1.55, F - 0.3, F - 0.24, C.FLOWER_YELLOW))
    elif kind == "deco2":                                                      # dart holes (trap!)
        for y in (0.9, 1.3, 1.7):
            for x in (-0.5, -0.2, 0.1, 0.4):
                p.append(cylinder(0.03, 0.03, 0.01, 6, C.TRIM_DARK).rot("x", -90).move(x + rng.uniform(-0.03, 0.03), y, F - 0.031))
    elif kind == "door":                                                       # sliding stone slab, half open
        o = ops[0]
        p.append(slab(o[0] + 0.45, o[1] + 0.35, 0, o[3], -0.08, 0.08, C.DOOR))
        _glyphs(p, o[0] + 0.55, o[1] + 0.25, 0.5, 1.9, -0.08, rng, C.TRIM_DARK)
        p += [slab(o[0] - 0.15, o[0], 0, o[3] + 0.2, F - 0.06, F + 0.02, C.TRIM), slab(o[1], o[1] + 0.15, 0, o[3] + 0.2, F - 0.06, F + 0.02, C.TRIM),
              slab(o[0] - 0.2, o[1] + 0.2, o[3], o[3] + 0.3, F - 0.1, F + 0.02, C.TRIM)]
        p.append(icosphere(0.1, 1, C.FLOWER_YELLOW).scale(1.6, 1, 0.3).move(0, o[3] + 0.15, F - 0.11))
    return p


_WALLS = {"cozy": _wall_cozy, "hall": _wall_hall, "riad": _wall_riad, "washitsu": _wall_washitsu, "loft": _wall_loft,
          "crypt": _wall_crypt, "cave": _wall_cave, "sewer": _wall_sewer, "temple": _wall_temple}
WINDOW = {"cozy": (-0.4, 0.4, 1.0, 2.1, False), "loft": (-0.7, 0.7, 0.6, 2.6, False), "washitsu": (-0.65, 0.65, 0.9, 1.95, False),
          "riad": (-0.45, 0.45, 1.25, 2.0, "pointed")}


def room_wall(theme, kind, seed=0):
    rng = np.random.default_rng(seed)
    ops = []
    if kind == "door":
        ops = [DOORS[theme]]
    elif theme in WINDOW and ((kind == "deco1" and theme in ("cozy", "loft", "washitsu")) or (kind == "deco2" and theme == "riad")):
        ops = [WINDOW[theme]]
    core = C.TRIM_DARK if theme not in ("cave",) else C.WALL_DARK
    parts = _core(ops, core) + _WALLS[theme](kind, ops, rng)
    return merge(*[p for p in parts if len(p.f)]).rot("y", 180)


# ================================================================= pillars
def room_pillar(theme, seed=0):
    rng = np.random.default_rng(seed)
    P = PL / 2
    if theme == "cozy":
        return merge(slab(-P, P, 0, H - 0.02, -P, P, C.WALL), slab(-0.12, 0.12, 0, H - 0.03, -0.12, 0.12, C.TRIM),
                     slab(-P - 0.01, P + 0.01, 0, 0.1, -P - 0.01, P + 0.01, C.TRIM_DARK), slab(-P - 0.02, P + 0.02, 2.75, H, -P - 0.02, P + 0.02, C.TRIM))
    if theme == "hall":
        return merge(slab(-P, P, 0, H, -P, P, C.WALL_DARK), _column(0, 0.0, H - 0.02, 0, 0.17, C.TRIM),
                     slab(-P - 0.04, P + 0.04, 0, 0.35, -P - 0.04, P + 0.04, C.PLINTH))
    if theme == "riad":
        parts = [slab(-P, P, 0, H, -P, P, C.WALL), _column(0, 0, H - 0.2, 0, 0.14, C.CREAM)]
        for y in np.arange(0.1, 1.1, 0.13):
            parts.append(cylinder(0.205, 0.205, 0.06, 8, C.ACCENT if int(y * 10) % 2 else C.ACCENT_DARK).move(0, y, 0))
        return merge(*parts)
    if theme == "washitsu":
        return merge(slab(-P, P, 0, H, -P, P, C.WALL), slab(-0.1, 0.1, 0, H - 0.02, -0.1, 0.1, C.TRIM))
    if theme == "loft":
        return merge(slab(-P, P, 0, H, -P, P, C.WALL), slab(-P - 0.01, P + 0.01, 0, 0.1, -P - 0.01, P + 0.01, C.WALL_DARK))
    if theme == "crypt":
        parts = [slab(-P, P, 0, H, -P, P, C.WALL_DARK)]
        y, k = 0.0, 0
        while y < H - 0.05:
            e = 0.04
            parts.append(slab(-P - e, P + e, y + 0.02, y + 0.4, -P - e, P + e, C.WALL if k % 2 else C.TRIM))
            y += 0.42; k += 1
        return merge(*parts)
    if theme == "cave":
        parts = [cylinder(0.28, 0.2, H, 7, C.WALL_DARK)]
        for _ in range(9):
            r = rng.uniform(0.15, 0.25)
            parts.append(icosphere(r, 1, C.WALL if rng.random() < 0.6 else C.TRIM).jitter(rng, r * 0.2).move(rng.uniform(-0.1, 0.1), rng.uniform(0, H), rng.uniform(-0.1, 0.1)))
        return merge(*parts)
    if theme == "sewer":
        parts = [slab(-P, P, 0, H, -P, P, C.WALL_DARK)]
        y, k = 0.4, 0
        while y < H - 0.05:
            if k % 2:
                parts.append(slab(-P - 0.02, P + 0.02, y + 0.012, y + 0.108, -P - 0.02, P - 0.03, C.WALL))
            else:
                parts.append(slab(-P - 0.02, P - 0.03, y + 0.012, y + 0.108, -P - 0.02, P + 0.02, C.WALL))
            y += 0.12; k += 1
        parts.append(slab(-P - 0.06, P + 0.06, 0, 0.4, -P - 0.06, P + 0.06, C.PLINTH))
        return merge(*parts)
    # temple: papyrus column
    prof = [(0.0, 0), (0.24, 0), (0.24, 0.12), (0.16, 0.2), (0.18, 0.5), (0.15, H - 0.65), (0.17, H - 0.5), (0.26, H - 0.3),
            (0.26, H - 0.22), (0.0, H - 0.22)]
    parts = [lathe(prof, 10, C.TRIM), slab(-P, P, H - 0.22, H, -P, P, C.WALL)]
    for y, c in ((0.6, C.ACCENT), (0.75, C.CLOTH), (H - 0.7, C.ACCENT)):
        parts.append(cylinder(0.185, 0.185, 0.07, 10, c).move(0, y, 0))
    return merge(*parts)


# =================================================================== floors
def _planks(p, rng, along_x=True, cols=(FLOOR, FLOOR, FLOOR_DARK), w=0.2):
    for k, u in enumerate(np.arange(-1, 1, w)):
        segs = [(-1, 1)] if rng.random() < 0.6 else [(-1, rng.uniform(-0.3, 0.5)), (None, 1)]
        if segs[-1][0] is None:
            segs[-1] = (segs[0][1], 1)
        for a, b in segs:
            col = cols[int(rng.integers(len(cols)))]
            dy = rng.uniform(-0.004, 0.004)
            if along_x:
                p.append(slab(a + 0.004, b - 0.004, -0.03 + dy, 0.0 + dy, u + 0.008, u + w - 0.008, col))
            else:
                p.append(slab(u + 0.008, u + w - 0.008, -0.03 + dy, 0.0 + dy, a + 0.004, b - 0.004, col))


def _flags(p, rng, cols, size=(0.35, 0.6), gap=0.03, jitter=0.012):
    z = -1.0
    while z < 1.0 - 0.05:
        h = min(rng.uniform(*size), 1.0 - z)
        x = -1.0 + rng.uniform(0, 0.2) * 0
        while x < 1.0 - 0.05:
            w = min(rng.uniform(*size), 1.0 - x)
            dy = rng.uniform(-jitter, jitter)
            p.append(slab(x + gap / 2, x + w - gap / 2, -0.04 + dy, 0.0 + dy, z + gap / 2, z + h - gap / 2, cols[int(rng.integers(len(cols)))]))
            x += w
        z += h


def room_floor(theme, variant="a", seed=0):
    rng = np.random.default_rng(seed)
    p = [slab(-1, 1, -0.12, -0.03, -1, 1, C.TRIM_DARK)]                     # bed / grout
    if theme == "cozy":
        _planks(p, rng, cols=(FLOOR, FLOOR, FLOOR_DARK, C.WOOD_LIGHT) if variant != "b" else (FLOOR_DARK, FLOOR, FLOOR_DARK))
        if variant == "c":
            for _ in range(5):
                p.append(slab(-0.02, 0.02, 0.0, 0.004, -0.02, 0.02, C.METAL).move(rng.uniform(-0.9, 0.9), 0, rng.uniform(-0.9, 0.9)))
            p.append(icosphere(0.12, 0, C.REED).scale(2.5, 0.15, 1.2).move(0.3, 0.01, -0.4))
    elif theme == "hall":
        _flags(p, rng, (FLOOR, FLOOR, FLOOR_DARK, C.PLINTH))
        if variant == "b":
            for _ in range(10):
                p.append(box(0.01, 0.004, rng.uniform(0.15, 0.3), C.REED).rot("y", rng.uniform(0, 180)).move(rng.uniform(-0.8, 0.8), 0.0, rng.uniform(-0.8, 0.8)))
        if variant == "c":
            x, z = -0.5, 0.2
            for k in range(4):
                nx_, nz_ = x + rng.uniform(0.1, 0.2), z + rng.uniform(-0.12, 0.12)
                L = math.hypot(nx_ - x, nz_ - z)
                p.append(box(L, 0.004, 0.014, C.TRIM_DARK).rot("y", -math.degrees(math.atan2(nz_ - z, nx_ - x))).move((x + nx_) / 2, 0.0, (z + nz_) / 2))
                x, z = nx_, nz_
    elif theme == "riad":
        p.append(slab(-1, 1, -0.03, 0.0, -1, 1, FLOOR))
        cols = (C.ACCENT, FLOOR, C.ACCENT_DARK, FLOOR) if variant != "b" else (FLOOR_DARK, FLOOR, FLOOR_DARK, FLOOR)
        n = 8
        for i in range(n):
            for j in range(n):
                x0, z0 = -1 + 2 * i / n, -1 + 2 * j / n
                c = cols[(i + j) % 4] if variant != "c" else (C.ACCENT if (i in (0, 7) or j in (0, 7)) else (C.CLOTH if (i + j) % 2 else FLOOR))
                if c != FLOOR:
                    s_ = 2 / n
                    p.append(box(s_ * 0.66, 0.006, s_ * 0.66, c).rot("y", 45).move(x0 + s_ / 2, 0.0, z0 + s_ / 2))
    elif theme == "washitsu":
        if variant == "c":                                                     # wooden engawa floor
            _planks(p, rng, along_x=False, cols=(C.TRIM, C.TRIM, C.TRIM_DARK), w=0.25)
        else:
            mats = [(-1, 0, -1, 1), (0, 1, -1, 1)] if variant == "a" else [(-1, 1, -1, 0), (-1, 1, 0, 1)]
            for x0, x1, z0, z1 in mats:
                p.append(slab(x0 + 0.01, x1 - 0.01, -0.04, 0.0, z0 + 0.01, z1 - 0.01, FLOOR))
                long_x = (x1 - x0) > (z1 - z0)
                for k in range(12):                                            # weave lines
                    if long_x:
                        zz = z0 + (z1 - z0) * (k + 0.5) / 12
                        p.append(slab(x0 + 0.06, x1 - 0.06, 0.0, 0.002, zz - 0.004, zz + 0.004, FLOOR_DARK))
                    else:
                        xx = x0 + (x1 - x0) * (k + 0.5) / 12
                        p.append(slab(xx - 0.004, xx + 0.004, 0.0, 0.002, z0 + 0.06, z1 - 0.06, FLOOR_DARK))
                if long_x:
                    p += [slab(x0 + 0.01, x1 - 0.01, -0.035, 0.004, z0 + 0.01, z0 + 0.06, C.CLOTH), slab(x0 + 0.01, x1 - 0.01, -0.035, 0.004, z1 - 0.06, z1 - 0.01, C.CLOTH)]
                else:
                    p += [slab(x0 + 0.01, x0 + 0.06, -0.035, 0.004, z0 + 0.01, z1 - 0.01, C.CLOTH), slab(x1 - 0.06, x1 - 0.01, -0.035, 0.004, z0 + 0.01, z1 - 0.01, C.CLOTH)]
    elif theme == "loft":
        if variant == "b":                                                     # polished concrete
            for i in range(2):
                for j in range(2):
                    p.append(slab(-1 + i + 0.004, i - 0.004, -0.04, 0.0, -1 + j + 0.004, j - 0.004, C.WALL_DARK))
        else:                                                                  # herringbone parquet
            for j, z in enumerate(np.arange(-1, 1, 0.25)):
                for i, x in enumerate(np.arange(-1, 1, 0.125)):
                    c = (FLOOR, FLOOR_DARK, FLOOR)[(i + j) % 3] if variant == "a" else (FLOOR_DARK, FLOOR)[(i * 2 + j) % 3 == 0]
                    p.append(slab(x + 0.006, x + 0.119, -0.03, 0.0, z + 0.006, z + 0.244, c))
    elif theme == "crypt":
        _flags(p, rng, (FLOOR, FLOOR_DARK, C.WALL_DARK, FLOOR), size=(0.4, 0.7), jitter=0.02)
        for _ in range(4):
            p.append(icosphere(0.06, 0, C.ACCENT).scale(1.6, 0.3, 1).move(rng.uniform(-0.9, 0.9), 0.0, rng.uniform(-0.9, 0.9)))
        if variant == "b":                                                     # scattered bones
            for _ in range(5):
                bn = cylinder(0.018, 0.015, rng.uniform(0.2, 0.35), 4, C.CREAM).rot("z", 90).rot("y", rng.uniform(0, 180))
                p.append(bn.move(rng.uniform(-0.7, 0.7), 0.02, rng.uniform(-0.7, 0.7)))
            p.append(icosphere(0.09, 1, C.CREAM).scale(1, 0.9, 1.1).move(0.4, 0.07, 0.3))
        if variant == "c":
            p.append(lathe([(0.55, 0), (0.0, 0.006)], 9, C.WATER).scale(1, 1, 0.7).move(-0.2, 0.002, 0.1))
    elif theme == "cave":
        n = 8
        V, Fc, Cc = [], [], []
        def hgt(x, z):
            if abs(abs(x) - 1) < 1e-6 or abs(abs(z) - 1) < 1e-6:
                return 0.0
            return 0.05 * math.sin(x * 4.1 + z * 2.3 + seed) * math.cos(z * 3.7 - x)
        for i in range(n):
            for j in range(n):
                x0, x1, z0, z1 = -1 + 2 * i / n, -1 + 2 * (i + 1) / n, -1 + 2 * j / n, -1 + 2 * (j + 1) / n
                q = [(x0, hgt(x0, z0), z0), (x1, hgt(x1, z0), z0), (x1, hgt(x1, z1), z1), (x0, hgt(x0, z1), z1)]
                k = len(V); V += q
                c = FLOOR if (i * 7 + j * 3) % 5 else FLOOR_DARK
                Fc += [(k, k + 2, k + 1), (k, k + 3, k + 2)]; Cc += [c, c]
        p.append(Mesh(V, Fc, Cc))
        for _ in range(8):
            r = rng.uniform(0.04, 0.12)
            p.append(icosphere(r, 0, (C.WALL, C.TRIM, C.WALL_DARK)[int(rng.integers(3))]).jitter(rng, r * 0.2).scale(1, 0.6, 1).move(rng.uniform(-0.85, 0.85), 0.0, rng.uniform(-0.85, 0.85)))
        if variant == "b":
            for _ in range(3):
                x, z = rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7)
                p.append(cylinder(0.12, 0.0, rng.uniform(0.3, 0.7), 6, C.TRIM).move(x, -0.02, z))
        if variant == "c":
            p.append(lathe([(0.5, 0), (0.0, 0.006)], 9, C.WATER).scale(1, 1, 0.7).move(0.2, 0.06, -0.1))
    elif theme == "sewer":
        p.append(slab(-1, 1, -0.05, -0.012, -1, 1, FLOOR_DARK))
        for j, z in enumerate(np.arange(-1, 1, 0.125)):
            for x in np.arange(-1 - (0.13 if j % 2 else 0), 1, 0.26):
                a, b = max(-1, x), min(1, x + 0.26)
                if b - a > 0.04:
                    dy = rng.uniform(-0.006, 0.006)
                    p.append(slab(a + 0.01, b - 0.01, -0.04 + dy, 0.0 + dy, z + 0.01, z + 0.115, FLOOR if rng.random() < 0.8 else C.WALL_DARK))
        if variant == "b":
            p.append(slab(-0.3, 0.3, 0.0, 0.015, -0.3, 0.3, C.METAL))              # drain grate
            for x in np.arange(-0.25, 0.3, 0.08):
                p.append(slab(x - 0.012, x + 0.012, 0.015, 0.025, -0.28, 0.28, C.TRIM_DARK))
        if variant == "c":
            p.append(lathe([(0.45, 0), (0.0, 0.006)], 9, C.ACCENT_DARK).scale(1, 1, 0.6).move(0.3, 0.012, 0.2))
            for _ in range(3):
                p.append(slab(-0.08, 0.08, 0.0, 0.05, -0.05, 0.05, (C.PAPER, C.DOOR, C.CLOTH)[_]).rot("y", rng.uniform(0, 90)).move(rng.uniform(-0.6, 0.6), 0.012, rng.uniform(-0.6, 0.6)))
    else:                                                                      # temple
        _flags(p, rng, (FLOOR, FLOOR, FLOOR_DARK), size=(0.6, 0.7), gap=0.025, jitter=0.006)
        if variant != "b":
            for k in range(3):
                x, z = rng.uniform(-0.7, 0.5), rng.uniform(-0.7, 0.5)
                p.append(slab(x, x + 0.16, 0.0, 0.004, z, z + 0.16, C.ACCENT))
                p.append(slab(x + 0.04, x + 0.12, 0.0, 0.006, z + 0.04, z + 0.12, C.FLOWER_YELLOW))
        if variant == "b":
            for _ in range(5):
                r = rng.uniform(0.15, 0.35)
                p.append(icosphere(r, 1, C.SAND).scale(1, 0.25, 1).move(rng.uniform(-0.8, 0.8), 0.0, rng.uniform(-0.8, 0.8)))
        if variant == "c":
            p.append(slab(-0.3, 0.1, 0.0, 0.05, -0.2, 0.15, FLOOR_DARK).rot("y", 17))
    return merge(*[q for q in p if len(q.f)])


def room_floor_water(theme, seed=0):
    """Floor with a channel along Z (open at both cell ends); water surface in material 'water'."""
    rng = np.random.default_rng(seed)
    base = room_floor(theme, "a", seed)
    keep = base.v[base.f].mean(1)
    sel = np.abs(keep[:, 0]) > 0.45
    walk = Mesh(base.v, base.f[sel], base.c[sel])
    p = [walk]
    edge = C.TRIM if theme not in ("cave",) else C.WALL
    p += [slab(-0.45, -0.4, -0.55, 0.02, -1, 1, edge), slab(0.4, 0.45, -0.55, 0.02, -1, 1, edge),
          slab(-0.4, 0.4, -0.6, -0.5, -1, 1, C.TRIM_DARK),
          slab(-0.4, -0.38, -0.5, -0.05, -1, 1, C.ACCENT_DARK), slab(0.38, 0.4, -0.5, -0.05, -1, 1, C.ACCENT_DARK)]
    water = slab(-0.4, 0.4, -0.5, -0.22, -1, 1, C.WATER)
    for _ in range(3):
        p.append(icosphere(0.05, 0, C.ACCENT).scale(1.4, 0.3, 1).move(rng.uniform(-0.3, 0.3), -0.22, rng.uniform(-0.9, 0.9)))
    return merge(*p), water


def room_floor_hole(theme, seed=0):
    """Floor of the level above a stairs-up tile (same rotation): the opening over the steps
    with a railing on both sides and at the +Z end."""
    base = room_floor(theme, "a", seed)
    cen = base.v[base.f].mean(1)
    sel = np.abs(cen[:, 0]) > 0.66
    p = [Mesh(base.v, base.f[sel], base.c[sel])]
    edge = C.TRIM if theme not in ("cave",) else C.WALL
    for s_ in (-1, 1):
        p.append(slab(s_ * 0.66 - 0.03, s_ * 0.66 + 0.03, -0.25, 0.0, -1, 1, edge))
    p.append(slab(-0.66, 0.66, -0.25, 0.0, 0.92, 0.98, edge))
    rail = C.METAL if theme in ("loft", "sewer") else (C.TRIM_DARK if theme not in ("crypt", "cave", "temple", "hall") else C.TRIM)
    if theme in ("crypt", "cave", "temple", "hall"):                         # low stone parapet
        for s_ in (-1, 1):
            p.append(slab(s_ * 0.7 - 0.05, s_ * 0.7 + 0.05, 0.0, 0.5, -0.9, 0.95, rail))
        p.append(slab(-0.75, 0.75, 0.0, 0.5, 0.92, 1.0, rail))
    else:
        for s_ in (-1, 1):
            for z in np.arange(-0.85, 0.96, 0.3):
                p.append(slab(s_ * 0.7 - 0.02, s_ * 0.7 + 0.02, 0.0, 0.9, z - 0.02, z + 0.02, rail))
            p.append(slab(s_ * 0.7 - 0.035, s_ * 0.7 + 0.035, 0.88, 0.94, -0.9, 0.97, rail))
        for x in np.arange(-0.55, 0.6, 0.27):
            p.append(slab(x - 0.02, x + 0.02, 0.0, 0.9, 0.93, 0.97, rail))
        p.append(slab(-0.72, 0.72, 0.88, 0.94, 0.92, 0.99, rail))
    return merge(*p)


def room_floor_trap(theme, seed=0):
    rng = np.random.default_rng(seed)
    base = room_floor(theme, "a", seed)
    cen = base.v[base.f].mean(1)
    sel = (np.abs(cen[:, 0]) > 0.6) | (np.abs(cen[:, 2]) > 0.6)
    p = [Mesh(base.v, base.f[sel], base.c[sel])]
    p += [slab(-0.6, 0.6, -0.6, -0.5, -0.6, 0.6, C.TRIM_DARK)]
    for s in (-1, 1):
        p += [slab(-0.62, 0.62, -0.5, 0.0, s * 0.6 - 0.02, s * 0.6 + 0.02, C.TRIM), slab(s * 0.6 - 0.02, s * 0.6 + 0.02, -0.5, 0.0, -0.62, 0.62, C.TRIM)]
    for x in np.linspace(-0.45, 0.45, 5):
        for z in np.linspace(-0.45, 0.45, 5):
            p.append(lathe([(0.04, 0), (0.0, 0.32)], 4, C.METAL).move(x, -0.5, z))
    p.append(icosphere(0.08, 1, C.CREAM).move(0.2, -0.42, -0.1))
    return merge(*p)


# =========================================================== stairs, ceiling
def room_stairs(theme, up=True, seed=0):
    """Stairs inside one cell. up: rise 3 m from the +Z edge to the -Z edge (exit at y = 3).
    down: a stairwell sinking from +Z to -Z, 3 m deep."""
    rng = np.random.default_rng(seed)
    step = {"cave": C.WALL, "crypt": C.TRIM, "hall": C.TRIM, "temple": C.TRIM, "sewer": C.TRIM}.get(theme, C.TRIM)
    n = 10
    p = []
    if up:
        base = room_floor(theme, "a", seed)
        p.append(base)
        for k in range(n):
            z1 = 0.9 - k * 0.19; y = (k + 1) * 0.3
            p.append(slab(-0.6, 0.6, y - 0.3 if theme not in ("loft",) else y - 0.06, y, z1 - 0.22, z1, step))
            p.append(slab(-0.6, 0.6, y - 0.02, y, z1 - 0.24, z1 + 0.02, C.TRIM_DARK if theme in ("cozy", "washitsu", "loft") else step))
        if theme in ("cozy", "washitsu", "loft", "riad", "hall"):          # railing
            rail = C.METAL if theme == "loft" else C.TRIM_DARK
            for k in range(0, n, 2):
                z1 = 0.9 - k * 0.19; y = (k + 1) * 0.3
                p.append(slab(0.56, 0.6, y, y + 0.9, z1 - 0.13, z1 - 0.09, rail))
            p.append(beam(0.9, 1.2, -1.0, 3.8, 0.05, 0.05, 0, rail).rot("y", 90).move(0.58, 0, 0))
    else:
        p.append(slab(-1, 1, -3.0, -0.03, -1, -0.7, C.TRIM_DARK))
        p.append(slab(-1, 1, -0.04, 0.0, -1, -0.72, C.ROOF))
        for a, b in ((-1, -0.7), (0.7, 1)):
            p.append(slab(a, b, -3.0, -0.04, -1, 1, C.TRIM_DARK))
            p.append(slab(a, b, -0.04, 0.0, -1, 1, C.ROOF))
        for k in range(n):
            z1 = 1.0 - k * 0.19; y = -(k + 1) * 0.3
            p.append(slab(-0.7, 0.7, y - 0.3, y, z1 - 0.22, z1, step))
            p.append(slab(-0.7, 0.7, y - 0.02, y, z1 - 0.24, z1, C.TRIM_DARK))
        p.append(slab(-0.72, 0.72, -0.06, 0.02, -0.75, -0.69, step))
        p.append(slab(-0.7, 0.7, -3.0, -1.2, -0.72, -0.7, C.SOIL_DARK))          # darkness below
    return merge(*p)


def room_ceiling(theme, seed=0):
    rng = np.random.default_rng(seed)
    p = [slab(-1, 1, H, H + 0.2, -1, 1, C.WALL_DARK if theme not in ("cozy", "washitsu") else C.TRIM_DARK)]
    if theme == "cozy":
        for x in (-0.6, 0.0, 0.6):
            p.append(slab(x - 0.08, x + 0.08, H - 0.18, H, -1, 1, C.TRIM))
    elif theme in ("hall", "crypt"):
        for s in (-1, 1):
            p.append(beam(-1, H - 0.05, 1, H - 0.05, 0.12, 0.14, 0, C.TRIM).rot("y", 45 * s))
    elif theme == "riad":
        for i in range(4):
            for j in range(4):
                p.append(slab(-1 + i * 0.5 + 0.04, -0.5 + i * 0.5 - 0.04, H - 0.06, H, -1 + j * 0.5 + 0.04, -0.5 + j * 0.5 - 0.04,
                              C.ACCENT if (i + j) % 2 else C.TRIM))
    elif theme == "washitsu":
        for u in np.arange(-0.75, 1, 0.5):
            p.append(slab(u - 0.03, u + 0.03, H - 0.06, H, -1, 1, C.TRIM))
            p.append(slab(-1, 1, H - 0.06, H, u - 0.03, u + 0.03, C.TRIM))
    elif theme == "loft":
        p.append(slab(-0.12, 0.12, H - 0.01, H, -0.12, 0.12, C.LAMP))
    elif theme == "cave":
        for _ in range(14):
            r = rng.uniform(0.2, 0.35)
            p.append(icosphere(r, 1, (C.WALL, C.WALL_DARK)[int(rng.integers(2))]).jitter(rng, r * 0.25).scale(1, 0.5, 1)
                     .move(rng.uniform(-0.9, 0.9), H + 0.02, rng.uniform(-0.9, 0.9)))
        for _ in range(3):
            p.append(cylinder(0.06, 0.0, rng.uniform(0.2, 0.45), 5, C.TRIM).rot("x", 180).move(rng.uniform(-0.8, 0.8), H, rng.uniform(-0.8, 0.8)))
    elif theme == "sewer":
        for z in np.arange(-1, 1, 0.25):
            p.append(slab(-1, 1, H - 0.08, H - 0.01, z + 0.01, z + 0.24, C.WALL))
    else:
        for i in range(6):
            x, z = rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)
            p.append(box(0.08, 0.004, 0.08, C.FLOWER_YELLOW).rot("y", 45).move(x, H - 0.006, z))
        p.append(slab(-1, 1, H - 0.002, H, -1, 1, C.ACCENT))
    return merge(*[q for q in p if len(q.f)])
