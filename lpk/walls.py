"""Wall pieces in four building traditions. Same frame for all (lpk/building.py rules):
wall along X between pillars (x in [-0.85, 0.85]), centered on the cell edge, outside = -Z,
3 m storey. Every family builds the same set of openings so pieces are interchangeable.

    timber   (Fachwerk)  plaster fields between oak beams, braces, rubble-stone plinth
    masonry  (Stein)     coursed ashlar with mortar joints, arches, cornice, quoins
    log      (Blockhaus) stacked round logs, crossed corner notches, board frames
    plaster  (Putz)      thick smooth walls, painted base, vigas, deep reveals, pots
"""
from __future__ import annotations
import math
import numpy as np
import triangle as tr

from .geo import Mesh, merge, box, cylinder, icosphere, lathe
from .palette import C

STOREY = 3.0
WALL_T = 0.2
PILLAR = 0.3
WALL_L = 2.0 - PILLAR
X0, X1 = -WALL_L / 2, WALL_L / 2
OUT = -WALL_T / 2
PLINTH_H = 0.5
BEAM_H = 0.2
TOP_PILLAR = 2.85
FAMILIES = ("timber", "masonry", "log", "plaster")
WORLD_FAMILIES = ("oriental", "asian", "classical", "brick", "modern", "bamboo")   # lpk/walls_world.py
ALL_FAMILIES = FAMILIES + WORLD_FAMILIES

# openings per kind: (x0, x1, y0, y1, arched)
OPENINGS = {
    "plain": [],
    "window": [(-0.4, 0.4, 1.05, 2.15, False)],
    "window2": [(-0.64, -0.2, 1.2, 2.05, False), (0.2, 0.64, 1.2, 2.05, False)],
    "door": [(-0.5, 0.5, 0.0, 2.25, False)],
    "door_double": [(-0.72, 0.72, 0.0, 2.4, False)],
    "shop": [(-0.72, 0.72, 0.6, 2.2, False)],
    "balcony": [(-0.45, 0.45, BEAM_H, 2.3, False)],
}
GROUND_KINDS = ("plain", "window", "window2", "door", "door_double", "shop")
UPPER_KINDS = ("plain", "window", "window2", "balcony")


# ------------------------------------------------------------------- helpers
def slab(x0, x1, y0, y1, z0, z1, color):
    if x1 - x0 < 1e-6 or y1 - y0 < 1e-6 or z1 - z0 < 1e-6:
        return Mesh()
    return box(x1 - x0, y1 - y0, z1 - z0, color).move((x0 + x1) / 2, y0, (z0 + z1) / 2)


def prism(poly, z0, z1, color):
    """Extrude any simple polygon [(x, y), ...] (CCW or CW) in the XY plane from z0 to z1."""
    pts = [tuple(p) for p in poly]
    n = len(pts)
    t = tr.triangulate({"vertices": np.array(pts), "segments": np.array([(i, (i + 1) % n) for i in range(n)])}, "p")
    T = t["triangles"]; V2 = t["vertices"]
    m = len(V2)
    V = [(x, y, z1) for x, y in V2] + [(x, y, z0) for x, y in V2]
    F = []
    for a, b, c in T:
        (ax, ay), (bx, by), (cx, cy) = V2[a], V2[b], V2[c]
        if (bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0:
            b, c = c, b
        F.append((a, b, c)); F.append((m + a, m + c, m + b))
    area = sum((pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]) for i in range(n))
    idx = {tuple(np.round(p, 9)): k for k, p in enumerate(V2)}
    ring = [idx[tuple(np.round(p, 9))] for p in pts]
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        q = (a, b, m + b, m + a) if area > 0 else (b, a, m + a, m + b)
        F.append((q[0], q[2], q[1])); F.append((q[0], q[3], q[2]))
    mesh = Mesh(V, F, np.full(len(F), color))
    if mesh.volume() < 0:
        mesh.f = mesh.f[:, ::-1]
    return mesh


ARCH_RISE = {True: 0.5, "round": 0.5, "pointed": math.sqrt(3) / 2, "seg": 0.2}


def arch_poly(x0, x1, y_spring, seg=8, shape=True):
    """Top of an arched opening, points from left spring point to right (apex in the middle).
    shape: True/"round" semicircle, "pointed" equilateral (two arcs), "seg" segmental."""
    w = x1 - x0; cx = (x0 + x1) / 2
    seg += seg % 2
    if shape == "pointed":
        h = seg // 2
        left = [(x1 + w * math.cos(math.pi - math.pi / 3 * i / h), y_spring + w * math.sin(math.pi - math.pi / 3 * i / h)) for i in range(h + 1)]
        right = [(x0 + w * math.cos(math.pi / 3 * (1 - i / h)), y_spring + w * math.sin(math.pi / 3 * (1 - i / h))) for i in range(1, h + 1)]
        return left + right
    if shape == "seg":
        r = ARCH_RISE["seg"] * w
        R = (w * w / 4 + r * r) / (2 * r)
        a0 = math.asin((w / 2) / R)
        cy = y_spring + r - R
        return [(cx - R * math.sin(a0 * (1 - 2 * i / seg)), cy + R * math.cos(a0 * (1 - 2 * i / seg))) for i in range(seg + 1)]
    r = w / 2
    return [(cx - r * math.cos(math.pi * i / seg), y_spring + r * math.sin(math.pi * i / seg)) for i in range(seg + 1)]


def opening_top(o):
    x0, x1, y0, y1, arched = o
    return y1 + (ARCH_RISE[arched] * (x1 - x0) if arched else 0)


def panel(openings, y0, y1, color, z0=-WALL_T / 2, z1=WALL_T / 2, x0=X0, x1=X1):
    """Wall body from y0..y1 with rectangular/arched holes (grid split + arch spandrels)."""
    xs = sorted({x0, x1} | {v for o in openings for v in (o[0], o[1]) if x0 < v < x1})
    ys = sorted({y0, y1} | {v for o in openings for v in (max(o[2], y0), min(opening_top(o), y1)) if y0 < v < y1})
    parts = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            cx, cy = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
            if any(o[0] < cx < o[1] and o[2] < cy < opening_top(o) for o in openings):
                continue
            parts.append(slab(xs[i], xs[i + 1], ys[j], ys[j + 1], z0, z1, color))
    for o in openings:
        if o[4]:
            ox0, ox1, _, oy1, _ = o
            arc = arch_poly(ox0, ox1, oy1, shape=o[4])
            top = opening_top(o)
            mid = len(arc) // 2
            left = [(ox0, oy1)] + [(ox0, top)] + [arc[k] for k in range(mid, 0, -1)]
            right = [(ox1, oy1)] + [arc[k] for k in range(len(arc) - 2, mid - 1, -1)] + [(ox1, top)]
            parts.append(prism(left, z0, z1, color))
            parts.append(prism(right[::-1], z0, z1, color))
    return parts


def free_spans(openings, x0=X0, x1=X1, margin=0.0):
    """X intervals of the wall not covered by an opening (for beams, studs, logs)."""
    cuts = sorted((o[0] - margin, o[1] + margin) for o in openings)
    spans, cur = [], x0
    for a, b in cuts:
        if a > cur:
            spans.append((cur, a))
        cur = max(cur, b)
    if cur < x1:
        spans.append((cur, x1))
    return [(a, b) for a, b in spans if b - a > 1e-3]


def beam(ax, ay, bx, by, w, d, z, color):
    """Rectangular beam between two points in the XY plane at depth z (centered)."""
    L = math.hypot(bx - ax, by - ay)
    ang = math.degrees(math.atan2(by - ay, bx - ax))
    return box(L, w, d, color).move(y=-w / 2).rot("z", ang).move((ax + bx) / 2, (ay + by) / 2, z)


def stone_row(x0, x1, y0, y1, z_face, rng, colors, depth=(0.03, 0.07), lmin=0.25, lmax=0.45, gap=0.025):
    """A course of irregular stones on a face (protruding from z_face towards -Z)."""
    parts, x = [], x0 + rng.uniform(0, 0.1)
    if x - x0 > 0.06:
        parts.append(slab(x0, x - gap, y0 + gap / 2, y1 - gap / 2, z_face - rng.uniform(*depth), z_face + 0.01,
                          colors[int(rng.integers(len(colors)))]))
    while x < x1 - 0.05:
        L = rng.uniform(lmin, lmax)
        xe = min(x1, x + L)
        parts.append(slab(x, xe - gap, y0 + gap / 2, y1 - gap / 2, z_face - rng.uniform(*depth), z_face + 0.01,
                          colors[int(rng.integers(len(colors)))]))
        x = xe
    return parts


# ------------------------------------------------------------- weathering
def _free_spot(openings, w, h, y0, y1, rng, tries=8, margin=0.08):
    for _ in range(tries):
        x = rng.uniform(X0 + 0.05, X1 - w - 0.05); y = rng.uniform(y0 + 0.05, max(y0 + 0.06, y1 - h - 0.05))
        if not any(o[0] - margin < x + w and x < o[1] + margin and o[2] - margin < y + h and y < opening_top(o) + margin
                   for o in openings):
            return x, y
    return None


def flaked_plaster(openings, y0, y1, zf, rng, brick=C.ROOF_DARK, back=C.WALL_DARK):
    """Patch where the render has fallen off and the brickwork shows (irregular outline)."""
    w, h = rng.uniform(0.3, 0.48), rng.uniform(0.24, 0.38)
    spot = _free_spot(openings, w, h, y0, y1, rng)
    if not spot:
        return []
    x, y = spot
    parts = [slab(x, x + w, y, y + h, zf - 0.004, zf, back)]
    for _ in range(3):                                           # ragged edge
        ex = rng.uniform(x - 0.04, x + w - 0.08); ey = rng.uniform(y - 0.04, y + h - 0.06)
        parts.append(slab(ex, ex + rng.uniform(0.08, 0.14), ey, ey + rng.uniform(0.05, 0.1), zf - 0.004, zf, back))
    bh, row = 0.075, 0
    yy = y + 0.02
    while yy + bh < y + h - 0.01:
        xx = x + 0.02 - (0.07 if row % 2 else 0)
        while xx < x + w - 0.04:
            a, b = max(xx, x + 0.02), min(xx + 0.13, x + w - 0.02)
            if b - a > 0.04 and rng.random() < 0.85:
                parts.append(slab(a + 0.006, b - 0.006, yy + 0.006, yy + bh - 0.006, zf - 0.014, zf - 0.003, brick))
            xx += 0.14
        yy += bh; row += 1
    return parts


def cracks(openings, y0, y1, zf, rng, color=C.WALL_DARK, n=1):
    parts = []
    for _ in range(n):
        spot = _free_spot(openings, 0.25, 0.45, y0, y1, rng)
        if not spot:
            continue
        x, y = spot
        pts = [(x, y + 0.45)]
        for k in range(4):
            px, py = pts[-1]
            pts.append((px + rng.uniform(-0.06, 0.09), py - rng.uniform(0.08, 0.14)))
        for (ax, ay), (bx, by) in zip(pts[:-1], pts[1:]):
            parts.append(beam(ax, ay, bx, by, 0.014, 0.006, zf - 0.003, color))
        bx, by = pts[2]
        parts.append(beam(bx, by, bx + rng.choice([-1, 1]) * 0.08, by - 0.06, 0.01, 0.006, zf - 0.003, color))
    return parts


def stains(openings, zf, color=C.WALL_DARK):
    """Rain streaks below window sills."""
    parts = []
    for o in openings:
        if o[2] > 0.3:
            for xx in (o[0] + 0.05, (o[0] + o[1]) / 2 - 0.02, o[1] - 0.09):
                parts.append(slab(xx, xx + 0.04, o[2] - 0.38, o[2] - 0.08, zf - 0.003, zf, color))
    return parts


def moss(x0, x1, y, zf, rng, n=4, colors=(C.CLIFF_MOSS, C.LEAF_DARK, C.CLIFF_MOSS)):
    """Little moss and grass tufts along a plinth's top edge and its foot."""
    parts = []
    if x1 - x0 < 0.16:
        return parts
    for _ in range(n):
        x = rng.uniform(x0 + 0.05, x1 - 0.05)
        r = rng.uniform(0.04, 0.08)
        parts.append(icosphere(r, 0, colors[int(rng.integers(len(colors)))]).scale(1.4, 0.5, 0.8).move(x, y, zf - 0.01))
    for _ in range(n):
        x = rng.uniform(x0 + 0.05, x1 - 0.05)
        for q in range(3):
            parts.append(box(0.012, rng.uniform(0.08, 0.15), 0.012, C.GRASS).rot("z", rng.uniform(-25, 25))
                         .move(x + q * 0.025, 0, zf - 0.05 - rng.uniform(0, 0.08)))
    return parts


# ------------------------------------------------------------ shared extras
def glass_window(o, z=0.0, mullions=True, recess=0.0):
    x0, x1, y0, y1, arched = o
    parts = []
    if arched:
        poly = [(x0, y0), (x1, y0)] + arch_poly(x0, x1, y1, shape=arched)[::-1]
        parts.append(prism(poly[::-1], z - 0.015 + recess, z + 0.015 + recess, C.GLASS))
    else:
        parts.append(slab(x0, x1, y0, y1, z - 0.015 + recess, z + 0.015 + recess, C.GLASS))
    if mullions:
        cx = (x0 + x1) / 2
        parts.append(slab(cx - 0.022, cx + 0.022, y0, y1, z - 0.04 + recess, z + recess, C.TRIM))
        cy = y0 + (y1 - y0) * 0.55
        parts.append(slab(x0, x1, cy - 0.022, cy + 0.022, z - 0.04 + recess, z + recess, C.TRIM))
    return parts


def shutters(o, z, color=C.TRIM_DARK):
    x0, x1, y0, y1, _ = o
    w = min(0.3, (x1 - x0) / 2 + 0.05)
    parts = []
    for a, b in ((x0 - 0.06 - w, x0 - 0.06), (x1 + 0.06, x1 + 0.06 + w)):
        if a < X0 - 0.02 or b > X1 + 0.02:
            continue
        parts.append(slab(a, b, y0, y1, z - 0.04, z, color))
        for yy in np.linspace(y0 + 0.12, y1 - 0.12, 5):
            parts.append(slab(a + 0.03, b - 0.03, yy - 0.012, yy + 0.012, z - 0.055, z - 0.04, C.TRIM))
        # little heart cut-out board (cute) at the top
        hx = (a + b) / 2
        parts.append(slab(hx - 0.03, hx + 0.03, y1 - 0.2, y1 - 0.14, z - 0.06, z - 0.04, C.WALL))
    return parts


def plank_door(o, z, double=False):
    x0, x1, y0, y1, arched = o
    parts = []
    leaves = [(x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)] if double else [(x0, x1)]
    for a, b in leaves:
        parts.append(slab(a + 0.005, b - 0.005, y0 + 0.02, y1, z - 0.03, z + 0.03, C.DOOR))
        n = max(2, int(round((b - a) / 0.17)))
        for k in range(1, n):
            xx = a + (b - a) * k / n
            parts.append(slab(xx - 0.01, xx + 0.01, y0 + 0.05, y1 - 0.03, z - 0.04, z - 0.03, C.TRIM_DARK))
        for yy in (y0 + 0.35, y1 - 0.4):                       # iron hinges
            parts.append(slab(a + 0.02, a + (b - a) * 0.6, yy, yy + 0.05, z - 0.05, z - 0.03, C.METAL))
        hx = b - 0.1 if (b - a) > 0.4 else (a + b) / 2
        parts.append(slab(hx - 0.03, hx + 0.03, y0 + 1.0, y0 + 1.08, z - 0.08, z - 0.03, C.METAL))
    if arched:
        poly = [(x0, y1), (x1, y1)] + arch_poly(x0, x1, y1, shape=arched)[::-1]
        parts.append(prism(poly[::-1], z - 0.03, z + 0.03, C.DOOR))
    return parts


def awning(x0, x1, y, depth, z, stripe_a=C.RED, stripe_b=C.CREAM):
    """Striped cloth awning sloping down and out from the wall face."""
    parts, n = [], 7
    drop = depth * 0.55
    for k in range(n):
        a = x0 + (x1 - x0) * k / n; b = x0 + (x1 - x0) * (k + 1) / n
        cloth = beam(0, y, depth, y - drop, 0.03, b - a, 0, stripe_a if k % 2 else stripe_b)
        parts.append(cloth.rot("y", 90).move((a + b) / 2, 0, z))
        # scalloped valance
        parts.append(slab(a, b, y - drop - 0.14, y - drop, z - depth - 0.02, z - depth + 0.01, stripe_a if k % 2 else stripe_b))
    for xx in (x0 + 0.04, x1 - 0.04):                           # iron brackets
        parts.append(beam(0, y - 0.45, depth * 0.85, y - drop + 0.02, 0.03, 0.03, 0, C.METAL).rot("y", 90).move(xx, 0, z))
    return parts


def flower_pots(x0, x1, y, z, rng, n=3):
    parts = []
    for k in range(n):
        x = x0 + (x1 - x0) * (k + 0.5) / n + rng.uniform(-0.03, 0.03)
        pot = lathe([(0.045, 0), (0.06, 0.1), (0.065, 0.12)], 7, C.ROOF_DARK)
        parts.append(pot.move(x, y, z))
        parts.append(icosphere(0.07, 1, C.LEAF).scale(1, 0.8, 1).move(x, y + 0.15, z))
        col = [C.RED, C.FLOWER_YELLOW, C.FLOWER_PURPLE, C.FLOWER_WHITE][int(rng.integers(4))]
        for q in range(3):
            a = rng.uniform(0, 2 * math.pi)
            parts.append(icosphere(0.025, 0, col).move(x + math.cos(a) * 0.05, y + 0.2, z + math.sin(a) * 0.05))
    return parts


def balcony(o, ground_y, z, style_rail, rng):
    """Platform, brackets, railing and flowers in front of a balcony door."""
    x0, x1 = o[0] - 0.25, o[1] + 0.25
    d = 0.75
    parts = [slab(x0, x1, ground_y - 0.08, ground_y + 0.02, z - d, z, C.WOOD)]
    for xx in (x0 + 0.08, x1 - 0.08):
        parts.append(beam(0, ground_y - 0.6, d - 0.05, ground_y - 0.08, 0.07, 0.07, 0, C.TRIM).rot("y", 90).move(xx, 0, z))
    top = ground_y + 0.95
    if style_rail == "iron":
        parts.append(slab(x0, x1, top - 0.03, top, z - d, z - d + 0.03, C.METAL))
        for xx in np.linspace(x0 + 0.02, x1 - 0.02, 12):
            parts.append(slab(xx - 0.01, xx + 0.01, ground_y, top, z - d, z - d + 0.02, C.METAL))
        for side in (x0, x1):
            parts.append(slab(side - 0.015, side + 0.015, ground_y, top, z - d, z, C.METAL))
    else:
        parts.append(slab(x0, x1, top - 0.06, top, z - d, z - d + 0.06, C.TRIM))
        for xx in np.linspace(x0 + 0.03, x1 - 0.03, 9):
            parts.append(slab(xx - 0.025, xx + 0.025, ground_y, top - 0.06, z - d + 0.005, z - d + 0.055, C.TRIM_DARK))
        for side in (x0 + 0.03, x1 - 0.03):
            parts.append(slab(side - 0.03, side + 0.03, ground_y, top, z - d, z - 0.02, C.TRIM))
    parts += flower_pots(x0 + 0.1, x1 - 0.1, top, z - d + 0.03, rng, n=4)
    return parts


# ================================================================== families
def _base_and_top(family, ground, openings, rng):
    """Plinth / floor band at the bottom and the top band of the wall."""
    parts = []
    face = OUT
    door_like = [o for o in openings if o[2] <= 0.01]
    spans = free_spans(door_like)
    if ground:
        if family in ("timber", "log"):
            for a, b in spans:
                parts.append(slab(a, b, 0, PLINTH_H, OUT + 0.01, WALL_T / 2, C.PLINTH))
                parts += stone_row(a, b, 0, 0.25, face, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.03, 0.06))
                parts += stone_row(a, b, 0.25, PLINTH_H, face, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.03, 0.06))
        elif family == "masonry":
            for a, b in spans:
                parts.append(slab(a, b, 0, PLINTH_H, OUT - 0.05, WALL_T / 2, C.PLINTH))
                parts.append(slab(a, b, PLINTH_H - 0.06, PLINTH_H, OUT - 0.08, WALL_T / 2, C.TRIM))   # plinth course
        else:   # plaster: painted base band
            for a, b in spans:
                parts.append(slab(a, b, 0, 0.45, OUT - 0.025, WALL_T / 2, C.WALL_DARK))
    else:
        if family == "timber":
            parts.append(slab(X0, X1, 0, BEAM_H, OUT - 0.03, WALL_T / 2, C.TRIM))
            for x in (-0.62, -0.2, 0.2, 0.62):                    # beam heads (Balkenkoepfe)
                parts.append(slab(x - 0.07, x + 0.07, 0.02, 0.16, OUT - 0.1, OUT, C.TRIM))
        elif family == "masonry":
            parts.append(slab(X0, X1, 0, BEAM_H, OUT - 0.04, WALL_T / 2, C.TRIM))         # string course
        elif family == "log":
            parts.append(slab(X0, X1, 0, BEAM_H, OUT, WALL_T / 2, C.WALL_DARK))
        else:
            parts.append(slab(X0, X1, 0, BEAM_H, OUT - 0.015, WALL_T / 2, C.WALL_DARK))
    # top
    H = STOREY
    if family == "timber":
        parts.append(slab(X0, X1, H - BEAM_H, H, OUT - 0.03, WALL_T / 2, C.TRIM))
    elif family == "masonry":
        parts.append(slab(X0, X1, H - BEAM_H, H, OUT - 0.06, WALL_T / 2, C.TRIM))         # cornice
        parts.append(slab(X0, X1, H - BEAM_H - 0.08, H - BEAM_H, OUT - 0.03, WALL_T / 2, C.WALL_DARK))
    elif family == "log":
        parts.append(slab(X0, X1, H - BEAM_H, H, OUT, WALL_T / 2, C.TRIM))
    else:
        parts.append(slab(X0, X1, H - BEAM_H, H, OUT - 0.01, WALL_T / 2, C.WALL))
        for x in (-0.6, -0.2, 0.2, 0.6):                          # vigas
            parts.append(cylinder(0.07, 0.07, 0.28, 7, C.TRIM).rot("x", -90).move(x, H - 0.42, OUT + 0.02))
    return parts


def _body(family, openings, y0, y1, rng):
    """Wall body between bottom band and top band."""
    parts = []
    face = OUT
    if family == "timber":
        parts += panel(openings, y0, y1, C.WALL)
        if rng.random() < 0.55:
            parts += flaked_plaster(openings, y0, y1, face, rng, brick=C.ROOF_DARK)
        # a few plaster patches where it flaked off
        for _ in range(int(rng.integers(1, 3))):
            px = rng.uniform(X0 + 0.15, X1 - 0.35); py = rng.uniform(y0 + 0.3, y1 - 0.4)
            if not any(o[0] - 0.1 < px + 0.2 and px < o[1] + 0.1 and o[2] - 0.1 < py + 0.15 and py < opening_top(o) + 0.1
                       for o in openings):
                parts.append(slab(px, px + rng.uniform(0.12, 0.22), py, py + rng.uniform(0.08, 0.14),
                                  face - 0.006, face, C.WALL_DARK))
        # studs around openings, rails and braces in free spans
        z = face - 0.02
        for o in openings:
            for xx in (o[0] - 0.05, o[1] + 0.05):
                if X0 + 0.04 < xx < X1 - 0.04:
                    parts.append(slab(xx - 0.05, xx + 0.05, y0, y1, z - 0.02, z + 0.02, C.TRIM))
            if o[2] > y0 + 0.1:
                parts.append(slab(o[0] - 0.1, o[1] + 0.1, o[2] - 0.12, o[2] - 0.02, z - 0.02, z + 0.02, C.TRIM))
            parts.append(slab(o[0] - 0.12, o[1] + 0.12, opening_top(o), opening_top(o) + 0.12, z - 0.03, z + 0.02, C.TRIM))
        for a, b in free_spans(openings, margin=0.1):
            if b - a < 0.25:
                continue
            mid_y = y0 + (y1 - y0) * 0.5
            parts.append(slab(a, b, mid_y - 0.05, mid_y + 0.05, z - 0.02, z + 0.02, C.TRIM))
            if b - a > 0.45:
                cx = (a + b) / 2
                parts.append(slab(cx - 0.045, cx + 0.045, y0, y1, z - 0.02, z + 0.02, C.TRIM))
                if rng.random() < 0.5:   # "Mann" figure: K braces
                    parts += [beam(a + 0.05, y0, cx, mid_y, 0.08, 0.04, z, C.TRIM), beam(b - 0.05, y0, cx, mid_y, 0.08, 0.04, z, C.TRIM),
                              beam(cx, mid_y, a + 0.05, y1, 0.08, 0.04, z, C.TRIM), beam(cx, mid_y, b - 0.05, y1, 0.08, 0.04, z, C.TRIM)]
                else:                     # St. Andrew's crosses
                    for lo, hi in ((y0, mid_y), (mid_y, y1)):
                        parts += [beam(a + 0.04, lo, cx - 0.04, hi, 0.07, 0.04, z, C.TRIM),
                                  beam(a + 0.04, hi, cx - 0.04, lo, 0.07, 0.04, z, C.TRIM),
                                  beam(cx + 0.04, lo, b - 0.04, hi, 0.07, 0.04, z, C.TRIM),
                                  beam(cx + 0.04, hi, b - 0.04, lo, 0.07, 0.04, z, C.TRIM)]
            else:
                parts.append(beam(a + 0.04, y0, b - 0.04, mid_y, 0.08, 0.04, z, C.TRIM))
    elif family == "masonry":
        parts += panel(openings, y0, y1, C.WALL_DARK)                      # mortar
        y, row = y0, 0
        while y < y1 - 0.05:
            h = min(0.3, y1 - y)
            for a, b in free_spans([o for o in openings if o[2] - 0.08 < y + h and opening_top(o) + 0.08 > y], margin=0.06):
                parts += stone_row(a, b, y, y + h, face, rng, [C.WALL, C.WALL, C.PLINTH], (0.015, 0.035), 0.3, 0.55, 0.03)
            y += h; row += 1
        for o in openings:                                                # dressed frames, arches
            x0, x1, oy0, oy1, arched = o
            if arched:
                arc = arch_poly(x0 - 0.06, x1 + 0.06, oy1, 7)
                for k in range(len(arc) - 1):
                    (ax, ay), (bx, by) = arc[k], arc[k + 1]
                    parts.append(beam(ax, ay, bx, by, 0.16, 0.08, face - 0.03, C.TRIM).move(0, 0.08, 0))
            else:
                parts.append(slab(x0 - 0.1, x1 + 0.1, oy1, oy1 + 0.22, face - 0.05, face + 0.02, C.TRIM))   # lintel
            for xx in (x0 - 0.1, x1):
                yy = oy0
                k = 0
                while yy < oy1 - 0.05:
                    w = 0.1 if k % 2 else 0.16
                    a, b = (xx + 0.1 - w, xx + 0.1) if xx < x0 else (xx, xx + w)
                    parts.append(slab(a, b, yy + 0.015, min(oy1, yy + 0.28) - 0.015, face - 0.045, face + 0.01, C.TRIM))
                    yy += 0.28; k += 1
    elif family == "log":
        parts += panel(openings, y0, y1, C.WALL_DARK, z0=-WALL_T / 2 + 0.03)   # chinking
        r = 0.11
        y = y0 + r
        row = 0
        while y + r <= y1 + 0.02:
            blocking = [o for o in openings if o[2] - 0.02 < y + r and opening_top(o) + 0.02 > y - r]
            for a, b in free_spans(blocking):
                if b - a < 0.08:
                    continue
                lg = cylinder(r, r * rng.uniform(0.92, 1.0), b - a, 7, C.WALL if row % 2 else C.WALL_DARK,
                              phase=rng.uniform(0, 1)).rot("z", -90).move(a, y, 0)
                parts.append(lg.paint(lambda n, c: C.WOOD_LIGHT if abs(n[0]) > 0.9 else None))
            y += 2 * r * 0.98; row += 1
        for o in openings:                                                # board frames
            x0, x1, oy0, oy1, _ = o
            top = opening_top(o)
            parts += [slab(x0 - 0.1, x0, oy0, top, OUT - 0.08, WALL_T / 2, C.TRIM),
                      slab(x1, x1 + 0.1, oy0, top, OUT - 0.08, WALL_T / 2, C.TRIM),
                      slab(x0 - 0.12, x1 + 0.12, top, top + 0.1, OUT - 0.09, WALL_T / 2, C.TRIM)]
            if oy0 > 0.3:
                parts.append(slab(x0 - 0.12, x1 + 0.12, oy0 - 0.08, oy0, OUT - 0.12, WALL_T / 2, C.TRIM))
    else:   # plaster
        parts += panel(openings, y0, y1, C.WALL, z0=OUT - 0.02)
        if rng.random() < 0.6:
            parts += flaked_plaster(openings, y0, y1, OUT - 0.02, rng, brick=C.ROOF_DARK)
        parts += cracks(openings, y0, y1, OUT - 0.02, rng, n=int(rng.integers(0, 2)))
        parts += stains(openings, OUT - 0.02)
        for _ in range(int(rng.integers(1, 3))):                          # soft colour washes
            px = rng.uniform(X0 + 0.1, X1 - 0.4); py = rng.uniform(y0 + 0.2, y1 - 0.5)
            if not any(o[0] - 0.1 < px + 0.3 and px < o[1] + 0.1 and o[2] - 0.1 < py + 0.3 and py < opening_top(o) + 0.1
                       for o in openings):
                parts.append(slab(px, px + rng.uniform(0.2, 0.32), py, py + rng.uniform(0.15, 0.3),
                                  OUT - 0.026, OUT - 0.02, C.WALL_DARK))
        for o in openings:                                                # deep reveals with painted frame
            x0, x1, oy0, oy1, arched = o
            top = opening_top(o)
            if not arched:
                parts += [slab(x0 - 0.07, x0, oy0, top + 0.07, OUT - 0.03, OUT - 0.015, C.TRIM),
                          slab(x1, x1 + 0.07, oy0, top + 0.07, OUT - 0.03, OUT - 0.015, C.TRIM),
                          slab(x0 - 0.07, x1 + 0.07, top, top + 0.07, OUT - 0.03, OUT - 0.015, C.TRIM)]
            else:
                arc = arch_poly(x0 - 0.035, x1 + 0.035, oy1, 8)
                for k in range(len(arc) - 1):
                    (ax, ay), (bx, by) = arc[k], arc[k + 1]
                    parts.append(beam(ax, ay, bx, by, 0.07, 0.015, OUT - 0.022, C.TRIM).move(0, 0.035, 0))
                parts += [slab(x0 - 0.07, x0, oy0, oy1, OUT - 0.03, OUT - 0.015, C.TRIM),
                          slab(x1, x1 + 0.07, oy0, oy1, OUT - 0.03, OUT - 0.015, C.TRIM)]
    return parts


def _fill_openings(family, kind, openings, ground, rng):
    parts = []
    face = OUT - (0.02 if family != "plaster" else 0.04)
    glass_z = 0.03 if family == "plaster" else 0.0
    for o in openings:
        x0, x1, oy0, oy1, arched = o
        if kind in ("window", "window2"):
            parts += glass_window(o, z=glass_z)
            sill_y = oy0
            parts.append(slab(x0 - 0.1, x1 + 0.1, sill_y - 0.07, sill_y, face - 0.14, face + 0.03,
                              C.TRIM if family != "masonry" else C.PLINTH))
            if family == "timber" and kind == "window":
                parts += shutters(o, face - 0.01)
            elif family == "log":
                parts += shutters(o, OUT - 0.09)
            elif family == "plaster":
                parts += shutters(o, OUT - 0.03, color=C.TRIM)
                parts += flower_pots(x0 + 0.05, x1 - 0.05, sill_y, face - 0.08, rng, n=2 if kind == "window" else 1)
            elif family == "masonry" and kind == "window":
                # iron grille on ground floor, lead lines up stairs
                if ground:
                    for xx in np.linspace(x0 + 0.13, x1 - 0.13, 4):
                        parts.append(slab(xx - 0.012, xx + 0.012, oy0, oy1, face - 0.03, face - 0.006, C.METAL))
        elif kind in ("door", "door_double"):
            parts += plank_door(o, glass_z * 0.5, double=(kind == "door_double"))
            if family == "timber":
                parts += [slab(x0 - 0.1, x0, 0, oy1 + 0.12, face - 0.04, face + 0.02, C.TRIM),
                          slab(x1, x1 + 0.1, 0, oy1 + 0.12, face - 0.04, face + 0.02, C.TRIM),
                          slab(x0 - 0.18, x1 + 0.18, oy1, oy1 + 0.16, face - 0.07, face + 0.02, C.TRIM)]
                # carved lintel ornament
                parts.append(slab((x0 + x1) / 2 - 0.12, (x0 + x1) / 2 + 0.12, oy1 + 0.03, oy1 + 0.13, face - 0.09, face - 0.07, C.TRIM_DARK))
            if kind == "door_double":
                parts += glass_window((x0 + 0.05, x1 - 0.05, oy1 - 0.42, oy1 - 0.08, False), z=glass_z - 0.04, mullions=True)
            if ground:
                parts.append(slab(x0 - 0.15, x1 + 0.15, -0.12, 0.1, OUT - 0.42, OUT, C.PLINTH))     # step
                parts.append(slab(x0 - 0.05, x1 + 0.05, -0.12, 0.04, OUT - 0.62, OUT - 0.42, C.STONE))
        elif kind == "shop":
            parts += glass_window(o, z=glass_z, mullions=False)
            for xx in np.linspace(x0, x1, 5)[1:-1]:
                parts.append(slab(xx - 0.025, xx + 0.025, oy0, oy1, glass_z - 0.04, glass_z, C.TRIM))
            parts.append(slab(x0, x1, oy0 + (oy1 - oy0) * 0.7 - 0.02, oy0 + (oy1 - oy0) * 0.7 + 0.02, glass_z - 0.04, glass_z, C.TRIM))
            parts.append(slab(x0 - 0.08, x1 + 0.08, oy0 - 0.08, oy0, face - 0.32, face + 0.03, C.WOOD))        # counter
            parts.append(slab(x0 - 0.04, x1 + 0.04, 0.1 if ground else BEAM_H, oy0 - 0.08, face - 0.06, face, C.TRIM))
            stripe = (C.RED, C.CREAM) if family in ("timber", "masonry") else ((C.TRIM, C.WALL) if family == "plaster" else (C.LEAF_DARK, C.CREAM))
            parts += awning(x0 - 0.05, x1 + 0.05, oy1 + 0.45, 0.75, face, *stripe)
            # goods on the counter
            for k in range(5):
                xx = x0 + 0.15 + k * (x1 - x0 - 0.3) / 4
                col = [C.RED, C.FLOWER_YELLOW, C.LEAF_LIGHT, C.FIRE, C.CREAM][k]
                parts.append(icosphere(0.06, 0, col).move(xx, oy0 + 0.05, face - 0.18))
            parts.append(slab(-0.32, 0.32, oy1 + 0.5, oy1 + 0.72, face - 0.05, face - 0.02, C.WOOD_LIGHT))    # sign board
        elif kind == "balcony":
            parts += glass_window((x0 + 0.04, x1 - 0.04, oy0 + 1.0, oy1 - 0.05, False), z=glass_z)
            parts.append(slab(x0, x1, oy0 + 0.02, oy0 + 1.0, glass_z - 0.03, glass_z + 0.03, C.DOOR))
            parts.append(slab(x0 - 0.08, x1 + 0.08, oy1, oy1 + 0.1, face - 0.05, face + 0.02, C.TRIM))
            parts += balcony(o, BEAM_H, OUT, "iron" if family in ("plaster", "masonry") else "wood", rng)
    return parts


def wall(family, kind, ground, seed=0):
    if family in WORLD_FAMILIES:
        from . import walls_world
        return walls_world.wall(family, kind, ground, seed)
    rng = np.random.default_rng(seed)
    openings = [tuple(o) for o in OPENINGS[kind]]
    if family in ("masonry", "plaster") and kind in ("window", "door", "door_double", "shop"):
        # arches: keep the outer height, spring lower
        openings = [(x0, x1, y0, y1 - (x1 - x0) / 2, True) if kind != "shop" or family == "masonry" else (x0, x1, y0, y1, False)
                    for x0, x1, y0, y1, _ in openings]
    if family == "plaster" and kind == "window2":
        openings = [(x0, x1, y0, y1 - (x1 - x0) / 2, True) for x0, x1, y0, y1, _ in openings]
    base_top = PLINTH_H if ground else BEAM_H
    if family == "plaster" and ground:
        base_top = 0.45
    parts = _base_and_top(family, ground, openings, rng)
    if ground:
        door_like = [o for o in openings if o[2] <= 0.01]
        for a, b in free_spans(door_like):
            parts += moss(a, b, PLINTH_H if family in ("timber", "log", "masonry") else 0.45, OUT - (0.06 if family == "masonry" else 0.03),
                          rng, n=max(1, int((b - a) * 3)))
    body_openings = [(o[0], o[1], max(o[2], base_top), o[3], o[4]) for o in openings]
    parts += _body(family, body_openings, base_top, STOREY - BEAM_H, rng)
    parts += _fill_openings(family, kind, openings, ground, rng)
    return merge(*[p for p in parts if len(p.f)])


# ------------------------------------------------------------------ pillars
def pillar(family, ground=True, top=False, seed=0):
    if family in WORLD_FAMILIES:
        from . import walls_world
        return walls_world.pillar(family, ground, top, seed)
    rng = np.random.default_rng(seed)
    h = TOP_PILLAR if top else STOREY
    P = PILLAR / 2
    parts = []
    if family == "timber":
        parts.append(slab(-P, P, 0, h, -P, P, C.TRIM))
        parts.append(slab(-P - 0.02, P + 0.02, h - 0.22, h - 0.12 if top else h - 0.12, -P - 0.02, P + 0.02, C.TRIM_DARK))
        if ground:
            parts.append(slab(-P - 0.07, P + 0.07, 0, PLINTH_H + 0.05, -P - 0.07, P + 0.07, C.PLINTH))
            parts.append(slab(-P - 0.09, P + 0.09, PLINTH_H - 0.02, PLINTH_H + 0.06, -P - 0.09, P + 0.09, C.STONE))
    elif family == "masonry":
        parts.append(slab(-P, P, 0, h, -P, P, C.WALL_DARK))
        y, k = 0.0, 0
        while y < h - 0.05:
            hh = min(0.3, h - y)
            if k % 2:
                parts.append(slab(-P - 0.04, P + 0.04, y + 0.015, y + hh - 0.015, -P - 0.04, P + 0.04 - 0.12, C.PLINTH))
                parts.append(slab(-P - 0.04, P + 0.04 - 0.12, y + 0.015, y + hh - 0.015, -P - 0.04, P + 0.04, C.PLINTH))
            else:
                parts.append(slab(-P - 0.04, P + 0.04 - 0.1, y + 0.015, y + hh - 0.015, -P - 0.04, P + 0.04, C.WALL))
                parts.append(slab(-P - 0.04, P + 0.04, y + 0.015, y + hh - 0.015, -P - 0.04, P + 0.04 - 0.1, C.WALL))
            y += hh; k += 1
        if ground:
            parts.append(slab(-P - 0.08, P + 0.08, 0, PLINTH_H, -P - 0.08, P + 0.08, C.PLINTH))
    elif family == "log":
        r = 0.11
        y, k = r, 0
        parts.append(slab(-P + 0.02, P - 0.02, 0, h, -P + 0.02, P - 0.02, C.WALL_DARK))
        while y + r <= h + 0.02:
            lg = cylinder(r, r * 0.95, 0.52, 7, C.WALL if k % 2 else C.WALL_DARK, phase=rng.uniform(0, 1))
            lg = lg.paint(lambda n, c: C.WOOD_LIGHT if abs(n[1]) > 0.9 else None)
            if k % 2:
                parts.append(lg.rot("z", -90).move(-0.26, y, 0))
            else:
                parts.append(lg.rot("x", 90).move(0, y, -0.26))
            y += 2 * r * 0.98; k += 1
        if ground:
            parts.append(slab(-P - 0.06, P + 0.06, 0, PLINTH_H, -P - 0.06, P + 0.06, C.PLINTH))
    else:  # plaster: soft rounded corner
        parts.append(cylinder(P + 0.02, P + 0.02, h, 10, C.WALL))
        if ground:
            parts.append(cylinder(P + 0.045, P + 0.045, 0.45, 10, C.WALL_DARK))
        if not top:
            parts.append(cylinder(P + 0.03, P + 0.03, BEAM_H, 10, C.WALL_DARK).move(y=h - BEAM_H))
    return merge(*parts)


# -------------------------------------------------------------------- ruins
def _jagged(rng, lo, hi, n=7, tilt=0.0):
    xs = np.linspace(X0, X1, n + 1)
    hs = [rng.uniform(lo, hi) + tilt * (x - X0) / WALL_L for x in xs]
    return xs, hs


def ruin_wall(family, variant="a", seed=0):
    """Broken wall: jagged top, charred edges, fallen pieces. Variants:
    a half height, b one side standing, c low stub with a window opening, tall: 2 storeys."""
    if family in WORLD_FAMILIES:
        from . import walls_world
        return walls_world.ruin_wall(family, variant, seed)
    rng = np.random.default_rng(seed)
    lo, hi, tilt = {"a": (1.0, 1.9, 0.0), "b": (0.6, 1.1, 1.6), "c": (0.5, 0.9, 0.0), "tall": (2.2, 3.6, 1.0)}[variant]
    xs, hs = _jagged(rng, lo, hi, 8, tilt)
    parts = []
    if family in ("timber", "log"):
        parts.append(slab(X0, X1, 0, PLINTH_H, OUT + 0.01, WALL_T / 2, C.PLINTH))
        parts += stone_row(X0, X1, 0, 0.25, OUT, rng, [C.PLINTH, C.STONE, C.STONE_DARK])
        parts += stone_row(X0, X1, 0.25, PLINTH_H, OUT, rng, [C.PLINTH, C.STONE_DARK, C.SOIL_DARK])
    else:
        parts.append(slab(X0, X1, 0, 0.45, OUT - 0.03, WALL_T / 2, C.WALL_DARK if family == "plaster" else C.PLINTH))
    base = 0.45
    for k in range(len(xs) - 1):
        a, b = xs[k], xs[k + 1]
        top = max(base + 0.05, (hs[k] + hs[k + 1]) / 2)
        if variant == "c" and -0.4 < (a + b) / 2 < 0.4:
            top = min(top, 1.0)
        if family == "masonry":
            parts.append(slab(a, b, base, top - 0.08, -WALL_T / 2 + 0.01, WALL_T / 2 - 0.01, C.WALL_DARK))
        elif family == "log":
            r = 0.11
            y = base + r
            while y + r < top:
                parts.append(cylinder(r, r * 0.95, b - a + 0.02, 7, C.WALL_DARK if rng.random() < 0.4 else C.WALL).rot("z", -90).move(a - 0.01, y, 0))
                y += 2 * r * 0.98
        else:
            parts.append(slab(a, b, base, top, -WALL_T / 2 + 0.005, WALL_T / 2 - 0.005, C.WALL))
            parts.append(slab(a, b, top - 0.08, top, OUT - 0.005, WALL_T / 2, C.SOIL_DARK))          # charred edge
            if family == "timber" and rng.random() < 0.5:
                bh = top + rng.uniform(0.1, 0.6)
                parts.append(slab((a + b) / 2 - 0.05, (a + b) / 2 + 0.05, base, bh, OUT - 0.04, OUT, C.TRIM_DARK))
    if family == "masonry":   # courses of stones following the broken outline
        def top_at(x):
            return float(np.interp(x, xs, hs))
        y = base
        while y < max(hs):
            for st in stone_row(X0, X1, y, y + 0.3, OUT, rng, [C.WALL, C.WALL, C.PLINTH, C.STONE_DARK], (0.015, 0.04), 0.28, 0.5, 0.03):
                c = st.v.mean(0)
                if c[1] + 0.15 <= top_at(c[0]) + 0.05:
                    parts.append(st)
            y += 0.3
    # soot streaks and a broken beam
    for _ in range(3):
        px = rng.uniform(X0 + 0.1, X1 - 0.2)
        parts.append(slab(px, px + 0.12, base + 0.1, base + rng.uniform(0.4, 0.9), OUT - 0.012, OUT - 0.005, C.SOIL_DARK))
    bx = rng.uniform(-0.4, 0.4)
    parts.append(beam(bx - 0.5, 0.05, bx + 0.4, 0.75, 0.1, 0.1, OUT - 0.35, C.TRIM_DARK))
    # fallen pieces on both sides
    for side in (-1, 1):
        for _ in range(int(rng.integers(3, 6))):
            r = rng.uniform(0.06, 0.13)
            st = icosphere(r, 0, [C.STONE, C.PLINTH, C.WALL, C.STONE_DARK][int(rng.integers(4))]).jitter(rng, r * 0.2)
            parts.append(st.scale(1, 0.7, 1).move(rng.uniform(X0, X1), r * 0.4, side * rng.uniform(0.2, 0.55)))
    return merge(*[p for p in parts if len(p.f)])


def ruin_pillar(family, seed=0):
    if family in WORLD_FAMILIES:
        from . import walls_world
        return walls_world.ruin_pillar(family, seed)
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.9, 1.8)
    P = PILLAR / 2
    parts = [slab(-P, P, 0, h, -P, P, C.TRIM_DARK if family in ("timber", "log") else C.WALL_DARK)]
    if family == "masonry":
        parts.append(slab(-P - 0.04, P + 0.04, 0, h * 0.7, -P - 0.04, P + 0.04, C.PLINTH))
    parts.append(slab(-P - 0.08, P + 0.08, 0, 0.45, -P - 0.08, P + 0.08, C.PLINTH))
    parts.append(slab(-P, P, h - 0.1, h, -P, P, C.SOIL_DARK))
    return merge(*parts)
