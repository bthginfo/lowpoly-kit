"""Facade toolkit for one-off buildings (landmarks): the same craft as the modular wall kit
(lpk/walls.py) at any size. A wall is built in its own frame along X from x0 to x1, outside
towards -Z, then turned and moved into place.

    masonry_wall   mortar core with holes, coursed stones that skip the openings, dressed jambs,
                   voussoir arches with keystone, sills
    quoins         alternating corner stones
    buttress       stepped buttress with sloped weatherings
    slate_roof     a roof plane laid as rows of individual slates (not one flat slab)
    tracery_rose   round window with ring, spokes and glass
    louvre         belfry opening with slanted boards
"""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh, merge, box, cylinder, lathe
from .palette import C
from .walls import slab, prism, arch_poly, beam, stone_row, panel, free_spans, opening_top, glass_window


def place(parts, deg=0.0, dx=0.0, dy=0.0, dz=0.0):
    out = []
    for p in parts:
        if len(p.f):
            m = p.rot("y", deg) if deg else p
            out.append(m.move(dx, dy, dz))
    return out


def masonry_wall(x0, x1, y0, y1, openings, rng, t=0.4, stone=(C.WALL, C.WALL, C.STONE_LIGHT), mortar=C.WALL_DARK,
                 frame=C.TRIM, course=0.36, glass=True, louvred=()):
    """openings: (x0, x1, y0, y1, arch) with arch False / True / "pointed" / "seg"."""
    face = -t / 2
    parts = panel(openings, y0, y1, mortar, z0=face, z1=t / 2, x0=x0, x1=x1)
    y = y0
    while y < y1 - 0.04:
        h = min(course, y1 - y)
        busy = [o for o in openings if o[2] - 0.08 < y + h and opening_top(o) + 0.1 > y]
        for a, b in free_spans(busy, x0, x1, margin=0.07):
            parts += stone_row(a, b, y, y + h, face, rng, list(stone), (0.012, 0.03), 0.4, 0.75, 0.03)
        y += h
    for o in openings:
        ox0, ox1, oy0, oy1, arched = o
        # deep reveal
        parts.append(slab(ox0 - 0.01, ox1 + 0.01, oy0 - 0.01, oy0, face, t / 2, mortar))
        if arched:
            arc = arch_poly(ox0 - 0.07, ox1 + 0.07, oy1, 9, shape=arched)
            for k in range(len(arc) - 1):
                (ax, ay), (bx, by) = arc[k], arc[k + 1]
                parts.append(beam(ax, ay, bx, by, 0.15, 0.07, face - 0.03, frame).move(0, 0.075, 0))
            top = opening_top(o)
            cx = (ox0 + ox1) / 2
            parts.append(slab(cx - 0.06, cx + 0.06, top + 0.02, top + 0.2, face - 0.06, face + 0.01, frame))   # keystone
        else:
            parts.append(slab(ox0 - 0.12, ox1 + 0.12, oy1, oy1 + 0.2, face - 0.05, face + 0.02, frame))
        for xx in (ox0 - 0.1, ox1):                                                                   # dressed jambs
            yy, k = oy0, 0
            while yy < oy1 - 0.04:
                w = 0.1 if k % 2 else 0.17
                a, b = (xx + 0.1 - w, xx + 0.1) if xx < ox0 else (xx, xx + w)
                parts.append(slab(a, b, yy + 0.014, min(oy1, yy + 0.27) - 0.014, face - 0.04, face + 0.01, frame))
                yy += 0.27; k += 1
        if oy0 > 0.05:
            parts.append(slab(ox0 - 0.12, ox1 + 0.12, oy0 - 0.08, oy0, face - 0.12, face + 0.03, frame))   # sill
            if glass and o not in louvred:
                parts += lancet_glass(o, face + 0.08)
    return parts


def lancet_glass(o, z):
    """Leaded glass: pane, mullion, transom, and a little tracery in the arch."""
    x0, x1, y0, y1, arched = o
    parts = glass_window(o, z=z, mullions=False)
    cx = (x0 + x1) / 2
    parts.append(slab(cx - 0.018, cx + 0.018, y0, opening_top(o) - 0.04, z - 0.035, z - 0.005, C.TRIM_DARK))
    for yy in np.arange(y0 + 0.3, y1, 0.32):
        parts.append(slab(x0, x1, yy - 0.012, yy + 0.012, z - 0.035, z - 0.005, C.TRIM_DARK))
    if arched:
        top = opening_top(o)
        r = (x1 - x0) * 0.17
        parts.append(annulus(r, r * 0.6, 0.03, 8, C.TRIM_DARK).move(cx, y1 + (top - y1) * 0.45, z - 0.035))
    return parts


def quoins(h, rng, x, z, size=0.26, col=C.PLINTH, step=0.3):
    """Corner stones up a vertical edge at (x, z), alternating long and short faces."""
    parts = []
    y, k = 0.0, 0
    while y < h - 0.05:
        hh = min(step, h - y)
        a, b = (size, size * 0.6) if k % 2 else (size * 0.6, size)
        sx, sz = np.sign(x) or 1, np.sign(z) or 1
        parts.append(slab(min(x, x - sx * a), max(x, x - sx * a) + 0.0, y + 0.012, y + hh - 0.012,
                          min(z, z - sz * b), max(z, z - sz * b), col).move(sx * 0.03, 0, sz * 0.03))
        y += hh; k += 1
    return parts


def buttress(h, depth, width, rng, col=C.WALL, band=C.WALL):
    """Stepped buttress standing on y=0, its back at z=0, projecting towards -Z."""
    parts = []
    steps = [(0.0, h * 0.55, depth), (h * 0.55, h * 0.92, depth * 0.62)]
    for y0, y1, d in steps:
        yy, k = y0, 0
        while yy < y1 - 0.04:
            hh = min(0.36, y1 - yy)
            parts.append(slab(-width / 2 - 0.01 * (k % 2), width / 2 + 0.01 * (k % 2), yy + 0.014, yy + hh - 0.014, -d - 0.01 * (k % 2), 0.0, col if k % 2 else band))
            yy += hh; k += 1
        parts.append(slab(-width / 2 + 0.02, width / 2 - 0.02, y0, y1, -d + 0.02, 0.0, C.WALL_DARK))
        # sloped weathering on top of each stage
        parts.append(_wedge(width + 0.04, d, d * 0.55, y1, col))
    return parts


def _wedge(w, d, rise, y, col):
    V = [(-w / 2, y, 0), (w / 2, y, 0), (w / 2, y, -d), (-w / 2, y, -d), (-w / 2, y + rise, 0), (w / 2, y + rise, 0)]
    F = [(0, 2, 1), (0, 3, 2), (3, 0, 4), (2, 5, 1), (3, 4, 5), (3, 5, 2), (0, 1, 5), (0, 5, 4)]
    m = Mesh(V, F, np.full(len(F), col))
    if m.volume() < 0:
        m.f = m.f[:, ::-1]
    return m


def slate_roof(length, run, rise, rng, cols=(C.ROOF, C.ROOF, C.ROOF_DARK), row=0.42, t=0.05, eave=0.25):
    """One roof plane: eave along X (length, centred) at y=0, z=0, rising to the ridge at z=-run,
    y=rise. Laid as overlapping courses of individual slates. Returns parts."""
    parts = []
    L = math.hypot(run, rise) + eave
    ang = math.degrees(math.atan2(rise, run))
    # the deck under the slates
    deck = box(length + 0.1, t, L, C.ROOF_DARK).move(0, -t, -L / 2)
    parts.append(deck)
    s = 0.0
    k = 0
    while s < L - 0.02:
        x = -length / 2 - 0.05 + (row * 0.5 if k % 2 else 0.0) - row
        while x < length / 2 + 0.05:
            w = row * rng.uniform(1.1, 1.5)
            a, b = max(x, -length / 2 - 0.05), min(x + w - 0.02, length / 2 + 0.05)
            if b - a > 0.05:
                sl = box(b - a, t, row * 1.35, cols[int(rng.integers(len(cols)))]).rot("x", -5).move((a + b) / 2, 0.0, -s - row * 0.6)
                parts.append(sl)
            x += w
        s += row; k += 1
    out = []
    for p in parts:
        out.append(p.move(0, 0, eave).rot("x", ang))
    return out


def annulus(R, r, h, seg, color):
    """Flat ring (washer) in the XY plane facing -Z, thickness h towards +Z."""
    V, F = [], []
    for k in range(seg):
        a = 2 * math.pi * k / seg
        for rad in (R, r):
            for z in (0.0, h):
                V.append((math.cos(a) * rad, math.sin(a) * rad, z))
    for k in range(seg):
        a, b = 4 * k, 4 * ((k + 1) % seg)
        Ro0, Ro1, ri0, ri1 = a, a + 1, a + 2, a + 3
        So0, So1, si0, si1 = b, b + 1, b + 2, b + 3
        F += [(Ro0, So0, si0), (Ro0, si0, ri0)]          # front (z=0)
        F += [(Ro1, ri1, si1), (Ro1, si1, So1)]          # back
        F += [(Ro0, Ro1, So1), (Ro0, So1, So0)]          # outer side
        F += [(ri0, si0, si1), (ri0, si1, ri1)]          # inner side
    m = Mesh(V, F, np.full(len(F), color))
    if m.volume() < 0:
        m.f = m.f[:, ::-1]
    return m


def tracery_rose(r, z, rng, glass=C.GLASS, stone=C.TRIM):
    """Round window facing -Z centred at the origin, in the plane z."""
    parts = []
    g = cylinder(r, r, 0.03, 16, glass).rot("x", 90).move(0, 0, z + 0.02)
    parts.append(g)
    parts.append(annulus(r + 0.1, r - 0.01, 0.08, 16, stone).move(0, 0, z - 0.05))
    hub = cylinder(r * 0.18, r * 0.18, 0.07, 8, stone).rot("x", 90).move(0, 0, z - 0.03)
    parts.append(hub)
    for k in range(8):
        a = 2 * math.pi * k / 8
        parts.append(beam(0, 0, math.cos(a) * r, math.sin(a) * r, 0.04, 0.05, z - 0.02, stone))
        c = (math.cos(a + math.pi / 8) * r * 0.62, math.sin(a + math.pi / 8) * r * 0.62)
        parts.append(annulus(r * 0.17, r * 0.12, 0.04, 8, stone).move(c[0], c[1], z - 0.025))
    return parts


def louvre(o, z, col=C.WOOD, frame=C.TRIM_DARK):
    """Belfry opening filled with slanted boards."""
    x0, x1, y0, y1, arched = o
    parts = [slab(x0, x1, y0, opening_top(o), z + 0.06, z + 0.1, C.TRIM_DARK)]
    for yy in np.arange(y0 + 0.08, y1, 0.16):
        parts.append(box(x1 - x0, 0.025, 0.14, col).rot("x", 35).move((x0 + x1) / 2, yy, z + 0.02))
    return parts
