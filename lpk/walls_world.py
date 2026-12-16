"""Wall pieces of the world's building traditions. Same frame as lpk/walls.py (wall along X
between pillars, x in [-0.85, 0.85], centred on the cell edge, outside = -Z, 3 m storey),
so every piece snaps into the same grid and resolver.

    oriental   (Orient)      thick plaster, pointed arches, tile friezes, mashrabiya screens
    asian      (Ostasien)    timber frame on a stone platform, shoji lattice, pent roofs
    classical  (Antike)      marble ashlar, entablature, pediments, columns, balusters
    brick      (Gruenderzeit) brick bond, segmental arches, sash windows, shop fronts
    modern     (Moderne)     render panels, big glazing, canopies, glass balustrades
    bamboo     (Tropen)      bamboo poles on stilts, woven mats, roll-up blinds
"""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh, merge, box, cylinder, icosphere, lathe
from .palette import C
from .walls import flaked_plaster, cracks, stains, moss
from .walls import (STOREY, WALL_T, PILLAR, X0, X1, OUT, BEAM_H, TOP_PILLAR, slab, prism, arch_poly,
                    opening_top, panel, free_spans, beam, stone_row, glass_window, plank_door, awning,
                    flower_pots, balcony as _balcony, _jagged)

FAMILIES = ("oriental", "asian", "classical", "brick", "modern", "bamboo")

P = "pointed"
OPENINGS = {
    "oriental": {"window": [(-0.32, 0.32, 1.0, 1.72, P)],
                 "window2": [(-0.62, -0.26, 1.15, 1.85, P), (0.26, 0.62, 1.15, 1.85, P)],
                 "door": [(-0.45, 0.45, 0.0, 1.72, P)], "door_double": [(-0.6, 0.6, 0.0, 1.52, P)],
                 "shop": [(-0.66, 0.66, 0.55, 1.42, P)], "balcony": [(-0.42, 0.42, BEAM_H, 1.6, P)]},
    "asian": {"window": [(-0.5, 0.5, 0.95, 1.95, False)],
              "window2": [(-0.66, -0.1, 1.0, 2.0, False), (0.1, 0.66, 1.0, 2.0, False)],
              "door": [(-0.55, 0.55, 0.0, 2.05, False)], "door_double": [(-0.75, 0.75, 0.0, 2.1, False)],
              "shop": [(-0.75, 0.75, 0.55, 2.1, False)], "balcony": [(-0.6, 0.6, BEAM_H, 2.1, False)]},
    "classical": {"window": [(-0.34, 0.34, 1.0, 1.95, False)],
                  "window2": [(-0.62, -0.24, 1.05, 1.72, True), (0.24, 0.62, 1.05, 1.72, True)],
                  "door": [(-0.42, 0.42, 0.0, 2.05, False)], "door_double": [(-0.5, 0.5, 0.0, 1.75, True)],
                  "shop": [(-0.7, 0.7, 0.6, 2.15, False)], "balcony": [(-0.42, 0.42, BEAM_H, 2.15, False)]},
    "brick": {"window": [(-0.34, 0.34, 0.95, 2.15, "seg")],
              "window2": [(-0.66, -0.22, 1.0, 2.1, "seg"), (0.22, 0.66, 1.0, 2.1, "seg")],
              "door": [(-0.45, 0.45, 0.0, 2.15, "seg")], "door_double": [(-0.62, 0.62, 0.0, 2.15, "seg")],
              "shop": [(-0.74, 0.74, 0.55, 2.1, False)], "balcony": [(-0.42, 0.42, BEAM_H, 2.25, "seg")]},
    "modern": {"window": [(-0.68, 0.68, 0.85, 2.3, False)],
               "window2": [(-0.8, 0.8, 0.32, 2.55, False)],
               "door": [(-0.45, 0.45, 0.0, 2.35, False)], "door_double": [(-0.7, 0.7, 0.0, 2.4, False)],
               "shop": [(-0.8, 0.8, 0.3, 2.3, False)], "balcony": [(-0.75, 0.75, BEAM_H, 2.5, False)]},
    "bamboo": {"window": [(-0.42, 0.42, 1.0, 1.9, False)],
               "window2": [(-0.66, -0.2, 1.05, 1.85, False), (0.2, 0.66, 1.05, 1.85, False)],
               "door": [(-0.45, 0.45, 0.0, 2.05, False)], "door_double": [(-0.62, 0.62, 0.0, 2.1, False)],
               "shop": [(-0.72, 0.72, 0.62, 2.15, False)], "balcony": [(-0.5, 0.5, BEAM_H, 2.1, False)]},
}


# ------------------------------------------------------------------- helpers
def _arc_y(arc, x):
    xs = [p[0] for p in arc]; ys = [p[1] for p in arc]
    return float(np.interp(x, xs, ys))


def _x_range_at(o, y):
    """Horizontal extent of opening o at height y (narrower inside the arch)."""
    x0, x1, y0, y1, arched = o
    if not arched or y <= y1:
        return x0, x1
    arc = arch_poly(x0, x1, y1, 24, arched)
    xs = np.linspace(x0, x1, 61)
    inside = [x for x in xs if _arc_y(arc, x) >= y]
    if not inside:
        return None
    return inside[0], inside[-1]


def _top_at(o, x):
    x0, x1, y0, y1, arched = o
    if not arched:
        return y1
    return _arc_y(arch_poly(x0, x1, y1, 24, arched), x)


def lattice(o, z, sx, sy, color, w=0.02, d=0.02, y_lo=None, diag=False):
    """Bars filling an opening (vertical every sx, horizontal every sy), clipped to its arch."""
    x0, x1, y0, y1, arched = o
    y_lo = y0 if y_lo is None else y_lo
    top = opening_top(o)
    parts = []
    if diag:   # diamond lattice: two families of 45 deg bars, clipped by sampling
        step = sx
        for k in range(-30, 30):
            for sgn in (1, -1):
                pts = []
                for t in np.linspace(0, 1, 40):
                    x = x0 + (x1 - x0) * t
                    y = y_lo + sgn * (x - x0) + k * step
                    if y_lo <= y <= _top_at(o, x) - 0.005:
                        pts.append((x, y))
                if len(pts) >= 2:
                    parts.append(beam(pts[0][0], pts[0][1], pts[-1][0], pts[-1][1], w, d, z, color))
        return parts
    n = max(1, int(round((x1 - x0) / sx)))
    for k in range(1, n):
        x = x0 + (x1 - x0) * k / n
        parts.append(slab(x - w / 2, x + w / 2, y_lo, _top_at(o, x), z - d / 2, z + d / 2, color))
    y = y_lo + sy
    while y < top - 0.02:
        r = _x_range_at(o, y)
        if r:
            parts.append(slab(r[0], r[1], y - w / 2, y + w / 2, z - d / 2, z + d / 2, color))
        y += sy
    return parts


def fill(o, z0, z1, color, y_lo=None):
    """Solid infill of an opening (shape-aware)."""
    x0, x1, y0, y1, arched = o
    y_lo = y0 if y_lo is None else y_lo
    if arched:
        poly = [(x0, y_lo), (x1, y_lo)] + arch_poly(x0, x1, y1, 12, arched)[::-1]
        return prism(poly[::-1], z0, z1, color)
    return slab(x0, x1, y_lo, y1, z0, z1, color)


def arch_band(o, off, width, z, depth, color, alternate=None, seg=10):
    """Voussoirs / tile band following the opening's top (off = distance outside the opening)."""
    x0, x1, y0, y1, arched = o
    parts = []
    if arched:
        arc = arch_poly(x0 - off, x1 + off, y1, seg, arched)
        for k in range(len(arc) - 1):
            (ax, ay), (bx, by) = arc[k], arc[k + 1]
            col = alternate if (alternate is not None and k % 2) else color
            parts.append(beam(ax, ay, bx, by, width, depth, z, col).move(0, width / 2, 0))
    else:
        parts.append(slab(x0 - off - width / 2, x1 + off + width / 2, y1 + off, y1 + off + width, z - depth / 2, z + depth / 2, color))
    return parts


def jambs(o, w, z, depth, color, y_lo=None):
    x0, x1, y0, y1, _ = o
    y_lo = y0 if y_lo is None else y_lo
    return [slab(x0 - w, x0, y_lo, y1, z - depth / 2, z + depth / 2, color),
            slab(x1, x1 + w, y_lo, y1, z - depth / 2, z + depth / 2, color)]


def rope(x, y, z, r, color=C.CREAM):
    return cylinder(r, r, 0.035, 6, color).move(x, y - 0.0175, z)


def pole(x0, y0, z0, x1, y1, z1, r, color, seg=5):
    """Cylinder between two 3D points."""
    p0, p1 = np.array([x0, y0, z0]), np.array([x1, y1, z1])
    ax = p1 - p0
    L = float(np.linalg.norm(ax))
    m = cylinder(r, r * 0.95, L, seg, color)
    # rotate +Y onto ax
    a = ax / L
    yv = np.array([0, 1.0, 0])
    v = np.cross(yv, a); s = np.linalg.norm(v); c = float(np.dot(yv, a))
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1, -1, -1])
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * ((1 - c) / s ** 2)
    m.v = m.v @ R.T + p0
    return m


def paper_lantern(x, y, z, r=0.11, h=0.26, body=C.LAMP, cap=C.TRIM_DARK):
    """Hanging paper lantern; y = top of the cord."""
    parts = [slab(x - 0.006, x + 0.006, y - 0.12, y, z - 0.006, z + 0.006, C.METAL)]
    yb = y - 0.12 - h
    parts.append(lathe([(r * 0.55, 0), (r, h * 0.3), (r, h * 0.7), (r * 0.55, h)], 8, body).move(x, yb, z))
    parts += [cylinder(r * 0.6, r * 0.6, 0.03, 8, cap).move(x, yb - 0.02, z),
              cylinder(r * 0.6, r * 0.6, 0.03, 8, cap).move(x, yb + h - 0.01, z)]
    return parts


def amphora(x, y, z, s=1.0, color=C.ROOF):
    prof = [(0.0, 0), (0.03, 0.0), (0.08, 0.12), (0.1, 0.25), (0.07, 0.38), (0.035, 0.45), (0.045, 0.5), (0.0, 0.5)]
    return lathe([(r * s, h * s) for r, h in prof], 8, color).move(x, y, z)


# ============================================================ family: oriental
def _oriental(kind, ground, ops, rng):
    parts = []
    base_top = 0.35 if ground else 0.12
    zf = OUT - 0.04
    doorish = [o for o in ops if o[2] <= 0.01]
    for a, b in free_spans(doorish):
        parts.append(slab(a, b, 0, base_top, zf - 0.015, WALL_T / 2, C.WALL_DARK))
    body = [(o[0], o[1], max(o[2], base_top), o[3], o[4]) for o in ops]
    parts += panel(body, base_top, 2.8, C.WALL, z0=zf)
    parts.append(slab(X0, X1, 2.8, 3.0, zf - 0.02, WALL_T / 2, C.WALL))
    parts.append(slab(X0, X1, 2.77, 2.8, zf - 0.03, zf, C.WALL_DARK))
    # tile frieze where no opening reaches up
    blocking = [o for o in ops if opening_top(o) > 2.42]
    for a, b in free_spans(blocking, margin=0.08):
        n = int((b - a) / 0.12)
        for k in range(n):
            xa = a + k * (b - a) / n
            col = (C.ACCENT, C.CREAM, C.ACCENT_DARK, C.CREAM)[k % 4]
            parts.append(slab(xa + 0.008, xa + (b - a) / n - 0.008, 2.5, 2.66, zf - 0.012, zf, col))
        parts.append(slab(a, b, 2.47, 2.49, zf - 0.012, zf, C.ACCENT_DARK))
        parts.append(slab(a, b, 2.67, 2.69, zf - 0.012, zf, C.ACCENT_DARK))
    for _ in range(int(rng.integers(1, 3))):                      # sun-bleached washes
        px = rng.uniform(X0 + 0.1, X1 - 0.4); py = rng.uniform(base_top + 0.2, 2.0)
        if not any(o[0] - 0.12 < px + 0.3 and px < o[1] + 0.12 and o[2] - 0.1 < py + 0.3 and py < opening_top(o) + 0.15 for o in ops):
            parts.append(slab(px, px + rng.uniform(0.2, 0.32), py, py + rng.uniform(0.15, 0.3), zf - 0.006, zf, C.WALL_DARK))
    if rng.random() < 0.6:
        parts += flaked_plaster(ops, base_top + 0.1, 2.3, zf, rng, brick=C.ROOF_DARK, back=C.WALL_DARK)
    parts += cracks(ops, base_top, 2.3, zf, rng, n=int(rng.integers(0, 2)))
    parts += stains(ops, zf)
    for o in ops:
        x0, x1, oy0, oy1, sh = o
        top = opening_top(o)
        # tiled arch band and slim jambs
        parts += arch_band(o, 0.0, 0.07, zf - 0.008, 0.02, C.ACCENT, alternate=C.CREAM, seg=12)
        parts += jambs(o, 0.045, zf - 0.008, 0.02, C.ACCENT_DARK, y_lo=max(oy0, base_top))
        if kind in ("window", "window2"):
            parts.append(fill(o, 0.03, 0.05, C.TRIM_DARK))                      # dark interior
            if kind == "window" and not ground:                                  # projecting mashrabiya bay
                bx0, bx1, by0, by1 = x0 - 0.1, x1 + 0.1, oy0 - 0.3, top + 0.05
                d = 0.42
                parts.append(slab(bx0 - 0.04, bx1 + 0.04, by0 - 0.08, by0, zf - d - 0.04, zf, C.TRIM))
                parts.append(slab(bx0 - 0.06, bx1 + 0.06, by1, by1 + 0.07, zf - d - 0.08, zf, C.TRIM))
                cap = prism([(bx0 - 0.06, by1 + 0.07), (bx1 + 0.06, by1 + 0.07), ((bx0 + bx1) / 2, by1 + 0.2)], zf - d - 0.08, zf, C.TRIM_DARK)
                parts.append(cap)
                front = (bx0, bx1, by0, by1, False)
                parts.append(slab(bx0, bx1, by0, by1, zf - d + 0.01, zf - d + 0.03, C.TRIM_DARK))
                parts += lattice(front, zf - d - 0.005, 0.075, 0.075, C.TRIM, w=0.022, d=0.025, diag=True)
                parts += [slab(bx0 - 0.03, bx0 + 0.02, by0, by1, zf - d - 0.03, zf, C.TRIM),
                          slab(bx1 - 0.02, bx1 + 0.03, by0, by1, zf - d - 0.03, zf, C.TRIM),
                          slab(bx0, bx1, (by0 + by1) / 2 - 0.02, (by0 + by1) / 2 + 0.02, zf - d - 0.03, zf - d, C.TRIM)]
                for xx in (bx0 + 0.05, bx1 - 0.05):                              # carved corbels
                    parts.append(prism([(0, 0), (0.28, 0), (0, -0.3)], -0.03, 0.03, C.TRIM).rot("y", 90).move(xx, by0 - 0.08, zf))
            else:
                parts += lattice(o, zf + 0.02, 0.07, 0.07, C.TRIM, w=0.02, d=0.02, diag=True)
                parts.append(slab(x0 - 0.08, x1 + 0.08, oy0 - 0.06, oy0, zf - 0.08, zf + 0.02, C.WALL_DARK))
                if ground and kind == "window":
                    parts += flower_pots(x0, x1, oy0, zf - 0.04, rng, n=2)
        elif kind in ("door", "door_double"):
            # alfiz: tiled rectangle framing the arch, spandrels filled with dark tiles
            ax0, ax1, atop = x0 - 0.16, x1 + 0.16, top + 0.12
            parts += panel([o], oy1, atop, C.ACCENT_DARK, z0=zf - 0.015, z1=zf, x0=ax0, x1=ax1)
            parts += [slab(ax0 - 0.05, ax0, 0, atop + 0.05, zf - 0.025, zf, C.ACCENT),
                      slab(ax1, ax1 + 0.05, 0, atop + 0.05, zf - 0.025, zf, C.ACCENT),
                      slab(ax0 - 0.05, ax1 + 0.05, atop, atop + 0.05, zf - 0.025, zf, C.ACCENT)]
            parts += plank_door(o, 0.02, double=(kind == "door_double"))
            for xx in np.linspace(x0 + 0.08, x1 - 0.08, 5 if kind == "door" else 7):     # iron studs
                for yy in np.linspace(0.3, oy1 - 0.1, 5):
                    parts.append(slab(xx - 0.018, xx + 0.018, yy - 0.018, yy + 0.018, -0.03, 0.0, C.METAL))
            if ground:
                parts.append(slab(x0 - 0.12, x1 + 0.12, -0.12, 0.08, zf - 0.4, zf, C.PLINTH))
        elif kind == "shop":
            parts.append(fill(o, 0.04, 0.06, C.TRIM_DARK))
            parts.append(slab(x0 - 0.04, x1 + 0.04, oy0 - 0.08, oy0, zf - 0.34, zf + 0.04, C.WOOD))
            parts.append(slab(x0 - 0.02, x1 + 0.02, 0.0, oy0 - 0.08, zf - 0.06, zf, C.TRIM))
            for k, col in enumerate((C.RED, C.FLOWER_YELLOW, C.FIRE, C.LEAF_LIGHT, C.SOIL, C.CLOTH)):   # spice cones
                xx = x0 + 0.12 + k * (x1 - x0 - 0.24) / 5
                parts.append(cylinder(0.075, 0.075, 0.05, 7, C.WOOD_LIGHT).move(xx, oy0, zf - 0.17))
                parts.append(cylinder(0.065, 0.0, 0.13, 7, col).move(xx, oy0 + 0.05, zf - 0.17))
            for side, col in ((x0 + 0.03, C.CLOTH), (x1 - 0.23, C.ACCENT)):     # hanging carpets
                parts.append(slab(side, side + 0.2, oy0 + 0.05, oy1 - 0.02, zf - 0.05, zf - 0.03, col))
                for yy in np.linspace(oy0 + 0.15, oy1 - 0.15, 4):
                    parts.append(slab(side + 0.02, side + 0.18, yy, yy + 0.035, zf - 0.056, zf - 0.05, C.CREAM))
            parts += awning(x0 - 0.1, x1 + 0.1, top + 0.1, 0.7, zf, C.CLOTH, C.CREAM)
            cx = (x0 + x1) / 2                                                   # brass lamp
            parts += [slab(cx - 0.006, cx + 0.006, oy1 + 0.2, top - 0.05, zf - 0.3, zf - 0.29, C.METAL),
                      lathe([(0.0, 0), (0.07, 0.04), (0.09, 0.12), (0.05, 0.2), (0.0, 0.26)], 6, C.LAMP).move(cx, oy1 - 0.08, zf - 0.3),
                      cylinder(0.05, 0.0, 0.08, 6, C.ACCENT_DARK).move(cx, oy1 + 0.17, zf - 0.3)]
        elif kind == "balcony":                                                  # closed wooden balcony
            parts.append(fill(o, 0.03, 0.05, C.TRIM_DARK))
            bx0, bx1, by0, by1, d = x0 - 0.22, x1 + 0.22, 0.25, 2.45, 0.6
            parts.append(slab(bx0 - 0.05, bx1 + 0.05, by0 - 0.1, by0, zf - d - 0.05, zf, C.TRIM))
            for xx in (bx0, bx1):
                parts.append(slab(xx - 0.03, xx + 0.03, by0, by1, zf - d - 0.03, zf - d + 0.03, C.TRIM))
                parts.append(slab(xx - 0.02, xx + 0.02, by0, by1, zf - d, zf, C.TRIM))
                parts.append(prism([(0, 0), (0.5, 0), (0, -0.45)], -0.035, 0.035, C.TRIM).rot("y", 90).move(xx, by0 - 0.1, zf))
            front = (bx0, bx1, 1.1, by1 - 0.1, False)
            parts.append(slab(bx0, bx1, by0, 1.1, zf - d - 0.01, zf - d + 0.02, C.TRIM))
            for yy in (0.45, 0.8):
                parts.append(slab(bx0 + 0.05, bx1 - 0.05, yy, yy + 0.18, zf - d - 0.025, zf - d - 0.01, C.TRIM_DARK))
            parts.append(slab(bx0, bx1, 1.1, by1 - 0.1, zf - d + 0.02, zf - d + 0.04, C.TRIM_DARK))
            parts += lattice(front, zf - d, 0.08, 0.08, C.TRIM, w=0.022, d=0.022, diag=True)
            parts += [slab(bx0, bx1, 1.08, 1.13, zf - d - 0.03, zf - d + 0.02, C.TRIM),
                      slab(bx0, bx1, (1.1 + by1) / 2 - 0.02, (1.1 + by1) / 2 + 0.02, zf - d - 0.03, zf - d, C.TRIM)]
            for sx in (-1, 1):                                                   # side screens
                xx = bx0 if sx < 0 else bx1
                parts.append(slab(xx - 0.01, xx + 0.01, 1.1, by1 - 0.1, zf - d, zf, C.TRIM_DARK))
            parts.append(slab(bx0 - 0.08, bx1 + 0.08, by1 - 0.1, by1, zf - d - 0.1, zf, C.TRIM))
            parts.append(prism([(bx0 - 0.08, by1), (bx1 + 0.08, by1), ((bx0 + bx1) / 2, by1 + 0.16)], zf - d - 0.1, zf, C.TRIM_DARK))
    if kind == "plain":                                                          # blind niche with tiles
        n = (-0.24, 0.24, base_top + 0.75, base_top + 1.25, P)
        parts.append(fill(n, zf - 0.008, zf, C.WALL_DARK))
        parts += arch_band(n, 0.0, 0.05, zf - 0.012, 0.012, C.ACCENT, alternate=C.ACCENT_DARK, seg=10)
        parts.append(slab(-0.3, 0.3, n[2] - 0.05, n[2], zf - 0.1, zf, C.WALL_DARK))
        if ground:
            parts.append(lathe([(0.0, 0), (0.07, 0.02), (0.1, 0.1), (0.07, 0.2), (0.05, 0.24), (0.06, 0.27), (0.0, 0.27)], 7,
                               C.ROOF_DARK).move(0, n[2], zf - 0.04))
    return parts


# =============================================================== family: asian
def _shoji(o, z, rng, frame=C.TRIM_DARK, lower=0.0, diag=False):
    x0, x1, y0, y1, _ = o
    parts = [slab(x0, x1, y0, y1, z - 0.012, z + 0.012, C.PAPER)]
    if lower > 0:
        parts.append(slab(x0, x1, y0, y0 + lower, z - 0.03, z + 0.012, C.TRIM))
    parts += [slab(x0, x0 + 0.04, y0, y1, z - 0.035, z, frame), slab(x1 - 0.04, x1, y0, y1, z - 0.035, z, frame),
              slab(x0, x1, y1 - 0.04, y1, z - 0.035, z, frame), slab(x0, x1, y0, y0 + 0.04, z - 0.035, z, frame)]
    inner = (x0 + 0.04, x1 - 0.04, y0 + lower + 0.02, y1 - 0.04, False)
    parts += lattice(inner, z - 0.02, 0.09 if not diag else 0.12, 0.18, frame, w=0.014, d=0.018, diag=diag)
    return parts


def _pent_roof(x0, x1, y, depth, z):
    """Small tiled pent roof along the wall: from wall face down/out, with round tile ribs."""
    from .building import _rod
    drop = depth * 0.55
    parts = [beam(0, y, depth, y - drop, 0.06, x1 - x0, 0, C.ROOF).rot("y", 90).move((x0 + x1) / 2, 0, z)]
    n = int((x1 - x0) / 0.17)
    for k in range(n + 1):
        xx = x0 + (x1 - x0) * k / n
        parts.append(_rod(np.array([xx, y + 0.03, z]), np.array([xx, y - drop + 0.03, z - depth]), 0.03, C.ROOF_DARK, 5))
    parts.append(slab(x0, x1, y - drop - 0.06, y - drop + 0.02, z - depth - 0.03, z - depth + 0.05, C.ROOF_DARK))
    for xx in (x0, x1):                                                          # little upturned tips
        parts.append(beam(xx, y - drop + 0.02, xx + (0.12 if xx == x1 else -0.12), y - drop + 0.12, 0.05, 0.08, z - depth, C.ROOF_DARK)
                     .move(0, 0, 0))
    return parts


def _asian(kind, ground, ops, rng):
    parts = []
    zf = OUT
    if ground:                                                                   # raised stone platform
        base_top = 0.42
        doorish = [o for o in ops if o[2] <= 0.01]
        parts.append(slab(X0, X1, 0, base_top, zf - 0.28, WALL_T / 2, C.PLINTH))
        parts += stone_row(X0, X1, 0, 0.21, zf - 0.28, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.02, 0.04), 0.3, 0.5)
        parts += stone_row(X0, X1, 0.21, base_top - 0.04, zf - 0.28, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.02, 0.04), 0.3, 0.5)
        parts.append(slab(X0, X1, base_top - 0.04, base_top, zf - 0.31, zf, C.STONE_LIGHT))
        board_top = 0.95
    else:
        base_top = BEAM_H
        parts.append(slab(X0, X1, 0, BEAM_H, zf - 0.05, WALL_T / 2, C.TRIM))
        parts += _pent_roof(X0 - 0.15, X1 + 0.15, 0.6, 0.55, zf - 0.05)
        board_top = 0.8
    body = [(o[0], o[1], max(o[2], base_top), o[3], o[4]) for o in ops]
    parts += panel(body, base_top, 2.8, C.WALL, z0=zf + 0.01)
    # wooden boards below the rail, plaster above
    for a, b in free_spans([o for o in ops if o[2] < board_top]):
        parts.append(slab(a, b, base_top, board_top, zf - 0.015, zf + 0.01, C.TRIM))
        for k in range(int((board_top - base_top) / 0.13)):
            yy = base_top + 0.13 * (k + 1)
            parts.append(slab(a, b, yy - 0.012, yy, zf - 0.025, zf - 0.015, C.TRIM_DARK))
    for yy, h in ((board_top, 0.1), (2.32, 0.11)):                              # nageshi rails
        for a, b in free_spans([o for o in ops if o[2] < yy < opening_top(o)]):
            parts.append(slab(a, b, yy, yy + h, zf - 0.05, zf + 0.01, C.TRIM))
    parts.append(slab(X0, X1, 2.8, 3.0, zf - 0.06, WALL_T / 2, C.TRIM))
    for k in range(5):                                                           # bracket blocks
        xx = X0 + 0.12 + k * (X1 - X0 - 0.24) / 4
        parts.append(slab(xx - 0.07, xx + 0.07, 2.62, 2.8, zf - 0.12, zf, C.TRIM_DARK))
        parts.append(slab(xx - 0.1, xx + 0.1, 2.74, 2.8, zf - 0.16, zf, C.TRIM))
        parts.append(slab(xx - 0.05, xx + 0.05, 2.66, 2.74, zf - 0.165, zf - 0.12, C.ACCENT))
    for o in ops:
        x0, x1, oy0, oy1, _ = o
        parts += [slab(x0 - 0.06, x0, max(oy0, base_top), oy1 + 0.06, zf - 0.05, zf + 0.01, C.TRIM),
                  slab(x1, x1 + 0.06, max(oy0, base_top), oy1 + 0.06, zf - 0.05, zf + 0.01, C.TRIM),
                  slab(x0 - 0.06, x1 + 0.06, oy1, oy1 + 0.08, zf - 0.05, zf + 0.01, C.TRIM)]
        if kind in ("window", "window2"):
            parts += _shoji(o, 0.0, rng, diag=(kind == "window2"))
            parts.append(slab(x0 - 0.06, x1 + 0.06, oy0 - 0.06, oy0, zf - 0.1, zf + 0.01, C.TRIM))
            if kind == "window":                                                 # slatted koshi screen
                for xx in np.linspace(x0 + 0.04, x1 - 0.04, 11):
                    parts.append(slab(xx - 0.013, xx + 0.013, oy0, oy1 - 0.02, zf - 0.09, zf - 0.065, C.TRIM_DARK))
                parts += [slab(x0, x1, oy0 + 0.25, oy0 + 0.28, zf - 0.1, zf - 0.06, C.TRIM_DARK),
                          slab(x0, x1, oy1 - 0.25, oy1 - 0.22, zf - 0.1, zf - 0.06, C.TRIM_DARK)]
        elif kind in ("door", "door_double"):
            nleaf = 2 if kind == "door" else 4
            for k in range(nleaf):
                a = x0 + (x1 - x0) * k / nleaf; b = x0 + (x1 - x0) * (k + 1) / nleaf
                zz = 0.0 if k % 2 == 0 else -0.04
                if kind == "door" and k == 1:
                    a, b = a - 0.18, b - 0.18                                     # one leaf slid half open
                parts += _shoji((a, b, 0.02, oy1, False), zz, rng, lower=0.5)
            if kind == "door" and True:
                parts.append(slab(x1 - 0.18, x1, 0.02, oy1, 0.04, 0.06, C.TRIM_DARK))   # dark gap behind
            if ground:                                                           # noren curtain + step stone
                n = 3 if kind == "door" else 4
                for k in range(n):
                    a = x0 + 0.03 + (x1 - x0 - 0.06) * k / n; b = x0 + 0.03 + (x1 - x0 - 0.06) * (k + 1) / n - 0.025
                    parts.append(slab(a, b, oy1 - 0.62, oy1, zf - 0.1, zf - 0.08, C.CLOTH))
                parts.append(slab(x0, x1, oy1 - 0.03, oy1 + 0.02, zf - 0.13, zf - 0.06, C.TRIM_DARK))
                cx = (x0 + x1) / 2
                parts.append(cylinder(0.12, 0.12, 0.01, 10, C.PAPER).rot("x", -90).move(cx, oy1 - 0.3, zf - 0.105))
                parts.append(slab(x0 + 0.05, x1 - 0.05, -0.1, 0.12, zf - 0.6, zf - 0.28, C.STONE_LIGHT))
                parts += paper_lantern(x1 + 0.22, 2.5, zf - 0.28)
                parts.append(slab(x1 + 0.2, x1 + 0.24, 2.48, 2.52, zf - 0.3, zf, C.TRIM_DARK))
        elif kind == "shop":
            parts.append(slab(x0, x1, oy0, oy1, 0.03, 0.05, C.TRIM_DARK))
            parts.append(slab(x0 - 0.04, x1 + 0.04, oy0 - 0.08, oy0, zf - 0.38, zf + 0.04, C.TRIM))
            parts.append(slab(x0, x1, 0.4, oy0 - 0.08, zf - 0.05, zf, C.TRIM_DARK))
            for k in range(6):                                                   # bowls, tea tins, rice
                xx = x0 + 0.12 + k * (x1 - x0 - 0.24) / 5
                col = (C.ACCENT, C.PAPER, C.LEAF, C.CREAM, C.ACCENT_DARK, C.FLOWER_YELLOW)[k]
                if k % 2:
                    parts.append(cylinder(0.05, 0.05, 0.12, 7, col).move(xx, oy0, zf - 0.2))
                else:
                    parts.append(lathe([(0.02, 0), (0.08, 0.04), (0.09, 0.07), (0.0, 0.07)], 7, col).move(xx, oy0, zf - 0.2))
            for k in range(4):                                                   # noren across the front
                a = x0 + (x1 - x0) * k / 4 + 0.01; b = x0 + (x1 - x0) * (k + 1) / 4 - 0.01
                parts.append(slab(a, b, oy1 - 0.45, oy1, zf - 0.09, zf - 0.07, C.CLOTH))
            parts.append(slab(x0, x1, oy1 - 0.03, oy1 + 0.02, zf - 0.12, zf - 0.05, C.TRIM_DARK))
            parts += paper_lantern(x0 + 0.1, oy1 + 0.45, zf - 0.25)
            parts += paper_lantern(x1 - 0.1, oy1 + 0.45, zf - 0.25)
            parts.append(slab(x0 + 0.08, x1 - 0.08, oy1 + 0.43, oy1 + 0.47, zf - 0.27, zf, C.TRIM_DARK))
            parts.append(slab(-0.25, 0.25, oy1 + 0.12, oy1 + 0.36, zf - 0.06, zf - 0.03, C.TRIM_DARK))   # sign board
            parts.append(slab(-0.2, 0.2, oy1 + 0.16, oy1 + 0.32, zf - 0.07, zf - 0.06, C.ACCENT))
        elif kind == "balcony":
            for k in range(2):
                a = x0 + (x1 - x0) * k / 2; b = x0 + (x1 - x0) * (k + 1) / 2
                parts += _shoji((a, b, oy0 + 0.02, oy1, False), -0.02 * k, rng, lower=0.4)
            d = 0.7
            bx0, bx1 = X0 - 0.05, X1 + 0.05
            parts.append(slab(bx0, bx1, BEAM_H - 0.06, BEAM_H + 0.02, zf - d, zf, C.WOOD))
            for xx in np.linspace(bx0 + 0.05, bx1 - 0.05, 3):
                parts.append(slab(xx - 0.04, xx + 0.04, BEAM_H - 0.12, BEAM_H - 0.06, zf - d, zf, C.TRIM))
            for xx in np.linspace(bx0 + 0.03, bx1 - 0.03, 5):
                parts.append(slab(xx - 0.03, xx + 0.03, BEAM_H, BEAM_H + 0.85, zf - d, zf - d + 0.06, C.TRIM))
                parts.append(slab(xx - 0.035, xx + 0.035, BEAM_H + 0.85, BEAM_H + 0.92, zf - d - 0.005, zf - d + 0.065, C.ACCENT_DARK))
            for yy in (BEAM_H + 0.3, BEAM_H + 0.78):
                parts.append(slab(bx0, bx1, yy, yy + 0.05, zf - d + 0.005, zf - d + 0.05, C.TRIM))
            for xx in (bx0 + 0.03, bx1 - 0.03):
                parts.append(slab(xx - 0.025, xx + 0.025, BEAM_H + 0.78, BEAM_H + 0.83, zf - d, zf, C.TRIM))
    if kind == "plain" and ground:                                               # bamboo rain barrel and hanging sign
        parts.append(cylinder(0.17, 0.17, 0.55, 8, C.TRIM).move(0.45, base_top, zf - 0.3))
        for yy in (0.1, 0.42):
            parts.append(cylinder(0.18, 0.18, 0.04, 8, C.TRIM_DARK).move(0.45, base_top + yy, zf - 0.3))
        parts.append(cylinder(0.15, 0.15, 0.01, 8, C.WATER).move(0.45, base_top + 0.52, zf - 0.3))
    if kind == "plain" and not ground:
        parts.append(slab(-0.18, 0.18, 1.2, 2.0, zf - 0.03, zf - 0.01, C.TRIM_DARK))
        parts.append(slab(-0.14, 0.14, 1.25, 1.95, zf - 0.035, zf - 0.03, C.PAPER))
        parts.append(slab(-0.02, 0.02, 1.4, 1.8, zf - 0.04, zf - 0.035, C.TRIM_DARK))
    return parts


# =========================================================== family: classical
def _pediment(x0, x1, y, h, z, depth, color=C.TRIM):
    return [slab(x0 - 0.04, x1 + 0.04, y, y + 0.06, z - depth - 0.02, z, color),
            prism([(x0, y + 0.06), (x1, y + 0.06), ((x0 + x1) / 2, y + 0.06 + h)], z - depth, z, color),
            prism([(x0 + 0.1, y + 0.09), (x1 - 0.1, y + 0.09), ((x0 + x1) / 2, y + 0.06 + h - 0.05)], z - depth - 0.01, z - depth + 0.005, C.WALL_DARK)]


def _column(x, y0, y1, z, r, color=C.TRIM):
    h = y1 - y0
    prof = [(r * 1.35, 0), (r * 1.35, 0.06), (r * 1.15, 0.09), (r, 0.12), (r * 0.88, h - 0.14), (r * 1.05, h - 0.1),
            (r * 1.4, h - 0.06), (r * 1.4, h), (0, h)]
    return lathe([(0, 0)] + prof, 10, color).move(x, y0, z)


def _classical(kind, ground, ops, rng):
    parts = []
    zf = OUT
    if ground:
        base_top = 0.45
        doorish = [o for o in ops if o[2] <= 0.01]
        for k, (y0, y1, dz) in enumerate(((0, 0.15, 0.3), (0.15, 0.3, 0.2), (0.3, 0.45, 0.1))):
            spans = [(X0, X1)] if k < 2 or not doorish else free_spans(doorish)
            for a, b in spans:
                parts.append(slab(a, b, y0, y1, zf - dz, WALL_T / 2, C.PLINTH if k % 2 == 0 else C.TRIM))
    else:
        base_top = 0.2
        parts += [slab(X0, X1, 0, 0.2, zf - 0.03, WALL_T / 2, C.TRIM), slab(X0, X1, 0.14, 0.2, zf - 0.06, zf, C.TRIM_DARK)]
    body = [(o[0], o[1], max(o[2], base_top), o[3], o[4]) for o in ops]
    parts += panel(body, base_top, 2.35, C.WALL_DARK)
    y = base_top
    while y < 2.3:                                                               # ashlar courses
        h = min(0.42, 2.35 - y)
        block = [o for o in ops if o[2] - 0.08 < y + h and opening_top(o) + 0.1 > y]
        for a, b in free_spans(block, margin=0.08):
            parts += stone_row(a, b, y, y + h, zf, rng, [C.WALL, C.WALL, C.WALL, C.TRIM], (0.008, 0.02), 0.55, 0.85, 0.018)
        y += h
    # entablature: architrave, frieze with triglyphs, dentils, cornice
    parts += [slab(X0, X1, 2.35, 2.55, zf - 0.04, WALL_T / 2, C.TRIM),
              slab(X0, X1, 2.48, 2.5, zf - 0.05, zf, C.TRIM_DARK),
              slab(X0, X1, 2.55, 2.78, zf - 0.01, WALL_T / 2, C.WALL)]
    for k in range(5):
        xx = X0 + 0.1 + k * (X1 - X0 - 0.2) / 4
        parts.append(slab(xx - 0.06, xx + 0.06, 2.56, 2.77, zf - 0.04, zf, C.TRIM))
        for g in (-0.03, 0.0, 0.03):
            parts.append(slab(xx + g - 0.008, xx + g + 0.008, 2.58, 2.75, zf - 0.046, zf - 0.04, C.TRIM_DARK))
    for k in range(4):                                                           # painted metopes
        xx = X0 + 0.1 + (k + 0.5) * (X1 - X0 - 0.2) / 4
        parts.append(icosphere(0.05, 0, C.ACCENT).scale(1, 1, 0.3).move(xx, 2.665, zf - 0.015))
    for xx in np.linspace(X0 + 0.04, X1 - 0.04, 16):
        parts.append(slab(xx - 0.025, xx + 0.025, 2.78, 2.84, zf - 0.08, zf, C.TRIM))
    parts += [slab(X0, X1, 2.84, 3.0, zf - 0.14, WALL_T / 2, C.TRIM), slab(X0, X1, 2.84, 2.87, zf - 0.15, zf, C.TRIM_DARK)]
    for o in ops:
        x0, x1, oy0, oy1, arched = o
        top = opening_top(o)
        yl = max(oy0, base_top)
        # moulded architrave frame
        parts += jambs(o, 0.07, zf - 0.03, 0.06, C.TRIM, y_lo=yl)
        parts += arch_band(o, 0.0, 0.08, zf - 0.03, 0.06, C.TRIM, seg=10)
        if arched:                                                               # keystone
            parts.append(slab(-0.05 + (x0 + x1) / 2, 0.05 + (x0 + x1) / 2, top - 0.02, top + 0.14, zf - 0.07, zf, C.TRIM))
        if kind in ("window", "window2"):
            parts += glass_window(o, z=0.0)
            parts.append(slab(x0 - 0.12, x1 + 0.12, oy0 - 0.08, oy0, zf - 0.12, zf + 0.02, C.TRIM))
            for xx in (x0 - 0.06, x1 + 0.06):                                    # little consoles
                parts.append(slab(xx - 0.035, xx + 0.035, oy0 - 0.22, oy0 - 0.08, zf - 0.09, zf, C.TRIM))
            if kind == "window":
                parts += _pediment(x0 - 0.14, x1 + 0.14, top + 0.08, 0.2, zf, 0.08)
            # wooden shutters folded back
            for a, b in ((x0 - 0.3, x0 - 0.09), (x1 + 0.09, x1 + 0.3)):
                if a > X0 and b < X1:
                    parts.append(slab(a, b, oy0, min(oy1, 2.3), zf - 0.04, zf, C.DOOR))
                    for yy in np.linspace(oy0 + 0.1, min(oy1, 2.3) - 0.1, 6):
                        parts.append(slab(a + 0.02, b - 0.02, yy - 0.01, yy + 0.01, zf - 0.05, zf - 0.04, C.TRIM_DARK))
        elif kind in ("door", "door_double"):
            parts += plank_door(o, 0.0, double=(kind == "door_double"))
            for xx in ((x0 + x1) / 2 - 0.12, (x0 + x1) / 2 + 0.12):
                parts.append(cylinder(0.05, 0.05, 0.015, 8, C.ACCENT_DARK).rot("x", -90).move(xx, 1.1, -0.04))
            if kind == "door":
                parts += _pediment(x0 - 0.22, x1 + 0.22, top + 0.08, 0.26, zf, 0.12)
                for xx in (x0 - 0.13, x1 + 0.13):
                    parts.append(slab(xx - 0.05, xx + 0.05, top - 0.2, top + 0.08, zf - 0.13, zf, C.TRIM))
            else:                                                                # flanking columns
                for xx in (x0 - 0.2, x1 + 0.2):
                    parts.append(_column(xx, base_top if ground else BEAM_H, 2.33, zf - 0.12, 0.075))
            if ground:
                parts.append(slab(x0 - 0.1, x1 + 0.1, 0.3, 0.45, zf - 0.32, zf, C.TRIM))
        elif kind == "shop":                                                     # taberna
            parts.append(slab(x0, x1, oy0, oy1, 0.03, 0.05, C.TRIM_DARK))
            parts.append(slab(x0 - 0.04, x1 + 0.04, oy0 - 0.08, oy0, zf - 0.4, zf + 0.04, C.TRIM))
            parts.append(slab(x0, x1, base_top if ground else BEAM_H, oy0 - 0.08, zf - 0.32, zf - 0.26, C.WALL))
            for k in range(4):
                parts.append(amphora(x0 + 0.18 + k * (x1 - x0 - 0.36) / 3, oy0, zf - 0.2, 0.7,
                                     C.ROOF if k % 2 else C.ROOF_DARK))
            if ground:
                parts.append(amphora(x0 - 0.0, base_top, zf - 0.55, 1.1, C.ROOF))
            parts.append(slab(x0, x1, oy1 + 0.04, oy1 + 0.16, zf - 0.04, zf - 0.02, C.ACCENT))
            parts += awning(x0 - 0.05, x1 + 0.05, 2.33, 0.6, zf - 0.04, C.ACCENT, C.CREAM)
        elif kind == "balcony":
            parts += glass_window((x0 + 0.04, x1 - 0.04, oy0 + 1.0, oy1 - 0.05, False), z=0.0)
            parts.append(slab(x0, x1, oy0 + 0.02, oy0 + 1.0, -0.03, 0.03, C.DOOR))
            d = 0.6
            bx0, bx1 = x0 - 0.3, x1 + 0.3
            parts.append(slab(bx0, bx1, BEAM_H - 0.1, BEAM_H + 0.02, zf - d, zf, C.TRIM))
            for xx in (bx0 + 0.08, bx1 - 0.08):
                parts.append(prism([(0, 0), (0.5, 0), (0, -0.4)], -0.05, 0.05, C.TRIM).rot("y", 90).move(xx, BEAM_H - 0.1, zf))
            for xx in np.linspace(bx0 + 0.06, bx1 - 0.06, 9):
                parts.append(lathe([(0.0, 0), (0.035, 0), (0.05, 0.12), (0.025, 0.3), (0.04, 0.55), (0.03, 0.6), (0.0, 0.6)], 6,
                                   C.TRIM).move(xx, BEAM_H + 0.02, zf - d + 0.05))
            parts.append(slab(bx0, bx1, BEAM_H + 0.62, BEAM_H + 0.72, zf - d, zf - d + 0.11, C.TRIM))
            for xx in (bx0 + 0.03, bx1 - 0.03):
                parts.append(slab(xx - 0.035, xx + 0.035, BEAM_H, BEAM_H + 0.72, zf - d, zf, C.TRIM))
            parts.append(slab(bx0 + 0.04, bx1 - 0.04, BEAM_H + 0.72, BEAM_H + 0.74, zf - d + 0.02, zf - d + 0.09, C.TRIM_DARK))
    if kind == "plain":
        if ground:                                                               # niche with an urn
            n = (-0.25, 0.25, 0.95, 1.55, True)
            parts.append(fill(n, zf - 0.006, zf, C.WALL_DARK))
            parts += arch_band(n, 0.0, 0.05, zf - 0.02, 0.04, C.TRIM, seg=10)
            parts.append(slab(-0.32, 0.32, 0.9, 0.97, zf - 0.12, zf, C.TRIM))
            parts.append(amphora(0, 0.97, zf - 0.08, 0.95, C.ACCENT_DARK))
        else:                                                                    # fresco panel
            parts.append(slab(-0.5, 0.5, 0.9, 1.9, zf - 0.03, zf, C.TRIM))
            parts.append(slab(-0.44, 0.44, 0.96, 1.84, zf - 0.035, zf - 0.03, C.ACCENT))
            parts.append(slab(-0.36, 0.36, 1.04, 1.76, zf - 0.04, zf - 0.035, C.CREAM))
            parts.append(icosphere(0.12, 1, C.LEAF).scale(1, 1, 0.2).move(-0.12, 1.35, zf - 0.045))
            parts.append(icosphere(0.08, 1, C.ACCENT_DARK).scale(1, 1, 0.2).move(0.15, 1.28, zf - 0.045))
    return parts


# =============================================================== family: brick
def brick_rows(spans_fn, y0, y1, z, rng, h=0.14, L=0.3, color=C.WALL, margin=0.08):
    parts, y, row = [], y0, 0
    while y < y1 - 0.03:
        hh = min(h, y1 - y)
        for a, b in spans_fn(y, y + hh, margin):
            x = a - (L / 2 if row % 2 else 0)
            while x < b - 0.01:
                xa, xb = max(a, x), min(b, x + L)
                if xb - xa > 0.04:
                    parts.append(slab(xa + 0.012, xb - 0.012, y + 0.012, y + hh - 0.012, z - rng.uniform(0.012, 0.03), z + 0.01, color))
                x += L
        y += hh; row += 1
    return parts


def _brick(kind, ground, ops, rng):
    parts = []
    zf = OUT
    if ground:
        base_top = 0.55
        doorish = [o for o in ops if o[2] <= 0.01]
        for a, b in free_spans(doorish):
            parts.append(slab(a, b, 0, base_top, zf - 0.03, WALL_T / 2, C.PLINTH))
            parts += stone_row(a, b, 0.0, 0.3, zf - 0.03, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.02, 0.05), 0.4, 0.6, 0.03)
            parts += stone_row(a, b, 0.3, base_top - 0.06, zf - 0.03, rng, [C.PLINTH, C.STONE], (0.02, 0.05), 0.4, 0.6, 0.03)
            parts.append(slab(a, b, base_top - 0.06, base_top, zf - 0.09, zf, C.TRIM))
    else:
        base_top = 0.16
        parts += [slab(X0, X1, 0, 0.16, zf - 0.06, WALL_T / 2, C.TRIM), slab(X0, X1, 0.12, 0.16, zf - 0.08, zf, C.TRIM_DARK)]
    body = [(o[0], o[1], max(o[2], base_top), o[3], o[4]) for o in ops]
    parts += panel(body, base_top, 2.62, C.WALL_DARK)

    def spans(ya, yb, margin):
        block = [o for o in ops if o[2] - 0.02 < yb and opening_top(o) + 0.16 > ya]
        return free_spans(block, margin=margin)
    parts += brick_rows(spans, base_top, 2.62, zf, rng, margin=0.13 if kind != "shop" else 0.02)
    # corbelled cornice: dentil bricks, projecting course, stone coping
    for xx in np.arange(X0 + 0.05, X1 - 0.03, 0.17):
        parts.append(slab(xx, xx + 0.09, 2.6, 2.68, zf - 0.07, zf, C.WALL))
    parts += [slab(X0, X1, 2.68, 2.82, zf - 0.1, WALL_T / 2, C.WALL), slab(X0, X1, 2.62, 2.68, zf - 0.02, WALL_T / 2, C.WALL_DARK),
              slab(X0, X1, 2.82, 3.0, zf - 0.14, WALL_T / 2, C.TRIM)]
    for o in ops:
        x0, x1, oy0, oy1, arched = o
        top = opening_top(o)
        yl = max(oy0, base_top)
        if kind != "shop":
            # soldier-course arch with keystone, stone sill, reveal
            parts += arch_band(o, 0.0, 0.14, zf - 0.02, 0.05, C.WALL, alternate=C.TRIM, seg=9)
            parts.append(slab((x0 + x1) / 2 - 0.06, (x0 + x1) / 2 + 0.06, top - 0.02, top + 0.2, zf - 0.07, zf, C.TRIM))
            for xx in (x0 - 0.13, x1):
                for k, yy in enumerate(np.arange(yl, oy1, 0.28)):
                    w = 0.13 if k % 2 == 0 else 0.08
                    a = xx if xx > x0 else xx + 0.13 - w
                    parts.append(slab(a, a + w, yy + 0.012, min(oy1, yy + 0.28) - 0.012, zf - 0.045, zf, C.TRIM))
        if kind in ("window", "window2"):
            parts.append(fill(o, 0.0, 0.02, C.GLASS))
            parts.append(slab(x0 - 0.1, x1 + 0.1, oy0 - 0.09, oy0, zf - 0.11, zf + 0.02, C.TRIM))
            # white sash: frame, meeting rail, glazing bars
            parts += jambs(o, -0.03, -0.015, 0.03, C.CREAM)
            parts += [slab(x0, x1, oy0, oy0 + 0.05, -0.03, 0.0, C.CREAM),
                      slab(x0, x1, (oy0 + oy1) / 2 - 0.025, (oy0 + oy1) / 2 + 0.025, -0.035, 0.0, C.CREAM)]
            parts += lattice((x0, x1, oy0, oy1, arched), -0.02, (x1 - x0) / 2, (oy1 - oy0) / 4, C.CREAM, w=0.02, d=0.02)
            parts += arch_band((x0, x1, oy0, oy1, arched), -0.03, 0.04, -0.015, 0.03, C.CREAM)
            if not ground and kind == "window":                                  # wrought-iron flower rail
                parts.append(slab(x0 - 0.06, x1 + 0.06, oy0 + 0.25, oy0 + 0.27, zf - 0.2, zf - 0.18, C.METAL))
                for xx in np.linspace(x0 - 0.04, x1 + 0.04, 7):
                    parts.append(slab(xx - 0.008, xx + 0.008, oy0, oy0 + 0.26, zf - 0.2, zf - 0.185, C.METAL))
                parts += flower_pots(x0, x1, oy0, zf - 0.1, rng, n=3)
        elif kind in ("door", "door_double"):
            fan = oy1 - 0.42
            parts.append(fill((x0, x1, fan, oy1, arched), -0.01, 0.01, C.GLASS))
            parts.append(slab(x0, x1, fan - 0.06, fan, -0.04, 0.0, C.CREAM))
            for xx in np.linspace(x0, x1, 5)[1:-1]:
                parts.append(slab(xx - 0.012, xx + 0.012, fan, _top_at(o, xx), -0.03, -0.01, C.CREAM))
            leaves = [(x0, x1)] if kind == "door" else [(x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)]
            for a, b in leaves:
                parts.append(slab(a + 0.005, b - 0.005, 0.02, fan - 0.06, -0.03, 0.03, C.DOOR))
                for (pa, pb) in ((0.15, 0.85), (1.0, fan - 0.18)):              # raised panels
                    for c0, c1 in ((a + 0.07, (a + b) / 2 - 0.03), ((a + b) / 2 + 0.03, b - 0.07)) if b - a > 0.5 else ((a + 0.07, b - 0.07),):
                        parts.append(slab(c0, c1, pa, pb, -0.05, -0.03, C.ACCENT_DARK))
                        parts.append(slab(c0 + 0.03, c1 - 0.03, pa + 0.03, pb - 0.03, -0.058, -0.05, C.DOOR))
                hx = b - 0.08 if kind == "door" else (b - 0.06 if a < (x0 + x1) / 2 - 0.01 else a + 0.06)
                parts.append(icosphere(0.03, 0, C.FLOWER_YELLOW).move(hx, 1.05, -0.07))
            if ground:
                parts += [slab(x0 - 0.2, x1 + 0.2, 0.3, 0.42, zf - 0.32, zf, C.TRIM),
                          slab(x0 - 0.3, x1 + 0.3, 0.14, 0.3, zf - 0.6, zf, C.PLINTH),
                          slab(x0 - 0.4, x1 + 0.4, -0.04, 0.14, zf - 0.88, zf, C.PLINTH)]
                parts.append(slab(x1 + 0.2, x1 + 0.34, 1.65, 1.77, zf - 0.03, zf, C.PAPER))      # house number
                parts.append(slab(x1 + 0.23, x1 + 0.31, 1.68, 1.74, zf - 0.035, zf - 0.03, C.ACCENT_DARK))
        elif kind == "shop":                                                     # shop front
            parts.append(slab(x0, x1, oy0, oy1, -0.01, 0.01, C.GLASS))
            parts.append(slab(x0 - 0.06, x1 + 0.06, oy0 - 0.06, oy0, -0.08, 0.02, C.ACCENT_DARK))
            parts.append(slab(x0, x1, base_top if ground else 0.16, oy0 - 0.06, zf - 0.04, zf + 0.02, C.ACCENT))
            for c0, c1 in ((x0 + 0.06, -0.04), (0.04, x1 - 0.06)):
                parts.append(slab(c0, c1, (base_top if ground else 0.16) + 0.07, oy0 - 0.13, zf - 0.06, zf - 0.04, C.ACCENT_DARK))
            for xx in np.linspace(x0, x1, 4)[1:-1]:
                parts.append(slab(xx - 0.025, xx + 0.025, oy0, oy1, -0.04, 0.0, C.ACCENT))
            parts.append(slab(x0, x1, oy1 - 0.4, oy1 - 0.37, -0.04, 0.0, C.ACCENT))
            for xx in (x0 - 0.06, x1 + 0.06):                                    # pilasters
                parts.append(slab(xx - 0.07, xx + 0.07, 0, oy1 + 0.45, zf - 0.08, zf, C.ACCENT))
                parts.append(slab(xx - 0.09, xx + 0.09, oy1 + 0.38, oy1 + 0.48, zf - 0.11, zf, C.ACCENT_DARK))
            parts.append(slab(x0 - 0.1, x1 + 0.1, oy1, oy1 + 0.42, zf - 0.09, zf, C.ACCENT))   # fascia
            parts.append(slab(x0 - 0.12, x1 + 0.12, oy1 + 0.42, oy1 + 0.48, zf - 0.13, zf, C.ACCENT_DARK))
            for k in range(7):                                                   # gilt letters
                xx = -0.5 + k * 1.0 / 6
                parts.append(slab(xx - 0.045, xx + 0.045, oy1 + 0.1, oy1 + 0.3, zf - 0.1, zf - 0.09, C.FLOWER_YELLOW))
            for k in range(5):                                                   # goods in the window
                xx = x0 + 0.15 + k * (x1 - x0 - 0.3) / 4
                col = (C.PAPER, C.ROOF, C.CREAM, C.LEAF, C.CLOTH)[k]
                parts.append(slab(xx - 0.07, xx + 0.07, oy0, oy0 + rng.uniform(0.12, 0.3), 0.03, 0.12, col))
            parts += awning(x0, x1, oy1 - 0.02, 0.55, zf - 0.09, C.CLOTH, C.CREAM)
        elif kind == "balcony":
            parts += glass_window((x0 + 0.04, x1 - 0.04, oy0 + 1.0, oy1, arched), z=0.0)
            parts.append(slab(x0, x1, oy0 + 0.02, oy0 + 1.0, -0.03, 0.03, C.DOOR))
            parts += _balcony(o, BEAM_H, zf, "iron", rng)
    if kind == "plain":
        parts.append(cylinder(0.045, 0.045, 3.0, 6, C.METAL).move(0.68, 0, zf - 0.1))       # cast-iron downpipe
        for yy in (0.7, 1.6, 2.5):
            parts.append(slab(0.62, 0.74, yy, yy + 0.04, zf - 0.15, zf, C.METAL))
        if ground:                                                               # faded painted advert
            parts.append(slab(-0.6, 0.45, 1.0, 2.0, zf - 0.035, zf - 0.025, C.PAPER))
            parts.append(slab(-0.52, 0.37, 1.65, 1.85, zf - 0.04, zf - 0.035, C.ACCENT))
            for k in range(3):
                parts.append(slab(-0.5, 0.2 - k * 0.15, 1.2 + k * 0.13, 1.27 + k * 0.13, zf - 0.04, zf - 0.035, C.ACCENT_DARK))
        else:                                                                    # wall anchor plates
            for xx in (-0.5, 0.2):
                parts.append(slab(xx - 0.02, xx + 0.02, 1.8, 2.2, zf - 0.04, zf, C.METAL))
                parts.append(slab(xx - 0.08, xx + 0.08, 1.98, 2.02, zf - 0.05, zf - 0.03, C.METAL))
    return parts


# ============================================================== family: modern
def _modern(kind, ground, ops, rng):
    parts = []
    zf = OUT
    if ground:
        base_top = 0.3
        doorish = [o for o in ops if o[2] <= 0.01]
        for a, b in free_spans(doorish):
            parts.append(slab(a, b, 0, base_top, zf + 0.01, WALL_T / 2, C.PLINTH))
    else:
        base_top = 0.22
        parts.append(slab(X0, X1, 0, 0.22, zf - 0.03, WALL_T / 2, C.WALL_DARK))
    body = [(o[0], o[1], max(o[2], base_top), o[3], o[4]) for o in ops]
    parts += panel(body, base_top, 2.86, C.WALL, z0=zf)
    for a, b in free_spans([o for o in ops if o[2] < 1.6 < o[3]], margin=0.0):  # panel joints
        parts.append(slab(a, b, 1.59, 1.6, zf - 0.004, zf, C.WALL_DARK))
    if not any(o[0] < 0 < o[1] for o in ops):
        parts.append(slab(-0.005, 0.005, base_top, 2.86, zf - 0.004, zf, C.WALL_DARK))
    parts.append(slab(X0, X1, 2.86, 3.0, zf - 0.04, WALL_T / 2, C.TRIM_DARK))
    for o in ops:
        x0, x1, oy0, oy1, _ = o
        yl = max(oy0, base_top)
        parts += [slab(x0, x0 + 0.045, yl, oy1, -0.03, 0.02, C.TRIM), slab(x1 - 0.045, x1, yl, oy1, -0.03, 0.02, C.TRIM),
                  slab(x0, x1, oy1 - 0.045, oy1, -0.03, 0.02, C.TRIM)]
        if kind in ("window", "window2"):
            parts.append(slab(x0, x1, yl, oy1, -0.01, 0.01, C.GLASS))
            parts.append(slab(x0, x1, yl, yl + 0.045, -0.03, 0.02, C.TRIM))
            n = 2 if kind == "window" else 3
            for k in range(1, n):
                xx = x0 + (x1 - x0) * k / n
                parts.append(slab(xx - 0.02, xx + 0.02, yl, oy1, -0.03, 0.0, C.TRIM))
            parts.append(slab(x0 - 0.03, x1 + 0.03, yl - 0.03, yl, zf - 0.07, zf + 0.02, C.TRIM_DARK))   # alu sill
            parts.append(slab(x0 - 0.02, x1 + 0.02, oy1, oy1 + 0.14, zf - 0.07, zf, C.TRIM_DARK))       # blind box
            drop = rng.uniform(0.15, 0.6) if kind == "window" else 0.0
            if drop > 0:
                parts.append(slab(x0 + 0.04, x1 - 0.04, oy1 - drop, oy1, zf - 0.04, zf - 0.03, C.WALL_DARK))
                for yy in np.arange(oy1 - drop + 0.04, oy1, 0.06):
                    parts.append(slab(x0 + 0.04, x1 - 0.04, yy, yy + 0.008, zf - 0.045, zf - 0.04, C.TRIM_DARK))
            if kind == "window2" and not ground:                                 # glass Juliet balcony
                parts.append(slab(x0 + 0.05, x1 - 0.05, 0.3, 1.05, zf - 0.08, zf - 0.065, C.GLASS))
                parts.append(slab(x0 + 0.03, x1 - 0.03, 1.05, 1.09, zf - 0.09, zf - 0.055, C.METAL))
        elif kind in ("door", "door_double"):
            parts.append(slab(x0 + 0.04, x1 - 0.04, 0.0, oy1 - 0.04, -0.01, 0.01, C.GLASS))
            leaves = [(x0, x1)] if kind == "door" else [(x0, (x0 + x1) / 2), ((x0 + x1) / 2, x1)]
            for a, b in leaves:
                parts += [slab(a + 0.04, a + 0.1, 0, oy1 - 0.04, -0.03, 0.0, C.TRIM), slab(b - 0.1, b - 0.04, 0, oy1 - 0.04, -0.03, 0.0, C.TRIM),
                          slab(a + 0.04, b - 0.04, 0, 0.12, -0.03, 0.0, C.TRIM)]
                hx = b - 0.16 if kind == "door" else ((x0 + x1) / 2 - 0.08 if a < (x0 + x1) / 2 - 0.01 else (x0 + x1) / 2 + 0.08)
                parts.append(slab(hx - 0.015, hx + 0.015, 0.7, 1.5, -0.09, -0.06, C.METAL))
                parts.append(slab(hx - 0.012, hx + 0.012, 0.75, 0.78, -0.06, -0.03, C.METAL))
                parts.append(slab(hx - 0.012, hx + 0.012, 1.42, 1.45, -0.06, -0.03, C.METAL))
            if ground:
                dd = 0.9 if kind == "door" else 1.1                              # cantilever canopy
                parts.append(slab(x0 - 0.25, x1 + 0.25, oy1 + 0.12, oy1 + 0.22, zf - dd, zf, C.WALL_DARK))
                parts.append(slab(x0 - 0.25, x1 + 0.25, oy1 + 0.22, oy1 + 0.25, zf - dd, zf, C.TRIM_DARK))
                for xx in (x0 + 0.1, x1 - 0.1):
                    parts.append(slab(xx - 0.05, xx + 0.05, oy1 + 0.11, oy1 + 0.12, zf - dd * 0.5 - 0.05, zf - dd * 0.5 + 0.05, C.LAMP))
                parts.append(slab(x0 - 0.05, x1 + 0.05, -0.04, 0.05, zf - 0.7, zf, C.PLINTH))
                parts += [slab(x1 + 0.12, x1 + 0.3, 1.2, 1.5, zf - 0.04, zf, C.TRIM),   # bell panel + letterbox
                          slab(x1 + 0.15, x1 + 0.27, 1.35, 1.45, zf - 0.045, zf - 0.04, C.LAMP),
                          slab(x1 + 0.12, x1 + 0.34, 0.85, 1.1, zf - 0.07, zf, C.TRIM_DARK),
                          slab(x1 + 0.15, x1 + 0.31, 1.02, 1.04, zf - 0.075, zf - 0.07, C.METAL)]
        elif kind == "shop":
            parts.append(slab(x0, x1, yl, oy1, -0.01, 0.01, C.GLASS))
            for xx in np.linspace(x0, x1, 4)[1:-1]:
                parts.append(slab(xx - 0.02, xx + 0.02, yl, oy1, -0.03, 0.0, C.TRIM))
            parts.append(slab(x0, x1, yl, yl + 0.05, -0.03, 0.02, C.TRIM))
            parts.append(slab(x0 - 0.05, x1 + 0.05, oy1 + 0.08, oy1 + 0.48, zf - 0.12, zf, C.TRIM_DARK))   # light box
            parts.append(slab(x0, x1, oy1 + 0.12, oy1 + 0.44, zf - 0.125, zf - 0.12, C.LAMP))
            for k in range(6):
                xx = -0.55 + k * 1.1 / 5
                parts.append(slab(xx - 0.06, xx + 0.06, oy1 + 0.18, oy1 + 0.38, zf - 0.13, zf - 0.125, C.ACCENT))
            for k in range(4):                                                   # display stands
                xx = x0 + 0.25 + k * (x1 - x0 - 0.5) / 3
                parts.append(slab(xx - 0.12, xx + 0.12, yl, yl + 0.35 + 0.15 * (k % 2), 0.05, 0.25, C.WALL_DARK))
                parts.append(slab(xx - 0.08, xx + 0.08, yl + 0.35 + 0.15 * (k % 2), yl + 0.55 + 0.15 * (k % 2), 0.08, 0.2,
                                  (C.ACCENT, C.CLOTH, C.PAPER, C.LEAF)[k]))
        elif kind == "balcony":
            parts.append(slab(x0 + 0.04, x1 - 0.04, oy0, oy1 - 0.04, -0.01, 0.01, C.GLASS))
            parts.append(slab(-0.02, 0.02, oy0, oy1 - 0.04, -0.03, 0.0, C.TRIM))
            d = 1.0
            bx0, bx1 = X0 - 0.1, X1 + 0.1
            parts.append(slab(bx0, bx1, 0.02, BEAM_H + 0.02, zf - d, zf, C.WALL_DARK))
            parts.append(slab(bx0 + 0.03, bx1 - 0.03, BEAM_H + 0.05, BEAM_H + 0.95, zf - d + 0.02, zf - d + 0.04, C.GLASS))
            parts.append(slab(bx0, bx1, BEAM_H + 0.95, BEAM_H + 1.0, zf - d, zf - d + 0.06, C.METAL))
            for xx in (bx0 + 0.15, bx1 - 0.15):
                parts.append(slab(xx - 0.02, xx + 0.02, BEAM_H, BEAM_H + 0.95, zf - d + 0.04, zf - d + 0.07, C.METAL))
            parts.append(slab(-0.55, -0.15, BEAM_H + 0.02, BEAM_H + 0.32, zf - d + 0.1, zf - d + 0.35, C.TRIM_DARK))   # planter
            for k in range(3):
                parts.append(icosphere(0.12, 1, C.LEAF).scale(1, 0.9, 1).move(-0.5 + k * 0.15, BEAM_H + 0.4, zf - d + 0.22))
            parts.append(lathe([(0.12, 0), (0.15, 0.3), (0.0, 0.3)], 7, C.WALL_DARK).move(0.5, BEAM_H + 0.02, zf - d + 0.3))
            parts.append(icosphere(0.18, 1, C.LEAF_DARK).scale(0.8, 1.4, 0.8).move(0.5, BEAM_H + 0.55, zf - d + 0.3))
    if kind == "plain":
        if not ground:                                                           # AC unit on brackets
            parts.append(slab(-0.4, 0.2, 0.9, 1.45, zf - 0.32, zf - 0.06, C.CREAM))
            parts.append(cylinder(0.19, 0.19, 0.01, 10, C.METAL).rot("x", -90).move(-0.17, 1.17, zf - 0.325))
            for k in range(4):
                parts.append(slab(-0.36, 0.0, 0.98 + k * 0.11, 0.99 + k * 0.11, zf - 0.335, zf - 0.325, C.TRIM_DARK))
            for xx in (-0.35, 0.15):
                parts.append(slab(xx - 0.02, xx + 0.02, 0.85, 0.9, zf - 0.34, zf, C.METAL))
        else:
            parts.append(slab(-0.6, 0.6, 0.3, 0.75, zf - 0.45, zf, C.TRIM_DARK))                   # planter bench
            parts.append(slab(-0.57, 0.57, 0.7, 0.74, zf - 0.42, zf - 0.03, C.SOIL))
            for k in range(5):
                parts.append(icosphere(0.13, 1, (C.LEAF, C.LEAF_DARK, C.LEAF_LIGHT)[k % 3]).move(-0.48 + k * 0.24, 0.85, zf - 0.22))
        parts.append(slab(0.66, 0.72, 0, 3.0, zf - 0.08, zf, C.TRIM_DARK))                         # rain pipe
    return parts


# ============================================================== family: bamboo
def _bamboo_poles(spans_y, y0, y1, z, rng, step=0.1, r=0.045):
    parts = []
    for x in np.arange(X0 + step / 2, X1, step):
        for ya, yb in spans_y(x, y0, y1):
            if yb - ya < 0.05:
                continue
            col = C.WALL if rng.random() < 0.75 else C.WALL_DARK
            parts.append(cylinder(r, r, yb - ya, 5, col, phase=rng.uniform(0, 1)).move(x, ya, z))
            yy = ya + rng.uniform(0.25, 0.5)
            while yy < yb - 0.1:                                                 # nodes
                parts.append(cylinder(r * 1.15, r * 1.15, 0.03, 5, C.WALL_DARK).move(x, yy, z))
                yy += rng.uniform(0.45, 0.7)
    return parts


def _bamboo(kind, ground, ops, rng):
    parts = []
    zf = OUT
    if ground:                                                                   # stilts and floor beam
        base_top = 0.55
        doorish = [o for o in ops if o[2] <= 0.01]
        parts.append(slab(X0, X1, 0, base_top, 0.0, 0.06, C.TRIM_DARK))
        for xx in np.linspace(X0 + 0.15, X1 - 0.15, 4):
            parts.append(cylinder(0.06, 0.06, base_top, 6, C.TRIM).move(xx, 0, zf + 0.02))
            parts.append(slab(xx - 0.09, xx + 0.09, 0, 0.08, zf - 0.07, zf + 0.11, C.STONE))
        parts.append(pole(X0, base_top - 0.07, zf - 0.02, X1, base_top - 0.07, zf - 0.02, 0.07, C.TRIM, 6))
    else:
        base_top = 0.14
        parts.append(pole(X0, 0.07, zf - 0.02, X1, 0.07, zf - 0.02, 0.07, C.TRIM, 6))
    body = [(o[0], o[1], max(o[2], base_top), o[3], o[4]) for o in ops]
    parts += panel(body, base_top, 2.78, C.WALL_DARK, z0=zf + 0.04)

    def spans_y(x, y0, y1):
        cuts = sorted((max(o[2], y0) - 0.03, opening_top(o) + 0.03) for o in ops if o[0] - 0.04 < x < o[1] + 0.04)
        out, cur = [], y0
        for a, b in cuts:
            if a > cur:
                out.append((cur, a))
            cur = max(cur, b)
        if cur < y1:
            out.append((cur, y1))
        return out
    parts += _bamboo_poles(spans_y, base_top, 2.78, zf + 0.04, rng)
    for yy in (1.0, 2.3):                                                        # lashed cross poles
        for a, b in free_spans([o for o in ops if o[2] < yy < opening_top(o)]):
            parts.append(pole(a, yy, zf - 0.03, b, yy, zf - 0.03, 0.04, C.TRIM, 5))
            for xx in np.arange(a + 0.15, b - 0.05, 0.4):
                parts.append(cylinder(0.05, 0.05, 0.04, 5, C.CREAM).rot("z", 90).move(xx + 0.02, yy, zf - 0.03))
    parts.append(pole(X0 - 0.02, 2.88, zf - 0.04, X1 + 0.02, 2.88, zf - 0.04, 0.11, C.TRIM, 7))
    parts.append(slab(X0, X1, 2.78, 3.0, zf + 0.02, WALL_T / 2, C.TRIM))
    for o in ops:
        x0, x1, oy0, oy1, _ = o
        yl = max(oy0, base_top)
        parts += [pole(x0 - 0.04, yl, zf - 0.03, x0 - 0.04, oy1 + 0.05, zf - 0.03, 0.04, C.TRIM),
                  pole(x1 + 0.04, yl, zf - 0.03, x1 + 0.04, oy1 + 0.05, zf - 0.03, 0.04, C.TRIM),
                  pole(x0 - 0.12, oy1 + 0.04, zf - 0.04, x1 + 0.12, oy1 + 0.04, zf - 0.04, 0.04, C.TRIM)]
        if kind in ("window", "window2"):
            parts.append(slab(x0, x1, oy0, oy1, 0.05, 0.07, C.TRIM_DARK))
            parts.append(pole(x0 - 0.12, oy0 - 0.03, zf - 0.04, x1 + 0.12, oy0 - 0.03, zf - 0.04, 0.04, C.TRIM))
            for k, ob in enumerate([o]):
                drop = (oy1 - oy0) * rng.uniform(0.25, 0.6)
                parts.append(slab(x0 + 0.02, x1 - 0.02, oy1 - drop, oy1, zf - 0.07, zf - 0.06, C.PAPER))   # mat blind
                for yy in np.arange(oy1 - drop + 0.05, oy1, 0.05):
                    parts.append(slab(x0 + 0.02, x1 - 0.02, yy, yy + 0.008, zf - 0.075, zf - 0.07, C.WALL_DARK))
                parts.append(pole(x0, oy1 - drop, zf - 0.08, x1, oy1 - drop, zf - 0.08, 0.035, C.PAPER))
                for xx in (x0 + 0.1, x1 - 0.1):
                    parts.append(slab(xx - 0.008, xx + 0.008, oy1 - drop, oy1, zf - 0.1, zf - 0.09, C.CREAM))
            if kind == "window" and ground:
                parts.append(slab(x0 - 0.1, x1 + 0.1, oy0 - 0.25, oy0 - 0.05, zf - 0.25, zf - 0.05, C.TRIM))
                parts += flower_pots(x0, x1, oy0 - 0.05, zf - 0.15, rng, n=3)
        elif kind in ("door", "door_double"):
            parts.append(slab(x0, x1, 0, oy1, 0.05, 0.07, C.TRIM_DARK))
            for xx in np.arange(x0 + 0.04, x1 - 0.02, 0.06):                     # bead curtain
                col_seq = (C.ACCENT, C.CREAM, C.CLOTH, C.WALL)
                for k, yy in enumerate(np.arange(max(oy0, base_top) + 0.1, oy1 - 0.05, 0.12)):
                    parts.append(icosphere(0.022, 0, col_seq[(k + int(xx * 50)) % 4]).move(xx, yy, zf - 0.02))
                parts.append(slab(xx - 0.003, xx + 0.003, max(oy0, base_top) + 0.1, oy1, zf - 0.02, zf - 0.016, C.CREAM))
            if kind == "door_double":
                parts.append(slab(x0 + 0.02, x0 + 0.3, base_top, oy1 - 0.05, zf - 0.12, zf - 0.1, C.CLOTH))
            if ground:                                                           # bamboo steps
                for k, (yy, dd) in enumerate(((0.38, 0.35), (0.2, 0.6), (0.02, 0.85))):
                    parts.append(pole(x0 - 0.05, yy, zf - dd, x1 + 0.05, yy, zf - dd, 0.06, C.TRIM, 6))
                for xx in (x0 - 0.05, x1 + 0.05):
                    parts.append(pole(xx, 0.0, zf - 0.95, xx, base_top, zf - 0.1, 0.045, C.TRIM_DARK))
        elif kind == "shop":
            parts.append(slab(x0, x1, oy0, oy1, 0.05, 0.07, C.TRIM_DARK))
            parts.append(slab(x0 - 0.05, x1 + 0.05, oy0 - 0.08, oy0, zf - 0.4, zf + 0.04, C.TRIM))
            for k in range(4):                                                   # bananas, coconuts, fruit
                xx = x0 + 0.18 + k * (x1 - x0 - 0.36) / 3
                if k % 2 == 0:
                    for q in range(5):
                        parts.append(cylinder(0.025, 0.02, 0.16, 5, C.FLOWER_YELLOW).rot("z", 70 - q * 12).move(xx - 0.05 + q * 0.025, oy0 + 0.03, zf - 0.2))
                else:
                    for q in range(3):
                        parts.append(icosphere(0.06, 1, C.SOIL if k == 1 else C.ACCENT).move(xx - 0.06 + q * 0.06, oy0 + 0.06, zf - 0.2 + (q % 2) * 0.05))
            parts += awning(x0 - 0.1, x1 + 0.1, oy1 + 0.45, 0.7, zf - 0.04, C.CLOTH, C.CREAM)
            for k in range(3):                                                   # hanging bunch
                parts.append(icosphere(0.05, 0, C.LEAF_LIGHT).move(-0.1 + k * 0.1, oy1 - 0.15 - (k % 2) * 0.05, zf - 0.15))
        elif kind == "balcony":
            parts.append(slab(x0, x1, oy0, oy1, 0.05, 0.07, C.TRIM_DARK))
            d = 0.7
            bx0, bx1 = X0 - 0.05, X1 + 0.05
            for xx in np.arange(bx0 + 0.04, bx1, 0.09):
                parts.append(pole(xx, BEAM_H - 0.02, zf - 0.02, xx, BEAM_H - 0.02, zf - d, 0.04, C.WALL, 5))
            for xx in np.linspace(bx0 + 0.04, bx1 - 0.04, 5):
                parts.append(pole(xx, BEAM_H, zf - d + 0.04, xx, BEAM_H + 0.9, zf - d + 0.04, 0.035, C.TRIM, 5))
                parts.append(pole(xx, BEAM_H - 0.5, zf - 0.05, xx, BEAM_H - 0.04, zf - d + 0.1, 0.03, C.TRIM_DARK, 5))
            for yy in (BEAM_H + 0.45, BEAM_H + 0.88):
                parts.append(pole(bx0, yy, zf - d + 0.04, bx1, yy, zf - d + 0.04, 0.035, C.WALL, 5))
            for xx in (bx0 + 0.04, bx1 - 0.04):
                parts.append(pole(xx, BEAM_H + 0.88, zf - d + 0.04, xx, BEAM_H + 0.88, zf, 0.035, C.WALL, 5))
    if kind == "plain":                                                          # woven pattern + hanging basket
        parts.append(slab(-0.55, 0.55, 1.4, 1.5, zf - 0.02, zf - 0.005, C.ACCENT))
        for k in range(8):
            xx = -0.5 + k * 1.0 / 7
            parts.append(prism([(xx - 0.05, 1.5), (xx + 0.05, 1.5), (xx, 1.6)], zf - 0.02, zf - 0.005, C.ACCENT_DARK))
        if ground:
            parts.append(lathe([(0.0, 0), (0.12, 0.02), (0.16, 0.12), (0.17, 0.2), (0.0, 0.2)], 7, C.WALL_DARK).move(-0.45, 1.75, zf - 0.22))
            parts.append(slab(-0.455, -0.445, 1.95, 2.4, zf - 0.23, zf - 0.21, C.CREAM))
            for q in range(3):
                parts.append(icosphere(0.05, 0, (C.ACCENT, C.FLOWER_YELLOW, C.LEAF_LIGHT)[q]).move(-0.5 + q * 0.05, 1.96, zf - 0.22))
    return parts


_BUILD = {"oriental": _oriental, "asian": _asian, "classical": _classical, "brick": _brick,
          "modern": _modern, "bamboo": _bamboo}


def wall(family, kind, ground, seed=0):
    rng = np.random.default_rng(seed)
    ops = [tuple(o) for o in OPENINGS[family].get(kind, [])]
    parts = _BUILD[family](kind, ground, ops, rng)
    if ground and family in ("asian", "classical", "brick", "oriental"):
        top = {"asian": 0.42, "classical": 0.15, "brick": 0.55, "oriental": 0.35}[family]
        dz = {"asian": 0.3, "classical": 0.31, "brick": 0.06, "oriental": 0.06}[family]
        for a, b in free_spans([o for o in ops if o[2] <= 0.01]):
            parts += moss(a, b, top, OUT - dz, rng, n=max(1, int((b - a) * 2.5)))
    if family == "classical":
        parts += stains(ops, OUT, C.WALL_DARK)
    return merge(*[p for p in parts if len(p.f)])


# ------------------------------------------------------------------ pillars
def pillar(family, ground=True, top=False, seed=0):
    rng = np.random.default_rng(seed)
    h = TOP_PILLAR if top else STOREY
    Pp = PILLAR / 2
    parts = []
    if family == "oriental":
        parts.append(slab(-Pp - 0.03, Pp + 0.03, 0, h, -Pp - 0.03, Pp + 0.03, C.WALL))
        if ground:
            parts.append(slab(-Pp - 0.05, Pp + 0.05, 0, 0.35, -Pp - 0.05, Pp + 0.05, C.WALL_DARK))
        if not top:
            parts.append(slab(-Pp - 0.05, Pp + 0.05, 2.8, 3.0, -Pp - 0.05, Pp + 0.05, C.WALL))
    elif family == "asian":
        parts.append(cylinder(0.13, 0.12, h, 10, C.TRIM))
        if ground:
            parts.append(slab(-Pp - 0.13, Pp + 0.13, 0, 0.42, -Pp - 0.13, Pp + 0.13, C.PLINTH))
            parts.append(cylinder(0.19, 0.17, 0.12, 10, C.STONE_LIGHT).move(y=0.42))
        else:
            parts.append(cylinder(0.15, 0.15, BEAM_H, 10, C.TRIM_DARK))
        parts.append(cylinder(0.145, 0.145, 0.06, 10, C.ACCENT).move(y=min(h, 2.6) - 0.1))
        if not top:
            parts.append(slab(-0.2, 0.2, 2.62, 2.8, -0.2, 0.2, C.TRIM_DARK))
            parts.append(slab(-0.24, 0.24, 2.8, 3.0, -0.24, 0.24, C.TRIM))
    elif family == "classical":
        parts.append(slab(-Pp - 0.02, Pp + 0.02, 0, h, -Pp - 0.02, Pp + 0.02, C.TRIM))
        for k in range(3):                                                       # pilaster flutes
            x = -0.1 + k * 0.1
            for face in (-1, 1):
                parts.append(slab(x - 0.012, x + 0.012, 0.6 if ground else 0.3, min(h, 2.3), face * (Pp + 0.02) - 0.004, face * (Pp + 0.02) + 0.004, C.TRIM_DARK))
                parts.append(slab(face * (Pp + 0.02) - 0.004, face * (Pp + 0.02) + 0.004, 0.6 if ground else 0.3, min(h, 2.3), x - 0.012, x + 0.012, C.TRIM_DARK))
        if ground:
            for y0, y1, e in ((0, 0.15, 0.3), (0.15, 0.3, 0.2), (0.3, 0.45, 0.1)):
                parts.append(slab(-Pp - e, Pp + e, y0, y1, -Pp - e, Pp + e, C.PLINTH))
        parts.append(slab(-Pp - 0.06, Pp + 0.06, 2.25, 2.35, -Pp - 0.06, Pp + 0.06, C.TRIM_DARK))
        if not top:
            parts.append(slab(-Pp - 0.06, Pp + 0.06, 2.35, 3.0, -Pp - 0.06, Pp + 0.06, C.TRIM))
            parts.append(slab(-Pp - 0.14, Pp + 0.14, 2.84, 3.0, -Pp - 0.14, Pp + 0.14, C.TRIM))
    elif family == "brick":
        parts.append(slab(-Pp, Pp, 0, h, -Pp, Pp, C.WALL_DARK))
        y, k = 0.55 if ground else 0.0, 0
        while y < h - 0.05:
            hh = min(0.14, h - y)
            e = 0.025
            if k % 2:
                parts.append(slab(-Pp - e, Pp + e, y + 0.012, y + hh - 0.012, -Pp - e, Pp - 0.02, C.WALL))
                parts.append(slab(-Pp - e, Pp - 0.02, y + 0.012, y + hh - 0.012, Pp - 0.01, Pp + e, C.WALL))
            else:
                parts.append(slab(-Pp - e, Pp - 0.02, y + 0.012, y + hh - 0.012, -Pp - e, Pp + e, C.WALL))
                parts.append(slab(Pp - 0.01, Pp + e, y + 0.012, y + hh - 0.012, -Pp - e, Pp - 0.02, C.WALL))
            y += hh; k += 1
        if ground:
            parts.append(slab(-Pp - 0.05, Pp + 0.05, 0, 0.55, -Pp - 0.05, Pp + 0.05, C.PLINTH))
        if not top:
            parts.append(slab(-Pp - 0.06, Pp + 0.06, 2.68, 2.82, -Pp - 0.06, Pp + 0.06, C.WALL))
            parts.append(slab(-Pp - 0.1, Pp + 0.1, 2.82, 3.0, -Pp - 0.1, Pp + 0.1, C.TRIM))
    elif family == "modern":
        parts.append(slab(-Pp, Pp, 0, h, -Pp, Pp, C.WALL))
        if ground:
            parts.append(slab(-Pp, Pp, 0, 0.3, -Pp, Pp, C.PLINTH))
        else:
            parts.append(slab(-Pp - 0.03, Pp + 0.03, 0, 0.22, -Pp - 0.03, Pp + 0.03, C.WALL_DARK))
        if not top:
            parts.append(slab(-Pp - 0.04, Pp + 0.04, 2.86, 3.0, -Pp - 0.04, Pp + 0.04, C.TRIM_DARK))
    elif family == "bamboo":
        parts.append(cylinder(0.12, 0.11, h, 7, C.WALL))
        for yy in np.arange(0.4, h - 0.1, 0.62):
            parts.append(cylinder(0.13, 0.13, 0.035, 7, C.WALL_DARK).move(y=yy))
        for yy in (1.0, 2.3):
            parts.append(cylinder(0.135, 0.135, 0.08, 7, C.CREAM).move(y=yy - 0.04))
        if ground:
            parts.append(slab(-0.17, 0.17, 0, 0.1, -0.17, 0.17, C.STONE))
        if not top:
            parts.append(slab(-0.16, 0.16, 2.78, 3.0, -0.16, 0.16, C.TRIM))
    return merge(*parts)


# -------------------------------------------------------------------- ruins
def ruin_wall(family, variant="a", seed=0):
    rng = np.random.default_rng(seed)
    lo, hi, tilt = {"a": (1.0, 1.9, 0.0), "b": (0.6, 1.1, 1.6), "c": (0.5, 0.9, 0.0), "tall": (2.2, 3.6, 1.0)}[variant]
    xs, hs = _jagged(rng, lo, hi, 8, tilt)
    parts = []
    base = {"oriental": 0.35, "asian": 0.42, "classical": 0.45, "brick": 0.55, "modern": 0.3, "bamboo": 0.55}[family]
    # base course as in the intact wall
    if family == "asian":
        parts.append(slab(X0, X1, 0, base, OUT - 0.28, WALL_T / 2, C.PLINTH))
        parts += stone_row(X0, X1, 0, base - 0.04, OUT - 0.28, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.02, 0.04), 0.3, 0.5)
    elif family == "classical":
        for y0, y1, dz in ((0, 0.15, 0.3), (0.15, 0.3, 0.2), (0.3, 0.45, 0.1)):
            parts.append(slab(X0, X1, y0, y1, OUT - dz, WALL_T / 2, C.PLINTH))
    elif family == "brick":
        parts.append(slab(X0, X1, 0, base, OUT - 0.03, WALL_T / 2, C.PLINTH))
        parts += stone_row(X0, X1, 0, base, OUT - 0.03, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.02, 0.05), 0.4, 0.6, 0.03)
    elif family == "bamboo":
        parts.append(slab(X0, X1, 0, base, 0.0, 0.06, C.TRIM_DARK))
        for xx in np.linspace(X0 + 0.15, X1 - 0.15, 4):
            parts.append(cylinder(0.06, 0.06, base, 6, C.TRIM).move(xx, 0, OUT + 0.02))
    else:
        parts.append(slab(X0, X1, 0, base, OUT - 0.04, WALL_T / 2, C.WALL_DARK if family == "oriental" else C.PLINTH))
    rngp = np.random.default_rng(seed + 1)
    for k in range(len(xs) - 1):
        a, b = xs[k], xs[k + 1]
        top = max(base + 0.05, (hs[k] + hs[k + 1]) / 2)
        if variant == "c" and -0.4 < (a + b) / 2 < 0.4:
            top = min(top, 1.0)
        if family == "bamboo":
            for xx in np.arange(a + 0.05, b, 0.1):
                t = top - rngp.uniform(0, 0.5)
                if t > base + 0.1:
                    parts.append(cylinder(0.045, 0.045, t - base, 5, C.WALL if rngp.random() < 0.6 else C.WALL_DARK).move(xx, base, OUT + 0.04))
            continue
        if family == "asian":
            parts.append(slab(a, b, base, min(top, 0.95), OUT - 0.015, WALL_T / 2 - 0.01, C.TRIM_DARK))
            if top > 0.95:
                parts.append(slab(a, b, 0.95, top, -WALL_T / 2 + 0.01, WALL_T / 2 - 0.01, C.WALL))
            parts.append(slab(a, b, top - 0.06, top, OUT - 0.005, WALL_T / 2, C.SOIL_DARK))
            continue
        body_col = {"oriental": C.WALL, "classical": C.WALL_DARK, "brick": C.WALL_DARK, "modern": C.WALL}[family]
        parts.append(slab(a, b, base, top - (0.05 if family == "brick" else 0), -WALL_T / 2 + 0.01, WALL_T / 2 - 0.01, body_col))
        if family == "oriental":                                                 # exposed mud bricks at the break
            for q in range(2):
                yy = top - 0.12 * (q + 1)
                if yy > base:
                    parts.append(slab(a + 0.02, b - 0.02, yy, yy + 0.09, OUT - 0.03, OUT + 0.02, C.WALL_DARK))
        elif family == "modern":                                                 # rebar sticking out
            parts.append(slab(a, b, top - 0.04, top, OUT - 0.005, WALL_T / 2, C.WALL_DARK))
            if rngp.random() < 0.6:
                xx = (a + b) / 2
                parts.append(beam(xx, top - 0.05, xx + rngp.uniform(-0.15, 0.15), top + rngp.uniform(0.2, 0.4), 0.015, 0.015, 0, C.METAL))
    if family == "classical":
        y = base
        top_at = lambda x: float(np.interp(x, xs, hs))
        while y < max(hs):
            for st in stone_row(X0, X1, y, y + 0.42, OUT, rng, [C.WALL, C.WALL, C.TRIM], (0.008, 0.02), 0.55, 0.85, 0.018):
                c = st.v.mean(0)
                if c[1] + 0.21 <= top_at(c[0]) + 0.05:
                    parts.append(st)
            y += 0.42
        for q in range(2):                                                       # fallen column drums
            parts.append(cylinder(0.14, 0.14, 0.3, 10, C.TRIM).rot("z", 90).move(rngp.uniform(-0.6, 0.3), 0.14, -0.5 - q * 0.2))
    elif family == "brick":
        top_at = lambda x: float(np.interp(x, xs, hs))
        def spans(ya, yb, m):
            return [(X0, X1)]
        for br in brick_rows(spans, base, max(hs), OUT, rng):
            c = br.v.mean(0)
            if c[1] + 0.07 <= top_at(c[0]):
                parts.append(br)
        parts.append(beam(-0.7, 0.05, 0.5, 1.2, 0.12, 0.08, OUT - 0.4, C.METAL))   # bent steel girder
    elif family == "asian":
        parts.append(beam(-0.6, 0.02, 0.3, 1.4, 0.13, 0.13, OUT - 0.4, C.TRIM_DARK))
        parts.append(beam(0.7, 0.02, 0.1, 0.9, 0.1, 0.1, OUT - 0.65, C.ROOF_DARK))
    elif family == "bamboo":
        for q in range(4):
            x0 = rngp.uniform(-0.8, 0.6)
            parts.append(pole(x0, 0.03, OUT - rngp.uniform(0.2, 0.7), x0 + rngp.uniform(0.4, 0.9), rngp.uniform(0.1, 0.8), OUT - rngp.uniform(0.1, 0.5), 0.045, C.WALL))
        parts.append(slab(-0.5, 0.2, 0.0, 0.04, OUT - 0.9, OUT - 0.4, C.ROOF_DARK))
    for _ in range(3):                                                           # soot / weathering
        px = rng.uniform(X0 + 0.1, X1 - 0.2)
        parts.append(slab(px, px + 0.12, base + 0.1, base + rng.uniform(0.3, 0.7), OUT - 0.045, OUT - 0.035, C.SOIL_DARK))
    for side in (-1, 1):
        for _ in range(int(rng.integers(3, 6))):
            r = rng.uniform(0.06, 0.13)
            col = {"brick": C.WALL, "bamboo": C.WALL_DARK}.get(family, [C.STONE, C.PLINTH, C.WALL, C.STONE_DARK][int(rng.integers(4))])
            st = icosphere(r, 0, col).jitter(rng, r * 0.2)
            parts.append(st.scale(1, 0.7, 1).move(rng.uniform(X0, X1), r * 0.4, side * rng.uniform(0.2, 0.55)))
    return merge(*[p for p in parts if len(p.f)])


def ruin_pillar(family, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.uniform(0.9, 1.8)
    Pp = PILLAR / 2
    if family in ("asian", "bamboo"):
        parts = [cylinder(0.12, 0.11, h, 8, C.TRIM_DARK if family == "asian" else C.WALL_DARK)]
        parts.append(cylinder(0.12, 0.08, 0.12, 8, C.SOIL_DARK).move(y=h))
        parts.append(slab(-0.2, 0.2, 0, 0.42 if family == "asian" else 0.1, -0.2, 0.2, C.PLINTH))
        return merge(*parts)
    col = {"classical": C.TRIM, "brick": C.WALL, "modern": C.WALL, "oriental": C.WALL}[family]
    parts = [slab(-Pp, Pp, 0, h, -Pp, Pp, col), slab(-Pp - 0.06, Pp + 0.06, 0, 0.4, -Pp - 0.06, Pp + 0.06, C.PLINTH),
             slab(-Pp, Pp, h - 0.08, h, -Pp, Pp, C.SOIL_DARK)]
    return merge(*parts)
