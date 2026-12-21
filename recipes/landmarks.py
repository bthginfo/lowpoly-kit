"""Kit: landmarks. Complete special buildings from every region and epoch, each placed as one
model. Origin = centre of the footprint on the ground, entrance towards +Z (south).
extras.landmark: footprint in cells (2 m), recommended style palette (spawn with that style)."""
import math
import numpy as np

from lpk.geo import Mesh, merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk import building as B
from lpk.walls import slab, prism, arch_poly, beam, stone_row
from lpk.walls_world import pole, paper_lantern, lattice, fill, arch_band, _column, amphora
from lpk.building import _rod
from lpk.walls import plank_door
from lpk import facade as F


def _lm(parts, fp, style, detail=None, collider="aabb"):
    ps = [(merge(*[p for p in parts if len(p.f)]), "palette")]
    if detail:
        d = merge(*[p for p in detail if len(p.f)])
        if len(d.f):
            ps.append((d, "detail"))
    return {"parts": ps, "collider": collider, "extras": {"landmark": {"footprint": fp, "style": style}}}


# ---------------------------------------------------------------- round buildings
def _ring_blocks(rng, r0, r1, y0, y1, rows, n, colors, out=0.05, gap=0.02, density=1.0, skip=None, depth=0.14):
    """Courses of dressed stones round a tower: every block is its own chunky solid that stands a little proud."""
    parts = []
    for k in range(rows):
        a, b = y0 + (y1 - y0) * k / rows, y0 + (y1 - y0) * (k + 1) / rows; r = r0 + (r1 - r0) * (k + 0.5) / rows
        for i in range(n):
            if rng.random() > density:
                continue
            t = 2 * math.pi * (i + 0.5 * (k % 2)) / n; w = 2 * r * math.sin(math.pi / n) - gap
            if skip and skip(t % (2 * math.pi), (a + b) / 2):
                continue
            o = out * rng.uniform(0.5, 1.2)
            m = box(w, b - a - gap, depth, colors[int(rng.integers(len(colors)))]).move(0, a + gap / 2, r * math.cos(math.pi / n) + o - depth / 2)
            parts.append(m.rot("y", math.degrees(t)))
    return parts


def _on_ring(parts, r, deg):
    """Place parts built around (0, y, 0), facing +Z, on a tower wall of radius r."""
    return [p.move(0, 0, r).rot("y", deg) for p in parts]


def _window(w, h, y, frame=C.TRIM, glass=C.GLASS, sill=C.STONE_LIGHT):
    """Small deep-set window: frame, glazing bars, sill and a lintel stone."""
    t = 0.07
    return [box(w, h, 0.05, glass).move(0, y, 0), box(t, h + t, 0.12, frame).move(-w / 2, y - t / 2, 0.02), box(t, h + t, 0.12, frame).move(w / 2, y - t / 2, 0.02),
            box(0.035, h, 0.08, frame).move(0, y, 0.01), box(w, 0.035, 0.08, frame).move(0, y + h * 0.5, 0.01),
            box(w + 0.26, 0.09, 0.22, sill).move(0, y - 0.11, 0.05), box(w + 0.2, 0.13, 0.15, sill).move(0, y + h, 0.02)]


def _door(w, h, col=C.DOOR, frame=C.STONE_LIGHT, iron=C.METAL):
    """Plank door in a stone arch, with iron straps and two steps."""
    parts = []
    n = 4
    for i in range(n):
        x = -w / 2 + w * (i + 0.5) / n; top = h - 0.32 * abs(x / (w / 2)) ** 2 * w
        parts.append(box(w / n - 0.015, top, 0.09, col).move(x, 0, 0))
    for y in (h * 0.24, h * 0.66):
        parts.append(box(w * 0.92, 0.07, 0.05, iron).move(0, y, 0.05))
    parts.append(icosphere(0.05, 0, C.FLOWER_YELLOW).move(w * 0.3, h * 0.46, 0.09))
    for sx in (-1, 1):
        for k in range(3):
            parts.append(box(0.2, (h - w * 0.32) / 3 - 0.02, 0.2, frame).move(sx * (w / 2 + 0.09 + 0.02 * (k % 2)), (h - w * 0.32) / 3 * k, 0.02))
    m = 5
    for k in range(m):
        a = math.pi * (k + 0.5) / m; rr = w / 2 + 0.1
        parts.append(box(0.27 * w / 0.8, 0.2, 0.21 + 0.03 * (k == 2), frame).move(0, 0, 0).rot("z", 90 - math.degrees(a) - 0).rot("z", 0).move(-math.cos(a) * -rr, h - w * 0.32 + math.sin(a) * rr * 0.72 - 0.06, 0.02))
    parts += [box(w + 0.5, 0.12, 0.34, C.PLINTH).move(0, -0.12, 0.2), box(w + 0.8, 0.12, 0.6, C.PLINTH).move(0, -0.24, 0.32)]
    return parts


def _shingle_cone(rng, prof, y, n, cols, rows, t=0.05):
    """Rows of thick shingles on a cone or onion given by its profile [(radius, height), ...]."""
    q = np.array(prof, float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; parts = []
    at = lambda s: np.array([np.interp(s, L, q[:, 0]), np.interp(s, L, q[:, 1])])
    for k in range(rows):
        s0, s1 = L[-1] * k / rows, L[-1] * min((k + 1.45) / rows, 1.0); (ra, ya), (rb, yb) = at(s0), at(s1); m = max(5, int(round(n * (0.35 + 0.65 * ra / q[:, 0].max()))))
        for i in range(m):
            a = 2 * math.pi * (i + 0.5 * (k % 2)) / m; w0, w1 = ra * math.sin(math.pi / m) * 0.96, max(rb * math.sin(math.pi / m) * 0.96, 0.01); d = rng.uniform(-0.02, 0.02)
            V = [(-w0, ya + d, ra + t), (w0, ya + d, ra + t), (w1, yb, rb + t * 0.4), (-w1, yb, rb + t * 0.4), (-w0, ya + d, ra - t * 0.3), (w0, ya + d, ra - t * 0.3), (w1, yb, rb - t * 0.6), (-w1, yb, rb - t * 0.6)]
            F = [(0, 1, 2), (0, 2, 3), (5, 4, 7), (5, 7, 6), (4, 5, 1), (4, 1, 0), (1, 5, 6), (1, 6, 2), (4, 0, 3), (4, 3, 7), (3, 2, 6), (3, 6, 7)]
            parts.append(Mesh(V, F, [cols[int(rng.integers(len(cols)))]] * 12).rot("y", math.degrees(a)).move(0, y, 0))
    return parts


def _curved_roof(scale_xz, scale_y, y, profile="curved"):
    """A whole free-standing roof (mask 0) scaled to the footprint: (top+rest, detail)."""
    r = B.roof_tile(0, profile)
    body = (r["top"] + r["rest"]).scale(scale_xz, scale_y, scale_xz).move(0, y, 0)
    det = r["detail"].scale(scale_xz, scale_y, scale_xz).move(0, y, 0)
    return body, det


def _finial(y, h=1.0, color=C.ACCENT_DARK):
    prof = [(0.0, 0), (0.12, 0.0), (0.12, 0.08), (0.05, 0.12)]
    yy = 0.12
    for k in range(5):
        prof += [(0.11 - k * 0.012, yy + 0.02), (0.11 - k * 0.012, yy + 0.06), (0.04, yy + 0.09)]
        yy += 0.11
    prof += [(0.03, h - 0.1), (0.06, h - 0.06), (0.0, h)]
    return lathe(prof, 8, color).move(0, y, 0)


# ------------------------------------------------------------------ Ostasien
@asset("pagoda", "landmark", ["landmark", "asia", "temple", "tower"], [{"seed": 1100, "suffix": ""}], name="Pagode")
def pagoda(rng):
    parts, det = [], []
    parts.append(slab(-2.3, 2.3, 0, 0.45, -2.3, 2.3, C.PLINTH))                     # platform
    parts += stone_row(-2.3, 2.3, 0, 0.45, -2.3, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.02, 0.04), 0.4, 0.7)
    parts.append(slab(-0.7, 0.7, -0.1, 0.25, 2.3, 2.9, C.STONE_LIGHT))             # steps
    parts.append(slab(-0.6, 0.6, 0.25, 0.45, 2.3, 2.55, C.STONE_LIGHT))
    y = 0.45
    for tier, (half, h) in enumerate(((1.7, 2.6), (1.35, 1.9), (1.05, 1.7), (0.8, 1.5))):
        parts.append(slab(-half, half, y, y + h, -half, half, C.WALL))
        for sx in (-1, 1):
            for sz in (-1, 1):
                parts.append(cylinder(0.11, 0.1, h, 8, C.TRIM).move(sx * (half - 0.02), y, sz * (half - 0.02)))
        for face in range(4):                                                      # lattice panels and rail
            for k in range(3 if tier == 0 else 2):
                n = 3 if tier == 0 else 2
                cx = -half + 2 * half * (k + 0.5) / n
                pnl = []
                pnl.append(slab(cx - half / n * 0.7, cx + half / n * 0.7, y + 0.5, y + h - 0.45, -half - 0.03, -half + 0.01, C.PAPER))
                pnl += lattice((cx - half / n * 0.7, cx + half / n * 0.7, y + 0.5, y + h - 0.45, False), -half - 0.04, 0.12, 0.2,
                               C.TRIM_DARK, w=0.025, d=0.02)
                parts += [m.rot("y", 90 * face) for m in pnl]
            parts.append(slab(-half, half, y + h - 0.32, y + h - 0.2, -half - 0.05, -half + 0.02, C.ACCENT).rot("y", 90 * face))
            parts.append(slab(-half, half, y, y + 0.35, -half - 0.03, -half + 0.02, C.TRIM).rot("y", 90 * face))
        if tier == 0:                                                              # doorway
            parts.append(slab(-0.45, 0.45, y, y + 2.0, half - 0.01, half + 0.04, C.TRIM_DARK))
            parts.append(slab(-0.55, 0.55, y + 2.0, y + 2.12, half - 0.01, half + 0.07, C.TRIM))
            parts += paper_lantern(-0.85, y + 2.35, half + 0.35)
            parts += paper_lantern(0.85, y + 2.35, half + 0.35)
            parts += [slab(-0.88, -0.82, y + 2.3, y + 2.36, half, half + 0.38, C.TRIM_DARK),
                      slab(0.82, 0.88, y + 2.3, y + 2.36, half, half + 0.38, C.TRIM_DARK)]
        for k in range(8):                                                         # bracket blocks
            t = -half + 2 * half * (k + 0.5) / 8
            for face in range(4):
                parts.append(slab(t - 0.08, t + 0.08, y + h - 0.2, y + h, -half - 0.16, -half, C.TRIM_DARK).rot("y", 90 * face))
        y += h
        body, d = _curved_roof(half * 0.98 + 0.05, 0.42 if tier < 3 else 0.75, y + 0.05)
        parts.append(body); det.append(d)
        for sx in (-1, 1):                                                         # wind bells at the corners
            for sz in (-1, 1):
                cx, cz = sx * (half * 1.35 + 0.15), sz * (half * 1.35 + 0.15)
                parts.append(slab(cx - 0.01, cx + 0.01, y - 0.2, y + 0.4, cz - 0.01, cz + 0.01, C.METAL))
                parts.append(cylinder(0.07, 0.04, 0.14, 6, C.ACCENT_DARK).move(cx, y - 0.34, cz))
        y += 0.35 if tier < 3 else 0.9
    parts.append(_finial(y - 0.05, 2.2))
    return _lm(parts, [3, 3], "japan", det, {"shape": "mesh"})


@asset("torii", "landmark", ["landmark", "asia", "gate", "shrine"], [{"seed": 1101, "suffix": ""}], name="Torii")
def torii(rng):
    parts = []
    for sx in (-1, 1):
        parts.append(cylinder(0.17, 0.14, 3.6, 10, C.ACCENT).move(sx * 1.35, 0, 0))
        parts.append(cylinder(0.23, 0.23, 0.35, 10, C.TRIM_DARK).move(sx * 1.35, 0, 0))
        parts.append(slab(sx * 1.35 - 0.2, sx * 1.35 + 0.2, 0, 0.08, -0.2, 0.2, C.STONE))
    parts.append(slab(-1.9, 1.9, 2.75, 2.98, -0.1, 0.1, C.ACCENT))                  # nuki
    parts.append(slab(-0.12, 0.12, 2.98, 3.55, -0.08, 0.08, C.ACCENT))              # gakuzuka
    parts.append(slab(-0.32, 0.32, 3.0, 3.48, -0.12, -0.08, C.TRIM_DARK))           # name plaque
    parts.append(slab(-0.25, 0.25, 3.07, 3.41, -0.13, -0.12, C.ACCENT_DARK))
    n = 14                                                                           # kasagi: curved top beam
    pts = [(-2.45 + 4.9 * k / n, 3.6 + 0.32 * (abs(-1 + 2 * k / n)) ** 2.4) for k in range(n + 1)]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        parts.append(beam(x0, y0, x1, y1, 0.22, 0.3, 0, C.ACCENT))
        parts.append(beam(x0, y0 + 0.22, x1, y1 + 0.22, 0.16, 0.36, 0, C.TRIM_DARK))
    return _lm(parts, [3, 1], "japan")


@asset("pavilion", "landmark", ["landmark", "asia", "pavilion", "garden"], [{"seed": 1102, "suffix": ""}], name="Pavillon")
def pavilion(rng):
    parts, det = [], []
    parts.append(slab(-1.6, 1.6, 0, 0.4, -1.6, 1.6, C.PLINTH))
    parts.append(slab(-1.7, 1.7, 0.36, 0.44, -1.7, 1.7, C.STONE_LIGHT))
    parts.append(slab(-0.6, 0.6, 0, 0.2, 1.6, 2.0, C.STONE_LIGHT))
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts.append(cylinder(0.11, 0.1, 2.5, 10, C.ACCENT).move(sx * 1.35, 0.44, sz * 1.35))
            parts.append(cylinder(0.16, 0.16, 0.14, 10, C.STONE).move(sx * 1.35, 0.44, sz * 1.35))
    for face in range(4):
        parts.append(slab(-1.45, 1.45, 2.6, 2.95, -1.45, -1.3, C.TRIM).rot("y", 90 * face))
        parts.append(slab(-1.3, 1.3, 2.62, 2.75, -1.47, -1.44, C.ACCENT_DARK).rot("y", 90 * face))
        for x in np.linspace(-1.2, 1.2, 7):                                         # fretwork frieze
            parts.append(slab(x - 0.06, x + 0.06, 2.35, 2.6, -1.37, -1.33, C.ACCENT).rot("y", 90 * face))
        if face != 2:                                                                # bench rails
            parts.append(slab(-1.25, 1.25, 0.85, 0.92, -1.4, -1.2, C.ACCENT).rot("y", 90 * face))
            parts.append(slab(-1.25, 1.25, 0.44, 0.85, -1.36, -1.3, C.TRIM).rot("y", 90 * face))
    body, d = _curved_roof(1.75, 0.8, 3.0)
    parts.append(body); det.append(d)
    parts.append(_finial(3.0 + 1.28, 0.7, C.ACCENT_DARK))
    parts += paper_lantern(0, 2.55, 0, 0.16, 0.36)
    return _lm(parts, [2, 2], "china", det, {"shape": "mesh"})


@asset("stone_lantern", "landmark", ["landmark", "asia", "lantern", "garden"], [{"seed": 1103, "suffix": ""}], name="Steinlaterne")
def stone_lantern(rng):
    prof = [(0.0, 0), (0.32, 0), (0.32, 0.12), (0.12, 0.18), (0.1, 0.9), (0.26, 0.98), (0.26, 1.05), (0.0, 1.05)]
    parts = [lathe(prof, 6, C.STONE)]
    parts.append(slab(-0.2, 0.2, 1.05, 1.42, -0.2, 0.2, C.STONE_LIGHT))
    for face in range(4):
        parts.append(slab(-0.1, 0.1, 1.12, 1.34, -0.205, -0.19, C.LAMP).rot("y", 90 * face))
    parts.append(lathe([(0.45, 0), (0.42, 0.06), (0.15, 0.3), (0.0, 0.32)], 6, C.STONE).move(0, 1.42, 0))
    parts.append(icosphere(0.08, 0, C.STONE_LIGHT).move(0, 1.78, 0))
    parts.append(icosphere(0.18, 1, C.CLIFF_MOSS).scale(1, 0.4, 1).move(0.15, 1.6, 0.1))
    return _lm(parts, [1, 1], "japan")


# --------------------------------------------------------------------- Orient
@asset("minaret", "landmark", ["landmark", "orient", "tower"], [{"seed": 1110, "suffix": ""}], name="Minarett")
def minaret(rng):
    parts = []
    parts.append(slab(-0.95, 0.95, 0, 3.2, -0.95, 0.95, C.WALL))                     # square base
    parts.append(slab(-1.0, 1.0, 0, 0.35, -1.0, 1.0, C.WALL_DARK))
    door = (-0.4, 0.4, 0.0, 1.5, "pointed")
    parts.append(fill(door, 0.94, 0.97, C.DOOR))
    parts += arch_band(door, 0.0, 0.08, 0.97, 0.03, C.ACCENT, C.CREAM, 12)
    for face in range(4):
        for k in range(9):
            x = -0.85 + k * 0.2
            parts.append(slab(x, x + 0.16, 2.7, 2.86, -0.97, -0.95, (C.ACCENT, C.CREAM, C.ACCENT_DARK)[k % 3]).rot("y", 90 * face))
    parts.append(lathe([(0.98, 0), (0.98, 0.15), (0.7, 0.4)], 8, C.WALL_DARK, phase=math.pi / 8).move(0, 3.2, 0))
    y = 3.6
    parts.append(cylinder(0.7, 0.62, 5.0, 8, C.WALL, phase=math.pi / 8).move(0, y, 0))   # shaft
    for k, yy in enumerate((y + 1.2, y + 2.9)):
        parts.append(cylinder(0.72, 0.72, 0.22, 8, C.ACCENT, phase=math.pi / 8).move(0, yy, 0))
        win = (-0.12, 0.12, yy + 0.5, yy + 0.95, "pointed")
        parts.append(fill(win, -0.68, -0.64, C.TRIM_DARK).rot("y", 180 * k))
    y += 5.0
    parts.append(lathe([(0.62, 0), (1.05, 0.45), (1.05, 0.6)], 8, C.WALL_DARK, phase=math.pi / 8).move(0, y, 0))  # muqarnas corbel
    y += 0.6
    for k in range(16):                                                              # balcony parapet
        a = 2 * math.pi * k / 16
        parts.append(slab(-0.17, 0.17, 0, 0.55 if k % 2 == 0 else 0.4, -0.05, 0.05, C.WALL)
                     .rot("y", -math.degrees(a) + 90).move(math.cos(a) * 1.0, y, math.sin(a) * 1.0))
    parts.append(cylinder(1.05, 1.05, 0.08, 16, C.ACCENT).move(0, y + 0.37, 0))
    parts.append(cylinder(0.5, 0.48, 2.2, 8, C.WALL, phase=math.pi / 8).move(0, y, 0))   # upper shaft
    for k in range(4):
        win = (-0.12, 0.12, y + 0.6, y + 1.3, "pointed")
        parts.append(fill(win, -0.52, -0.46, C.TRIM_DARK).rot("y", 90 * k))
    y += 2.2
    parts.append(cylinder(0.62, 0.62, 0.15, 8, C.ACCENT_DARK, phase=math.pi / 8).move(0, y, 0))
    parts.append(lathe([(0.55, 0), (0.62, 0.2), (0.55, 0.5), (0.3, 0.8), (0.08, 1.0), (0.0, 1.05)], 10, C.ACCENT).move(0, y + 0.15, 0))
    parts.append(_finial(y + 1.15, 1.0, C.FLOWER_YELLOW))
    parts.append(cylinder(0.12, 0.12, 0.03, 10, C.FLOWER_YELLOW).rot("x", 90).move(0, y + 2.25, 0))
    return _lm(parts, [1, 1], "orient")


@asset("domed_hall", "landmark", ["landmark", "orient", "dome", "hall"], [{"seed": 1111, "suffix": ""}], name="Kuppelbau")
def domed_hall(rng):
    parts = []
    H = 4.2
    parts.append(slab(-1.9, 1.9, 0, H, -1.9, 1.9, C.WALL))
    parts.append(slab(-2.0, 2.0, 0, 0.4, -2.0, 2.0, C.WALL_DARK))
    for face in range(4):
        f = []
        big = (-0.8, 0.8, 0.0, 2.1, "pointed") if face == 2 else (-0.45, 0.45, 1.3, 2.5, "pointed")
        f.append(fill(big, -1.93, -1.88, C.TRIM_DARK if face != 2 else C.ACCENT_DARK))
        f += arch_band(big, 0.0, 0.1, -1.94, 0.03, C.ACCENT, C.CREAM, 14)
        if face == 2:                                                                # iwan portal
            f.append(slab(-1.15, 1.15, 0, 3.75, -2.08, -1.9, C.WALL))
            f.append(fill((-0.85, 0.85, 0.0, 2.2, "pointed"), -2.1, -2.06, C.ACCENT_DARK))
            f += arch_band((-0.85, 0.85, 0.0, 2.2, "pointed"), 0.0, 0.11, -2.11, 0.03, C.ACCENT, C.CREAM, 14)
            f.append(fill((-0.5, 0.5, 0.0, 1.6, "pointed"), -2.12, -2.09, C.DOOR))
            for k in range(13):
                x = -1.1 + k * 0.17
                f.append(slab(x, x + 0.14, 3.3, 3.6, -2.1, -2.08, (C.ACCENT, C.CREAM)[k % 2]))
            for k in range(7):
                x = -1.1 + k * 0.36
                f.append(slab(x, x + 0.18, 3.75, 4.0, -2.08, -1.95, C.WALL))
        else:
            f += lattice(big, -1.9, 0.08, 0.08, C.TRIM, diag=True)
        for k in range(22):
            x = -1.9 + k * 3.8 / 22
            f.append(slab(x, x + 0.15, H - 0.45, H - 0.3, -1.93, -1.9, (C.ACCENT, C.CREAM, C.ACCENT_DARK, C.CREAM)[k % 4]))
        parts += [m.rot("y", 90 * face + 180) for m in f]
    for sx in (-1, 1):                                                               # corner turrets
        for sz in (-1, 1):
            parts.append(cylinder(0.22, 0.22, H + 0.6, 8, C.WALL).move(sx * 1.9, 0, sz * 1.9))
            parts.append(lathe([(0.25, 0), (0.25, 0.1), (0.15, 0.35), (0.0, 0.5)], 8, C.ACCENT).move(sx * 1.9, H + 0.6, sz * 1.9))
    parts.append(cylinder(1.5, 1.5, 0.7, 16, C.WALL).move(0, H, 0))                  # drum
    for k in range(16):
        a = 2 * math.pi * (k + 0.5) / 16
        win = slab(-0.08, 0.08, H + 0.15, H + 0.55, -0.03, 0.03, C.TRIM_DARK)
        parts.append(win.rot("y", -math.degrees(a) + 90).move(math.cos(a) * 1.5, 0, math.sin(a) * 1.5))
    parts.append(cylinder(1.55, 1.55, 0.1, 16, C.ACCENT).move(0, H + 0.7, 0))
    prof = [(1.5, 0), (1.62, 0.35), (1.6, 0.8), (1.4, 1.25), (1.05, 1.65), (0.6, 2.0), (0.2, 2.3), (0.0, 2.42)]
    dome = lathe(prof, 16, C.ACCENT).paint(lambda n, c: C.ACCENT_DARK if n[1] < 0.45 else None)
    parts.append(dome.move(0, H + 0.8, 0))
    for k in range(16):                                                              # dome ribs
        a = 2 * math.pi * k / 16
        for (r0, y0), (r1, y1) in zip(prof[:-2], prof[1:-1]):
            parts.append(_rod(np.array([math.cos(a) * (r0 + 0.02), H + 0.8 + y0, math.sin(a) * (r0 + 0.02)]),
                              np.array([math.cos(a) * (r1 + 0.02), H + 0.8 + y1, math.sin(a) * (r1 + 0.02)]), 0.03, C.CREAM, 4))
    parts.append(_finial(H + 3.2, 1.0, C.FLOWER_YELLOW))
    return _lm(parts, [2, 2], "orient", collider={"shape": "mesh"})


@asset("bedouin_tent", "landmark", ["landmark", "orient", "desert", "tent"], [{"seed": 1112, "suffix": ""}], name="Beduinenzelt")
def bedouin_tent(rng):
    parts = []
    poles = [(-1.6, -1.1, 1.5), (0, -1.1, 1.9), (1.6, -1.1, 1.5), (-1.6, 1.1, 1.5), (0, 1.1, 1.9), (1.6, 1.1, 1.5),
             (-1.6, 0, 1.75), (0, 0, 2.15), (1.6, 0, 1.75)]
    for x, z, h in poles:
        parts.append(cylinder(0.04, 0.035, h, 5, C.WOOD).move(x, 0, z))
    # cloth: quads between pole tops, striped
    grid = {(x, z): h + 0.02 for x, z, h in poles}
    xs, zs = (-1.6, 0, 1.6), (-1.1, 0, 1.1)
    k = 0
    for i in range(2):
        for j in range(2):
            a, b, c, d = (xs[i], zs[j]), (xs[i + 1], zs[j]), (xs[i + 1], zs[j + 1]), (xs[i], zs[j + 1])
            for n in range(4):
                t0, t1 = n / 4, (n + 1) / 4
                def P(u, v):
                    x = a[0] + (b[0] - a[0]) * u; z = a[1] + (d[1] - a[1]) * v
                    h = (grid[a] * (1 - u) * (1 - v) + grid[b] * u * (1 - v) + grid[c] * u * v + grid[d] * (1 - u) * v)
                    return (x, h - 0.12 * math.sin(math.pi * u) * math.sin(math.pi * v), z)
                q = [P(t0, 0), P(t1, 0), P(t1, 1), P(t0, 1)]
                sub = []
                for m in range(4):
                    v0, v1 = m / 4, (m + 1) / 4
                    sub = [P(t0, v0), P(t1, v0), P(t1, v1), P(t0, v1)]
                    col = C.CLOTH if (n + i * 4) % 2 else C.TRIM_DARK
                    V = sub + [(p[0], p[1] - 0.03, p[2]) for p in sub]
                    F = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
                    parts.append(Mesh(V, F, [col] * 4))
    for x0 in (-1.6, 1.6):                                                           # side walls (rolled up on one side)
        parts.append(slab(-0.02, 0.02, 0.0, 1.45, -1.1, 1.1, C.TRIM_DARK).move(x0, 0, 0))
    parts.append(slab(-1.6, 1.6, 0.0, 1.45, -1.12, -1.08, C.TRIM_DARK))
    parts.append(cylinder(0.08, 0.08, 3.2, 6, C.CLOTH).rot("z", 90).move(1.6, 1.4, 1.1))
    for k, (x, z, col) in enumerate(((-0.8, 0.1, C.CLOTH), (0.6, -0.2, C.ACCENT), (-0.1, 0.6, C.FLOWER_YELLOW))):
        parts.append(slab(x - 0.6, x + 0.6, 0.0, 0.025, z - 0.4, z + 0.4, col))
        parts.append(slab(x - 0.5, x + 0.5, 0.025, 0.03, z - 0.3, z + 0.3, C.CREAM))
    for x, z in ((-1.2, -0.7), (1.1, -0.6)):
        parts.append(icosphere(0.25, 1, C.CLOTH).scale(1, 0.5, 1).move(x, 0.1, z))
    parts.append(lathe([(0.0, 0), (0.12, 0.0), (0.15, 0.15), (0.06, 0.3), (0.08, 0.36), (0.0, 0.36)], 7, C.FLOWER_YELLOW).move(0.2, 0.03, 0.3))
    for z in (-1.9, 1.9):                                                            # guy ropes and pegs
        for x in (-1.6, 0, 1.6):
            parts.append(_rod(np.array([x, 1.4, z * 0.58]), np.array([x * 1.1, 0.05, z]), 0.012, C.CREAM, 4))
            parts.append(slab(x * 1.1 - 0.03, x * 1.1 + 0.03, 0, 0.15, z - 0.03, z + 0.03, C.WOOD))
    return _lm(parts, [2, 2], "orient")


@asset("obelisk", "landmark", ["landmark", "orient", "monument"], [{"seed": 1113, "suffix": ""}], name="Obelisk")
def obelisk(rng):
    parts = [slab(-0.85, 0.85, 0, 0.26, -0.85, 0.85, C.PLINTH), slab(-0.7, 0.7, 0.26, 0.5, -0.7, 0.7, C.WALL_DARK), slab(-0.58, 0.58, 0.5, 0.95, -0.58, 0.58, C.WALL),
             slab(-0.64, 0.64, 0.95, 1.05, -0.64, 0.64, C.WALL_DARK)]
    H = 4.7; r0, r1 = 0.62, 0.44; half = lambda y: (r0 + (r1 - r0) * y / H) * math.cos(math.pi / 4)
    parts.append(lathe([(r0, 0), (r1, H)], 4, C.WALL, phase=math.pi / 4).move(0, 1.05, 0))
    parts.append(lathe([(r1 + 0.05, 0), (r1 + 0.05, 0.1)], 4, C.FLOWER_YELLOW, phase=math.pi / 4).move(0, 1.05 + H, 0))
    parts.append(lathe([(r1 + 0.01, 0), (0.0, 0.72)], 4, C.FLOWER_YELLOW, phase=math.pi / 4).move(0, 1.15 + H, 0))
    signs = {"eye": [(-0.13, 0.03, 0.26, 0.04), (-0.03, 0.0, 0.08, 0.09), (0.02, -0.08, 0.05, 0.08)], "water": [(-0.13, 0.05, 0.08, 0.04), (-0.04, 0.0, 0.08, 0.04), (0.05, 0.05, 0.08, 0.04)],
             "bird": [(-0.03, 0.0, 0.1, 0.13), (0.04, 0.12, 0.08, 0.05), (-0.13, 0.02, 0.1, 0.05), (0.0, -0.07, 0.03, 0.07)], "ankh": [(-0.02, -0.08, 0.045, 0.13), (-0.09, 0.03, 0.18, 0.04), (-0.055, 0.08, 0.11, 0.09)],
             "sun": [(-0.06, -0.03, 0.12, 0.12), (-0.13, 0.015, 0.05, 0.03), (0.08, 0.015, 0.05, 0.03)], "reed": [(-0.08, -0.07, 0.04, 0.2), (0.0, -0.07, 0.04, 0.2), (0.075, -0.07, 0.04, 0.15)]}
    names = list(signs)
    for face in range(4):                                                    # a framed column of carved signs on every side
        P = []
        for k in range(10):
            y = 0.42 + k * 0.43; z = half(y); sc = 1.0 - 0.028 * k
            for x, yy, w, h in signs[names[int(rng.integers(len(names)))]]:
                P.append(box(w * sc, h * sc, 0.05, C.WALL_DARK if (k + face) % 3 else C.FLOWER_YELLOW).move((x + w / 2) * sc, y + yy, z + 0.006))
        for sx in (-1, 1):
            for k in range(6):
                y = 0.12 + k * 0.76; w = half(y + 0.38); P.append(box(0.055, 0.73, 0.06, C.WALL_DARK).move(sx * (w - 0.055), y, half(y + 0.38) + 0.004))
        parts.append(merge(*P).move(0, 1.05, 0).rot("y", 90 * face))
    for k in range(6):                                                       # chipped blocks and drifted sand at the foot
        a = rng.uniform(0, 2 * math.pi); parts.append(box(rng.uniform(0.12, 0.24), rng.uniform(0.08, 0.16), 0.16, C.WALL_DARK).rot("y", rng.uniform(0, 90)).move(math.cos(a) * 1.1, 0, math.sin(a) * 1.1))
    return _lm(parts, [1, 1], "orient")


@asset("pyramid", "landmark", ["landmark", "orient", "desert", "monument"], [{"seed": 1114, "suffix": ""}], name="Pyramide")
def pyramid(rng):
    parts = []
    S, Hh, n = 5.8, 5.2, 9
    for k in range(n):                                                       # every step is a row of dressed blocks
        s0 = S * (1 - k / n); y0 = Hh * k / n; h = Hh / n
        parts.append(slab(-s0 + 0.12, s0 - 0.12, y0, y0 + h, -s0 + 0.12, s0 - 0.12, C.WALL_DARK))
        m = max(2, int(round(2 * s0 / 1.25))); w = 2 * s0 / m
        for face in range(4):
            for i in range(m):
                if k == 0 and face == 0 and abs(-s0 + w * (i + 0.5)) < 0.75 or (rng.random() < 0.04 and k > 1):
                    continue
                o = rng.uniform(-0.035, 0.03)
                parts.append(box(w - 0.025, h - 0.02 + rng.uniform(-0.02, 0.0), 0.5, [C.WALL, C.WALL, C.WALL_DARK, C.SAND][int(rng.integers(4))]).move(-s0 + w * (i + 0.5), y0, s0 - 0.25 + o).rot("y", 90 * face))
    parts.append(lathe([(S / n * 1.42, 0), (0.0, Hh / n * 1.5)], 4, C.FLOWER_YELLOW, phase=math.pi / 4).move(0, Hh, 0))
    z = S - 0.02
    parts += [slab(-0.42, 0.42, 0.0, 1.15, z - 0.5, z, C.TRIM_DARK), slab(-0.78, -0.42, 0, 1.15, z - 0.4, z + 0.28, C.WALL), slab(0.42, 0.78, 0, 1.15, z - 0.4, z + 0.28, C.WALL),
              slab(-0.95, 0.95, 1.15, 1.45, z - 0.4, z + 0.34, C.WALL_DARK), slab(-0.7, 0.7, 1.45, 1.6, z - 0.4, z + 0.22, C.WALL), slab(-0.16, 0.16, 1.2, 1.4, z + 0.33, z + 0.4, C.FLOWER_YELLOW)]
    for sx in (-1, 1):                                                       # braziers beside the entrance
        parts += [cylinder(0.13, 0.17, 0.75, 6, C.PLINTH).move(sx * 1.2, 0, z + 0.6), cylinder(0.18, 0.27, 0.16, 7, C.FLOWER_YELLOW).move(sx * 1.2, 0.75, z + 0.6), icosphere(0.17, 0, C.FIRE).scale(0.8, 1.5, 0.8).move(sx * 1.2, 1.02, z + 0.6)]
    for k in range(12):                                                      # fallen blocks
        a = rng.uniform(0, 2 * math.pi); d = S * max(abs(math.cos(a)), abs(math.sin(a))) ** -1 + rng.uniform(0.25, 0.8)
        parts.append(box(rng.uniform(0.3, 0.55), rng.uniform(0.2, 0.35), 0.35, C.WALL if k % 3 else C.WALL_DARK).rot("z", rng.uniform(-9, 9)).rot("y", rng.uniform(0, 90)).move(math.cos(a) * d, -0.03, math.sin(a) * d))
    return _lm(parts, [6, 6], "orient", collider={"shape": "mesh"})


# ---------------------------------------------------------------------- Antike
@asset("greek_temple", "landmark", ["landmark", "antiquity", "temple"], [{"seed": 1120, "suffix": ""}], name="Tempel")
def greek_temple(rng):
    parts = []
    W, L = 2.8, 3.8
    for k, e in enumerate((0.6, 0.35, 0.1)):                                         # crepidoma
        parts.append(slab(-W - e, W + e, k * 0.22, (k + 1) * 0.22, -L - e, L + e, C.PLINTH if k % 2 == 0 else C.TRIM))
    y0 = 0.66
    parts.append(slab(-1.9, 1.9, y0, y0 + 3.4, -2.6, 2.0, C.WALL))                   # cella
    parts.append(slab(-0.55, 0.55, y0, y0 + 2.4, 1.99, 2.03, C.DOOR))
    parts.append(slab(-0.68, 0.68, y0 + 2.4, y0 + 2.55, 1.98, 2.08, C.TRIM))
    xs = np.linspace(-W + 0.35, W - 0.35, 5)
    zs = np.linspace(-L + 0.35, L - 0.35, 7)
    for x in xs:
        for z in (zs[0], zs[-1]):
            parts.append(_column(x, y0, y0 + 3.4, z, 0.24))
    for z in zs[1:-1]:
        for x in (xs[0], xs[-1]):
            parts.append(_column(x, y0, y0 + 3.4, z, 0.24))
    y = y0 + 3.4
    parts.append(slab(-W + 0.05, W - 0.05, y, y + 0.35, -L + 0.05, L - 0.05, C.TRIM))  # architrave
    parts.append(slab(-W + 0.08, W - 0.08, y + 0.35, y + 0.75, -L + 0.08, L - 0.08, C.WALL))
    for x in np.linspace(-W + 0.2, W - 0.2, 9):                                       # triglyphs (front/back)
        for z in (-L + 0.06, L - 0.06):
            parts.append(slab(x - 0.09, x + 0.09, y + 0.37, y + 0.73, z - 0.04, z + 0.04, C.TRIM_DARK))
    for z in np.linspace(-L + 0.2, L - 0.2, 13):
        for x in (-W + 0.06, W - 0.06):
            parts.append(slab(x - 0.04, x + 0.04, y + 0.37, y + 0.73, z - 0.09, z + 0.09, C.TRIM_DARK))
    parts.append(slab(-W - 0.1, W + 0.1, y + 0.75, y + 0.95, -L - 0.1, L + 0.1, C.TRIM))
    y += 0.95
    rise = 1.0                                                                        # low gable roof + pediments
    for sx in (-1, 1):
        V = [(0, y + rise, -L - 0.15), (0, y + rise, L + 0.15), (sx * (W + 0.25), y - 0.05, L + 0.15), (sx * (W + 0.25), y - 0.05, -L - 0.15)]
        roof = Mesh(V + [(p[0], p[1] - 0.12, p[2]) for p in V], [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (3, 2, 6), (3, 6, 7)], [C.ROOF] * 6)
        if sx < 0:
            roof.f = roof.f[:, ::-1]
        parts.append(roof)
        for k in range(10):                                                           # tile ribs
            z = -L + k * 2 * L / 9
            parts.append(_rod(np.array([0, y + rise + 0.03, z]), np.array([sx * (W + 0.25), y - 0.02, z]), 0.05, C.ROOF_DARK, 4))
    parts.append(_rod(np.array([0, y + rise + 0.05, -L - 0.15]), np.array([0, y + rise + 0.05, L + 0.15]), 0.08, C.ROOF_DARK, 4))
    for z in (-L - 0.02, L + 0.02):
        parts.append(prism([(-W, y), (W, y), (0, y + rise - 0.05)], z - 0.1, z + 0.1, C.TRIM))
        parts.append(prism([(-W + 0.35, y + 0.08), (W - 0.35, y + 0.08), (0, y + rise - 0.2)], z - 0.13 if z < 0 else z + 0.1,
                           z - 0.1 if z < 0 else z + 0.13, C.ACCENT))
        for x in (-1.2, 0.0, 1.1):                                                    # pediment figures
            parts.append(icosphere(0.16, 1, C.WALL).scale(0.8, 1.5 - abs(x) * 0.4, 0.4).move(x, y + 0.3, z + (0.14 if z > 0 else -0.14)))
        for x in (-W, 0, W):                                                          # acroteria
            parts.append(icosphere(0.14, 0, C.FLOWER_YELLOW).scale(1, 1.4, 0.4).move(x, (y + rise + 0.1) if x == 0 else y + 0.1, z))
    return _lm(parts, [3, 4], "greek", collider={"shape": "mesh"})


@asset("colonnade_ruin", "landmark", ["landmark", "antiquity", "ruin"], [{"seed": 1121, "suffix": ""}], name="Säulenruine")
def colonnade_ruin(rng):
    parts = [slab(-2.4, 2.4, 0, 0.25, -1.2, 1.2, C.PLINTH), slab(-2.2, 2.2, 0.25, 0.45, -1.0, 1.0, C.TRIM)]
    heights = (3.6, 2.3, 3.6, 1.1, 3.6)
    for k, x in enumerate(np.linspace(-1.8, 1.8, 5)):
        parts.append(_column(x, 0.45, 0.45 + heights[k], 0.0, 0.22) if heights[k] > 3 else
                     lathe([(0, 0), (0.3, 0), (0.3, 0.06), (0.25, 0.12), (0.23, heights[k]), (0, heights[k])], 10, C.TRIM).move(x, 0.45, 0))
    parts.append(slab(-2.2, 0.2, 4.05, 4.45, -0.28, 0.28, C.TRIM))                     # remaining architrave
    parts.append(slab(-2.2, 0.2, 4.45, 4.6, -0.32, 0.32, C.TRIM_DARK))
    for k in range(4):                                                                # fallen drums and blocks
        parts.append(cylinder(0.24, 0.24, 0.5, 10, C.TRIM).rot("z", 90).move(rng.uniform(-1.5, 2.0) - 0.25, 0.24, rng.choice([-1, 1]) * rng.uniform(1.4, 2.0)))
    parts.append(slab(-0.8, 0.8, 0, 0.4, 1.4, 1.75, C.TRIM).rot("y", 12).move(1.2, 0, 0.3))
    for _ in range(6):
        parts.append(icosphere(0.18, 1, C.LEAF).scale(1, 0.6, 1).move(rng.uniform(-2.3, 2.3), 0.05, rng.uniform(-1.5, 1.5)))
    return _lm(parts, [3, 2], "roman")


# --------------------------------------------------------------- Mitteleuropa
@asset("windmill", "landmark", ["landmark", "europe", "mill"], [{"seed": 1130, "suffix": ""}], name="Windmühle")
def windmill(rng):
    ph = math.pi / 8; front = lambda t, y: math.cos(t) > 0.93
    parts = [lathe([(1.36, 0), (1.3, 1.25)], 8, C.STONE_DARK, phase=ph)]
    parts += _ring_blocks(rng, 1.4, 1.33, 0, 1.25, 4, 16, [C.PLINTH, C.STONE, C.STONE_LIGHT], out=0.05, skip=lambda t, y: math.cos(t) > 0.95)
    parts.append(lathe([(1.45, 0), (1.45, 0.13)], 8, C.TRIM, phase=ph).move(0, 1.25, 0))
    R = lambda y: 1.27 - (y - 1.38) / 4.9 * 0.42
    parts.append(lathe([(1.27, 0), (0.85, 4.9)], 8, C.WALL, phase=ph).move(0, 1.38, 0))
    for k in range(8):                                                       # timber posts on the corners, braces between
        a = 45 * k + 22.5
        p0, p1 = np.array([math.sin(math.radians(a)), 0, math.cos(math.radians(a))]) * 1.28, np.array([math.sin(math.radians(a)), 0, math.cos(math.radians(a))]) * 0.87
        parts.append(_rod(p0 + (0, 1.38, 0), p1 + (0, 6.25, 0), 0.085, C.TRIM, 5))
    for yy in (3.0, 4.65):
        parts.append(lathe([(R(yy) + 0.05, 0), (R(yy) + 0.045, 0.14)], 8, C.TRIM, phase=ph).move(0, yy, 0))
    f = math.cos(math.pi / 8)
    parts += _on_ring(_door(0.82, 1.75), 1.36 * f, 0) if False else [p.move(0, 0.24, 1.36 * f + 0.02) for p in _door(0.82, 1.75)]
    for deg, yy in ((0, 3.45), (90, 2.0), (-90, 3.45), (180, 2.0), (0, 5.05)):
        parts += _on_ring(_window(0.42, 0.52, yy), R(yy + 0.3) * f + 0.0, deg)
    for k in range(5):                                                       # patches where the plaster has come off
        deg = 45 * int(rng.integers(1, 8)); yy = rng.uniform(1.6, 5.4)
        for i in range(3):
            parts.append(box(0.24, 0.12, 0.05, C.PLINTH if i % 2 else C.STONE_LIGHT).move(rng.uniform(-0.1, 0.1) + 0.12 * (i - 1), yy + 0.14 * i, R(yy) * f + 0.005).rot("y", deg))
    y = 6.2                                                                            # cap
    parts.append(lathe([(1.06, 0), (1.08, 0.16)], 8, C.TRIM_DARK, phase=ph).move(0, y, 0))
    prof = [(1.08, 0.1), (0.98, 0.6), (0.68, 1.12), (0.28, 1.52), (0.03, 1.66)]
    parts.append(lathe([(1.0, 0.1), (0.92, 0.6), (0.63, 1.1), (0.24, 1.5), (0.0, 1.62)], 8, C.ROOF_DARK, phase=ph).move(0, y, 0))
    parts += _shingle_cone(rng, prof, y, 16, [C.ROOF, C.ROOF, C.ROOF_DARK], 6)
    parts += [icosphere(0.11, 1, C.FLOWER_YELLOW).move(0, y + 1.76, 0), _rod(np.array([0, y + 0.6, -0.9]), np.array([0, 3.2, -2.3]), 0.05, C.TRIM, 5)]
    parts.append(cylinder(0.14, 0.14, 0.95, 7, C.TRIM_DARK).rot("x", 90).move(0, y + 0.55, 0.6))
    hub = np.array([0.0, y + 0.55, 1.5])
    sails = [icosphere(0.21, 1, C.METAL).move(*hub)]
    for k in range(4):                                                                 # sails with lattice
        a = math.radians(20 + 90 * k)
        u = np.array([math.cos(a), math.sin(a), 0.0])
        v = np.array([-math.sin(a), math.cos(a), 0.0])
        sails.append(_rod(hub, hub + u * 4.4, 0.085, C.TRIM_DARK, 5))
        for t in np.linspace(0.8, 4.3, 8):
            sails.append(_rod(hub + u * t + v * 0.02, hub + u * t + v * 0.8, 0.034, C.TRIM, 4))
        sails.append(_rod(hub + u * 0.8 + v * 0.75, hub + u * 4.3 + v * 0.8, 0.045, C.TRIM, 4))
        for t0, t1, c in ((0.95, 2.0, C.CREAM), (2.05, 3.1, C.FLOWER_WHITE), (3.15, 4.2, C.CREAM)):       # three cloth panels, billowing a little
            if (k, t0) in ((1, 3.15), (3, 2.05)):
                continue                                                                  # some are furled
            q = [hub + u * t0 + v * 0.1, hub + u * t1 + v * 0.1, hub + u * t1 + v * 0.74, hub + u * t0 + v * 0.74]; mid = sum(q) / 4 + np.array([0, 0, 0.13])
            V = [tuple(p + np.array([0, 0, 0.05])) for p in q] + [tuple(mid)] + [tuple(p + np.array([0, 0, 0.02])) for p in q]
            F_ = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (5, 7, 6), (5, 8, 7), (0, 5, 6), (0, 6, 1), (1, 6, 7), (1, 7, 2), (2, 7, 8), (2, 8, 3), (3, 8, 5), (3, 5, 0)]
            sails.append(Mesh(V, F_, [c] * len(F_)))
    for k in range(3):                                                                 # flour sacks and a millstone
        x = 1.05 + 0.3 * (k % 2); parts.append(icosphere(0.24, 1, C.CREAM).scale(1, 1.15, 0.8).move(x, 0.2 + 0.32 * (k == 2), 1.35 - 0.36 * (k // 2) - 0.1 * k)); parts.append(cylinder(0.07, 0.12, 0.1, 6, C.CREAM).move(x, 0.44 + 0.32 * (k == 2), 1.35 - 0.36 * (k // 2) - 0.1 * k))
    parts += [cylinder(0.42, 0.42, 0.16, 12, C.STONE_LIGHT).rot("x", 78).move(-1.25, 0.42, 1.05), cylinder(0.11, 0.11, 0.18, 7, C.STONE_DARK).rot("x", 78).move(-1.25, 0.43, 1.06)]
    res = _lm(parts, [2, 2], "timber", collider={"shape": "cylinder", "radius": 1.45, "height": 7.9})
    res["movers"] = [{"name": "sails", "mesh": merge(*sails), "pivot": tuple(hub), "kind": "spin", "axis": (0, 0, -1)}]
    return res


@asset("chapel", "landmark", ["landmark", "europe", "church"], [{"seed": 1131, "suffix": ""}], name="Kapelle")
def chapel(rng):
    """Village chapel: coursed ashlar, stepped buttresses, lancet windows with leaded glass,
    slate roof laid slate by slate, rose window in the west gable, bell tower with louvred
    belfry, clock, corner pinnacles and an octagonal broach spire with lucarnes."""
    parts = []
    W, H, rise = 1.8, 3.6, 2.2
    z0, z1 = -2.8, 1.6                                       # nave from west gable to tower
    t = 0.4
    # plinth and floor
    parts.append(slab(-W - 0.1, W + 0.1, 0, 0.45, z0 - 0.1, z1, C.PLINTH))
    parts += stone_row(-W - 0.1, W + 0.1, 0.0, 0.45, z0 - 0.1, rng, [C.PLINTH, C.STONE, C.STONE_DARK], (0.02, 0.04), 0.35, 0.6)
    # side walls with three lancets each
    wz = (-1.9, -0.6, 0.7)
    for side in (1, -1):
        ops = [((z - 0.27) * side if side > 0 else -z - 0.27, (z + 0.27) * side if side > 0 else -z + 0.27, 1.25, 2.45, "pointed") for z in wz]
        lx0, lx1 = (z0, z1) if side > 0 else (-z1, -z0)
        wall = F.masonry_wall(lx0, lx1, 0.45, H - 0.15, ops, rng, t)
        parts += F.place(wall, -90 if side > 0 else 90, side * (W - t / 2), 0, 0)
        for z in (-1.25, 0.05, z0 + 0.15):
            parts += F.place(F.buttress(3.0, 0.5, 0.34, rng), -90 if side > 0 else 90, side * W, 0, z)
        # cornice on corbels
        parts.append(slab(side * W - 0.12 if side > 0 else -W - 0.12, side * W + 0.12 if side > 0 else -W + 0.12, H - 0.15, H, z0 - 0.1, z1, C.TRIM))
        for z in np.arange(z0 + 0.2, z1, 0.45):
            parts.append(slab(side * (W + 0.04) - 0.05, side * (W + 0.04) + 0.05, H - 0.3, H - 0.15, z - 0.06, z + 0.06, C.TRIM))
    # west end: wall with a lancet, gable with rose window and coping
    west = F.masonry_wall(-W, W, 0.45, H, [(-0.3, 0.3, 1.2, 2.6, "pointed")], rng, t)
    parts += F.place(west, 0, 0, 0, z0 + t / 2)
    gz = z0 + t / 2
    parts.append(prism([(-W, H), (W, H), (0, H + rise - 0.05)], gz - t / 2 + 0.02, gz + t / 2, C.WALL_DARK))
    y = H
    while y < H + rise - 0.2:
        h = 0.36
        half = W * (1 - (y + h - H) / rise) - 0.05
        if half > 0.12:
            for a, b in ((-half, -0.62), (0.62, half)) if H + 0.25 < y + h and y < H + 1.4 else ((-half, half),):
                if b - a > 0.1:
                    parts += stone_row(a, b, y, y + h, gz - t / 2, rng, [C.WALL, C.WALL, C.STONE_LIGHT], (0.012, 0.03), 0.4, 0.7, 0.03)
        y += h
    parts += F.place(F.tracery_rose(0.5, 0.0, rng), 0, 0, H + 0.82, gz - t / 2 - 0.02)
    ez = z1 - 0.2                                            # east gable, meets the tower
    parts.append(prism([(-W, H), (W, H), (0, H + rise - 0.05)], ez - 0.2, ez + 0.2, C.WALL_DARK))
    y = H
    while y < H + rise - 0.2:
        half = W * (1 - (y + 0.36 - H) / rise) - 0.05
        if half > 0.12:
            parts += [q.rot("y", 180).move(0, 0, 2 * ez) for q in stone_row(-half, half, y, y + 0.36, ez - 0.2, rng, [C.WALL, C.WALL, C.STONE_LIGHT], (0.012, 0.03), 0.4, 0.7, 0.03)]
        y += 0.36
    for sx in (-1, 1):                                       # coping stones up the rakes
        parts.append(beam(sx * (W + 0.12), H - 0.05, 0.0, H + rise + 0.07, 0.16, 0.5, 0, C.TRIM).move(0, 0, gz))
    parts.append(slab(-0.03, 0.03, H + rise, H + rise + 0.5, gz - 0.03, gz + 0.03, C.METAL))
    parts.append(slab(-0.16, 0.16, H + rise + 0.32, H + rise + 0.37, gz - 0.03, gz + 0.03, C.METAL))
    # slate roof
    run = W + 0.12
    for side in (1, -1):
        plane = F.slate_roof(z1 - z0 + 0.35, run, rise, rng, eave=0.3)
        parts += F.place(plane, 90 if side > 0 else -90, side * run, H - 0.05, (z0 + z1) / 2 - 0.05)
    parts.append(_rod(np.array((0, H + rise + 0.02, z0 - 0.15)), np.array((0, H + rise + 0.02, z1)), 0.07, C.ROOF_DARK, 6))

    # bell tower at the entrance (+Z)
    T, TH = 1.1, 6.6
    tz = z1 + T - 0.1
    parts.append(slab(-T - 0.1, T + 0.1, 0, 0.45, tz - T - 0.1, tz + T + 0.1, C.PLINTH))
    portal = (-0.55, 0.55, 0.0, 1.85, "pointed")
    small = (-0.17, 0.17, 2.75, 3.45, "pointed")
    bell_o = (-0.38, 0.38, 4.75, 5.55, "pointed")
    for face, deg in enumerate((180, -90, 0, 90)):
        ops = [small, bell_o] + ([portal] if face == 0 else [])
        wall = F.masonry_wall(-T, T, 0.45 if face else 0.0, TH, ops if face != 2 else [bell_o], rng, t, glass=True, louvred=(bell_o,))
        wall += F.louvre(bell_o, -t / 2 + 0.05)
        dx = {-90: T - t / 2, 90: -(T - t / 2)}.get(deg, 0.0)
        dz = tz + (T - t / 2 if deg == 180 else (-(T - t / 2) if deg == 0 else 0.0))
        parts += F.place(wall, deg, dx, 0, dz)
    for sx in (-1, 1):
        for sz in (-1, 1):
            parts += [q.move(0, 0, tz) for q in F.quoins(TH, rng, sx * T, sz * T)]
    for yy, d in ((3.25, 0.06), (4.6, 0.06), (TH - 0.12, 0.12)):                        # string courses, cornice
        parts.append(slab(-T - d, T + d, yy, yy + 0.14, tz - T - d, tz + T + d, C.TRIM))
    for sx in (-1, 1):                                                                   # corner pinnacles
        for sz in (-1, 1):
            pin = lathe([(0.15, 0), (0.15, 0.25), (0.0, 0.85)], 4, C.TRIM, phase=math.pi / 4)
            parts.append(pin.move(sx * (T - 0.05), TH + 0.02, tz + sz * (T - 0.05)))
    # portal: doors, stepped archivolts, steps
    pz = tz + T
    parts += [d.move(0, 0, pz - 0.05) for d in plank_door(portal, 0.0, double=True)]
    for k, grow in enumerate((0.1, 0.22)):
        arc = arch_poly(portal[0] - grow, portal[1] + grow, portal[3], 9, shape="pointed")
        for i in range(len(arc) - 1):
            (ax, ay), (bx, by) = arc[i], arc[i + 1]
            parts.append(beam(ax, ay, bx, by, 0.11, 0.1 + k * 0.06, pz + 0.04 + k * 0.03, C.TRIM).move(0, 0.055, 0))
        for sx in (-1, 1):
            parts.append(slab(sx * (0.55 + grow) - 0.055, sx * (0.55 + grow) + 0.055, 0.0, portal[3], pz - 0.02, pz + 0.1 + k * 0.06, C.TRIM))
    for k in range(3):
        parts.append(slab(-0.95 + k * 0.08, 0.95 - k * 0.08, -0.1, 0.05 + k * 0.13, pz + 0.55 - k * 0.2, pz + 0.75 - k * 0.2, C.STONE_LIGHT if k % 2 else C.PLINTH))
    # clock above the small window
    parts.append(cylinder(0.36, 0.36, 0.05, 16, C.TRIM).rot("x", 90).move(0, 4.05, pz + 0.04))
    parts.append(cylinder(0.31, 0.31, 0.05, 16, C.CREAM).rot("x", 90).move(0, 4.05, pz + 0.07))
    for k in range(12):
        a = 2 * math.pi * k / 12
        parts.append(slab(-0.012, 0.012, 0.24, 0.29, -0.01, 0.01, C.TRIM_DARK).rot("z", math.degrees(a)).move(0, 4.05, pz + 0.1))
    parts.append(beam(0, 4.05, 0.0, 4.27, 0.035, 0.02, pz + 0.11, C.TRIM_DARK))
    parts.append(beam(0, 4.05, 0.15, 4.0, 0.035, 0.02, pz + 0.12, C.TRIM_DARK))
    # bell inside the belfry
    parts.append(lathe([(0.0, 0.0), (0.38, 0.0), (0.34, 0.08), (0.22, 0.42), (0.1, 0.55), (0.0, 0.56)], 10, C.METAL).move(0, 4.85, tz))
    # octagonal broach spire laid in bands, with four lucarnes
    sp = lathe([(T * 1.12, 0), (T * 0.98, 0.35), (T * 0.62, 1.2), (0.0, 4.0)], 8, C.ROOF, phase=math.pi / 8)
    sp = sp.paint(lambda n, c: C.ROOF_DARK if (int((c[1]) / 0.32) % 2) else C.ROOF)
    parts.append(sp.move(0, TH + 0.1, tz))
    for deg in (0, 90, 180, 270):                                                        # lucarnes
        luc = [slab(-0.14, 0.14, 0.0, 0.3, 0.45, 0.86, C.ROOF), slab(-0.09, 0.09, 0.04, 0.24, 0.86, 0.875, C.TRIM_DARK),
               prism([(-0.19, 0.3), (0.19, 0.3), (0.0, 0.52)], 0.42, 0.9, C.ROOF_DARK)]
        parts += [q.rot("y", deg).move(0, TH + 1.05, tz) for q in luc]
    parts.append(icosphere(0.09, 1, C.FLOWER_YELLOW).move(0, TH + 4.15, tz))
    parts.append(slab(-0.03, 0.03, TH + 4.1, TH + 4.95, tz - 0.03, tz + 0.03, C.FLOWER_YELLOW))
    parts.append(slab(-0.2, 0.2, TH + 4.62, TH + 4.68, tz - 0.03, tz + 0.03, C.FLOWER_YELLOW))
    return _lm(parts, [2, 3], "stone", collider={"shape": "mesh"})


@asset("watchtower", "landmark", ["landmark", "europe", "tower", "wood"], [{"seed": 1132, "suffix": ""}], name="Wachturm")
def watchtower(rng):
    parts = []
    legs = [(-0.8, -0.8), (0.8, -0.8), (0.8, 0.8), (-0.8, 0.8)]
    for x, z in legs:
        parts.append(pole(x * 1.15, 0, z * 1.15, x * 0.85, 4.6, z * 0.85, 0.11, C.WOOD, 6))
        parts.append(slab(x * 1.15 - 0.18, x * 1.15 + 0.18, 0, 0.2, z * 1.15 - 0.18, z * 1.15 + 0.18, C.STONE))
    for k, (a, b) in enumerate(zip(legs, legs[1:] + legs[:1])):                          # cross bracing
        for y0, y1 in ((0.4, 2.3), (2.3, 4.2)):
            f0, f1 = 1.15 - 0.3 * y0 / 4.6, 1.15 - 0.3 * y1 / 4.6
            parts.append(pole(a[0] * f0, y0, a[1] * f0, b[0] * f1, y1, b[1] * f1, 0.05, C.WOOD_LIGHT, 5))
            parts.append(pole(b[0] * f0, y0, b[1] * f0, a[0] * f1, y1, a[1] * f1, 0.05, C.WOOD_LIGHT, 5))
    parts.append(slab(-1.2, 1.2, 4.5, 4.7, -1.2, 1.2, C.WOOD))
    for k in range(9):
        x = -1.15 + k * 0.29
        for face in range(4):
            parts.append(slab(x - 0.06, x + 0.06, 4.7, 5.6, -1.2, -1.1, C.WOOD_LIGHT if k % 2 else C.WOOD).rot("y", 90 * face))
    for x, z in legs:
        parts.append(cylinder(0.07, 0.07, 2.0, 5, C.WOOD).move(x * 1.3, 4.7, z * 1.3))
    parts.append(lathe([(1.7, 0), (0.0, 1.3)], 4, C.ROOF, phase=math.pi / 4).move(0, 6.7, 0))
    parts.append(lathe([(1.68, 0), (1.68, 0.1), (0.0, 0.1)], 4, C.ROOF_DARK, phase=math.pi / 4).move(0, 6.6, 0))
    for k in range(12):                                                                   # ladder
        parts.append(slab(-0.25, 0.25, 0.3 + k * 0.36, 0.34 + k * 0.36, 1.25 - k * 0.012, 1.3 - k * 0.012, C.WOOD_LIGHT))
    for sx in (-1, 1):
        parts.append(pole(sx * 0.27, 0, 1.38, sx * 0.27, 4.6, 1.12, 0.035, C.WOOD, 5))
    parts.append(slab(-0.02, 0.02, 7.9, 8.8, -0.02, 0.02, C.TRIM_DARK))                    # banner
    flag = merge(*[slab(0.02 + k * 0.15, 0.17 + k * 0.15, 8.4 - k * 0.01, 8.78 - k * 0.02, -0.01, 0.01, C.RED) for k in range(4)])
    res = _lm(parts, [2, 2], "timber")
    res["movers"] = [{"name": "flag", "mesh": flag, "pivot": (0.0, 8.6, 0.0), "kind": "wave", "axis": (0, 1, 0), "amp": 18.0}]
    return res


@asset("lighthouse", "landmark", ["landmark", "coast", "tower"], [{"seed": 1133, "suffix": ""}], name="Leuchtturm")
def lighthouse(rng):
    parts = [lathe([(1.62, 0), (1.5, 0.75), (0.0, 0.75)], 12, C.STONE_DARK)]
    parts += _ring_blocks(rng, 1.7, 1.56, 0, 0.78, 2, 15, [C.STONE, C.STONE_LIGHT, C.STONE], out=0.06, depth=0.24)
    parts.append(lathe([(1.5, 0), (1.44, 0.12), (0, 0.12)], 12, C.STONE_LIGHT).move(0, 0.76, 0))
    y0, y1 = 0.86, 8.86; R = lambda y: 1.27 - 0.62 * ((y - y0) / (y1 - y0)) ** 0.8; bands = 5; h = (y1 - y0) / bands
    for k in range(bands):                                                   # red and white, every band with its own courses
        a, col = y0 + k * h, C.RED if k % 2 else C.CREAM
        parts.append(lathe([(R(a), 0), (R(a + h / 2), h / 2), (R(a + h), h)], 12, col).move(0, a, 0))
        parts += _ring_blocks(rng, R(a) + 0.015, R(a + h) + 0.015, a + 0.06, a + h - 0.06, 5, 12, [col], out=0.025, density=0.42, depth=0.08, skip=lambda t, y: math.cos(t) > 0.8 and y < 3.4)
        parts.append(lathe([(R(a + h) + 0.05, 0), (R(a + h) + 0.05, 0.09)], 12, C.STONE_LIGHT if k < bands - 1 else col).move(0, a + h - 0.05, 0))
    parts += [p.move(0, 0.9, 1.2) for p in _door(0.78, 1.7, C.ACCENT_DARK)]
    for k in range(4):                                                       # steps down from the plinth
        parts.append(box(1.15 + 0.12 * k, 0.19, 0.3, C.STONE_LIGHT if k % 2 else C.STONE).move(0, 0.57 - 0.19 * k, 1.68 + 0.27 * k))
    for k, yy in enumerate((3.3, 4.95, 6.6, 2.2)):
        parts += _on_ring(_window(0.34, 0.5, yy, C.STONE_LIGHT), R(yy + 0.25) * math.cos(math.pi / 12), (0, 120, 240, 180)[k])
    y = y1
    for k in range(12):                                                      # corbels carry the gallery
        parts.append(prism([(0.55, 0.0), (1.12, 0.42), (0.55, 0.42)], -0.07, 0.07, C.STONE_LIGHT).rot("y", 30 * k).move(0, y - 0.12, 0))
    parts.append(lathe([(0.66, 0), (1.22, 0.3), (1.3, 0.34), (1.3, 0.5), (0, 0.5)], 12, C.STONE_LIGHT).move(0, y, 0))
    for k in range(12):
        a = 2 * math.pi * (k + 0.5) / 12; p = np.array([math.cos(a) * 1.2, y + 0.5, math.sin(a) * 1.2]); a2 = 2 * math.pi * (k + 1.5) / 12; q = np.array([math.cos(a2) * 1.2, y + 0.5, math.sin(a2) * 1.2])
        parts.append(_rod(p, p + (0, 0.62, 0), 0.035, C.METAL, 5)); parts.append(icosphere(0.06, 0, C.METAL).move(*(p + (0, 0.66, 0))))
        for hh, rr in ((0.6, 0.034), (0.32, 0.022)):
            parts.append(_rod(p + (0, hh, 0), q + (0, hh, 0), rr, C.METAL, 4))
    parts.append(lathe([(0.8, 0), (0.76, 0.36), (0.82, 0.38), (0.82, 0.44)], 10, C.RED).move(0, y + 0.5, 0))
    parts.append(cylinder(0.62, 0.62, 1.0, 10, C.LAMP).move(0, y + 0.92, 0))               # lantern room (glows)
    for k in range(10):
        a = 2 * math.pi * k / 10; p = np.array([math.cos(a) * 0.66, y + 0.92, math.sin(a) * 0.66]); a2 = a + 2 * math.pi / 10; q = np.array([math.cos(a2) * 0.66, y + 0.92, math.sin(a2) * 0.66])
        parts.append(_rod(p, p + (0, 1.0, 0), 0.036, C.METAL, 4)); parts.append(_rod(p + (0, 0.5, 0), q + (0, 0.5, 0), 0.024, C.METAL, 4))
    parts.append(lathe([(0.9, 0), (0.9, 0.09), (0.0, 0.09)], 10, C.METAL).move(0, y + 1.9, 0))
    parts.append(lathe([(0.86, 0), (0.72, 0.36), (0.4, 0.66), (0.14, 0.8), (0.0, 0.82)], 10, C.RED).move(0, y + 1.98, 0))
    parts += [icosphere(0.13, 1, C.FLOWER_YELLOW).move(0, y + 2.86, 0), cylinder(0.035, 0.01, 0.65, 5, C.METAL).move(0, y + 2.92, 0), slab(0.03, 0.42, y + 3.18, y + 3.3, -0.015, 0.015, C.METAL)]
    from recipes.nature import _stone
    for k in range(9):                                                       # surf-worn boulders round the foot
        a = 0.95 + (2 * math.pi - 1.4) * k / 8 + math.pi / 2 - 0.25; d = rng.uniform(1.85, 2.1); parts.append(_stone(rng, rng.uniform(0.4, 0.75), 0.7, moss=False).move(math.cos(a) * d * 1.0, 0, -math.sin(a) * d if False else math.sin(a) * d) if math.sin(a) < 0.72 else Mesh())
    return _lm(parts, [2, 2], "white", collider={"shape": "cylinder", "radius": 1.7, "height": 12.0})


@asset("factory_chimney", "landmark", ["landmark", "industry", "chimney"], [{"seed": 1134, "suffix": ""}], name="Fabrikschlot")
def factory_chimney(rng):
    parts = [slab(-1.05, 1.05, 0.4, 2.3, -1.05, 1.05, C.WALL), slab(-1.2, 1.2, 0, 0.42, -1.2, 1.2, C.PLINTH), slab(-1.18, 1.18, 2.3, 2.42, -1.18, 1.18, C.TRIM), slab(-1.1, 1.1, 2.42, 2.55, -1.1, 1.1, C.WALL_DARK)]
    for face in range(4):                                                    # base with corner piers and brick courses
        P = [slab(-1.14, -0.8, 0.42, 2.3, 1.04, 1.14, C.WALL), slab(0.8, 1.14, 0.42, 2.3, 1.04, 1.14, C.WALL)]
        for k in range(7):
            for i in range(4):
                if rng.random() < 0.55 and not (face == 0 and abs(i - 1.5) < 1.1 and k < 5):
                    P.append(box(0.35, 0.2, 0.08, C.WALL if rng.random() < 0.6 else C.WALL_DARK).move(-0.57 + 0.38 * i + 0.09 * (k % 2), 0.5 + 0.25 * k, 1.05))
        parts.append(merge(*P).rot("y", 90 * face))
    door = (-0.42, 0.42, 0.42, 1.55, "seg")
    parts.append(fill(door, 1.05, 1.1, C.METAL)); parts += arch_band(door, 0.0, 0.16, 1.12, 0.07, C.TRIM, C.TRIM, 8)
    y0, H = 2.55, 11.0; R = lambda y: 0.9 - (y - y0) / H * 0.4
    parts.append(lathe([(R(y0), 0), (R(y0 + H), H)], 12, C.WALL).move(0, y0, 0))
    parts += _ring_blocks(rng, R(y0) + 0.01, R(y0 + H) + 0.01, y0 + 0.05, y0 + H - 0.1, 34, 12, [C.WALL, C.WALL, C.WALL_DARK, C.TRIM], out=0.02, density=0.4, depth=0.08)
    for k in range(5):                                                       # light bands and iron hoops with bolts
        yy = 4.2 + k * 1.95; r = R(yy)
        parts.append(cylinder(r + 0.055, r + 0.05, 0.17, 12, C.TRIM if k % 2 == 0 else C.METAL).move(0, yy, 0))
        if k % 2:
            parts += [box(0.12, 0.24, 0.12, C.METAL).move(0, yy - 0.03, r + 0.07).rot("y", 90 * i + 45) for i in range(4)]
    top = y0 + H
    parts.append(lathe([(0.52, 0), (0.6, 0.14), (0.6, 0.26), (0.72, 0.36), (0.72, 0.62), (0.62, 0.68), (0.46, 0.68), (0.44, 0.5), (0, 0.5)], 12, C.TRIM).move(0, top - 0.1, 0))
    parts += _ring_blocks(rng, 0.66, 0.66, top + 0.02, top + 0.24, 1, 12, [C.WALL_DARK, C.TRIM], out=0.03, depth=0.12)
    for k in range(26):                                                      # climbing irons
        yy = 2.9 + k * 0.41; parts.append(box(0.34, 0.045, 0.045, C.METAL).move(0, yy, R(yy) + 0.13))
        if k % 2 == 0:
            parts += [box(0.045, 0.045, 0.16, C.METAL).move(sx * 0.15, yy, R(yy) + 0.06) for sx in (-1, 1)]
    return _lm(parts, [1, 1], "brick", collider={"shape": "cylinder", "radius": 1.2, "height": 14.0})


# ------------------------------------------------------------- Steppe, Tropen
@asset("yurt", "landmark", ["landmark", "steppe", "tent"], [{"seed": 1140, "suffix": ""}], name="Jurte")
def yurt(rng):
    parts = []
    R = 2.0
    parts.append(lathe([(R, 0), (R, 1.5), (R + 0.05, 1.55), (0.45, 2.7), (0.45, 2.75), (0.0, 2.75)], 16, C.CREAM))
    for yy in (0.25, 1.25):                                                               # felt bands
        parts.append(cylinder(R + 0.02, R + 0.02, 0.12, 16, C.ACCENT).move(0, yy, 0))
    for k in range(16):                                                                   # roof ropes
        a = 2 * math.pi * (k + 0.5) / 16
        parts.append(_rod(np.array([math.cos(a) * (R + 0.07), 1.55, math.sin(a) * (R + 0.07)]),
                          np.array([math.cos(a) * 0.5, 2.72, math.sin(a) * 0.5]), 0.018, C.ACCENT_DARK, 4))
    for k in range(8):                                                                    # lattice bands around
        a = 2 * math.pi * k / 8
        p = np.array([math.cos(a) * (R + 0.03), 0.0, math.sin(a) * (R + 0.03)])
        parts.append(_rod(p + np.array([0, 0.4, 0]), p + np.array([0, 1.2, 0]), 0.02, C.ACCENT_DARK, 4))
    parts.append(cylinder(0.48, 0.48, 0.2, 10, C.ACCENT).move(0, 2.7, 0))                 # crown
    parts.append(cylinder(0.06, 0.06, 0.6, 5, C.METAL).move(0.2, 2.7, 0.1))               # stove pipe
    parts.append(slab(-0.45, 0.45, 0, 1.45, R - 0.08, R + 0.06, C.ACCENT))                 # painted door
    parts.append(slab(-0.38, 0.38, 0.08, 1.35, R + 0.05, R + 0.08, C.ACCENT_DARK))
    parts.append(slab(-0.55, 0.55, 1.45, 1.6, R - 0.05, R + 0.1, C.ACCENT))
    for k in range(3):
        parts.append(slab(-0.25, 0.25, 0.35 + k * 0.35, 0.4 + k * 0.35, R + 0.08, R + 0.1, C.FLOWER_YELLOW))
    return _lm(parts, [2, 2], "tropic", collider={"shape": "cylinder", "radius": R, "height": 2.9})


@asset("tipi", "landmark", ["landmark", "prairie", "tent"], [{"seed": 1141, "suffix": ""}], name="Tipi")
def tipi(rng):
    parts = []
    H, R, n = 4.0, 1.55, 11; T = H - 0.55; rad = lambda y: 0.17 + (R - 0.17) * (1 - y / T) ** 1.06
    ang = [2 * math.pi * (k + 0.5) / n + math.pi / 2 for k in range(n)]
    rows = [0.0, 0.42, 0.6, 1.25, 2.15, 2.4, 3.05, T]; cols = [C.ACCENT_DARK, C.FLOWER_YELLOW, C.CREAM, C.CREAM, C.RED, C.CREAM, C.SOIL]
    for (ya, yb), c in zip(zip(rows[:-1], rows[1:]), cols):                   # hides stretched over the poles, sagging a little in between
        for k in range(n):
            a, b = ang[k], ang[(k + 1) % n]; m = (a + (b if b > a else b + 2 * math.pi)) / 2
            P = lambda t, y, s: (math.cos(t) * rad(y) * s, y, math.sin(t) * rad(y) * s)
            V = [P(a, ya, 1), P(m, ya, 0.94), P(b, ya, 1), P(a, yb, 1), P(m, yb, 0.94), P(b, yb, 1)]
            parts.append(Mesh(V, [(0, 3, 4), (0, 4, 1), (1, 4, 5), (1, 5, 2)], [c] * 4))
    for k in range(n):                                                       # pegs, and the lodge poles that cross above
        a = ang[k]; d = np.array([math.cos(a), 0, math.sin(a)])
        parts.append(_rod(d * R * 0.985, d * -0.42 + np.array([0, H + 0.55 + 0.12 * (k % 3), 0]), 0.045, C.WOOD if k % 2 else C.BARK, 5))
        parts.append(_rod(d * (R + 0.13) + np.array([0, 0.16, 0]), d * (R - 0.02) + np.array([0, -0.04, 0]), 0.032, C.WOOD_LIGHT, 4))
    parts.append(cylinder(0.24, 0.22, 0.13, 8, C.TRIM).move(0, T - 0.03, 0))
    tilt = math.degrees(math.atan2(R - 0.17, T))
    door = [prism([(-0.42, 0), (0.42, 0), (0.0, 1.45)], -0.03, 0.02, C.TRIM_DARK), prism([(0.05, 0.0), (0.5, 0.0), (0.22, 1.32)], 0.02, 0.08, C.WOOD_LIGHT).rot("y", 24)]
    door += [_rod(np.array([-0.45, 0, 0.03]), np.array([0, 1.52, 0.03]), 0.035, C.RED, 5), _rod(np.array([0.45, 0, 0.03]), np.array([0, 1.52, 0.03]), 0.035, C.RED, 5)]
    parts += [p.rot("x", -tilt).move(0, 0.02, R * 0.985) for p in door]
    for k in range(5):                                                       # lacing pins above the door
        y = 1.75 + 0.28 * k; parts.append(box(0.24, 0.045, 0.05, C.WOOD).move(0, y, rad(y) * 0.97))
    for k in (1, 3, 5, 7, 9):                                                # painted hands and suns between the bands
        a = math.degrees(ang[k]); y = 1.55; r = rad(y + 0.15) * 1.0
        sign = [icosphere(0.15, 1, C.RED if k % 4 == 1 else C.ACCENT).scale(1, 1, 0.25)] + [box(0.05, 0.13, 0.04, C.RED if k % 4 == 1 else C.ACCENT).move(0, 0.18, 0).rot("z", 60 * j) for j in range(6)]
        parts.append(merge(*sign).rot("x", -tilt).move(0, y + 0.15, r).rot("y", 90 - a))
    for k in range(7):                                                       # fire ring
        a = 2 * math.pi * k / 7; parts.append(icosphere(0.13, 0, C.STONE).scale(1, 0.7, 1).move(1.25 + math.cos(a) * 0.3, 0.05, 1.75 + math.sin(a) * 0.3))
    parts += [_rod(np.array([1.05, 0.03, 1.62]), np.array([1.42, 0.16, 1.88]), 0.045, C.BARK, 5), _rod(np.array([1.4, 0.03, 1.6]), np.array([1.1, 0.16, 1.9]), 0.045, C.BARK, 5)]
    return _lm(parts, [2, 2], "log", collider={"shape": "cylinder", "radius": R, "height": H})


@asset("round_hut", "landmark", ["landmark", "africa", "tropics", "hut"], [{"seed": 1142, "suffix": ""}], name="Rundhütte")
def round_hut(rng):
    parts = []
    R = 1.5
    parts.append(lathe([(R + 0.1, 0), (R + 0.1, 0.25), (R, 0.3), (R - 0.03, 2.0), (0, 2.0)], 14, C.DIRT))
    parts.append(cylinder(R + 0.01, R + 0.01, 0.2, 14, C.DIRT_DARK).move(0, 0.3, 0))
    for k in range(14):                                                                   # painted pattern
        a = 2 * math.pi * k / 14
        parts.append(prism([(-0.12, 0), (0.12, 0), (0, 0.22)], -0.01, 0.01, C.SOIL_DARK if k % 2 else C.CREAM)
                     .rot("y", -math.degrees(a) + 90).move(math.cos(a) * (R + 0.005), 0.55, math.sin(a) * (R + 0.005)))
    door = (-0.38, 0.38, 0.0, 1.3, True)
    parts.append(fill(door, R - 0.06, R + 0.03, C.TRIM_DARK))
    parts += arch_band(door, 0.0, 0.08, R + 0.04, 0.04, C.SOIL_DARK, seg=8)
    roof = lathe([(R + 0.55, 0), (R + 0.5, 0.18), (0.25, 2.1), (0.0, 2.3)], 14, C.ROOF).move(0, 1.85, 0)
    parts.append(roof)
    for k in range(4):                                                                    # thatch layers
        r = R + 0.55 - k * 0.42
        yy = 1.85 + k * 0.5
        parts.append(lathe([(r + 0.04, 0), (r - 0.2, 0.22)], 14, C.ROOF_DARK).move(0, yy, 0))
    parts.append(cylinder(0.12, 0.0, 0.45, 6, C.TRIM).move(0, 4.1, 0))
    for k in range(3):
        a = rng.uniform(0, 2 * math.pi)
        parts.append(lathe([(0.0, 0), (0.16, 0.05), (0.2, 0.25), (0.1, 0.42), (0.12, 0.48), (0.0, 0.48)], 7, C.ROOF_DARK)
                     .move(math.cos(a) * (R + 0.5), 0, math.sin(a) * (R + 0.5)))
    return _lm(parts, [2, 2], "tropic", collider={"shape": "cylinder", "radius": R + 0.5, "height": 4.5})


@asset("stilt_hut", "landmark", ["landmark", "tropics", "hut", "water"], [{"seed": 1143, "suffix": ""}], name="Pfahlhütte")
def stilt_hut(rng):
    parts, det = [], []
    FL = 1.6                                                                  # deck height
    # stilts with a dark water line and cross bracing
    for x in (-1.45, 0, 1.45):
        for z in (-1.45, 0, 1.45, 2.55):
            if z == 2.55 and x == 0:
                continue
            parts.append(pole(x + rng.uniform(-0.03, 0.03), -1.2, z, x, FL - 0.1, z + rng.uniform(-0.03, 0.03), 0.085, C.TRIM, 6))
            parts.append(cylinder(0.095, 0.095, 0.25, 6, C.SOIL_DARK).move(x, -0.2, z))
            for q in range(3):                                                # barnacles
                a_ = rng.uniform(0, 2 * math.pi)
                parts.append(icosphere(0.025, 0, C.STONE_LIGHT).move(x + math.cos(a_) * 0.09, -0.25 + q * 0.07, z + math.sin(a_) * 0.09))
    for z in (-1.45, 1.45):
        parts.append(pole(-1.45, -0.1, z, 1.45, 1.2, z, 0.04, C.TRIM_DARK, 5))
        parts.append(pole(-1.45, 1.2, z, 1.45, -0.1, z, 0.04, C.TRIM_DARK, 5))
    for x in (-1.45, 1.45):
        parts.append(pole(x, 1.35, -1.6, x, 1.35, 2.7, 0.07, C.TRIM, 6))         # deck beams
    for z in (-1.45, 0, 1.45, 2.55):
        parts.append(pole(-1.6, 1.42, z, 1.6, 1.42, z, 0.06, C.TRIM, 6))
    # deck planks with gaps, a little uneven
    k = 0
    for x in np.arange(-1.7, 1.7, 0.17):
        if k == 14:                                                             # one plank missing
            k += 1; continue
        dy = rng.uniform(-0.012, 0.012)
        col = (C.WALL, C.WALL_DARK, C.WOOD_LIGHT)[int(rng.integers(3))]
        parts.append(slab(x + 0.01, x + 0.16, FL - 0.05 + dy, FL + dy, -1.7, 2.7 + rng.uniform(-0.05, 0.05), col))
        k += 1
    # bamboo walls with nodes, two lashed rails, windows with rolled mats
    def wall_run(axis, fixed, lo, hi, openings):
        out = []
        for u in np.arange(lo + 0.045, hi, 0.092):
            cut = [o for o in openings if o[0] - 0.04 < u < o[1] + 0.04]
            spans = [(FL, 3.75)]
            for o in cut:
                spans = [(a, min(b, o[2])) for a, b in spans] + [(o[3], 3.75)] if o[3] < 3.7 else [(a, min(b, o[2])) for a, b in spans]
            for ya, yb in spans:
                if yb - ya < 0.05:
                    continue
                col = (C.WALL, C.WALL, C.WOOD_LIGHT, C.WALL_DARK)[int(rng.integers(4))]
                x, z = (u, fixed) if axis == "x" else (fixed, u)
                out.append(cylinder(0.044, 0.044, yb - ya, 6, col, phase=rng.uniform(0, 1)).move(x, ya, z))
                yy = ya + rng.uniform(0.2, 0.5)
                while yy < yb - 0.1:
                    out.append(cylinder(0.05, 0.05, 0.03, 6, C.WALL_DARK).move(x, yy, z))
                    yy += rng.uniform(0.45, 0.7)
        for yy in (FL + 0.45, 3.35):
            p0 = (lo, yy, fixed) if axis == "x" else (fixed, yy, lo)
            p1 = (hi, yy, fixed) if axis == "x" else (fixed, yy, hi)
            outward = 0.06 * np.sign(fixed)
            q0 = list(p0); q1 = list(p1)
            if axis == "x":
                q0[2] += outward; q1[2] += outward
            else:
                q0[0] += outward; q1[0] += outward
            out.append(pole(*q0, *q1, 0.04, C.TRIM, 6))
            for u in np.arange(lo + 0.2, hi, 0.45):
                x, z = (u, fixed + outward) if axis == "x" else (fixed + outward, u)
                out.append(cylinder(0.052, 0.052, 0.05, 6, C.CREAM).move(x, yy - 0.025, z))
        return out
    win = (-0.45, 0.45, FL + 0.85, FL + 1.65)
    parts += wall_run("x", -1.3, -1.3, 1.3, [win])
    parts += wall_run("x", 1.3, -1.3, 1.3, [(-0.45, 0.45, FL, FL + 2.0)])      # front with door
    parts += wall_run("z", -1.3, -1.3, 1.3, [win])
    parts += wall_run("z", 1.3, -1.3, 1.3, [win])
    parts.append(slab(-1.28, 1.28, FL, 3.75, -1.28, 1.28, C.TRIM_DARK))       # dark interior
    for (axis, fixed) in (("x", -1.3), ("z", -1.3), ("z", 1.3)):              # windows: frame + rolled mat
        sgn = np.sign(fixed)
        def P(u, y, d=0.0):
            return (u, y, fixed + sgn * d) if axis == "x" else (fixed + sgn * d, y, u)
        parts.append(pole(*P(-0.55, win[3] + 0.05, 0.08), *P(0.55, win[3] + 0.05, 0.08), 0.035, C.TRIM, 5))
        parts.append(pole(*P(-0.55, win[2] - 0.03, 0.08), *P(0.55, win[2] - 0.03, 0.08), 0.035, C.TRIM, 5))
        parts.append(pole(*P(-0.47, win[3] - 0.08, 0.11), *P(0.47, win[3] - 0.08, 0.11), 0.06, C.PAPER, 7))
        for u in (-0.3, 0.3):
            parts.append(pole(*P(u, win[3] + 0.03, 0.12), *P(u, win[3] - 0.15, 0.12), 0.012, C.CREAM, 4))
    # door: curtain tied to one side, lantern, threshold
    parts.append(slab(1.32, 1.36, FL + 0.2, FL + 2.0, -0.45, -0.15, C.CLOTH))
    parts.append(slab(1.33, 1.37, FL + 1.0, FL + 1.05, -0.47, -0.13, C.CREAM))
    parts += [p.move(0, 0, 0) for p in paper_lantern(1.5, FL + 2.15, 0.6, 0.1, 0.24)]
    parts.append(slab(1.3, 1.55, FL + 2.1, FL + 2.15, 0.58, 0.62, C.TRIM_DARK))
    # roof: thatch with crossed ridge sticks
    body, d = _curved_roof(1.6, 1.0, 3.75, "thatch")
    parts.append(body); det.append(d)
    for sx in (-1, 1):
        parts.append(pole(sx * 0.2, 3.75 + 2.05, -0.15, -sx * 0.25, 3.75 + 2.6, 0.15, 0.035, C.TRIM_DARK, 5))
    # railing on the front deck with a drying net and fish
    for z in (-1.6, 2.6):
        for x in (1.62,):
            pass
    for x in (-1.6, 1.6):
        parts.append(pole(x, FL, 2.62, x, FL + 0.95, 2.62, 0.04, C.TRIM, 5))
    for x in np.arange(-1.6, 1.61, 0.8):
        parts.append(pole(x, FL, 2.62, x, FL + 0.95, 2.62, 0.035, C.TRIM, 5))
    parts.append(pole(-1.6, FL + 0.92, 2.62, 1.6, FL + 0.92, 2.62, 0.035, C.WALL, 5))
    parts.append(pole(-1.6, FL + 0.45, 2.62, -0.2, FL + 0.45, 2.62, 0.03, C.WALL, 5))
    net = (-1.55, -0.25, FL + 0.2, FL + 0.9, False)
    parts += [m.move(0, 0, 2.62) for m in lattice(net, 0.02, 0.09, 0.09, C.CREAM, w=0.012, d=0.01, diag=True)]
    for k, x in enumerate(np.linspace(0.2, 1.4, 5)):                           # fish on a line
        parts.append(icosphere(0.06, 1, C.STONE_LIGHT).scale(0.5, 1.6, 0.25).move(x, FL + 0.72, 2.66))
        parts.append(prism([(-0.04, 0), (0.04, 0), (0, 0.06)], -0.005, 0.005, C.STONE).rot("z", 180).move(x, FL + 0.64, 2.66))
    parts.append(pole(0.1, FL + 0.84, 2.66, 1.5, FL + 0.84, 2.66, 0.006, C.CREAM, 4))
    # ladder down to the canoe
    for k in range(6):
        parts.append(pole(-0.4, FL - 0.25 - k * 0.3, 2.75 + k * 0.08, 0.4, FL - 0.25 - k * 0.3, 2.75 + k * 0.08, 0.03, C.TRIM, 5))
    for sx in (-1, 1):
        parts.append(pole(sx * 0.4, FL, 2.7, sx * 0.4, -1.0, 3.2, 0.035, C.TRIM_DARK, 5))
    hull = lathe([(0.0, -1.3), (0.16, -1.0), (0.26, -0.3), (0.27, 0.3), (0.16, 1.0), (0.0, 1.3)], 8, C.TRIM).scale(1, 1, 0.6)
    hull = hull.rot("z", 90).move(0, 0.0, 0).scale(1, 1, 1)
    parts.append(hull.move(0.9, 0.08, 3.35))
    parts.append(slab(-0.9, 0.9, 0.08, 0.1, -0.13, 0.13, C.TRIM_DARK).move(0.9, 0.0, 3.35))
    parts.append(pole(0.2, 0.12, 3.2, 1.5, 0.45, 3.5, 0.02, C.WOOD_LIGHT, 4))   # paddle
    parts.append(pole(-0.4, FL - 0.2, 2.7, 0.3, 0.1, 3.35, 0.008, C.CREAM, 4))  # mooring rope
    # life on the deck: basket of fruit, pots, coconut shells
    parts.append(lathe([(0.0, 0), (0.22, 0.03), (0.27, 0.18), (0.0, 0.18)], 8, C.WALL_DARK).move(-1.0, FL, 2.05))
    for q in range(4):
        parts.append(icosphere(0.065, 0, (C.FLOWER_YELLOW, C.ACCENT, C.LEAF_LIGHT, C.RED)[q]).move(-1.05 + q * 0.05, FL + 0.2, 2.02 + (q % 2) * 0.06))
    for x in (0.95, 1.25):
        parts.append(lathe([(0.1, 0), (0.13, 0.22), (0.0, 0.22)], 7, C.ROOF_DARK).move(x, FL, 1.75))
        parts.append(icosphere(0.16, 1, C.LEAF).scale(1, 1.2, 1).move(x, FL + 0.38, 1.75))
    parts.append(icosphere(0.08, 1, C.SOIL).scale(1, 0.6, 1).move(-0.3, FL + 0.03, 2.3))
    return _lm(parts, [2, 2], "tropic", det, {"shape": "mesh"})


@asset("igloo", "landmark", ["landmark", "arctic", "snow"], [{"seed": 1144, "suffix": ""}], name="Iglu")
def igloo(rng):
    parts = []
    R = 1.6
    rows = 7
    for k in range(rows):                                                                 # spiral of snow blocks
        a0, a1 = (math.pi / 2) * k / rows, (math.pi / 2) * (k + 1) / rows
        y0, y1 = R * math.sin(a0), R * math.sin(a1)
        r0, r1 = R * math.cos(a0), R * math.cos(a1)
        n = max(3, int(2 * math.pi * r0 / 0.55))
        for b in range(n):
            t0 = 2 * math.pi * (b + 0.5 * (k % 2)) / n
            t1 = 2 * math.pi * (b + 1 + 0.5 * (k % 2)) / n - 0.04
            pts = []
            for (r, y) in ((r0, y0 + 0.015), (r1, y1 - 0.015)):
                for t in (t0 + 0.02, t1):
                    pts.append((math.cos(t) * r, y, math.sin(t) * r))
            inner = [(p[0] * 0.85, p[1], p[2] * 0.85) for p in pts]
            V = pts + inner
            F = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5)]
            m = Mesh(V, F, [C.SNOW if (b + k) % 3 else C.ICE] * 12)
            if m.volume() < 0:
                m.f = m.f[:, ::-1]
            parts.append(m)
    parts.append(icosphere(0.22, 1, C.SNOW).scale(1, 0.4, 1).move(0, R - 0.02, 0))
    parts.append(lathe([(R * 0.98, 0), (R * 0.98, 0.02), (0, 0.02)], 14, C.ICE_DARK))
    tunnel = []                                                                           # entrance tunnel
    for k in range(5):
        a0, a1 = math.pi * k / 5, math.pi * (k + 1) / 5
        tunnel.append(slab(-0.08, 0.08, 0, 0.18, 0, 1.0, C.SNOW if k % 2 else C.ICE)
                      .move(0, 0, 0).rot("z", 90 - math.degrees((a0 + a1) / 2)).move(math.cos((a0 + a1) / 2) * 0.6, math.sin((a0 + a1) / 2) * 0.6, R - 0.2))
    parts += tunnel
    parts.append(slab(-0.44, 0.44, 0, 0.62, R + 0.55, R + 0.6, C.TRIM_DARK))
    parts.append(prism([(0.02, 0), (0.5, 0), (0.44, 0.62), (0.08, 0.66)], R + 0.78, R + 0.86, C.SOIL).rot("y", 6))   # a hide as door
    for sx, z0, l in ((-1, R + 0.45, 0.95), (1, R + 0.5, 0.7)):                            # snow banks
        for k in range(3):
            parts.append(icosphere(0.24 - 0.04 * k, 1, C.SNOW).scale(1.2, 0.6, 1).move(sx * (0.98 + 0.3 * k), 0.04, z0 - 0.45 * k))
    parts += [_rod(np.array([-1.35, 0, R + 0.35]), np.array([-1.15, 1.75, R + 0.2]), 0.035, C.WOOD, 5), _rod(np.array([-1.0, 0, R + 0.3]), np.array([-1.22, 1.7, R + 0.24]), 0.035, C.WOOD, 5)]   # skis and a catch of fish
    parts.append(_rod(np.array([1.15, 0, R + 0.75]), np.array([1.15, 0.95, R + 0.75]), 0.04, C.WOOD, 5)); parts.append(_rod(np.array([1.75, 0, R + 0.45]), np.array([1.75, 0.95, R + 0.45]), 0.04, C.WOOD, 5)); parts.append(_rod(np.array([1.05, 0.92, R + 0.8]), np.array([1.85, 0.92, R + 0.4]), 0.03, C.WOOD_LIGHT, 5))
    for k in range(4):
        t = 0.2 + 0.2 * k; q = np.array([1.05, 0.92, R + 0.8]) * (1 - t) + np.array([1.85, 0.92, R + 0.4]) * t
        parts += [icosphere(0.09, 0, C.STONE_LIGHT if k % 2 else C.ACCENT).scale(0.6, 2.0, 0.9).move(q[0], 0.68, q[2]), prism([(-0.07, 0), (0.07, 0), (0, 0.12)], -0.01, 0.01, C.STONE_LIGHT if k % 2 else C.ACCENT).move(q[0], 0.42, q[2])]
    return _lm(parts, [2, 2], "log", collider={"shape": "cylinder", "radius": R, "height": R})
