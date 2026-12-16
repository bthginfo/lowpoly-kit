"""Modular building pieces on the terrain grid.

Rules:
* Cells are 2 x 2 m (same grid as terrain). A building occupies cells; each cell has a
  number of storeys. One storey = 3 m = 3 terrain levels.
* Walls stand on cell EDGES (centered on the edge line, 0.2 m thick, 1.7 m long between
  pillars), pillars on cell CORNERS (0.3 x 0.3 m), floors fill cells.
* Wall pieces are modeled along X with the outside facing -Z; rotation like terrain
  (Ry(r*90deg)): N edge r=0, W edge r=1, S edge r=2, E edge r=3.
* Roof tiles sit on top of the highest storey (y = storeys * 3) and are cut from one global
  field: height = SLOPE * min(CAP, chebyshev distance to the outside), which gives hips,
  valleys and ridges for any footprint. Overhangs are mitered where two eaves meet, so
  neighboring roof tiles never overlap and never leave gaps.
"""
from __future__ import annotations
import math
import numpy as np
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

from .geo import Mesh, merge, box, cylinder, icosphere
from .palette import C
from .terrain import NB8, SIDES, SIDE_VEC, surface, _order_ring, densify

STOREY = 3.0
WALL_T = 0.2
PILLAR = 0.3
WALL_L = 2.0 - PILLAR
PLINTH_H = 0.5
BEAM_H = 0.2

SLOPE = 0.85          # roof rise per metre (~40deg)
CAP_D = 1.9           # field cap (in metres of distance) -> ridge 1.6 m above the eaves line
OVER = 0.35           # overhang beyond the walls
THICK = 0.14          # roof slab thickness
ROW = 0.3             # shingle row height
ROOF_Y = 0.14         # roof tiles sit this much above the wall top (clears the outer wall face)
TOP_PILLAR = 2.85     # pillar height under a roof (stays below the eaves)


# --------------------------------------------------------------------- helpers
def slab(x0, x1, y0, y1, z0, z1, color):
    """Axis-aligned box from bounds."""
    return box(x1 - x0, y1 - y0, z1 - z0, color).move((x0 + x1) / 2, y0, (z0 + z1) / 2)


OUT = -WALL_T / 2          # exterior face z


def _panel_with_hole(y0, y1, hole, color):
    """Wall body between pillars from y0..y1, minus a rectangular hole (x0, x1, h0, h1)."""
    x0, x1 = -WALL_L / 2, WALL_L / 2
    t0, t1 = -WALL_T / 2, WALL_T / 2
    if hole is None:
        return [slab(x0, x1, y0, y1, t0, t1, color)]
    hx0, hx1, hy0, hy1 = hole
    parts = [slab(x0, hx0, y0, y1, t0, t1, color), slab(hx1, x1, y0, y1, t0, t1, color),
             slab(hx0, hx1, hy1, y1, t0, t1, color)]
    if hy0 > y0:
        parts.append(slab(hx0, hx1, y0, hy0, t0, t1, color))
    return parts


# ----------------------------------------------------------------------- walls
def wall(kind="window", ground=True):
    """kind: plain | window | door. Outside faces -Z."""
    H = STOREY
    parts = []
    x0, x1 = -WALL_L / 2, WALL_L / 2
    if ground:
        base_top = PLINTH_H
        parts.append(slab(x0, x1, 0, PLINTH_H, OUT - 0.04, WALL_T / 2, C.PLINTH))
    else:
        base_top = BEAM_H
        parts.append(slab(x0, x1, 0, BEAM_H, OUT - 0.03, WALL_T / 2, C.TRIM))
    # top beam
    parts.append(slab(x0, x1, H - BEAM_H, H, OUT - 0.03, WALL_T / 2, C.TRIM))

    face = OUT - 0.02          # timber details sit on the outside
    if kind == "door":
        hole = (-0.5, 0.5, 0.0 if ground else base_top, 2.25)
        if ground:
            # cut the plinth too: rebuild plinth around the door
            parts[0] = merge(slab(x0, -0.5, 0, PLINTH_H, OUT - 0.04, WALL_T / 2, C.PLINTH),
                             slab(0.5, x1, 0, PLINTH_H, OUT - 0.04, WALL_T / 2, C.PLINTH))
        body = _panel_with_hole(base_top, H - BEAM_H, (-0.5, 0.5, base_top, 2.25), C.WALL)
        parts += body
        # frame, leaf, planks, handle, step
        parts += [slab(-0.6, -0.5, 0, 2.35, face - 0.03, face + 0.02, C.TRIM),
                  slab(0.5, 0.6, 0, 2.35, face - 0.03, face + 0.02, C.TRIM),
                  slab(-0.6, 0.6, 2.25, 2.37, face - 0.04, face + 0.02, C.TRIM)]
        parts.append(slab(-0.5, 0.5, 0.02, 2.25, -0.03, 0.03, C.DOOR))
        for k in (-0.25, 0.0, 0.25):
            parts.append(slab(k - 0.012, k + 0.012, 0.05, 2.2, -0.045, -0.03, C.TRIM_DARK))
        parts.append(slab(0.3, 0.36, 1.0, 1.08, -0.08, -0.03, C.METAL))
        if ground:
            parts.append(slab(-0.65, 0.65, -0.12, 0.1, OUT - 0.4, OUT, C.PLINTH))      # step
        # side posts (timber)
        parts += [slab(-0.85, -0.75, base_top, H - BEAM_H, face - 0.02, face + 0.02, C.TRIM),
                  slab(0.75, 0.85, base_top, H - BEAM_H, face - 0.02, face + 0.02, C.TRIM)]
    elif kind == "window":
        hx0, hx1, hy0, hy1 = -0.4, 0.4, 1.05, 2.15
        parts += _panel_with_hole(base_top, H - BEAM_H, (hx0, hx1, hy0, hy1), C.WALL)
        # glass + mullions
        parts.append(slab(hx0, hx1, hy0, hy1, -0.015, 0.015, C.GLASS))
        parts.append(slab(-0.025, 0.025, hy0, hy1, -0.04, 0.0, C.TRIM))
        parts.append(slab(hx0, hx1, (hy0 + hy1) / 2 - 0.025, (hy0 + hy1) / 2 + 0.025, -0.04, 0.0, C.TRIM))
        # frame
        f = 0.07
        parts += [slab(hx0 - f, hx0, hy0 - f, hy1 + f, face - 0.03, face + 0.03, C.TRIM),
                  slab(hx1, hx1 + f, hy0 - f, hy1 + f, face - 0.03, face + 0.03, C.TRIM),
                  slab(hx0 - f, hx1 + f, hy1, hy1 + f, face - 0.03, face + 0.03, C.TRIM),
                  slab(hx0 - 0.12, hx1 + 0.12, hy0 - 0.07, hy0, face - 0.14, face + 0.03, C.TRIM)]   # sill
        # shutters
        for sx in (-1, 1):
            a, b = (hx1 + f + 0.02, hx1 + f + 0.3) if sx > 0 else (hx0 - f - 0.3, hx0 - f - 0.02)
            parts.append(slab(a, b, hy0, hy1, face - 0.05, face - 0.01, C.TRIM_DARK))
            for yy in np.linspace(hy0 + 0.12, hy1 - 0.12, 4):
                parts.append(slab(a + 0.03, b - 0.03, yy - 0.012, yy + 0.012, face - 0.065, face - 0.05, C.TRIM))
        # timber rails below and above the window
        parts += [slab(x0, x1, hy0 - 0.2, hy0 - 0.12, face - 0.02, face + 0.02, C.TRIM)]
    else:  # plain: half-timbered cross
        parts += _panel_with_hole(base_top, H - BEAM_H, None, C.WALL)
        rail_y = 1.6
        parts.append(slab(x0, x1, rail_y - 0.05, rail_y + 0.05, face - 0.02, face + 0.02, C.TRIM))
        parts.append(slab(-0.05, 0.05, base_top, H - BEAM_H, face - 0.02, face + 0.02, C.TRIM))
        for (ax, ay, bx, by) in ((x0 + 0.05, base_top, -0.05, rail_y), (x1 - 0.05, base_top, 0.05, rail_y),
                                 (x0 + 0.05, H - BEAM_H, -0.05, rail_y), (x1 - 0.05, H - BEAM_H, 0.05, rail_y)):
            L = math.hypot(bx - ax, by - ay)
            ang = math.degrees(math.atan2(by - ay, bx - ax))
            brace = box(L, 0.09, 0.04, C.TRIM).move(y=-0.045).rot("z", ang)
            parts.append(brace.move((ax + bx) / 2, (ay + by) / 2, face))
    return merge(*parts)


def pillar(ground=True, top=False):
    h = TOP_PILLAR if top else STOREY
    parts = [slab(-PILLAR / 2, PILLAR / 2, 0, h, -PILLAR / 2, PILLAR / 2, C.TRIM)]
    if ground:
        w = PILLAR / 2 + 0.06
        parts.append(slab(-w, w, 0, PLINTH_H + 0.05, -w, w, C.PLINTH))
    return merge(*parts)


def floor_tile(ground=True):
    parts = []
    n = 8
    y0, y1 = (0.0, 0.1) if ground else (-0.16, 0.0)
    for k in range(n):
        z0 = -1 + 2 * k / n
        parts.append(slab(-1, 1, y0 + (0.06 if not ground else 0), y1, z0, z0 + 2 / n,
                          C.WOOD if k % 2 else C.WOOD_LIGHT))
    if not ground:   # ceiling beams below
        parts.append(slab(-1, 1, y0, y0 + 0.06, -1, 1, C.WALL_DARK))
        for x in (-0.5, 0.5):
            parts.append(slab(x - 0.08, x + 0.08, y0 - 0.14, y0, -1, 1, C.TRIM))
    return merge(*parts)


# ------------------------------------------------------------------------ roof
def side_plane(side):
    """f(x, z) = distance inside the cell from that side's edge (1 - p.n)."""
    nx, nz = SIDE_VEC[side]
    return lambda x, z: 1 - (x * nx + z * nz)


DIAG_SIDES = {1: ("N", "E"), 3: ("E", "S"), 5: ("S", "W"), 7: ("W", "N")}   # NB8 index -> sides


def roof_field(mask8):
    """Height above the eaves line at (x, z) for interior-neighbor mask (bit set = inside)."""
    ext_orth = [s for b, s in zip((0, 2, 4, 6), SIDES) if not mask8 & (1 << b)]
    ext_diag = [DIAG_SIDES[b] for b in (1, 3, 5, 7) if not mask8 & (1 << b)]

    def d(x, z):
        v = CAP_D
        for s in ext_orth:
            v = min(v, side_plane(s)(x, z))
        for a, b in ext_diag:
            v = min(v, max(side_plane(a)(x, z), side_plane(b)(x, z)))
        return v
    return d, ext_orth, ext_diag


def _corner_square(cx, cz):
    """Square beyond the cell corner (cx, cz) (components +-1), OVER on a side."""
    return sbox(min(cx, cx * (1 + OVER)), min(cz, cz * (1 + OVER)),
                max(cx, cx * (1 + OVER)), max(cz, cz * (1 + OVER)))


def roof_region(mask8):
    """Cell + eave strips on outside sides. At each strip end, looking at the adjacent side a
    and the diagonal cell beyond the corner:
      diagonal inside           -> 45deg miter (that cell's eave meets ours there)
      a outside, diagonal out   -> corner square (convex corner)
      a inside, diagonal out    -> plain end (the neighbor's eave continues ours)"""
    inside = lambda b: bool(mask8 & (1 << b))
    side_bit = {"N": 0, "E": 2, "S": 4, "W": 6}
    diag_bit = {frozenset(("N", "E")): 1, frozenset(("E", "S")): 3,
                frozenset(("S", "W")): 5, frozenset(("W", "N")): 7}
    parts = [sbox(-1, -1, 1, 1)]
    for s in SIDES:
        if inside(side_bit[s]):
            continue
        nx, nz = SIDE_VEC[s]
        strip = sbox(min(nx, nx * (1 + OVER)) if nx else -1, min(nz, nz * (1 + OVER)) if nz else -1,
                     max(nx, nx * (1 + OVER)) if nx else 1, max(nz, nz * (1 + OVER)) if nz else 1)
        for a in SIDES:
            ax, az = SIDE_VEC[a]
            if ax * nx + az * nz != 0:          # same or opposite side
                continue
            if inside(diag_bit[frozenset((s, a))]):
                strip = strip.intersection(_halfplane((nx + ax, nz + az), 2.0))
            elif not inside(side_bit[a]):
                strip = strip.union(_corner_square(nx + ax, nz + az))
        parts.append(strip)
    return unary_union(parts)


def _halfplane(n, c, big=5.0):
    """Polygon {p : p.n <= c} clipped to a big square."""
    sq = sbox(-big, -big, big, big)
    nx, nz = n
    # two far points on the line p.n = c
    L = math.hypot(nx, nz)
    ux, uz = nx / L, nz / L
    px, pz = ux * c / L, uz * c / L
    tx, tz = -uz, ux
    a = (px + tx * big * 3, pz + tz * big * 3)
    b = (px - tx * big * 3, pz - tz * big * 3)
    poly = Polygon([a, b, (b[0] - ux * big * 3, b[1] - uz * big * 3), (a[0] - ux * big * 3, a[1] - uz * big * 3)])
    return poly.intersection(sq)


def chebyshev_to_footprint(mask8, x, z):
    """Chebyshev distance from (x, z) to the footprint (own cell + inside neighbors)."""
    cells = [(0, 0)] + [NB8[b] for b in range(8) if mask8 & (1 << b)]
    best = 1e9
    for dx, dz in cells:
        x0, x1, z0, z1 = dx * 2 - 1, dx * 2 + 1, dz * 2 - 1, dz * 2 + 1
        ddx = max(x0 - x, 0, x - x1); ddz = max(z0 - z, 0, z - z1)
        best = min(best, max(ddx, ddz))
    return best


# Roof profiles: height above the eaves line as a function of the field d (metres from the
# outside, capped at CAP_D) plus an optional corner flare (East Asian upturned corners).
PROFILES = {
    "hip": {"h": lambda d: SLOPE * d, "thick": THICK, "lip": 0.045, "back": 0.32, "ridge_r": 0.07, "flare": 0.0, "style": "tile"},
    "curved": {"h": lambda d: 0.45 * d + (0.2055 * d * d if d >= 0 else 2.5 * d * d), "thick": 0.12, "lip": 0.05,
               "back": 0.3, "ridge_r": 0.1, "flare": 3.0, "style": "round"},
    "thatch": {"h": lambda d: 1.15 * d, "thick": 0.2, "lip": 0.1, "back": 0.2, "ridge_r": 0.11, "flare": 0.0, "style": "straw",
               "row_div": 2},
}


def roof_tile(mask8, profile="hip"):
    PR = PROFILES[profile]
    d, ext_orth, ext_diag = roof_field(mask8)
    region = roof_region(mask8)
    orth_planes = [side_plane(s_) for s_ in ext_orth]

    def H(x, z):
        h = PR["h"](d(x, z))
        if PR["flare"] and len(orth_planes) >= 2:
            p2 = sorted(f(x, z) for f in orth_planes)[1]
            if p2 < 0:
                h += PR["flare"] * p2 * p2
        return h
    # crease and shingle-row lines: where planes meet, and where height hits a row line
    planes = {s for s in ext_orth} | {s for pair in ext_diag for s in pair}
    lines = []
    big = 3.0
    pl = sorted(planes)
    for i, a in enumerate(pl):
        for b in pl[i + 1:]:
            ln = _plane_eq_line(a, b, big)
            if ln is not None:
                lines.append(ln)
    rows, ridges = [], []
    actives = {a: _active_region(a, ext_orth, ext_diag, region) for a in pl}
    for a in pl:
        active = actives[a]
        if active.is_empty:
            continue
        rdiv = PR.get("row_div", 1)
        step = ROW / SLOPE / rdiv
        for k in range(0, int((CAP_D + OVER) / step) + 1):          # first row sits on the eave line
            ln = _plane_level_line(a, -OVER + 0.002 + k * step, big).intersection(active)
            if not ln.is_empty:
                lines.append(ln)
                rows.append((a, ln, k))
        cap_ln = _plane_level_line(a, CAP_D, big)
        lines.append(cap_ln)
        ridges.append(cap_ln.intersection(active.buffer(1e-4)).intersection(region))
    for i, a in enumerate(pl):
        for b in pl[i + 1:]:
            ln = _plane_eq_line(a, b, big)
            if ln is not None and not actives[a].is_empty and not actives[b].is_empty:
                cand = ln.intersection(actives[a].buffer(1e-4)).intersection(actives[b].buffer(1e-4))
                ridges.append(_convex_only(cand, d))
    feats = []
    if lines:
        u = unary_union(lines).intersection(region.buffer(-1e-7))
        for g in getattr(u, "geoms", [u]):
            if g.geom_type == "LineString" and g.length > 1e-4:
                feats.append(g)
            elif g.geom_type == "MultiLineString":
                feats += [x for x in g.geoms if x.length > 1e-4]
    # ring: region exterior + feature endpoints on it
    ring_pts = {(round(x, 9), round(z, 9)) for x, z in region.exterior.coords[:-1]}
    for f in feats:
        for p in (f.coords[0], f.coords[-1]):
            if region.exterior.distance(Point(p)) < 1e-6:
                q = region.exterior.interpolate(region.exterior.project(Point(p)))
                ring_pts.add((round(q.x, 9), round(q.y, 9)))
    # make the features end exactly on the ring
    fixed = []
    for f in feats:
        cs = list(f.coords)
        for idx in (0, -1):
            p = Point(cs[idx])
            if region.exterior.distance(p) < 1e-6:
                q = region.exterior.interpolate(region.exterior.project(p))
                cs[idx] = (round(q.x, 9), round(q.y, 9))
        fixed.append(LineString(cs))
    # edge samples on the cell square so neighbors share vertices
    for t in (-1.0, -0.5, 0.0, 0.5, 1.0):
        for p in ((t, -1.0), (t, 1.0), (-1.0, t), (1.0, t)):
            if region.exterior.distance(Point(p)) < 1e-9:
                ring_pts.add(p)
    ring = _order_ring(region, ring_pts)

    def height(x, z):
        return H(x, z)

    def color(x, z):
        dd = d(x, z)
        if dd >= CAP_D - 1e-6:
            return C.ROOF_DARK
        return C.ROOF if int(math.floor(dd * SLOPE / ROW)) % 2 == 0 else C.ROOF_DARK

    top, ring_y = surface(fixed, height, color, np.random.default_rng(0), ring=ring, jitter=0.0,
                          spacing=99.0, pinned=lambda x, z: True)
    # underside (soffit)
    THK = PR["thick"]
    under = Mesh(top.v - (0, THK, 0), top.f[:, ::-1], np.full(len(top.f), C.TRIM_DARK if profile != "thatch" else C.ROOF_DARK))
    # fascia along the eaves (outer limit of the overhang only)
    V, F, Cc = [], [], []
    n = len(ring_y)
    for i in range(n):
        a, b = np.array(ring_y[i]), np.array(ring_y[(i + 1) % n])
        mx, mz = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
        if abs(chebyshev_to_footprint(mask8, mx, mz) - OVER) > 1e-6:
            continue
        k = len(V)
        V += [tuple(a), tuple(b), tuple(b - (0, THK, 0)), tuple(a - (0, THK, 0))]
        tri1, tri2 = (k, k + 2, k + 1), (k, k + 3, k + 2)
        out_x, out_z = mx - np.clip(mx, -1, 1), mz - np.clip(mz, -1, 1)
        for t in (tri1, tri2):
            P = [np.array(V[q]) for q in t]
            nrm = np.cross(P[1] - P[0], P[2] - P[0])
            if nrm[0] * out_x + nrm[2] * out_z < 0:
                t = (t[0], t[2], t[1])
            F.append(t); Cc.append(C.TRIM if profile == "hip" else C.ROOF_DARK)
        if profile == "thatch":                         # ragged straw fringe hanging over the fascia
            L = np.linalg.norm(b - a)
            out = np.array([out_x, 0, out_z]); out = out / (np.linalg.norm(out) + 1e-12)
            n_sp = max(1, int(L / 0.07))
            for q in range(n_sp):
                t0, t1 = q / n_sp, (q + 1) / n_sp
                p0, p1 = a + (b - a) * t0, a + (b - a) * t1
                pm = (p0 + p1) / 2
                drop = THK + 0.05 + 0.12 * _hash01((round(pm[0], 2), round(pm[2], 2)))
                tip = pm - np.array([0, drop, 0]) + out * 0.04
                kk = len(V)
                V += [tuple(p0 + out * 0.02), tuple(p1 + out * 0.02), tuple(tip)]
                tri = (kk, kk + 1, kk + 2)
                P = [np.array(V[q2]) for q2 in tri]
                nrm = np.cross(P[1] - P[0], P[2] - P[0])
                if nrm[0] * out[0] + nrm[2] * out[2] < 0:
                    tri = (tri[0], tri[2], tri[1])
                F.append(tri); Cc.append(C.ROOF if q % 3 else C.ROOF_DARK)
    fascia = Mesh(V, F, Cc)
    detail = _shingles(rows, H, PR["lip"], PR["back"], PR["style"]) + _ridge_beams(ridges, H, PR["ridge_r"], PR["style"])
    return {"top": top, "rest": under + fascia, "detail": detail}


def _convex_only(geom, d):
    """Keep crease pieces that are ridges/hips (field higher on the line than beside it)."""
    keep = []
    for ln in _lines(geom):
        (x0, z0), (x1, z1) = ln.coords[0], ln.coords[-1]
        mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
        tx, tz = x1 - x0, z1 - z0
        L = math.hypot(tx, tz) or 1
        nx, nz = -tz / L * 0.05, tx / L * 0.05
        if d(mx, mz) > (d(mx + nx, mz + nz) + d(mx - nx, mz - nz)) / 2 + 1e-4:
            keep.append(ln)
    return unary_union(keep) if keep else LineString()


def _lines(geom):
    if geom.is_empty:
        return []
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.geom_type == "LineString" and g.length > 0.02:
            out.append(g)
        elif g.geom_type == "MultiLineString":
            out += [x for x in g.geoms if x.length > 0.02]
    return out


def _shingles(rows, H, lip=0.04, back=0.15, style="tile"):
    """One small plate per roof tile / straw bundle along every row line.
    style: tile (beaver-tail, slightly pointed), round (East Asian), straw (ragged bundles).
    Tiles are cut at fixed world positions (L divides the 2 m cell), staggered per row, so
    neighbouring roof tiles continue the same pattern."""
    L = {"tile": 0.25, "round": 0.2, "straw": 0.2}[style]
    gap = {"tile": 0.014, "round": 0.02, "straw": 0.0}[style]
    V, F, Cc = [], [], []

    def add_tri(a, b, c, col, want=None):
        P = [np.array(a), np.array(b), np.array(c)]
        nrm = np.cross(P[1] - P[0], P[2] - P[0])
        if np.linalg.norm(nrm) < 1e-10:
            return
        if (want is None and nrm[1] < 0) or (want is not None and nrm[0] * want[0] + nrm[2] * want[1] < 0):
            P = [P[0], P[2], P[1]]
        k = len(V); V.extend(tuple(p) for p in P); F.append((k, k + 1, k + 2)); Cc.append(col)

    for a, geom, k_row in rows:
        nx, nz = SIDE_VEC[a]
        along = 2 if nx else 0                          # coordinate that runs along the row
        for ln in _lines(geom):
            (x0, z0), (x1, z1) = ln.coords[0], ln.coords[-1]
            u0, u1 = sorted(((x0, z0)[along // 2], (x1, z1)[along // 2]))
            off = (L / 2) * (k_row % 2)
            n0 = math.floor((u0 - off) / L)
            fixed = (x0 if along == 2 else z0)
            for n in range(n0, n0 + int((u1 - u0) / L) + 3):
                ta, tb = max(u0, n * L + off + gap / 2), min(u1, (n + 1) * L + off - gap / 2)
                if tb - ta < 0.02:
                    continue
                def P(u, up=0.0, dh=0.0):
                    x, z = (fixed, u) if along == 2 else (u, fixed)
                    x -= nx * up; z -= nz * up
                    return (x, H(x, z) + dh, z)
                hsh = _hash01((round(n * L + off, 3), k_row, a))
                lp = lip * (0.75 + 0.5 * hsh)
                if style == "straw":
                    col = (C.ROOF, C.ROOF_DARK, C.ROOF, C.WOOD_LIGHT)[int(hsh * 4) % 4]
                    tip = 0.03 + 0.07 * _hash01((n, k_row * 7, a))
                else:
                    col = C.ROOF if hsh > 0.28 else C.ROOF_DARK
                    tip = 0.025 if style == "tile" else 0.0
                tm = (ta + tb) / 2
                BL, BR = P(ta, 0, lp), P(tb, 0, lp)
                BM = P(tm, -tip, lp - tip * 0.6)
                TL, TR = P(ta, back, 0.004), P(tb, back, 0.004)
                SL, SR, SM = P(ta, 0, 0.0), P(tb, 0, 0.0), P(tm, -tip, -tip * 0.6 - 0.01)
                add_tri(TL, BL, BM, col); add_tri(TL, BM, TR, col); add_tri(TR, BM, BR, col)
                dark = C.ROOF_DARK if style != "straw" else (C.ROOF_DARK if col != C.ROOF_DARK else C.TRIM_DARK)
                for (p, q, sp, sq) in ((BL, BM, SL, SM), (BM, BR, SM, SR)):
                    add_tri(p, q, sq, dark, want=(nx, nz)); add_tri(p, sq, sp, dark, want=(nx, nz))
                if style == "round":                    # convex ridge of the round tile
                    add_tri(P(tm, 0, lp + 0.035), BL, TL, col); add_tri(P(tm, 0, lp + 0.035), TR, BR, col)
    return Mesh(V, F, Cc)


def _hash01(key):
    h = 2166136261
    for ch in repr(key).encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return (h & 0xFFFFFF) / float(0xFFFFFF)


def _ridge_beams(ridges, H, r=0.07, style="tile"):
    """Square ridge/hip caps along convex roof creases (straw: bound bundles with crossed sticks)."""
    parts = []
    if style == "straw":
        for geom in ridges:
            for ln in _lines(geom):
                pts = densify(list(ln.coords), 0.22)
                for k, (x, z) in enumerate(pts):
                    h = H(x, z)
                    q = _hash01((round(x, 2), round(z, 2)))
                    parts.append(icosphere(r * (1.05 + 0.25 * q), 0, C.ROOF_DARK if k % 2 else C.ROOF).scale(1, 0.8, 1).move(x, h + r * 0.35, z))
                for (x0, z0), (x1, z1) in zip(pts[:-1:2], pts[1::2]):
                    xm, zm = (x0 + x1) / 2, (z0 + z1) / 2
                    tx, tz = x1 - x0, z1 - z0
                    L = math.hypot(tx, tz) or 1
                    nx_, nz_ = -tz / L, tx / L
                    hm = H(xm, zm) + r * 0.9
                    for s_ in (-1, 1):                       # crossed ridge sticks ("Reiter")
                        parts.append(_rod(np.array([xm - nx_ * 0.28, hm - 0.12, zm - nz_ * 0.28]) + s_ * np.array([tx, 0, tz]) / L * 0.06,
                                          np.array([xm + nx_ * 0.1, hm + 0.14, zm + nz_ * 0.1]) - s_ * np.array([tx, 0, tz]) / L * 0.06,
                                          0.018, C.TRIM_DARK, 4))
        return merge(*parts) if parts else Mesh()
    for geom in ridges:
        for ln in _lines(geom):
            pts = densify(list(ln.coords), 0.6)
            for (x0, z0), (x1, z1) in zip(pts[:-1], pts[1:]):
                p0 = np.array([x0, H(x0, z0) + r * 0.35, z0]); p1 = np.array([x1, H(x1, z1) + r * 0.35, z1])
                parts.append(_rod(p0, p1, r, C.ROOF_DARK))
    return merge(*parts) if parts else Mesh()


def _rod(p0, p1, r, color, seg=4):
    """Prism of `seg` sides between two 3D points (diamond for seg=4)."""
    axis = p1 - p0
    L = np.linalg.norm(axis)
    if L < 1e-6:
        return Mesh()
    u = axis / L
    a = np.array([0, 1, 0]) if abs(u[1]) < 0.9 else np.array([1, 0, 0])
    v1 = np.cross(u, a); v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)
    ring = [(math.cos(2 * math.pi * k / seg + math.pi / 4) * v1 + math.sin(2 * math.pi * k / seg + math.pi / 4) * v2) * r
            for k in range(seg)]
    V = [tuple(p0 + q) for q in ring] + [tuple(p1 + q) for q in ring]
    F = []
    for k in range(seg):
        k1 = (k + 1) % seg
        F += [(k, k1, seg + k1), (k, seg + k1, seg + k)]
    F += [(0, k + 1, k) for k in range(1, seg - 1)] + [(seg, seg + k, seg + k + 1) for k in range(1, seg - 1)]
    m = Mesh(V, F, np.full(len(F), color))
    if m.volume() < 0:
        m.f = m.f[:, ::-1]
    return m


def _le(a, b):
    """Half-plane where side_plane(a) <= side_plane(b)."""
    ax, az = SIDE_VEC[a]; bx, bz = SIDE_VEC[b]
    if (ax, az) == (bx, bz):
        return sbox(-9, -9, 9, 9)
    return _halfplane((bx - ax, bz - az), 0.0)


def _active_region(a, ext_orth, ext_diag, region):
    """Where side plane a is the roof surface: some field term containing a is the minimum
    of all terms, and inside a valley term max(a, b) plane a is the larger one."""
    nx, nz = SIDE_VEC[a]
    terms = [(s,) for s in ext_orth] + [tuple(p) for p in ext_diag]
    out = []
    for T in terms:
        if a not in T:
            continue
        r = region.intersection(_halfplane((-nx, -nz), CAP_D - 1))          # a <= CAP
        if len(T) == 2:
            other = T[0] if T[1] == a else T[1]
            r = r.intersection(_le(other, a))                               # a is the max
        for U in terms:
            if U == T:
                continue
            if len(U) == 1:
                r = r.intersection(_le(a, U[0]))
            else:
                r = r.intersection(_le(a, U[0]).union(_le(a, U[1])))
            if r.is_empty:
                break
        if not r.is_empty:
            out.append(r)
    return unary_union(out).buffer(1e-6) if out else sbox(0, 0, 0, 0).buffer(0)


def _plane_eq_line(a, b, big):
    """Line where side_plane(a) == side_plane(b):  p.(n_a - n_b) = 0."""
    ax, az = SIDE_VEC[a]; bx, bz = SIDE_VEC[b]
    nx, nz = ax - bx, az - bz
    if abs(nx) < 1e-9 and abs(nz) < 1e-9:
        return None
    tx, tz = -nz, nx
    return LineString([(-tx * big, -tz * big), (tx * big, tz * big)])


def _plane_level_line(a, v, big):
    """Line where side_plane(a) == v:  1 - p.n = v  ->  p.n = 1 - v."""
    nx, nz = SIDE_VEC[a]
    c = 1 - v
    px, pz = nx * c, nz * c
    tx, tz = -nz, nx
    return LineString([(px - tx * big, pz - tz * big), (px + tx * big, pz + tz * big)])



def dormer():
    """Dormer for a long straight eave. Origin = wall line centre at the roof base height,
    outside -Z (like wall pieces); needs the roof to reach full height behind it."""
    from .walls import glass_window, slab as sl
    zf, zb, w, eave, ridge = 0.38, 1.9, 0.48, 1.12, 1.6
    hf = SLOPE * zf
    parts = [sl(-w, w, hf - 0.12, eave, zf, zb, C.WALL),
             sl(-w - 0.05, w + 0.05, hf - 0.15, hf - 0.02, zf - 0.04, zb, C.TRIM)]
    parts += glass_window((-0.26, 0.26, hf + 0.12, eave - 0.12, False), z=zf - 0.01)
    parts += [sl(-0.33, -0.26, hf + 0.05, eave - 0.05, zf - 0.04, zf, C.TRIM), sl(0.26, 0.33, hf + 0.05, eave - 0.05, zf - 0.04, zf, C.TRIM),
              sl(-0.33, 0.33, eave - 0.12, eave - 0.05, zf - 0.04, zf, C.TRIM), sl(-0.36, 0.36, hf + 0.05, hf + 0.12, zf - 0.1, zf, C.TRIM)]
    # gable front triangle
    parts.append(_gable_tri(-w, w, eave, ridge, zf))
    # little gable roof, ridge along Z
    over = 0.12
    for sgn in (-1, 1):
        a = np.array([0.0, ridge + 0.05, zf - over]); b = np.array([sgn * (w + over), eave - 0.06, zf - over])
        c = np.array([sgn * (w + over), eave - 0.06, zb]); dd = np.array([0.0, ridge + 0.05, zb])
        parts.append(_quad_slab(a, b, c, dd, 0.06, C.ROOF if sgn > 0 else C.ROOF_DARK))
    parts.append(_rod(np.array([0, ridge + 0.09, zf - over]), np.array([0, ridge + 0.09, zb]), 0.06, C.ROOF_DARK))
    return merge(*parts)


def _gable_tri(x0, x1, y0, y1, z):
    from .walls import prism
    tri = prism([(x0, y0), (x1, y0), ((x0 + x1) / 2, y1)], z, z + 0.08, C.WALL)
    return tri


def _quad_slab(a, b, c, d, t, color):
    n = np.cross(b - a, d - a); n = n / np.linalg.norm(n)
    if n[1] < 0:
        n = -n
    top = [a, b, c, d]
    bot = [p - n * t for p in top]
    V = [tuple(p) for p in top + bot]
    F = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    m = Mesh(V, F, np.full(len(F), color))
    if m.volume() < 0:
        m.f = m.f[:, ::-1]
    return m


def roof_ruin(seed=0):
    """Charred rafters fallen into a burnt-out cell, roof shards, ash. Origin = cell centre, floor."""
    rng = np.random.default_rng(seed)
    parts = []
    for k in range(int(rng.integers(3, 5))):
        side = rng.integers(4)
        t = rng.uniform(-0.7, 0.7)
        sx, sz = [(t, -1), (1, t), (t, 1), (-1, t)][side]
        p0 = np.array([sx * 0.9, rng.uniform(1.2, 2.2), sz * 0.9])
        p1 = np.array([rng.uniform(-0.5, 0.5), 0.06, rng.uniform(-0.5, 0.5)])
        p1 = p0 + (p1 - p0) * rng.uniform(0.75, 1.0)
        parts.append(_rod(p0, p1, 0.07, C.TRIM_DARK))
        tip = p0 + (p1 - p0) * 0.12
        parts.append(_rod(p0, tip, 0.075, C.SOIL_DARK))
    for _ in range(int(rng.integers(10, 16))):
        x, z = rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)
        sh = box(rng.uniform(0.12, 0.22), 0.025, rng.uniform(0.1, 0.18), C.ROOF if rng.random() < 0.6 else C.ROOF_DARK)
        parts.append(sh.rot("x", rng.uniform(-12, 12)).rot("y", rng.uniform(0, 180)).move(x, 0.1, z))
    for _ in range(3):
        x, z = rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)
        parts.append(cylinder(rng.uniform(0.2, 0.35), rng.uniform(0.15, 0.3), 0.03, 7, C.SOIL_DARK).move(x, 0.1, z))
    return merge(*parts)


def floor_ruin(seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    n = 8
    for k in range(n):
        z0 = -1 + 2 * k / n
        if rng.random() < 0.25:
            continue
        L = rng.uniform(1.2, 2.0)
        x0 = rng.uniform(-1, 1 - L)
        col = C.TRIM_DARK if rng.random() < 0.35 else (C.WOOD if k % 2 else C.WOOD_LIGHT)
        parts.append(slab(x0, x0 + L, 0.0, 0.08 + rng.uniform(-0.01, 0.02), z0, z0 + 2 / n - 0.01, col))
    parts.append(slab(-1, 1, -0.06, 0.0, -1, 1, C.SOIL_DARK))
    for _ in range(int(rng.integers(6, 10))):
        r = rng.uniform(0.07, 0.16)
        st = icosphere(r, 0, [C.STONE, C.PLINTH, C.WALL, C.STONE_DARK, C.WALL_DARK][int(rng.integers(5))]).jitter(rng, r * 0.25)
        parts.append(st.scale(1, 0.7, 1).move(rng.uniform(-0.8, 0.8), 0.08 + r * 0.3, rng.uniform(-0.8, 0.8)))
    return merge(*parts)


# ---------------------------------------------------------------- flat roofs
FLAT_PARAPET = 0.15        # half thickness of the parapet (centred on the cell edge)


def flat_roof_tile(mask8, crenel=False):
    """Flat roof with a parapet on every outside edge. crenel: stepped merlons, water spouts
    (Orient); otherwise a low attic with metal coping (modern). Parapets of neighbouring
    cells meet exactly on the cell edges; inner corners get a post so the ring is closed."""
    inside = lambda b: bool(mask8 & (1 << b))
    side_bit = {"N": 0, "E": 2, "S": 4, "W": 6}
    diag = {("N", "E"): 1, ("E", "S"): 3, ("S", "W"): 5, ("W", "N"): 7}
    T, y0 = FLAT_PARAPET, -ROOF_Y - 0.02
    hp = 0.62 if crenel else 0.42                    # parapet top above the roof line
    top = [slab(-1, 1, y0, 0.0, -1, 1, C.ROOF)]
    rest = []
    for s_ in SIDES:
        if inside(side_bit[s_]):
            continue
        nx, nz = SIDE_VEC[s_]
        # run along the edge; extend past convex corners
        tx, tz = -nz, nx
        lo, hi = -1.0, 1.0
        for sign in (-1, 1):
            a = [k for k in SIDES if SIDE_VEC[k] == (tx * sign, tz * sign)][0]
            if not inside(side_bit[a]):
                if sign < 0:
                    lo = -1 - T
                else:
                    hi = 1 + T
        def seg(u0, u1, ya, yb, inner=T, outer=T, color=C.WALL):
            if nx:   # E/W edge: runs along z
                return slab(nx - inner if nx > 0 else nx - outer, nx + outer if nx > 0 else nx + inner, ya, yb,
                            min(u0 * tx + 0, u1 * tx) if False else min(tz * u0, tz * u1), max(tz * u0, tz * u1), color)
            return slab(min(tx * u0, tx * u1), max(tx * u0, tx * u1), ya, yb,
                        nz - inner if nz > 0 else nz - outer, nz + outer if nz > 0 else nz + inner, color)
        if crenel:
            rest.append(seg(lo, hi, y0, hp - 0.22))
            rest.append(seg(lo, hi, hp - 0.26, hp - 0.22, T + 0.02, T + 0.03, C.WALL_DARK))
            n = 5
            for k in range(n):                                   # stepped merlons
                c = lo + (hi - lo) * (k + 0.5) / n
                rest.append(seg(c - 0.13, c + 0.13, hp - 0.22, hp - 0.08))
                rest.append(seg(c - 0.07, c + 0.07, hp - 0.08, hp))
            # tiled band on the outside and a wooden water spout
            rest.append(seg(lo, hi, hp - 0.4, hp - 0.32, -T, T + 0.012, C.ACCENT))
            mid = 0.0
            sp = slab(-0.05, 0.05, 0.02, 0.12, 0.0, 0.5, C.TRIM)
            ang = {"N": 180, "S": 0, "E": 90, "W": -90}[s_]
            rest.append(sp.rot("y", ang).move(nx * (1 + T - 0.05), 0, nz * (1 + T - 0.05)))
        else:
            rest.append(seg(lo, hi, y0, hp - 0.05))
            rest.append(seg(lo, hi, hp - 0.05, hp, T + 0.02, T + 0.03, C.TRIM_DARK))
    # posts at inner corners (both sides inside, diagonal outside)
    for (a, b), bit in diag.items():
        if inside(side_bit[a]) and inside(side_bit[b]) and not inside(bit):
            cx = SIDE_VEC[a][0] + SIDE_VEC[b][0]; cz = SIDE_VEC[a][1] + SIDE_VEC[b][1]
            rest.append(slab(cx - T, cx + T, y0, hp - (0.22 if crenel else 0.05), cz - T, cz + T, C.WALL))
            rest.append(slab(cx - T - (0.02 if crenel else 0.03), cx + T + (0.02 if crenel else 0.03),
                             hp - (0.26 if crenel else 0.05), hp - (0.22 if crenel else 0.0),
                             cz - T - (0.02 if crenel else 0.03), cz + T + (0.02 if crenel else 0.03),
                             C.WALL_DARK if crenel else C.TRIM_DARK))
    # roof clutter: a few slabs of gravel or rugs, depends only on the mask (deterministic)
    rng = np.random.default_rng(mask8 + (500 if crenel else 0))
    for _ in range(3):
        x, z = rng.uniform(-0.6, 0.6, 2)
        w = rng.uniform(0.15, 0.35)
        top.append(slab(x - w, x + w, 0.0, 0.004, z - w * 0.7, z + w * 0.7, C.ROOF_DARK))
    return {"top": merge(*top), "rest": merge(*rest), "detail": Mesh()}
