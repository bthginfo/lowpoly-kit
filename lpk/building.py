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

from .geo import Mesh, merge, box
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


def roof_tile(mask8):
    d, ext_orth, ext_diag = roof_field(mask8)
    region = roof_region(mask8)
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
    for a in pl:
        active = _active_region(a, ext_orth, ext_diag, region)
        if active.is_empty:
            continue
        for k in range(-3, int(CAP_D / (ROW / SLOPE)) + 2):
            ln = _plane_level_line(a, k * ROW / SLOPE, big).intersection(active)
            if not ln.is_empty:
                lines.append(ln)
        lines.append(_plane_level_line(a, CAP_D, big))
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
        return SLOPE * d(x, z)

    def color(x, z):
        h = SLOPE * d(x, z)
        if h >= SLOPE * CAP_D - 1e-6:
            return C.ROOF_DARK
        return C.ROOF if int(math.floor(h / ROW)) % 2 == 0 else C.ROOF_DARK

    top, ring_y = surface(fixed, height, color, np.random.default_rng(0), ring=ring, jitter=0.0,
                          spacing=99.0, pinned=lambda x, z: True)
    # underside (soffit)
    under = Mesh(top.v - (0, THICK, 0), top.f[:, ::-1], np.full(len(top.f), C.TRIM_DARK))
    # fascia along the eaves (outer limit of the overhang only)
    V, F, Cc = [], [], []
    n = len(ring_y)
    for i in range(n):
        a, b = np.array(ring_y[i]), np.array(ring_y[(i + 1) % n])
        mx, mz = (a[0] + b[0]) / 2, (a[2] + b[2]) / 2
        if abs(chebyshev_to_footprint(mask8, mx, mz) - OVER) > 1e-6:
            continue
        k = len(V)
        V += [tuple(a), tuple(b), tuple(b - (0, THICK, 0)), tuple(a - (0, THICK, 0))]
        tri1, tri2 = (k, k + 2, k + 1), (k, k + 3, k + 2)
        out_x, out_z = mx - np.clip(mx, -1, 1), mz - np.clip(mz, -1, 1)
        for t in (tri1, tri2):
            P = [np.array(V[q]) for q in t]
            nrm = np.cross(P[1] - P[0], P[2] - P[0])
            if nrm[0] * out_x + nrm[2] * out_z < 0:
                t = (t[0], t[2], t[1])
            F.append(t); Cc.append(C.TRIM)
    fascia = Mesh(V, F, Cc)
    return {"top": top, "rest": under + fascia}


def _active_region(a, ext_orth, ext_diag, region):
    """Where side plane a is the one that defines the roof (lowest term of the field)."""
    nx, nz = SIDE_VEC[a]
    act = region.intersection(_halfplane((-nx, -nz), CAP_D - 1))        # plane_a <= CAP_D
    for b in ext_orth:
        if b != a:
            bx, bz = SIDE_VEC[b]                                         # plane_a <= plane_b
            act = act.intersection(_halfplane((bx - nx, bz - nz), 0.0)) if (bx, bz) != (-nx, -nz) or True else act
    for c, d in ext_diag:
        if a in (c, d):
            continue
        cx, cz = SIDE_VEC[c]; dx, dz = SIDE_VEC[d]
        act = act.intersection(_halfplane((cx - nx, cz - nz), 0.0).union(_halfplane((dx - nx, dz - nz), 0.0)))
    return act.buffer(1e-6)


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
