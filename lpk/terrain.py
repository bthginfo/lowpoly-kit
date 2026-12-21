"""Terrain tile toolkit.

Rules every tile follows, so any tile fits next to any other:

* Footprint 2 x 2 m, local x/z in [-1, 1], origin at the center of the walkable top.
* Top surface at local y = 0 (ramps: y = 0 at the low edge, +1 at the high edge).
  Place a tile at y = level * LEVEL.
* North is -Z. Neighbor bits: 4-masks N,E,S,W = 1,2,4,8; 8-masks clockwise from N
  (N, NE, E, SE, S, SW, W, NW = 1..128).
* Rotation r means Ry(r * 90 deg), counter-clockwise seen from above: E -> N.
* Edges are pinned: every tile edge carries the same fixed samples (every 0.5 m, y = 0)
  plus feature crossings that both neighbors compute identically. No jitter on edges.
* Skirts go down to y = -1 below the lowest walkable point, so map borders look like a
  diorama; inside a map they are hidden.
"""
from __future__ import annotations
import math
import numpy as np
import triangle as tr
from shapely.geometry import LineString, Point, Polygon, box, MultiPolygon
from shapely.ops import unary_union

from .geo import Mesh
from .palette import C
from . import crag

TILE = 2.0
LEVEL = 1.0
WATER_Y = -0.28
BED_Y = -0.7
SKIRT = 1.0
BAND = 0.1                      # colored band at the top of every skirt
EDGE_SAMPLES = (-1.0, -0.5, 0.0, 0.5, 1.0)
EPS = 1e-6

SIDES = ["N", "E", "S", "W"]
SIDE_VEC = {"N": (0.0, -1.0), "E": (1.0, 0.0), "S": (0.0, 1.0), "W": (-1.0, 0.0)}
NB8 = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]  # N NE E SE S SW W NW

SQUARE = box(-1, -1, 1, 1)


# ------------------------------------------------------------- masks/rotation
def rot4(m, r=1):
    for _ in range(r % 4):
        m = ((m >> 1) | ((m & 1) << 3)) & 15          # E->N, S->E, W->S, N->W
    return m


def rot8(m, r=1):
    for _ in range(r % 4):
        m = ((m >> 2) | ((m & 3) << 6)) & 255
    return m


def blob8(m):
    """Drop diagonal bits that don't matter (diagonal counts only if both sides are clear)."""
    out = m & 0b01010101
    for d in (1, 3, 5, 7):
        a, b = (d - 1) % 8, (d + 1) % 8
        if m & (1 << d) and not (m & (1 << a)) and not (m & (1 << b)):
            out |= 1 << d
    return out


def canonical(m, rot):
    """Smallest rotation of m, and r so that rot(canon, r) == m."""
    best = min(rot(m, r) for r in range(4))
    for r in range(4):
        if rot(best, r) == m:
            return best, r
    raise AssertionError


def rotate_points(v, r):
    """Same rotation engines apply: Ry(r*90deg): x' = x cos + z sin, z' = -x sin + z cos."""
    v = np.array(v, float)
    for _ in range(r % 4):
        x, z = v[..., 0].copy(), v[..., 2].copy()
        v[..., 0], v[..., 2] = z, -x
    return v


# ------------------------------------------------------------------- helpers
def on_edge(x, z):
    return abs(abs(x) - 1) < 1e-7 or abs(abs(z) - 1) < 1e-7


def perim_t(x, z):
    """Perimeter parameter, clockwise from NW corner (as seen from above)."""
    if abs(z + 1) < 1e-7:
        return (x + 1) / 2
    if abs(x - 1) < 1e-7:
        return 1 + (z + 1) / 2
    if abs(z - 1) < 1e-7:
        return 2 + (1 - x) / 2
    return 3 + (1 - z) / 2


def snap_to_square(x, z):
    """Snap a point within 1e-4 of the square boundary onto it."""
    for v in (-1.0, 1.0):
        if abs(x - v) < 1e-4:
            x = v
        if abs(z - v) < 1e-4:
            z = v
    return x, z


def lines_of(geom):
    """All LineStrings contained in a (multi)geometry boundary, clipped to the open square."""
    if geom.is_empty:
        return []
    inner = geom.intersection(SQUARE).difference(SQUARE.exterior.buffer(1e-7))
    out = []
    for g in getattr(inner, "geoms", [inner]):
        if g.geom_type == "LineString" and g.length > 1e-4:
            out.append(g)
        elif g.geom_type == "MultiLineString":
            out += [x for x in g.geoms if x.length > 1e-4]
    return out


def densify(coords, step=0.25):
    out = [coords[0]]
    for a, b in zip(coords[:-1], coords[1:]):
        d = math.dist(a, b)
        n = max(1, math.ceil(d / step))
        for i in range(1, n + 1):
            t = i / n
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


def noise2(x, z, seed=0.0):
    """Smooth deterministic value in [-1, 1] (sum of sines, no tile state)."""
    return (math.sin(1.7 * x + 0.9 * z + seed) * 0.5 + math.sin(-1.1 * x + 2.3 * z + 1.7 * seed) * 0.3
            + math.sin(3.1 * x - 2.6 * z + 2.9 * seed) * 0.2)


# ------------------------------------------------------------------- surface
def surface(features, height, color, rng, *, ring=None, jitter=0.03, spacing=0.42,
            pinned=None, extra_edge_pts=()):
    """Triangulated top surface.

    features: LineStrings inside the tile (endpoints may lie on the boundary) that must
              become triangle edges (color / height breaks).
    height:   f(x, z) -> y (pinned vertices get exactly this, others + jitter).
    color:    f(cx, cz) -> palette index for a triangle centroid.
    ring:     closed outline [(x, z), ...] (default: the tile square with edge samples).
    Returns (mesh, ring_points_with_y).
    """
    feats = [densify([snap_to_square(*c) for c in ln.coords]) for ln in features]
    if ring is None:
        pts = {(x, z) for x in EDGE_SAMPLES for z in (-1.0, 1.0)} | {(x, z) for z in EDGE_SAMPLES for x in (-1.0, 1.0)}
        for f in feats:
            for p in (f[0], f[-1]):
                if on_edge(*p):
                    pts.add(p)
        for p in extra_edge_pts:
            pts.add(p)
        ring = sorted(pts, key=lambda p: perim_t(*p))
    key = lambda p: (round(p[0], 6), round(p[1], 6))
    index, verts = {}, []

    def vid(p):
        k = key(p)
        if k not in index:
            index[k] = len(verts); verts.append(k)
        return index[k]

    segs = []
    ring_ids = [vid(p) for p in ring]
    for i in range(len(ring_ids)):
        segs.append((ring_ids[i], ring_ids[(i + 1) % len(ring_ids)]))
    for f in feats:
        ids = [vid(p) for p in f]
        segs += [(a, b) for a, b in zip(ids[:-1], ids[1:]) if a != b]

    region = Polygon(ring)
    inner = region.buffer(-0.12)
    flines = [LineString(f) for f in feats]
    n = int(math.ceil(2 / spacing))
    for i in range(n + 1):
        for j in range(n + 1):
            x = -1 + 2 * i / n + rng.uniform(-0.3, 0.3) * spacing
            z = -1 + 2 * j / n + rng.uniform(-0.3, 0.3) * spacing
            p = Point(x, z)
            if inner.contains(p) and all(fl.distance(p) > 0.1 for fl in flines):
                vid((x, z))

    t = tr.triangulate({"vertices": np.array(verts), "segments": np.array(segs)}, "p")
    V2, T = t["vertices"], t["triangles"]
    assert len(V2) == len(verts), "triangle added vertices (crossing features?)"
    pin = pinned or (lambda x, z: on_edge(x, z))
    ys = np.array([height(x, z) + (0 if pin(x, z) else rng.uniform(-jitter, jitter)) for x, z in V2])
    V3 = np.column_stack([V2[:, 0], ys, V2[:, 1]])
    faces, cols = [], []
    for a, b, c in T:
        (ax, az), (bx, bz), (cx, cz) = V2[a], V2[b], V2[c]
        if (bz - az) * (cx - ax) - (bx - ax) * (cz - az) < 0:   # want normal +Y
            b, c = c, b
        faces.append((a, b, c))
        cols.append(color((ax + bx + cx) / 3, (az + bz + cz) / 3))
    ring_y = [(V3[i][0], V3[i][1], V3[i][2]) for i in ring_ids]
    return Mesh(V3, faces, cols), ring_y


def side_points(ring_y, side):
    """Ring points on one tile side, ordered so the skirt faces outward."""
    sx, sz = SIDE_VEC[side]
    pts = [p for p in ring_y if (sx and abs(p[0] - sx) < 1e-7) or (sz and abs(p[2] - sz) < 1e-7)]
    key = {"N": lambda p: p[0], "E": lambda p: p[2], "S": lambda p: -p[0], "W": lambda p: -p[2]}[side]
    return sorted(pts, key=key)


def skirt(points, outward, bands, band_color):
    """Vertical curtain below an ordered top polyline.

    bands: [(y_bottom, color), ...] top to bottom (absolute local y); the first BAND
    metres below the top use band_color(x, z)."""
    pts = [np.array(p, float) for p in points]
    if len(pts) < 2:
        return Mesh()
    rows = []
    for p in pts:
        ys = [p[1], p[1] - BAND]
        for yb, _ in bands:
            ys.append(min(yb, ys[-1]))
        rows.append(ys)
    V, F, Cc = [], [], []
    for i, p in enumerate(pts):
        for y in rows[i]:
            V.append((p[0], y, p[2]))
    k = len(rows[0])
    out = np.array(outward, float)
    for i in range(len(pts) - 1):
        for j in range(k - 1):
            a, b = i * k + j, (i + 1) * k + j
            c, d = b + 1, a + 1
            col = band_color((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][2] + pts[i + 1][2]) / 2) if j == 0 else bands[j - 1][1]
            for tri in ((a, b, c), (a, c, d)):
                P = [np.array(V[q]) for q in tri]
                nrm = np.cross(P[1] - P[0], P[2] - P[0])
                if np.linalg.norm(nrm) < 1e-12:
                    continue
                F.append(tri if np.dot(nrm, out) > 0 else (tri[0], tri[2], tri[1])); Cc.append(col)
    return Mesh(V, F, Cc)


def ground_color(seed):
    """Grass with soft darker patches that never touch tile edges (no visible tile grid)."""
    def f(x, z):
        edge = 1 - max(abs(x), abs(z))
        return C.GROUND_DARK if edge > 0.28 and noise2(x * 1.1, z * 1.1, seed) > 0.3 else C.GROUND
    return f


def soil_skirts(ring_y, color, sides=SIDES, top_extra=()):
    """Standard skirts: band in surface color, then soil to y = -SKIRT."""
    m = Mesh()
    for s in sides:
        m = m + skirt(side_points(ring_y, s), (*SIDE_VEC[s][:1], 0, SIDE_VEC[s][1]),
                      [*top_extra, (-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], color)
    return m


def _outward(side):
    sx, sz = SIDE_VEC[side]
    return (sx, 0.0, sz)


# --------------------------------------------------------------------- tiles
FRINGE_D = 0.55
FRINGE_MARK = 1000


def split_marked(mesh):
    """Split faces whose color carries FRINGE_MARK into a second mesh."""
    m = mesh.c >= FRINGE_MARK
    a = Mesh(mesh.v, mesh.f[~m], mesh.c[~m])
    b = Mesh(mesh.v, mesh.f[m], mesh.c[m] - FRINGE_MARK)
    return a, b


def sym_noise(x, z):
    """Noise that is identical on both sides of every tile edge, for any tile rotation
    (built from cos(pi*k*x) terms, which mirror at x = +-1 and swap under 90deg turns)."""
    c = np.cos
    return (0.35 * (c(2 * np.pi * x) * c(3 * np.pi * z) + c(3 * np.pi * x) * c(2 * np.pi * z))
            + 0.15 * c(5 * np.pi * x) * c(5 * np.pi * z))


FRINGE_GRID = 48


def fringe_region(mask8, base=0.62, amp=0.32):
    """Where a neighboring (stronger) biome grows into this tile.

    Region = {p : dist(p, neighbor biome) < base + amp * sym_noise(p)}, contoured on a grid
    whose nodes sit at the same places on every tile edge -> crossings match exactly."""
    import contourpy
    other = land_of(mask8)
    xs = np.linspace(-1, 1, FRINGE_GRID + 1)
    X, Z = np.meshgrid(xs, xs)
    D = np.vectorize(lambda x, z: other.distance(Point(x, z)))(X, Z)
    F = D - (base + amp * sym_noise(X, Z))
    gen = contourpy.contour_generator(xs, xs, F, fill_type="OuterOffset")
    pts_list, offs_list = gen.filled(-1e9, 0.0)
    polys = []
    for pts, offs in zip(pts_list, offs_list):
        rings = [pts[offs[k]:offs[k + 1]] for k in range(len(offs) - 1)]
        poly = Polygon(rings[0], rings[1:]).buffer(0)
        if poly.area > 1e-4:
            polys.append(poly)
    return unary_union(polys).intersection(SQUARE)


def fringe_tile(mask8, rng, seed=0.0):
    """Ground tile whose `fringe` part takes the neighbor biome's material."""
    reg = fringe_region(mask8)
    gcol = ground_color(seed)

    def color(x, z):
        c = gcol(x, z)
        if reg.contains(Point(x, z)):
            return (C.GROUND if c == C.GROUND_DARK else c) + FRINGE_MARK
        return c

    feats = [ln.simplify(0.04) for ln in lines_of(reg.boundary)]
    top, ring = surface(feats, lambda x, z: 0.0, color, rng)
    sk = Mesh()
    for s in SIDES:
        sk = sk + skirt(side_points(ring, s), _outward(s), [(-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], color)
    top_a, top_b = split_marked(top)
    sk_a, sk_b = split_marked(sk)
    return {"top": top_a, "rest": sk_a, "fringe": top_b + sk_b}


def ground_tile(rng, seed=0.0):
    col = ground_color(seed)
    top, ring = surface([], lambda x, z: 0.0, col, rng)
    sk = Mesh()
    for s in SIDES:
        sk = sk + skirt(side_points(ring, s), _outward(s), [(-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], col)
    return {"top": top, "rest": sk}


PATH_W = 0.9
PATH_DIP = -0.035


def path_dip(x, z):
    """Trodden dip, fading to 0 towards tile edges (so a path may end at any edge)."""
    e = 1 - max(abs(x), abs(z))
    return PATH_DIP * min(1.0, max(0.0, e / 0.3))


def path_region(mask, rng):
    """Path polygon for connection mask (N,E,S,W bits)."""
    conn = [s for i, s in enumerate(SIDES) if mask & (1 << i)]
    r = PATH_W / 2
    if len(conn) == 2 and (mask in (3, 6, 12, 9)):          # adjacent pair -> curved
        a, b = (SIDE_VEC[s] for s in conn)
        cx, cz = a[0] + b[0], a[1] + b[1]                    # shared corner
        dl = 0.15                                            # straight stub at each edge
        a_in = (a[0] * (1 - dl), a[1] * (1 - dl))
        b_in = (b[0] * (1 - dl), b[1] * (1 - dl))
        ox, oz = cx * (1 - dl), cz * (1 - dl)                # arc center, radius 1 - dl
        rr = 1 - dl
        t0 = math.atan2(a_in[1] - oz, a_in[0] - ox)
        t1 = math.atan2(b_in[1] - oz, b_in[0] - ox)
        if t1 - t0 > math.pi: t1 -= 2 * math.pi
        if t0 - t1 > math.pi: t1 += 2 * math.pi
        arc = [(ox + rr * math.cos(t0 + (t1 - t0) * i / 16), oz + rr * math.sin(t0 + (t1 - t0) * i / 16))
               for i in range(17)]
        line = LineString([(a[0] * 1.4, a[1] * 1.4), a] + arc + [b, (b[0] * 1.4, b[1] * 1.4)])
        reg = line.buffer(r, cap_style="flat", join_style="round", quad_segs=8)
    elif not conn:
        reg = Point(0, 0).buffer(0.72, quad_segs=6)
    else:
        parts = [LineString([(0, 0), (SIDE_VEC[s][0] * 1.4, SIDE_VEC[s][1] * 1.4)]).buffer(r, cap_style="round", quad_segs=6)
                 for s in conn]
        reg = unary_union(parts)
        if len(conn) >= 2:
            reg = reg.buffer(0.3, quad_segs=6).buffer(-0.3, quad_segs=6)   # fillet junctions
    reg = reg.intersection(SQUARE)
    # organic wobble, interior only (keeps edge crossings exact)
    def wob(geom):
        ext = []
        for x, z in densify(list(geom.exterior.coords), 0.15):
            if max(abs(x), abs(z)) < 0.72:
                k = noise2(x * 3, z * 3, 5.0) * 0.045
                ext.append((x + k, z - k * 0.6))
            else:
                ext.append((x, z))
        return Polygon(ext).buffer(0)
    reg = unary_union([wob(g) for g in getattr(reg, "geoms", [reg])])
    return reg


def _strewn(line, rng, n, size, h):
    """A few half-buried stones along a line, clear of the tile borders."""
    out, made = Mesh(), []
    for _ in range(n * 6):
        if len(made) == n:
            break
        p = line.interpolate(rng.uniform(0, 1), normalized=True); x, z = p.x + rng.uniform(-0.05, 0.05), p.y + rng.uniform(-0.05, 0.05)
        r = rng.uniform(*size)
        if max(abs(x), abs(z)) > 0.94 - r or any(math.dist((x, z), q) < 0.3 for q in made):
            continue
        made.append((x, z)); out = out + crag.pebble(rng, x, h(x, z), z, r)
    return out


def path_tile(mask, rng, seed=0.0):
    reg = path_region(mask, rng)
    gcol = ground_color(seed)
    inside = reg.buffer(-1e-6)

    def color(x, z):
        if reg.contains(Point(x, z)):
            return C.DIRT_DARK if noise2(x * 2.2, z * 2.2, seed + 3) > 0.55 else C.DIRT
        return gcol(x, z)

    def height(x, z):
        return path_dip(x, z) if inside.contains(Point(x, z)) else 0.0

    top, ring = surface(lines_of(reg.boundary), height, color, rng)
    sk = Mesh()
    for s in SIDES:
        sk = sk + skirt(side_points(ring, s), _outward(s), [(-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], color)
    deco = np.random.default_rng(int(seed * 1e6) + mask)
    return {"top": top, "rest": sk, "path": reg, "carved": _strewn(reg.boundary, deco, 5, (0.05, 0.1), lambda x, z: 0.0)}


# water: profile by distance d to land
SHORE = [(0.0, 0.0), (0.35, -0.06), (0.8, -0.36), (1.2, -0.62), (1.5, BED_Y)]


def shore_h(d):
    if d >= SHORE[-1][0]:
        return BED_Y
    for (d0, h0), (d1, h1) in zip(SHORE[:-1], SHORE[1:]):
        if d <= d1:
            return h0 + (h1 - h0) * (d - d0) / (d1 - d0)
    return BED_Y


def _shore_d(y):
    for (d0, h0), (d1, h1) in zip(SHORE[:-1], SHORE[1:]):
        if h1 <= y <= h0:
            return d0 + (d1 - d0) * (y - h0) / (h1 - h0)
    raise ValueError


D_GRASS = 0.35
D_WATERLINE = _shore_d(WATER_Y)
D_WET = 1.0


SHORE_ROUND = 0.6


def land_of(mask8):
    """Land around a water cell, with inner corners rounded (shores bend softly)."""
    sq = [box(dx * 2 - 1, dz * 2 - 1, dx * 2 + 1, dz * 2 + 1) for i, (dx, dz) in enumerate(NB8) if mask8 & (1 << i)]
    if not sq:
        return None
    land = unary_union(sq)
    closed = land.buffer(SHORE_ROUND, quad_segs=8, join_style="round").buffer(-SHORE_ROUND, quad_segs=8, join_style="round")
    return unary_union([land, closed])     # union keeps the original corners exact


FILLET = 1.25     # land fillet in inner lake corners -> waterline corner radius ~0.57 m


def land_raw(mask8):
    """Land around a water cell; inner corners (two orthogonal land neighbors) get a round
    fillet so lake corners are soft. Fillets stay inside this tile next to its land edges,
    so neighbors never need to know about them."""
    sq = [box(dx * 2 - 1, dz * 2 - 1, dx * 2 + 1, dz * 2 + 1) for i, (dx, dz) in enumerate(NB8) if mask8 & (1 << i)]
    if not sq:
        return None
    parts = list(sq)
    for a, b, (cx, cz) in ((0, 2, (1, -1)), (2, 4, (1, 1)), (4, 6, (-1, 1)), (6, 0, (-1, -1))):
        if mask8 & (1 << a) and mask8 & (1 << b):
            ox, oz = cx - FILLET * cx, cz - FILLET * cz
            corner = box(min(cx, ox), min(cz, oz), max(cx, ox), max(cz, oz))
            parts.append(corner.difference(Point(ox, oz).buffer(FILLET, quad_segs=16)))
    return unary_union(parts)


def water_tile(mask8, rng, seed=0.0):
    land = land_raw(mask8)
    gcol = ground_color(seed)

    def dist(x, z):
        return land.distance(Point(x, z)) if land is not None else 99.0

    def color(x, z):
        d = dist(x, z)
        if d < D_GRASS:
            return gcol(x, z)
        if d < D_WATERLINE:
            return C.SAND
        if d < D_WET:
            return C.SAND_WET
        return C.LAKEBED

    feats = []
    if land is not None:
        feats += lines_of(land.boundary)
        for d0 in (D_GRASS, D_WATERLINE, 0.8, D_WET, 1.2, 1.5):
            feats += lines_of(land.buffer(d0, quad_segs=8).boundary)
    top, ring = surface(feats, lambda x, z: shore_h(dist(x, z)), color, rng, jitter=0.02)
    sk = Mesh()
    for s in SIDES:
        sk = sk + skirt(side_points(ring, s), _outward(s), [(-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], color)
    # water surface
    wreg = SQUARE if land is None else SQUARE.difference(land.buffer(D_WATERLINE, quad_segs=8))
    water = Mesh()
    for poly in getattr(wreg, "geoms", [wreg]):
        if poly.area < 1e-4:
            continue
        ring_w = [snap_to_square(x, z) for x, z in poly.exterior.coords[:-1]]
        pts = set(ring_w)
        for x in EDGE_SAMPLES:          # keep edge samples so neighbors' water edges match
            for z in (-1.0, 1.0):
                if poly.buffer(1e-7).contains(Point(x, z)):
                    pts.add((x, z))
                if poly.buffer(1e-7).contains(Point(z, x)):
                    pts.add((z, x))
        ring_w = _order_ring(poly, pts)
        wm, _ = surface([], lambda x, z: WATER_Y, lambda x, z: C.WATER, rng, ring=ring_w, jitter=0.0,
                        spacing=0.7, pinned=lambda x, z: True)
        water = water + wm
    deco, stones = np.random.default_rng(int(seed * 1e6) + mask8), Mesh()
    if land is not None:
        line = land.buffer(D_WATERLINE + 0.12, quad_segs=8).boundary
        stones = _strewn(line, deco, 5, (0.07, 0.15), lambda x, z: shore_h(dist(x, z)))
    return {"top": top, "rest": sk, "water": water, "carved": stones}


def _order_ring(poly, pts):
    """Order boundary points along the polygon exterior."""
    ext = poly.exterior
    return sorted(pts, key=lambda p: ext.project(Point(p)))


# ---------------------------------------------------------------------- cliffs
LIP = 0.06


def wall_rows(height):
    """Row offsets below a wall top: lip, under-lip, then rock rows (shared by all walls)."""
    n = max(2, int(round(height / 0.42)) + 1)
    return [0.0, -0.13] + [(-0.4 - (height - 0.3) * t) for t in np.linspace(0, 1, n)]


def rock_wall(cols, bottom, rng, seed):
    """Rocky wall below a top polyline.

    cols: [(x, y_top, z, nx, nz, pinned)] in order; (x, y_top, z) is the lip (top edge).
    Rows follow wall_rows(height of the tallest column); shorter columns are squeezed.
    Pinned columns (ends shared with a neighbor's wall) get no jitter and no lip offset."""
    H = max(c[1] for c in cols) - bottom
    rel = wall_rows(H - 0.1)
    k = len(rel)
    V, F, Cc = [], [], []
    for x, yt, z, nx, nz, pinned in cols:
        h = yt - bottom
        for j, r in enumerate(rel):
            # squeeze rows into this column's height (identical to rel when h == H)
            y = yt + r * (h / H) if j >= 2 else max(yt + r, bottom)
            if j == k - 1:
                y = bottom
            if j == 0:
                V.append((x, yt, z)); continue
            if pinned:
                V.append((x, y, z)); continue
            bx, bz = x - nx * LIP, z - nz * LIP
            if j == 1 or h < 0.2:
                V.append((bx, y, bz)); continue
            bulge = 0.02 + 0.12 * (0.5 + 0.5 * noise2(x * 2.1 + y * 1.7, z * 2.1 - y, seed + 7))
            bulge += rng.uniform(-0.03, 0.03)
            yy = y + (rng.uniform(-0.05, 0.05) * min(1, h / H) if j < k - 1 else 0)
            bulge *= 0.2                                     # the hewn rocks stand in front of it (lpk/crag.py)
            V.append((bx + nx * bulge, yy, bz + nz * bulge))
    for ci in range(len(cols) - 1):
        ni = (cols[ci][3] + cols[ci + 1][3], cols[ci][4] + cols[ci + 1][4])
        for j in range(k - 1):
            a, b = ci * k + j, (ci + 1) * k + j
            c, d = b + 1, a + 1
            if j == 0:
                col = C.GROUND
            else:
                col = C.STONE_DARK                            # shows only as the gaps between the rocks
            for tri in ((a, b, c), (a, c, d)):
                P = [np.array(V[q]) for q in tri]
                nrm = np.cross(P[1] - P[0], P[2] - P[0])
                if np.linalg.norm(nrm) < 1e-9:
                    continue
                if nrm[0] * ni[0] + nrm[2] * ni[1] < 0:
                    tri = (tri[0], tri[2], tri[1])
                F.append(tri); Cc.append(col)
    return Mesh(V, F, Cc)
CORNER_R = 0.45


def cliff_tile(mask4, depth, rng, seed=0.0):
    """Raised block. Exposed sides (bits) get rock walls down to y = -depth - 0.1."""
    exposed = {s for i, s in enumerate(SIDES) if mask4 & (1 << i)}
    corners = {"NE": ("N", "E", (1, -1)), "SE": ("E", "S", (1, 1)), "SW": ("S", "W", (-1, 1)), "NW": ("W", "N", (-1, -1))}
    # build outline clockwise from NW: list of (x, z, nx, nz, wall?, pinned_end?)
    outline = []

    def add(x, z, nx, nz, wall):
        outline.append([x, z, nx, nz, wall])

    order = [("N", "NW", "NE"), ("E", "NE", "SE"), ("S", "SE", "SW"), ("W", "SW", "NW")]
    for side, c0, c1 in order:
        sx, sz = SIDE_VEC[side]
        a = corners[c0][2]; b = corners[c1][2]
        conv0 = corners[c0][0] in exposed and corners[c0][1] in exposed
        conv1 = corners[c1][0] in exposed and corners[c1][1] in exposed
        # corner arc at start corner (only once, at c0)
        if conv0:
            cx, cz = a[0] - CORNER_R * a[0], a[1] - CORNER_R * a[1]
            ang0 = math.atan2(-sz if side in ("N", "S") else 0, 0)
            # arc from previous side direction to this side direction
            prev_side = corners[c0][0] if corners[c0][1] == side else corners[c0][1]
            p_n = SIDE_VEC[prev_side]
            t0 = math.atan2(p_n[1], p_n[0]); t1 = math.atan2(sz, sx)
            if t1 - t0 > math.pi: t1 -= 2 * math.pi
            if t0 - t1 > math.pi: t1 += 2 * math.pi
            for i in range(1, 6):
                t = t0 + (t1 - t0) * i / 6
                r = CORNER_R + LIP
                add(cx + r * math.cos(t), cz + r * math.sin(t), math.cos(t), math.sin(t), True)
        # straight part of side
        if side in exposed:
            along = [(-1 + i * 0.25) for i in range(9)]
            lo = -1 + (CORNER_R if conv0 or conv1 else 0)  # trimmed below
            for u in along:
                # u runs along the side in clockwise order
                if side == "N": x, z = u, -1
                elif side == "E": x, z = 1, u
                elif side == "S": x, z = -u, 1
                else: x, z = -1, -u
                # skip parts eaten by convex corner arcs
                if conv0 and u < -1 + CORNER_R - 1e-9: continue
                if conv1 and u > 1 - CORNER_R + 1e-9: continue
                end = (abs(u + 1) < 1e-9 and not conv0) or (abs(u - 1) < 1e-9 and not conv1)
                off = 0.0 if end else LIP
                add(x + sx * off, z + sz * off, sx, sz, True)
                if end:
                    outline[-1].append("end")
        else:
            for u in EDGE_SAMPLES:
                if side == "N": x, z = u, -1
                elif side == "E": x, z = 1, u
                elif side == "S": x, z = -u, 1
                else: x, z = -1, -u
                add(x, z, sx, sz, False)
    # dedupe consecutive duplicates (corners shared by two sides)
    ring = []
    for p in outline:
        if ring and math.dist(ring[-1][:2], p[:2]) < 1e-7:
            ring[-1][4] = ring[-1][4] or p[4]
            if "end" in p and "end" not in ring[-1]:
                ring[-1].append("end")
            continue
        ring.append(p)
    if math.dist(ring[0][:2], ring[-1][:2]) < 1e-7:
        last = ring.pop()
        ring[0][4] = ring[0][4] or last[4]
        if "end" in last and "end" not in ring[0]:
            ring[0].append("end")

    gcol = ground_color(seed)
    top, ring_y = surface([], lambda x, z: 0.0, gcol, rng, ring=[(p[0], p[1]) for p in ring],
                          pinned=lambda x, z: on_edge(x, z) or not SQUARE.buffer(-0.02).contains(Point(x, z)))
    parts = [top]

    # walls: chains of consecutive wall points
    n = len(ring)
    if all(p[4] for p in ring):
        chains = [list(range(n)) + [0]]
    else:
        chains, cur = [], []
        start = next(i for i in range(n) if not ring[i][4])
        for k in range(1, n + 1):
            i = (start + k) % n
            if ring[i][4]:
                cur.append(i)
            else:
                if len(cur) > 1:
                    chains.append(cur)
                cur = []
        if len(cur) > 1:
            chains.append(cur)
    for chain in chains:
        cols = [(ring[i][0], 0.0, ring[i][1], ring[i][2], ring[i][3], "end" in ring[i]) for i in chain]
        parts.append(rock_wall(cols, -depth - 0.1, rng, seed))

    # skirts on non-exposed sides (only visible at map borders)
    for s in SIDES:
        if s in exposed:
            continue
        pts = side_points(ring_y, s)
        parts.append(skirt(pts, _outward(s), [(-depth, C.STONE), (-depth - SKIRT + 0.35, C.SOIL),
                                              (-depth - SKIRT, C.SOIL_DARK)], gcol))
    rest = Mesh()
    for p in parts[1:]:
        rest = rest + p
    deco = np.random.default_rng(int(seed * 1e6) + depth)            # own stream: the tile itself stays as it was
    walls = [crag.dress([(ring[i][0], 0.0, ring[i][1], ring[i][2], ring[i][3], "end" in ring[i]) for i in ch], -depth - 0.1, deco, LIP) for ch in chains]
    return {"top": top, "rest": rest, "carved": sum(walls, Mesh())}


# ----------------------------------------------------------------------- ramps
def ramp_tile(rng, with_path=False, seed=0.0):
    """Rises from y=0 at the south edge to y=+1 at the north edge."""
    gcol = ground_color(seed)
    reg = path_region(0b0101, rng) if with_path else None
    inside = reg.buffer(-1e-6) if reg is not None else None

    def h(x, z):
        base = (1 - z) / 2 * LEVEL
        return base + (path_dip(x, z) if inside is not None and inside.contains(Point(x, z)) else 0.0)

    def color(x, z):
        if reg is not None and reg.contains(Point(x, z)):
            return C.DIRT_DARK if noise2(x * 2.2, z * 2.2, seed + 3) > 0.55 else C.DIRT
        return gcol(x, z)

    feats = lines_of(reg.boundary) if reg is not None else []
    top, ring = surface(feats, h, color, rng)
    rest, carved, deco = Mesh(), Mesh(), np.random.default_rng(int(seed * 1e6) + 77)
    for s in ("E", "W"):
        pts = side_points(ring, s)
        nx, _, nz = _outward(s)
        cols = [(p[0], p[1], p[2], nx, nz, abs(abs(p[2]) - 1) < 1e-7) for p in pts]
        rest = rest + rock_wall(cols, -0.1, rng, seed)
        carved = carved + crag.dress(cols, -0.1, deco, LIP)
        flat = [(p[0], 0.0, p[2]) for p in pts]
        rest = rest + skirt(flat, _outward(s), [(-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], lambda x, z: C.SOIL)
    rest = rest + skirt(side_points(ring, "S"), _outward("S"), [(-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], color)
    rest = rest + skirt(side_points(ring, "N"), _outward("N"), [(0.0, C.STONE), (-SKIRT + 0.35, C.SOIL), (-SKIRT, C.SOIL_DARK)], color)
    return {"top": top, "rest": rest, "carved": carved}
