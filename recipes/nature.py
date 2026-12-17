"""Kit: nature. Trees, rocks, bushes, grass, mushrooms.

Pines are stacks of drooping star-shaped branch skirts. Oaks and bushes have a crown of a few big,
gently lumpy leaf masses in clean rows (faces buried in a neighbour are dropped, tops catch light in
patches). Rocks are boxes cut by random planes: few, large, clean facets with moss on top. Bushes
carry flowers or berries, grass is a tuft of curved blades.
"""
import math
import numpy as np
from lpk.geo import Mesh, merge, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset, lerp


# ------------------------------------------------------------------ helpers
def _limb(p0, p1, r0, r1, color, n=5):
    """Tapered cylinder between two points."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    ax = p1 - p0; L = float(np.linalg.norm(ax))
    m = cylinder(r0, r1, L, n, color)
    a = ax / L; y = np.array([0, 1.0, 0])
    v = np.cross(y, a); s = np.linalg.norm(v); c = float(np.dot(y, a))
    if s > 1e-9:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * ((1 - c) / s ** 2)
        m.v = m.v @ R.T
    m.v += p0
    return m


def _trunk(rng, r0, r1, h, color=C.BARK, roots=4, n=7):
    """Trunk with a flared foot and root wedges."""
    prof = [(r0 * 1.45, 0), (r0 * 1.08, h * 0.07), (r0, h * 0.16), (lerp(r0, r1, 0.6), h * 0.6), (r1, h)]
    t = lathe(prof, n, color, phase=rng.uniform(0, 1)).jitter(rng, r0 * 0.06, (1, 0.2, 1))
    parts = [t]
    for k in range(roots):
        a = 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / roots
        d = np.array((math.cos(a), 0, math.sin(a)))
        parts.append(_limb(d * r0 * 0.4 + (0, h * 0.09, 0), d * r0 * 2.1 + (0, -0.02, 0), r0 * 0.38, r0 * 0.08, color, 4))
    return parts


def _skirt(rng, r, h, droop, n, col_top, col_under, inner=0.62):
    """Pine branch tier: star cone, branch tips droop below the valleys."""
    ph = rng.uniform(0, 2 * math.pi)
    V = [(0, h, 0)]
    for k in range(2 * n):
        a = ph + math.pi * k / n
        tip = k % 2 == 0
        rr = r * (rng.uniform(0.92, 1.08) if tip else inner)
        V.append((math.cos(a) * rr, (-droop if tip else 0.0) + rng.uniform(-0.02, 0.02), math.sin(a) * rr))
    V.append((0, h * 0.18, 0))                                     # underside centre
    F, Cc = [], []
    m = 2 * n
    for k in range(m):
        a, b = 1 + k, 1 + (k + 1) % m
        F.append((0, b, a)); Cc.append(col_top)
        F.append((m + 1, a, b)); Cc.append(col_under)
    mesh = Mesh(V, F, Cc)
    # light-catching tips
    nrm = mesh.face_normals()
    cen = mesh.v[mesh.f].mean(1)
    for i in range(0, len(F), 2):
        if nrm[i][1] > 0.55 and rng.random() < 0.15:
            mesh.c[i] = C.LEAF
    return mesh


def _chisel(m, rng, cuts=5):
    """Flatten a blob with random planar cuts (crisp rock facets)."""
    v = m.v.copy()
    cen = v.mean(0)
    for _ in range(cuts):
        nrm = rng.normal(size=3); nrm[1] = abs(nrm[1]) * 0.6 + 0.2 if rng.random() < 0.5 else nrm[1]
        nrm /= np.linalg.norm(nrm)
        d = (v - cen) @ nrm
        lim = np.quantile(d, rng.uniform(0.72, 0.88))
        over = d > lim
        v[over] -= np.outer(d[over] - lim, nrm)
    out = m.copy(); out.v = v
    return out


def _blob_sphere(rng, r, seg=9, rings=6):
    """Low-poly sphere in clean rows (lathe), its radius pushed in and out by a smooth lumpy field."""
    prof = [(0.0, -r)] + [(r * math.sin(math.pi * k / rings), -r * math.cos(math.pi * k / rings)) for k in range(1, rings)] + [(0.0, r)]
    m = lathe(prof, seg, C.LEAF, phase=rng.uniform(0, 1))
    if m.volume() < 0:
        m.f = m.f[:, ::-1]
    ph = rng.uniform(0, 2 * math.pi, 3)
    d = m.v / np.maximum(np.linalg.norm(m.v, axis=1, keepdims=True), 1e-9)
    w = 1 + 0.1 * np.sin(d[:, 0] * 3.1 + ph[0]) * np.cos(d[:, 2] * 2.7 + ph[1]) + 0.06 * np.sin(d[:, 1] * 4.0 + ph[2])
    m.v = m.v * w[:, None]
    return m


def _crown(rng, blobs, tones=(C.LEAF_LIGHT, C.LEAF, C.LEAF_DARK)):
    """Leaf masses from a few big blobs: faces buried inside a neighbour are dropped, tops catch light
    in patches, undersides are dark."""
    light, mid, dark = tones
    meshes = []
    for c, r, sq in blobs:
        meshes.append(_blob_sphere(rng, r).scale(1, sq, 1).move(*c))
    out = []
    patch = [np.array(rng.normal(size=3)) for _ in range(3)]
    for i, m in enumerate(meshes):
        cen = m.v[m.f].mean(1)
        keep = np.ones(len(m.f), bool)
        for j, (c, r, sq) in enumerate(blobs):
            if j == i:
                continue
            q = (cen - np.asarray(c)) / np.array((r, r * sq, r))
            keep &= (q * q).sum(1) > 0.92 ** 2
        m.f, m.c = m.f[keep], m.c[keep]
        n = m.face_normals()
        cc = np.full(len(m.f), mid)
        lit = n[:, 1] > 0.35
        for pv in patch:
            pv = pv / np.linalg.norm(pv); pv[1] = abs(pv[1]) + 0.6; pv /= np.linalg.norm(pv)
            lit |= (n @ pv) > 0.82
        cc[lit & (n[:, 1] > -0.1)] = light
        cc[n[:, 1] < -0.45] = dark
        m.c = cc
        out.append(m)
    return out


def _stone(rng, size, flat=0.75, cuts=None, moss=True):
    """A stone as a box cut by random planes: few, large, clean facets."""
    from scipy.spatial import HalfspaceIntersection, ConvexHull
    a, b, c = size / 2, size / 2 * flat, size / 2 * rng.uniform(0.75, 1.0)
    H = [[1, 0, 0, -a], [-1, 0, 0, -a], [0, 1, 0, -b], [0, -1, 0, -b], [0, 0, 1, -c], [0, 0, -1, -c]]
    for _ in range(cuts or int(rng.integers(13, 19))):
        n = rng.normal(size=3); n /= np.linalg.norm(n)
        supp = abs(n[0]) * a + abs(n[1]) * b + abs(n[2]) * c
        H.append([n[0], n[1], n[2], -supp * rng.uniform(0.5, 0.78)])
    hs = HalfspaceIntersection(np.array(H, float), np.zeros(3))
    V = hs.intersections
    hull = ConvexHull(V)
    F = hull.simplices.copy()
    t = V[F]
    nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    bad = np.einsum("ij,ij->i", nrm, t.mean(1)) < 0
    F[bad] = F[bad][:, ::-1]
    m = Mesh(V, F, np.full(len(F), C.STONE))
    m = m.rot("y", rng.uniform(0, 360))
    n = m.face_normals()
    lo, hi = m.v[:, 1].min(), m.v[:, 1].max()
    cen = m.v[m.f].mean(1)
    cc = np.where(n[:, 1] > 0.45, C.STONE_LIGHT, np.where(n[:, 1] < -0.25, C.STONE_DARK, C.STONE))
    # side faces alternate a little so facets read separately
    plane_id = np.round(n * 4).astype(int) @ np.array((17, 5, 3))
    cc = np.where((n[:, 1] <= 0.45) & (n[:, 1] >= -0.25) & (plane_id % 3 == 0), C.STONE_DARK, cc)
    if moss and size >= 0.5:
        cc = np.where((n[:, 1] > 0.78) & ((cen[:, 1] - lo) > (hi - lo) * 0.55), C.CLIFF_MOSS, cc)
    m.c = cc
    return m.ground(sink=size * 0.06)


# ------------------------------------------------------------------ trees
@asset("pine", "nature", ["tree", "conifer"], [
    {"seed": 1, "height": 3.2, "tiers": 4, "suffix": "small"},
    {"seed": 2, "height": 4.5, "tiers": 5, "suffix": "medium"},
    {"seed": 3, "height": 6.0, "tiers": 6, "suffix": "tall"},
])
def pine(rng, height=4.5, tiers=4):
    trunk_h = height * 0.2
    parts = _trunk(rng, 0.15, 0.06, height * 0.8, roots=3)
    crown = height - trunk_h
    for i in range(tiers):
        t = i / max(tiers - 1, 1)
        r = lerp(height * 0.29, height * 0.1, t ** 0.9) * rng.uniform(0.93, 1.07)
        th = crown / tiers * 1.55
        y = trunk_h + t * (crown - th * 0.9)
        sk = _skirt(rng, r, th, r * 0.28, 7 if r > 0.6 else 6, C.LEAF_DARK, C.BARK if i == 0 else C.LEAF_DARK)
        parts.append(sk.rot("y", rng.uniform(0, 360)).move(rng.uniform(-0.03, 0.03), y, rng.uniform(-0.03, 0.03)))
    parts.append(lathe([(0.05, 0), (0.0, height * 0.09)], 4, C.LEAF_DARK).move(0, height * 0.97, 0))
    # a few cones hanging under the lowest tier
    for _ in range(3):
        a = rng.uniform(0, 2 * math.pi); d = height * rng.uniform(0.1, 0.18)
        parts.append(icosphere(0.045, 0, C.WOOD).scale(1, 1.6, 1).move(math.cos(a) * d, trunk_h + 0.05, math.sin(a) * d))
    return merge(*parts), {"shape": "cylinder", "radius": 0.16, "height": height}


@asset("oak", "nature", ["tree", "deciduous"], [
    {"seed": 4, "height": 3.6, "suffix": "a"},
    {"seed": 5, "height": 4.4, "suffix": "b"},
    {"seed": 6, "height": 5.2, "suffix": "c"},
])
def oak(rng, height=4.4):
    trunk_h = height * 0.45
    parts = _trunk(rng, 0.25, 0.16, trunk_h, roots=4, n=8)
    cy = height * 0.66
    R = height * 0.3
    blobs = [((rng.uniform(-0.08, 0.08), cy + R * 0.35, rng.uniform(-0.08, 0.08)), R * 1.05, 0.86)]
    nb = int(rng.integers(3, 5))
    for k in range(nb):
        a = 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / nb
        d = R * rng.uniform(0.75, 0.95)
        end = np.array((math.cos(a) * d, cy - R * rng.uniform(0.1, 0.35), math.sin(a) * d))
        parts.append(_limb((0, trunk_h * 0.92, 0), end * (0.8, 1, 0.8) + (0, -R * 0.1, 0), 0.1, 0.05, C.BARK, 5))
        blobs.append((tuple(end), R * rng.uniform(0.5, 0.65), 0.78))
    parts += _crown(rng, blobs)
    m = merge(*parts)
    return m.ground(), {"shape": "cylinder", "radius": 0.24, "height": height}


# ------------------------------------------------------------------ rocks
def _rock(rng, size, moss=True):
    r = size / 2
    m = icosphere(r, 2 if size > 0.9 else 1).scale(1, rng.uniform(0.6, 0.85), rng.uniform(0.75, 1.0))
    m = m.jitter(rng, r * 0.1)
    m = _chisel(m, rng, cuts=int(rng.integers(4, 8)))
    m = m.rot("y", rng.uniform(0, 360)).rot("z", rng.uniform(-8, 8))
    lo, hi = m.v[:, 1].min(), m.v[:, 1].max()
    band = rng.uniform(0.25, 0.45)
    mossy = moss and size >= 0.5

    def col(n, c):
        h = (c[1] - lo) / max(hi - lo, 1e-6)
        if mossy and n[1] > 0.72 and h > 0.55:
            return C.CLIFF_MOSS
        if n[1] > 0.5:
            return C.STONE_LIGHT
        if n[1] < -0.2:
            return C.STONE_DARK
        return C.STONE_DARK if abs(h - band) < 0.06 else C.STONE        # a darker stratum line
    m = m.paint(col)
    return m.ground(sink=size * 0.08)


def _pebbles(rng, n, rad, s=0.08):
    out = []
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi); d = rad * rng.uniform(0.8, 1.3)
        sz = s * rng.uniform(0.6, 1.3)
        out.append(icosphere(sz, 0, C.STONE if rng.random() < 0.6 else C.STONE_LIGHT).scale(1, 0.6, 1)
                   .rot("y", rng.uniform(0, 90)).move(math.cos(a) * d, sz * 0.2, math.sin(a) * d))
    return out


def _tuft(rng, at, n=5, h=0.22, color=C.GRASS):
    out = []
    for _ in range(n):
        hh = h * rng.uniform(0.6, 1.1)
        b = cylinder(0.025, 0, hh, 3, color).rot("x", rng.uniform(-25, 25)).rot("z", rng.uniform(-25, 25))
        out.append(b.rot("y", rng.uniform(0, 360)).move(at[0] + rng.uniform(-0.05, 0.05), at[1], at[2] + rng.uniform(-0.05, 0.05)))
    return out


@asset("rock", "nature", ["rock", "stone"], [
    {"seed": 7, "size": 0.5, "suffix": "small"},
    {"seed": 8, "size": 1.0, "suffix": "medium"},
    {"seed": 9, "size": 1.8, "suffix": "large"},
])
def rock(rng, size=1.0):
    parts = [_stone(rng, size, flat=rng.uniform(0.6, 0.8))]
    for _ in range(int(1 + size * 2)):
        a = rng.uniform(0, 2 * math.pi); d = size * rng.uniform(0.55, 0.75)
        sz = size * rng.uniform(0.12, 0.22)
        parts.append(_stone(rng, sz, 0.6, cuts=6, moss=False).move(math.cos(a) * d, 0, math.sin(a) * d))
    if size >= 1.0:
        for k in range(2):
            a = rng.uniform(0, 2 * math.pi)
            parts += _tuft(rng, (math.cos(a) * size * 0.5, 0, math.sin(a) * size * 0.45), n=5, h=0.2)
    return merge(*parts)


@asset("rock_cluster", "nature", ["rock", "stone", "group"], [
    {"seed": 10, "suffix": "a"}, {"seed": 11, "suffix": "b"},
])
def rock_cluster(rng):
    parts = [_stone(rng, 1.3, 0.7)]
    for k in range(int(rng.integers(3, 6))):
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0.7, 1.0)
        parts.append(_stone(rng, rng.uniform(0.3, 0.65), rng.uniform(0.55, 0.8)).move(math.cos(a) * d, 0, math.sin(a) * d))
    parts += _tuft(rng, (0.4, 0, -0.7), 6) + _tuft(rng, (-0.7, 0, 0.3), 5)
    return merge(*parts)


# ------------------------------------------------------------------ plants
@asset("bush", "nature", ["bush", "plant"], [
    {"seed": 12, "suffix": "a"}, {"seed": 13, "suffix": "b"}, {"seed": 14, "suffix": "c"},
])
def bush(rng):
    blobs = [((0, 0.42, 0), 0.46, 0.8)]
    for k in range(int(rng.integers(2, 4))):
        a = 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / 3; d = rng.uniform(0.28, 0.4)
        r = rng.uniform(0.26, 0.34)
        blobs.append(((math.cos(a) * d, r * 0.75, math.sin(a) * d), r, 0.82))
    m = merge(*_crown(rng, blobs))
    deco = []
    kind = rng.integers(0, 3)                         # 0: berries, 1: white blossoms, 2: plain with twigs
    cen = m.v[m.f].mean(1); nrm = m.face_normals()
    cand = np.where(nrm[:, 1] > -0.1)[0]
    for i in rng.choice(cand, size=min(len(cand), 14 if kind < 2 else 0), replace=False):
        p = cen[i] + nrm[i] * 0.02
        if kind == 0:
            deco.append(icosphere(0.035, 0, C.RED).move(*p))
        else:
            deco.append(icosphere(0.04, 0, C.FLOWER_WHITE).scale(1, 0.5, 1).move(*p))
            deco.append(icosphere(0.015, 0, C.FLOWER_YELLOW).move(*(p + (0, 0.02, 0))))
    for _ in range(3 if kind == 2 else 1):
        a = rng.uniform(0, 2 * math.pi)
        deco.append(_limb((math.cos(a) * 0.1, 0.0, math.sin(a) * 0.1), (math.cos(a) * 0.3, 0.35, math.sin(a) * 0.3), 0.025, 0.01, C.BARK, 4))
    return merge(m, *deco).ground(sink=0.04)


@asset("grass", "nature", ["grass", "plant", "decal"], [
    {"seed": 15, "suffix": "a"}, {"seed": 16, "suffix": "b"},
])
def grass(rng):
    parts = []
    for _ in range(int(rng.integers(12, 17))):
        h = rng.uniform(0.2, 0.48)
        lean = rng.uniform(-30, 30)
        col = C.GRASS if rng.random() < 0.7 else (C.LEAF_LIGHT if rng.random() < 0.6 else C.LEAF)
        low = cylinder(0.03, 0.018, h * 0.55, 3, col)
        up = cylinder(0.018, 0, h * 0.5, 3, col).rot("x", lean * 0.8).move(0, h * 0.52, 0)
        blade = merge(low, up).rot("x", lean * 0.4).rot("z", rng.uniform(-15, 15))
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0, 0.16)
        parts.append(blade.rot("y", rng.uniform(0, 360)).move(math.cos(a) * d, 0, math.sin(a) * d))
    for _ in range(int(rng.integers(1, 3))):          # seed heads
        h = rng.uniform(0.45, 0.6); a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0, 0.1)
        x, z = math.cos(a) * d, math.sin(a) * d
        parts.append(_limb((x, 0, z), (x * 1.6, h, z * 1.6), 0.008, 0.006, C.GRASS, 3))
        parts.append(icosphere(0.022, 0, C.CREAM).scale(1, 2.2, 1).move(x * 1.6, h + 0.03, z * 1.6))
    return merge(*parts), None


def _mushroom(rng, s):
    stem = lathe([(0.058, 0), (0.045, 0.06), (0.042, 0.16), (0.04, 0.2)], 8, C.CREAM)
    ring = lathe([(0.042, 0.13), (0.06, 0.12), (0.06, 0.135), (0.042, 0.14)], 8, C.FLOWER_WHITE)
    cap = lathe([(0.035, 0.17), (0.16, 0.18), (0.158, 0.23), (0.1, 0.29), (0, 0.315)], 9, C.RED)
    cap = cap.paint(lambda n, c: C.CREAM if n[1] < -0.3 else None)
    spots = []
    for k in range(7):
        a = 2 * math.pi * k / 7 + rng.uniform(-0.3, 0.3)
        rr = 0.12 if k % 2 else 0.07
        spots.append(icosphere(0.022, 0, C.SNOW).scale(1, 0.45, 1).move(math.cos(a) * rr, 0.25 + (0.035 if rr < 0.1 else 0), math.sin(a) * rr))
    m = merge(stem, ring, cap.jitter(rng, 0.006), *spots)
    return m.rot("z", rng.uniform(-8, 8)).scale(s)


@asset("mushroom", "nature", ["mushroom", "plant"], [
    {"seed": 17, "count": 1, "suffix": "single"}, {"seed": 18, "count": 3, "suffix": "group"},
])
def mushroom(rng, count=1):
    parts = [_mushroom(rng, 1.0)]
    for k in range(count - 1):
        a = rng.uniform(0, 2 * math.pi)
        parts.append(_mushroom(rng, rng.uniform(0.55, 0.75)).move(math.cos(a) * 0.2, 0, math.sin(a) * 0.2))
    parts += _tuft(rng, (0.12, 0, 0.1), 4, 0.15)
    return merge(*parts), None
