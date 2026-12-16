"""Seasonal overlays generated from any model's geometry.

snow_layer:   a soft snow cap on every upward-facing surface (roofs, sills, ledges, merlons,
              props). Raised by a few cm, lumpy, with rounded drooping borders.
leaf_litter:  fallen autumn leaves scattered on upward-facing surfaces.

Both go into their own glTF material ("season_snow", "season_leaves") that engines show only
in the matching colorway (catalog.palette.seasonal). Heights are derived from world-space
position hashes, so neighbouring tiles agree on the snow surface at shared edges.
"""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh
from .palette import C

SEASONAL = {"season_snow": ["winter"], "season_leaves": ["autumn"]}


def _hash01(p):
    """Deterministic 0..1 from a 3D position (same on both sides of a tile seam)."""
    x, y, z = (np.round(np.asarray(p, float), 4) * 1000).astype(np.int64)
    h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791)
    return ((h & 0xFFFFFF) / float(0xFFFFFF))


def _faces(meshes):
    V, F, Cc = [], [], []
    off = 0
    for m in meshes:
        if not len(m.f):
            continue
        V.append(m.v); F.append(m.f + off); Cc.append(m.c); off += len(m.v)
    if not V:
        return None, None, None
    return np.vstack(V), np.vstack(F), np.concatenate(Cc)


def snow_layer(meshes, min_ny=0.42, t=0.075, seam=None, min_area=0.0015, min_island=0.03):
    """seam(p0, p1) -> True for edges that continue in a neighbouring tile (kept at full height,
    no skirt), e.g. edges on a roof tile's cell border."""
    V, F, _ = _faces(meshes)
    if V is None:
        return Mesh()
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1)
    ok = area > 1e-12
    ny = np.zeros(len(F)); ny[ok] = n[ok, 1] / area[ok]
    sel = np.where((ny > min_ny) & (area * 0.5 > min_area))[0]
    if not len(sel):
        return Mesh()
    # weld
    key = {}
    W = []
    def wid(p):
        k = tuple(np.round(p, 5))
        if k not in key:
            key[k] = len(W); W.append(np.array(p, float))
        return key[k]
    faces = [tuple(wid(V[i]) for i in F[f]) for f in sel]
    # drop tiny isolated islands (snow dots on knobs, nodes, studs)
    parent = list(range(len(W)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b, c in faces:
        for u, v in ((a, b), (b, c)):
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
    comp_area = {}
    for (a, b, c), f in zip(faces, sel):
        r = find(a); comp_area[r] = comp_area.get(r, 0.0) + area[f] * 0.5
    keep = [k for k, (a, b, c) in enumerate(faces) if comp_area[find(a)] >= min_island]
    faces = [faces[k] for k in keep]
    if not faces:
        return Mesh()
    # boundary edges
    ecount = {}
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            k = (min(e), max(e))
            ecount[k] = ecount.get(k, 0) + 1
    boundary = {k for k, c in ecount.items() if c == 1 and not (seam and seam(W[k[0]], W[k[1]]))}
    bverts = {v for e in boundary for v in e}
    # outward push for boundary vertices (horizontal, away from the face centroid)
    push = {v: np.zeros(3) for v in bverts}
    for a, b, c in faces:
        cen = (W[a] + W[b] + W[c]) / 3
        for e in ((a, b), (b, c), (c, a)):
            if (min(e), max(e)) in boundary:
                mid = (W[e[0]] + W[e[1]]) / 2
                d = mid - cen; d[1] = 0
                L = np.linalg.norm(d)
                if L > 1e-9:
                    for v in e:
                        push[v] += d / L
    top = []
    for i, p in enumerate(W):
        j = _hash01(p)
        if i in bverts:
            d = push[i]; L = np.linalg.norm(d)
            d = d / L * 0.025 if L > 1e-9 else d
            top.append(p + d + np.array([0, t * 0.45, 0]))
        else:
            top.append(p + np.array([0, t * (0.8 + 0.4 * j), 0]))
    out_v, out_f, out_c = [], [], []
    for a, b, c in faces:
        k = len(out_v)
        out_v += [top[a], top[b], top[c]]
        out_f.append((k, k + 1, k + 2))
        out_c.append(C.SNOW)
    # skirts: from the drooping border down to just below the original surface
    for a, b, c in faces:
        cen = (W[a] + W[b] + W[c]) / 3
        for e0, e1 in ((a, b), (b, c), (c, a)):
            if (min(e0, e1), max(e0, e1)) not in boundary:
                continue
            p0, p1 = top[e0], top[e1]
            q0, q1 = W[e0] - np.array([0, 0.02, 0]), W[e1] - np.array([0, 0.02, 0])
            k = len(out_v)
            out_v += [p0, p1, q1, q0]
            nrm = np.cross(p1 - p0, q0 - p0)
            mid = (p0 + p1) / 2 - cen
            if np.dot(nrm, mid) < 0:
                out_f += [(k, k + 3, k + 2), (k, k + 2, k + 1)]
            else:
                out_f += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
            out_c += [C.ICE, C.ICE]
    return Mesh(out_v, out_f, out_c)


def leaf_litter(meshes, rng, density=3.0, min_ny=0.55, colors=(C.LEAF, C.LEAF_LIGHT, C.RED, C.LEAF, C.LEAF_DARK),
                size=(0.05, 0.09), lift=0.012, max_leaves=900):
    V, F, _ = _faces(meshes)
    if V is None:
        return Mesh()
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) * 0.5
    ok = area > 1e-9
    ny = np.zeros(len(F)); ny[ok] = n[ok, 1] / (2 * area[ok])
    sel = np.where((ny > min_ny) & ok)[0]
    if not len(sel):
        return Mesh()
    A = area[sel]
    total = A.sum()
    count = min(max_leaves, int(rng.poisson(total * density)))
    if count == 0:
        return Mesh()
    pick = rng.choice(sel, size=count, p=A / total)
    out_v, out_f, out_c = [], [], []
    for f in pick:
        a, b, c = tri[f]
        r1, r2 = rng.random(), rng.random()
        if r1 + r2 > 1:
            r1, r2 = 1 - r1, 1 - r2
        p = a + (b - a) * r1 + (c - a) * r2
        nn = n[f] / np.linalg.norm(n[f])
        s = rng.uniform(*size)
        ang = rng.uniform(0, 2 * math.pi)
        # tangent frame on the surface
        tx = np.cross(nn, [0, 0, 1.0]); tx = tx / (np.linalg.norm(tx) + 1e-12)
        tz = np.cross(tx, nn)
        u = (tx * math.cos(ang) + tz * math.sin(ang)) * s
        w = (-tx * math.sin(ang) + tz * math.cos(ang)) * s * 0.5
        base = p + nn * (lift + rng.uniform(0, 0.01))
        curl = nn * s * 0.25
        k = len(out_v)
        out_v += [base - u, base + w + curl * 0.5, base + u + curl, base - w + curl * 0.5]
        col = colors[int(rng.integers(len(colors)))]
        out_f += [(k, k + 2, k + 1), (k, k + 3, k + 2)]
        out_c += [col, col]
    m = Mesh(out_v, out_f, out_c)
    # make faces point up
    tri2 = m.v[m.f]
    nn2 = np.cross(tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 0])
    flip = nn2[:, 1] < 0
    m.f[flip] = m.f[flip][:, ::-1]
    return m
