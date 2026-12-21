"""Chisel: turn smooth clay into few, deliberate planes (the look of a carved wooden toy).

Plain thinning gives random triangles. Here the surface is first divided into K regions that are
each as flat as possible (variational shape approximation: Lloyd iterations over the faces), every
vertex is moved onto the planes of the regions it touches, and only then the mesh is thinned: inside
a plane triangles cost nothing, so what is left are the edges between planes."""
from __future__ import annotations
import heapq
import numpy as np


def _faces(V, F):
    t = V[F]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(n, axis=1)
    return t.mean(1), n / (a[:, None] + 1e-15), a / 2


def _adj(F):
    e = {}
    nb = [[] for _ in range(len(F))]
    for i, f in enumerate(F.tolist()):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            k = (f[a], f[b]) if f[a] < f[b] else (f[b], f[a])
            j = e.get(k)
            if j is None:
                e[k] = i
            else:
                nb[i].append(j); nb[j].append(i)
    return nb


def regions(V, F, k, compact=0.35, rounds=9):
    c, n, a = _faces(V, F); nb = _adj(F)
    k = min(k, len(F) // 3)
    size = np.sqrt(a.sum() / k)
    X = np.concatenate([c / size, n * 1.6], 1)
    seeds = [int(np.argmax(X @ np.array((0.1, 1, 0.3, 0, 0, 0))))]; d = ((X - X[seeds[0]]) ** 2).sum(1)
    while len(seeds) < k:
        s = int(d.argmax()); seeds.append(s); d = np.minimum(d, ((X - X[s]) ** 2).sum(1))
    pn, pc = n[seeds].copy(), c[seeds].copy()
    for it in range(rounds):
        lab = -np.ones(len(F), int)
        cost = lambda i, r: a[i] * (((n[i] - pn[r]) ** 2).sum() + compact * ((c[i] - pc[r]) ** 2).sum() / size ** 2)
        h = [(-1.0, s, r) for r, s in enumerate(seeds)]; heapq.heapify(h)
        while h:
            _, i, r = heapq.heappop(h)
            if lab[i] >= 0:
                continue
            lab[i] = r
            js = [j for j in nb[i] if lab[j] < 0]
            for j in js:
                heapq.heappush(h, (cost(j, r), j, r))
        for i in np.nonzero(lab < 0)[0]:            # separate shells without a seed
            lab[i] = int((((c[i] - pc) ** 2).sum(1)).argmin())
        for r in range(len(seeds)):
            m = np.nonzero(lab == r)[0]
            if not len(m):
                continue
            q = (n[m] * a[m, None]).sum(0); pn[r] = q / (np.linalg.norm(q) + 1e-12)
            pc[r] = (c[m] * a[m, None]).sum(0) / a[m].sum()
            e = ((n[m] - pn[r]) ** 2).sum(1) + compact * ((c[m] - pc[r]) ** 2).sum(1) / size ** 2
            seeds[r] = int(m[e.argmin()])
    return lab, pn, pc


def snap(V, F, lab, pn, pc, keep=0.06, limit=0.05, sym=False):
    """Move every vertex to the point closest to all planes it touches (least squares, lightly tied to its place)."""
    A = np.tile(np.eye(3) * keep, (len(V), 1, 1)); b = V * keep
    seen = set()
    for f, r in zip(F.tolist(), lab.tolist()):
        for v in f:
            if (v, r) in seen:
                continue
            seen.add((v, r)); nn = pn[r]
            A[v] += np.outer(nn, nn); b[v] += nn * (nn @ pc[r])
    if sym:
        m = np.abs(V[:, 0]) < 1e-5; A[m] += np.diag((1e3, 0, 0))
    W = np.linalg.solve(A, b[..., None])[..., 0]
    d = W - V; L = np.linalg.norm(d, axis=1, keepdims=True)
    return V + d * np.minimum(1, limit / (L + 1e-12))


def chisel(V, F, k, thin, sym=False, density=2.6, compact=0.35, limit=0.05):
    """-> V, F, region per face, region normals, region centres."""
    from scipy.spatial import cKDTree
    if sym:
        V, F = half(V, F)
    lab, pn, pc = regions(V, F, k, compact)
    W = snap(V, F, lab, pn, pc, limit=limit, sym=sym)
    c0, n0, _ = _faces(V, F)
    w = 0.02
    tree = cKDTree(np.concatenate([_faces(W, F)[0], pn[lab] * w], 1))
    if sym:                                 # thin the closed body: an open seam would be eaten away
        A, B = mirror(W, F); V2, F2 = half(*thin(A, B, int(2 * k * density), mirror=True))
    else:
        V2, F2 = thin(W, F, int(k * density))
    if sym:
        V2[np.abs(V2[:, 0]) < 0.0015, 0] = 0
    c, n, a = _faces(V2, F2)
    F2, c, n = F2[a > 1e-9], c[a > 1e-9], n[a > 1e-9]
    l2 = lab[tree.query(np.concatenate([c, n * w], 1))[1]]
    V2 = snap(V2, F2, l2, pn, pc, keep=0.25, limit=0.012, sym=sym)
    # the final planes
    c, n, a = _faces(V2, F2)
    for r in np.unique(l2):
        m = l2 == r; q = (n[m] * a[m, None]).sum(0)
        if np.linalg.norm(q) > 1e-10:
            pn[r] = q / np.linalg.norm(q); pc[r] = (c[m] * a[m, None]).sum(0) / a[m].sum()
    if sym:
        nv, nr = len(V2), len(pn); mid = np.abs(V2[:, 0]) < 1e-5
        idx = np.where(mid, np.arange(nv), np.cumsum(~mid) - 1 + nv)
        M = np.array((-1.0, 1, 1))
        V2 = np.concatenate([V2, V2[~mid] * M]); F2 = np.concatenate([F2, idx[F2][:, ::-1]])
        l2 = np.concatenate([l2, l2 + nr]); pn = np.concatenate([pn, pn * M]); pc = np.concatenate([pc, pc * M])
    return V2, F2, l2, pn, pc


def mirror(V, F):
    nv = len(V); mid = np.abs(V[:, 0]) < 1e-5
    idx = np.where(mid, np.arange(nv), np.cumsum(~mid) - 1 + nv)
    return np.concatenate([V, V[~mid] * (-1.0, 1, 1)]), np.concatenate([F, idx[F][:, ::-1]])


def half(V, F):
    """Cut at x = 0 and keep the left half (x > 0)."""
    import bpy, bmesh
    me = bpy.data.meshes.new("h"); me.from_pydata(V.tolist(), [], F.tolist())
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(-1, 0, 0), clear_outer=True, dist=1e-6)
    bmesh.ops.triangulate(bm, faces=bm.faces[:]); bm.verts.index_update()
    V = np.array([v.co[:] for v in bm.verts]); F = np.array([[v.index for v in f.verts] for f in bm.faces], int)
    bm.free(); bpy.data.meshes.remove(me)
    V[np.abs(V[:, 0]) < 2e-6, 0] = 0
    return V, F


def borders(V, F, lab):
    """region -> {other region: edge segments (n, 2, 3) they share}, by position so that seams count too."""
    e, out = {}, {}
    K = [tuple(x) for x in np.round(V, 5).tolist()]
    for f, r in zip(F.tolist(), lab.tolist()):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            a, b = f[a], f[b]; k = (K[a], K[b]) if K[a] < K[b] else (K[b], K[a]); q = e.setdefault(k, r)
            if q != r:
                out.setdefault(q, {}).setdefault(r, []).append((V[a], V[b])); out.setdefault(r, {}).setdefault(q, []).append((V[a], V[b]))
    return {r: {q: np.array(s) for q, s in d.items()} for r, d in out.items()}
