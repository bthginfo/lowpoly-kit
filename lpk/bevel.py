"""Soft carved edges for everything that is built from plain solids (walls, roofs, props, furniture).

Every long convex edge gets a narrow chamfer. The big faces keep their own flat normal, the chamfer
blends between the two, so an edge reads as rounded and catches light, for very few triangles. The
palette UVs stay untouched: seasons, biomes and building styles keep working."""
from __future__ import annotations
import math
import numpy as np
from .geo import Mesh


def _components(n, F):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    a = np.concatenate([F[:, 0], F[:, 1]]); b = np.concatenate([F[:, 1], F[:, 2]])
    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]


def inside(P, T):
    """Is each point inside any of the solids? (winding number over all triangles)"""
    out = np.zeros(len(P), np.float32); step = max(1, int(3e6 // max(len(T), 1)))
    for i in range(0, len(P), step):
        a = (T[None, :, 0] - P[i:i + step, None]).astype(np.float32); b = (T[None, :, 1] - P[i:i + step, None]).astype(np.float32); c = (T[None, :, 2] - P[i:i + step, None]).astype(np.float32)
        la, lb, lc = (np.sqrt((x * x).sum(-1)) for x in (a, b, c))
        num = (a * np.cross(b, c)).sum(-1); den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        out[i:i + step] = np.arctan2(num, den).sum(1) / (2 * math.pi)
    return out > 0.5


def width(size):
    return min(0.017 * max(size, 0.05) ** 0.55, 0.042)


def bevel(mesh, b, tile=False, budget=1.3, sharp=30.0, strict=False):
    """-> (mesh, source face of every face, corner normals (n, 3, 3), highlight per corner (n, 3)) or None.
    tile: leave edges alone that lie on the border of a 2 m module (they meet a neighbour there)."""
    import bpy, bmesh  # noqa: F401
    V, F = mesh.v, mesh.f
    if len(F) < 4 or len(F) > 30000 or strict:                 # strict: roof skins have to match their height field exactly
        return None
    fn = mesh.face_normals()
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1); fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((E[:, 1], E[:, 0])); E, fi = E[o], fi[o]
    new = np.r_[True, (E[1:] != E[:-1]).any(1)]; st = np.nonzero(new)[0]; cnt = np.diff(np.r_[st, len(E)])
    st = st[cnt == 2]; e = E[st]; f0, f1 = fi[st], fi[st + 1]
    ang = (fn[f0] * fn[f1]).sum(1)
    cen = V[F].mean(1)
    convex = ((cen[f1] - cen[f0]) * fn[f0]).sum(1) < -1e-7
    L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    real = ang < math.cos(math.radians(8))                    # edges that exist for the eye
    sel = convex & (ang < math.cos(math.radians(sharp))) & (L > b * 3.5)
    lo, hi = V.min(0), V.max(0)
    a0, a1 = V[e[:, 0]], V[e[:, 1]]
    if tile:
        for ax in (0, 2):
            for s in (-1, 1):
                sel &= ~((np.abs(a0[:, ax] - s) < 2e-3) & (np.abs(a1[:, ax] - s) < 2e-3))
        for y in (lo[1], hi[1]):
            sel &= ~((np.abs(a0[:, 1] - y) < 2e-3) & (np.abs(a1[:, 1] - y) < 2e-3) & (np.abs((a0 - a1)[:, 1]) < 1e-4) & ((np.abs(a0[:, 0]) > 0.9) | (np.abs(a0[:, 2]) > 0.9)))
    else:                                                      # the edge that stands on the ground stays
        sel &= ~((np.abs(a0[:, 1] - lo[1]) < 2e-3) & (np.abs(a1[:, 1] - lo[1]) < 2e-3) & (lo[1] > -0.05))
    if not sel.any():
        return None
    # where another solid carries the same face on (panels round a window, stacked blocks flush with each
    # other) or the edge is buried, a chamfer would only draw a false joint
    k = np.nonzero(sel)[0]; mid = (a0[k] + a1[k]) / 2; d = max(0.25 * b, 0.003); n0, n1 = fn[f0[k]], fn[f1[k]]
    joint = inside(np.concatenate([mid + n1 * d - n0 * d, mid + n0 * d - n1 * d]), V[F])
    sel[k[joint[:len(k)] | joint[len(k):]]] = False
    if not sel.any():
        return None
    comp = _components(len(V), F); ce = comp[e[:, 0]]
    # one tiny edge must not cost a whole boulder its chamfer: use a low percentile (blender clamps the rest)
    short = np.full(comp.max() + 1, 1e9); r_ = np.nonzero(real)[0]; r_ = r_[np.lexsort((L[r_], ce[r_]))]
    c_ = ce[r_]; s_ = np.nonzero(np.r_[True, c_[1:] != c_[:-1]])[0]; n_ = np.diff(np.r_[s_, len(c_)])
    short[c_[s_]] = L[r_[s_ + np.where(n_ > 16, (n_ * 0.15).astype(int), 0)]]
    # thin plates: the smallest box side limits the chamfer as well
    ext = np.zeros((comp.max() + 1, 3)); mn = np.full((comp.max() + 1, 3), 1e9); mx = -mn
    np.minimum.at(mn, comp, V); np.maximum.at(mx, comp, V); ext = mx - mn
    off = np.minimum(b, short * 0.3)
    n_sel = np.bincount(ce[sel], minlength=len(off))
    gain = np.bincount(ce[sel], L[sel], minlength=len(off)) * off
    ok = (n_sel > 0) & (off > b * 0.22)
    order = np.argsort(-gain / np.maximum(n_sel, 1), kind="stable")
    left = max(500, len(F) * budget); use = np.zeros(len(off), bool)
    for c in order:
        if ok[c]:
            cost = n_sel[c] * 2.7
            if cost <= left:
                use[c] = True; left -= cost
    if not use.any():
        return None
    level = np.where(use, np.maximum(np.round(off / b * 6) / 6, 1 / 6) * b, 0)
    level = np.where(use, np.minimum(level, off), 0)
    bm = bmesh.new(); lay = bm.faces.layers.int.new("src")
    vs = [bm.verts.new(p) for p in V.tolist()]; bm.verts.ensure_lookup_table()
    dup = []
    for i, t in enumerate(F.tolist()):
        try:
            fc = bm.faces.new([vs[k] for k in t]); fc[lay] = i
        except ValueError:
            dup.append(i)
    if dup:
        bm.free(); return None
    # flat pairs become quads first, so that no chamfer runs over a diagonal
    bm.normal_update()
    flat = []
    es = {}
    for ed in bm.edges:
        es[tuple(sorted((ed.verts[0].index, ed.verts[1].index)))] = ed
    bm.verts.index_update()
    for ed in bm.edges:
        es[tuple(sorted((ed.verts[0].index, ed.verts[1].index)))] = ed
    same = (ang > 0.99995) & (mesh.c[f0] == mesh.c[f1]) & use[ce]
    pick = {}
    for k in np.nonzero(sel & use[ce])[0]:
        pick.setdefault(round(float(level[ce[k]]), 6), []).append(es[tuple(e[k])])
    flat = [es[tuple(q)] for q in e[same]]
    bmesh.ops.dissolve_edges(bm, edges=flat, use_verts=False, use_face_split=False)
    old = set(bm.faces)
    for f in bm.faces:
        f.tag = False
    fresh = []
    for w in sorted(pick, reverse=True):
        ed = [x for x in pick[w] if x.is_valid]
        if ed:
            r = bmesh.ops.bevel(bm, geom=ed, offset=w, offset_type="OFFSET", segments=1, profile=0.5, affect="EDGES", clamp_overlap=True, material=-1)
            fresh += r["faces"]
    for f in fresh:
        if f.is_valid:
            f.tag = True
    bm.normal_update()
    tri = bm.calc_loop_triangles()
    bm.verts.index_update()
    P = np.array([v.co[:] for v in bm.verts])
    T = np.array([[l.vert.index for l in t] for t in tri], int)
    src = np.array([t[0].face[lay] for t in tri], int); isb = np.array([t[0].face.tag for t in tri])
    bm.free()
    # blender hands faces and vertices back in an order that depends on memory addresses: sort them, start corner included
    P = np.round(P, 6) + 0.0
    _, first, inv = np.unique(P, axis=0, return_index=True, return_inverse=True)       # only for the ranking, nothing is welded
    rank = inv.reshape(-1)[T]; r0 = rank.argmin(1)
    T = np.stack([T[np.arange(len(T)), (r0 + k) % 3] for k in range(3)], 1); rank = np.stack([rank[np.arange(len(T)), (r0 + k) % 3] for k in range(3)], 1)
    o = np.lexsort((isb, rank[:, 2], rank[:, 1], rank[:, 0], src)); T, src, isb = T[o], src[o], isb[o]
    _, first, inv = np.unique(T.reshape(-1), return_index=True, return_inverse=True)
    k_ = np.argsort(first); back = np.empty_like(k_); back[k_] = np.arange(len(k_))
    P, T = P[T.reshape(-1)[first[k_]]], back[inv.reshape(-1)].reshape(T.shape)
    q = P[T]; cr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); ar = np.linalg.norm(cr, axis=1)
    good = ar > 1e-10; T, src, isb, cr, ar = T[good], src[good], isb[good], cr[good], ar[good]
    n = cr / ar[:, None]
    acc = np.zeros((len(P), 3))
    for k in range(3):
        np.add.at(acc, T[~isb, k], n[~isb] * ar[~isb, None])
    ln = np.linalg.norm(acc, axis=1, keepdims=True); acc = np.where(ln > 1e-12, acc / (ln + 1e-15), 0)
    N = np.repeat(n[:, None], 3, 1)
    vb = acc[T]; has = (np.abs(vb).sum(-1) > 0) & isb[:, None] & ((vb * N).sum(-1) > 0.25)
    N = np.where(has[..., None], vb, N)
    H = np.where(isb[:, None], 1.0, 0.0).repeat(3, 1)
    return Mesh(P, T, mesh.c[src]), src, N, H
