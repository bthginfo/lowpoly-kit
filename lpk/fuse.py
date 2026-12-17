"""Fuse overlapping pieces into one surface, then thin it out: the "sculpt, then decimate" look.

Hand-built fur is a pile of separate pieces (capes, tufts, beard wedges). Real stylised assets are
one closed mass whose clumps melt into each other and whose triangles are big and irregular. This
module does exactly that with Blender (bpy as a Python module): voxel remesh = boolean union of
everything plus watertight surface, then quadric collapse down to a triangle budget. Without bpy
the pieces are returned unchanged, so the build still runs (it just looks like the old model).
"""
from __future__ import annotations
import numpy as np

from .geo import Mesh

try:
    import bpy  # noqa: F401
    HAVE_BPY = True
except Exception:          # pragma: no cover - optional dependency
    HAVE_BPY = False


def fuse(mesh: Mesh, voxel=0.02, tris=4000, smooth=0, planar=0.0):
    """Union + remesh + decimate (+ planar dissolve, angle in radians). Returns (V, F) or None."""
    if not HAVE_BPY or len(mesh.f) == 0:
        return None
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("fuse")
    me.from_pydata(mesh.v.tolist(), [], mesh.f.tolist())
    me.update()
    ob = bpy.data.objects.new("fuse", me)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    m = ob.modifiers.new("remesh", "REMESH")
    m.mode = "VOXEL"; m.voxel_size = voxel; m.adaptivity = 0.0
    bpy.ops.object.modifier_apply(modifier="remesh")
    if smooth:
        s = ob.modifiers.new("smooth", "SMOOTH")
        s.factor = 0.5; s.iterations = smooth
        bpy.ops.object.modifier_apply(modifier="smooth")
    n = sum(len(p.vertices) - 2 for p in ob.data.polygons)
    if n > tris:
        d = ob.modifiers.new("decimate", "DECIMATE")
        d.decimate_type = "COLLAPSE"; d.ratio = tris / n; d.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier="decimate")
    if planar:
        # merge nearly coplanar triangles into big flat facets ("shards")
        p = ob.modifiers.new("planar", "DECIMATE")
        p.decimate_type = "DISSOLVE"; p.angle_limit = planar
        bpy.ops.object.modifier_apply(modifier="planar")
    ob.data.calc_loop_triangles()
    V = np.array([v.co[:] for v in ob.data.vertices], float)
    F = np.array([t.vertices[:] for t in ob.data.loop_triangles], int)
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    # keep outward winding (signed volume)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]
    return np.round(V, 6), F


def transfer_colors(src: Mesh, V, F, k=6, smooth=2):
    """Colours for a fused mesh from the pieces it was made of: majority of the k nearest source
    faces, then a few rounds of neighbour-majority smoothing so region borders are clean lines."""
    from scipy.spatial import cKDTree
    sc = src.v[src.f].mean(1)
    tree = cKDTree(sc)
    cen = V[F].mean(1)
    _, idx = tree.query(cen, k=k)
    cand = np.asarray(src.c)[idx]
    col = np.array([np.bincount(r).argmax() for r in cand])
    if smooth:
        # face adjacency via shared edges
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        fi = np.tile(np.arange(len(F)), 3)
        e = np.sort(e, axis=1)
        order = np.lexsort((e[:, 1], e[:, 0]))
        e, fi = e[order], fi[order]
        same = np.all(e[1:] == e[:-1], axis=1)
        a, b = fi[:-1][same], fi[1:][same]
        nb = [[] for _ in range(len(F))]
        for x, y in zip(a, b):
            nb[x].append(y); nb[y].append(x)
        for _ in range(smooth):
            new = col.copy()
            for i, n in enumerate(nb):
                if len(n) >= 2:
                    vals = col[n]
                    m = np.bincount(vals).argmax()
                    if (vals == m).sum() >= 2 and m != col[i]:
                        new[i] = m
            col = new
    return col


def piece_colors(pieces, V, F, fallback):
    """Colour of each fused face = colour of the last-drawn convex piece that contains a point just
    under the face; faces no piece contains keep the fallback colour."""
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    P = t.mean(1) - n * 0.006
    col = np.asarray(fallback).copy()
    for eq, c in pieces:
        inside = np.all(P @ eq[:, :3].T + eq[:, 3] <= 1e-4, axis=1)
        col[inside] = c
    return col
