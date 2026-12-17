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
