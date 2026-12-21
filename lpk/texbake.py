"""Painted texture for hero parts, generated in code (no image model, no hand painting).

Blender unwraps the part (Smart UV Project); then every texel is painted from the face's palette
colour plus procedural "brush work" evaluated at the texel's 3D position:
  * soft blotches and fine grain (3D value noise) so big flat facets are not one flat colour,
  * a slight cool/warm hue drift across the surface,
  * worn metal on gold: darker tarnish in patches, bright scuffed edges,
  * lighter streaks on horn and hoof facets.
Output: base colour PNG and a matching metallic-roughness PNG. Deterministic for a given mesh.
"""
from __future__ import annotations
import io
import math
import numpy as np
from PIL import Image
from scipy import ndimage

from . import palette


def unwrap(v, f, margin=0.02, tight=False, planes=None):
    """Per-corner UVs (len(f)*3, 2) from Blender's Smart UV Project, or None without bpy."""
    try:
        import bpy
    except Exception:
        return None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("uv")
    me.from_pydata(np.asarray(v).tolist(), [], np.asarray(f).tolist())
    me.update()
    ob = bpy.data.objects.new("uv", me)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(50), island_margin=margin, area_weight=0.0, scale_to_bounds=True)
    if tight:                              # same texel size everywhere, islands nested into each other
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.0, area_weight=0.3, scale_to_bounds=False)
        if planes is not None:             # a plane is its own island: its normals belong to it alone
            bpy.ops.object.mode_set(mode="OBJECT")
            v_, lay = np.asarray(v, float), me.uv_layers.active.data
            for r in np.unique(planes[planes >= 0]):
                fs = np.nonzero(planes == r)[0]; t = v_[np.asarray(f)[fs]]
                n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(0); n /= np.linalg.norm(n) + 1e-15
                a = np.cross(n, np.eye(3)[int(np.abs(n).argmin())]); a /= np.linalg.norm(a); b = np.cross(n, a)
                off = (r * 7.31, r * 0.0)
                for fi in fs:
                    for li in me.polygons[int(fi)].loop_indices:
                        q = v_[me.loops[li].vertex_index]; lay[li].uv = (q @ a + off[0], q @ b + off[1])
            bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, rotate_method="ANY", scale=True, margin_method="FRACTION", margin=margin, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    uvl = me.uv_layers.active.data
    uv = np.zeros((len(f) * 3, 2))
    # polygons map 1:1 to our triangles; loops in order
    for pi, poly in enumerate(me.polygons):
        for k, li in enumerate(poly.loop_indices):
            uv[pi * 3 + k] = uvl[li].uv[:]
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    return np.round(uv, 6)


def _hash3(ix, iy, iz, seed):
    h = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def vnoise(P, scale, seed=0):
    """Trilinear 3D value noise in [0, 1] at points P (n, 3)."""
    Q = P * scale
    i = np.floor(Q).astype(np.int64); t = Q - i
    t = t * t * (3 - 2 * t)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                out = out + w * _hash3(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


GOLDS = {"gold", "gold_dark"}
HORNS = {"navy", "periwinkle"}
FURS = {"snow", "fur_mid", "fur_dark", "ice", "flower_white"}


def bake(v, f, c, uv, size=512, colorway="summer"):
    """Rasterise painted base colour + metallic-roughness for one part. Returns (base_png, mr_png)."""
    cols = palette.colors(colorway)
    rgb = np.array([[int(cols[n][i:i + 2], 16) / 255 for i in (1, 3, 5)] for n in palette.NAMES])
    names = palette.NAMES
    gloss = {palette.NAMES.index(n): rm for n, rm in palette.GLOSS.items()}
    base = np.zeros((size, size, 3)); mr = np.zeros((size, size, 3)); filled = np.zeros((size, size), bool)
    mr[..., 0] = 1.0; mr[..., 1] = 0.9
    V = np.asarray(v, float); F = np.asarray(f, int)
    T = V[F]                                     # (m, 3, 3)
    UV = np.asarray(uv).reshape(-1, 3, 2) * (size - 1)
    UV[..., 1] = (size - 1) - UV[..., 1]         # glTF: v down
    pix_tri = -np.ones((size, size), int); pix_bary = np.zeros((size, size, 3))
    for ti in range(len(F)):
        a, b, cc = UV[ti]
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), cc)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), cc)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (b[1] - cc[1]) * (a[0] - cc[0]) + (cc[0] - b[0]) * (a[1] - cc[1])
        if abs(d) < 1e-12:
            continue
        l0 = ((b[1] - cc[1]) * (xs - cc[0]) + (cc[0] - b[0]) * (ys - cc[1])) / d
        l1 = ((cc[1] - a[1]) * (xs - cc[0]) + (a[0] - cc[0]) * (ys - cc[1])) / d
        l2 = 1 - l0 - l1
        inside = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02)
        yy, xx = np.nonzero(inside)
        yy = yy + y0; xx = xx + x0
        pix_tri[yy, xx] = ti
        pix_bary[yy, xx] = np.stack([l0[inside], l1[inside], l2[inside]], 1)
    m = pix_tri >= 0
    tri = pix_tri[m]; bar = np.clip(pix_bary[m], 0, 1)
    bar /= bar.sum(1, keepdims=True)
    P = np.einsum("nk,nkd->nd", bar, T[tri])
    ci = np.asarray(c, int)[tri]
    col = rgb[ci].copy()
    n1 = vnoise(P, 6.0, 1); n2 = vnoise(P, 22.0, 2); n3 = vnoise(P, 60.0, 3)
    is_gold = np.isin(ci, [names.index(n) for n in GOLDS])
    is_horn = np.isin(ci, [names.index(n) for n in HORNS])
    is_fur = np.isin(ci, [names.index(n) for n in FURS])
    # everything: soft blotches + grain
    val = 1.0 - 0.07 * (n1 - 0.5) - 0.05 * (n3 - 0.5)
    col *= val[:, None]
    # fur: cool/warm drift, faint strand grain
    drift = (n2 - 0.5)[:, None] * np.array((-0.04, -0.01, 0.03))
    col[is_fur] = np.clip(col[is_fur] + drift[is_fur], 0, 1)
    # painted key light on fur: faces turned away from the upper-front-left go lavender blue
    fnrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); fnrm /= np.linalg.norm(fnrm, axis=1, keepdims=True) + 1e-12
    L = np.array((-0.45, 0.75, 0.5)); L /= np.linalg.norm(L)
    lit = np.clip(fnrm[tri] @ L, 0, 1)[:, None]
    shade = np.array((0.8, 0.82, 0.97))
    col[is_fur] = (col * (shade + (1 - shade) * lit ** 0.7))[is_fur]
    # gold: tarnished patches and darker grime low down, bright scuffs in spots
    tarnish = np.clip((n1 - 0.55) * 2.0, 0, 0.6)[:, None]
    gold_dark = col * np.array((0.8, 0.68, 0.52))
    col[is_gold] = (col * (1 - tarnish) + gold_dark * tarnish)[is_gold]
    # horn / hoof / muzzle: lighter streaks along the surface
    streak = np.clip((vnoise(P * np.array((1, 4, 1)), 14.0, 4) - 0.6) * 2.5, 0, 1)[:, None]
    col[is_horn] = np.clip(col[is_horn] * (1 + 0.18 * streak[is_horn]), 0, 1)
    base[m] = col
    rough = np.full(len(ci), 0.9); metal = np.zeros(len(ci))
    for k_, (r_, mt) in gloss.items():
        sel = ci == k_
        rough[sel] = r_; metal[sel] = mt
    rough = np.clip(rough + 0.25 * tarnish[:, 0] * is_gold, 0, 1)
    mr[m, 1] = rough; mr[m, 2] = metal
    filled[m] = True
    # bleed the painted texels outwards so mip/filtering never picks up the empty background
    idx = ndimage.distance_transform_edt(~filled, return_distances=False, return_indices=True)
    base = base[idx[0], idx[1]]; mr = mr[idx[0], idx[1]]

    def png(a):
        buf = io.BytesIO()
        Image.fromarray(np.clip(np.round(a * 255), 0, 255).astype(np.uint8)).save(buf, "PNG")
        return buf.getvalue()
    return png(base), png(mr)


def bake_field(v, f, uv, size, groups, painter, cache=None, nsize=512):
    """Atlas for clay figures: every texel is painted from its 3D position and smooth normal.
    groups: (face count, corner normals, piece index) in face order; painter(k, P, N) -> rgb, rough, metal, true normal.
    Returns (base, surface, normal map) as PNG and the per-corner tangents the normal map refers to."""
    if cache is not None and "raster" in cache:
        T, UV, NN, PI, tri, bary, ok, idx = cache["raster"]
    else:
        T = np.asarray(v, float)[np.asarray(f, int)]
        UV = np.asarray(uv).reshape(-1, 3, 2) * size
        UV[..., 1] = size - UV[..., 1]
        NN = np.concatenate([g[1] for g in groups]); PI = np.concatenate([np.full(g[0], g[2]) for g in groups])
        tri = -np.ones((size, size), int); bary = np.zeros((size, size, 3)); best = np.full((size, size), -1e9)
        for ti in range(len(T)):
            a, b, c = UV[ti]
            d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
            if abs(d) < 1e-9:
                continue
            x0, y0 = np.maximum(np.floor(UV[ti].min(0) - 1).astype(int), 0); x1, y1 = np.minimum(np.ceil(UV[ti].max(0) + 1).astype(int), size - 1)
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            X, Y = xs + 0.5, ys + 0.5
            l0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
            l1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
            L = np.stack([l0, l1, 1 - l0 - l1], -1)
            # distance to the triangle's sides in texels (not in shares of the triangle: slivers would win)
            hs = np.array([abs(d) / max(np.linalg.norm(p - q), 1e-9) for p, q in ((b, c), (c, a), (a, b))])
            m = (L * hs).min(-1)
            # one texel of overlap on every side (evaluated outside the triangle: same surface, no bleed)
            if hs.min() < 0.05:
                continue
            ok = (m > -2.0) & (m > best[ys, xs])
            yy, xx = ys[ok], xs[ok]
            tri[yy, xx] = ti; bary[yy, xx] = L[ok]; best[yy, xx] = np.minimum(m[ok], 0)
        ok = tri >= 0
        if __import__("os").environ.get("LPK_VERBOSE"):
            print("atlas filled", round(float(ok.mean()), 2))
        idx = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        if cache is not None:
            cache["raster"] = (T, UV, NN, PI, tri, bary, ok, idx)
    ti = tri[ok]; L = bary[ok]
    P = np.einsum("nk,nkd->nd", L, T[ti]); N = np.einsum("nk,nkd->nd", L, NN[ti])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    # tangent frame per triangle, squared up against every corner normal (exactly what the engines rebuild)
    uvg = np.asarray(uv).reshape(-1, 3, 2) * (1, -1)
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; d1, d2 = uvg[:, 1] - uvg[:, 0], uvg[:, 2] - uvg[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    tg = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * np.sign(det)[:, None]
    tg = np.where((np.linalg.norm(tg, axis=1) > 1e-12)[:, None], tg, e1)
    TC = tg[:, None] - (NN * tg[:, None]).sum(-1, keepdims=True) * NN
    ln = np.linalg.norm(TC, axis=-1, keepdims=True)
    alt = np.cross(NN, (0.31, 0.87, 0.38)); alt /= np.linalg.norm(alt, axis=-1, keepdims=True) + 1e-12
    TC = np.where(ln > 1e-9, TC / (ln + 1e-12), alt)
    sg = np.where(det < 0, 1.0, -1.0)
    tangents = np.concatenate([TC, np.repeat(sg[:, None, None], 3, 1)], -1).astype(np.float32)
    Tt = np.einsum("nk,nkd->nd", L, TC[ti]); Tt /= np.linalg.norm(Tt, axis=1, keepdims=True) + 1e-12
    Bt = np.cross(N, Tt) * sg[ti][:, None]
    nmap = np.zeros((len(P), 3)); nmap[:, 2] = 1
    col = np.zeros((len(P), 3)); mrt = np.zeros((len(P), 3)); mrt[:, 0] = 1
    start = {int(k): int(np.argmax(PI == k)) for k in np.unique(PI)}      # first face of every piece
    for k in np.unique(PI):
        s = PI[ti] == k
        if s.any():
            col[s], mrt[s, 1], mrt[s, 2], tn = painter(int(k), P[s], N[s], ti[s] - start[k])
            M = np.stack([Tt[s], Bt[s], N[s]], 2)                     # columns; solve tn = M @ n
            n_ = np.linalg.solve(M + np.eye(3) * 1e-9, tn[..., None])[..., 0]
            n_[:, 2] = np.maximum(n_[:, 2], 0.05); nmap[s] = n_ / np.linalg.norm(n_, axis=1, keepdims=True)
    base = np.zeros((size, size, 3)); mr = np.zeros((size, size, 3)); base[ok] = col; mr[ok] = mrt
    nm = np.zeros((size, size, 3)); nm[ok] = nmap * 0.5 + 0.5
    def png(a, half=False):
        buf = io.BytesIO()
        im = Image.fromarray(np.clip(np.round(a[idx[0], idx[1]] * 127.5) * 2, 0, 255).astype(np.uint8))      # even values: smaller files
        if half and nsize < size:
            im = im.resize((nsize, nsize), Image.BOX)
        im.save(buf, "PNG", optimize=False)
        return buf.getvalue()
    return png(base), png(mr, True), png(nm, True), tangents
