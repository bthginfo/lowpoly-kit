"""Baked ambient occlusion as vertex colours (COLOR_0).

Every model gets soft shading in creases, under eaves, between fingers, where a wall meets the
ground: the look of a hand-painted stylised asset, at no runtime cost. Deterministic (fixed ray
set), so builds stay bit-identical.

Method: all solid parts of a model are rasterised into a coarse occupancy grid (plus the ground
plane for models that stand on y=0). For every shared vertex, a fixed fan of hemisphere rays around
its smoothed normal is marched through the grid; the hit fraction, weighted by distance, is the
occlusion. Values are averaged over vertices at the same position, so corners of separate pieces
blend and the result interpolates smoothly across faces.
"""
from __future__ import annotations
import math
import numpy as np

STRENGTH = 0.55     # how dark full occlusion gets (perceptual)
FLOOR = 0.5        # never darker than this
N_DIRS = 14
N_STEPS = 7


def _dirs():
    """Fixed cosine-ish hemisphere directions around +Z (golden spiral)."""
    out = []
    ga = math.pi * (3 - math.sqrt(5))
    for i in range(N_DIRS):
        z = 1 - (i + 0.5) / N_DIRS * 0.92          # keep away from the horizon
        r = math.sqrt(max(0.0, 1 - z * z))
        out.append((math.cos(ga * i) * r, math.sin(ga * i) * r, z))
    return np.array(out)


DIRS = _dirs()


def _frame(n):
    """Per-row orthonormal frames (t, b, n)."""
    a = np.where(np.abs(n[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]))
    t = np.cross(a, n); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-12
    b = np.cross(n, t)
    return t, b


def ao(meshes, ground=None):
    """meshes: list of geo.Mesh (solid parts of one model). -> list of per-vertex factors (0..1]."""
    meshes = [m for m in meshes]
    alltri = [m.v[m.f] for m in meshes if len(m.f)]
    if not alltri:
        return [np.ones(len(m.v)) for m in meshes]
    T = np.concatenate(alltri)
    lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
    size = float((hi - lo).max())
    vox = float(np.clip(size / 60.0, 0.012, 0.3))
    pad = vox * 3
    lo = lo - pad; hi = hi + pad
    dims = np.maximum(np.ceil((hi - lo) / vox).astype(int), 1)
    occ = np.zeros(dims, bool)
    # rasterise: barycentric samples with spacing ~ voxel
    e1 = np.linalg.norm(T[:, 1] - T[:, 0], axis=1); e2 = np.linalg.norm(T[:, 2] - T[:, 0], axis=1)
    k = np.clip(np.ceil(np.maximum(e1, e2) / (vox * 0.7)).astype(int), 1, 40)
    for kk in np.unique(k):
        sel = T[k == kk]
        u, v = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1))
        m = (u + v) <= kk
        u = u[m] / kk; v = v[m] / kk
        P = sel[:, None, 0] + u[None, :, None] * (sel[:, None, 1] - sel[:, None, 0]) + v[None, :, None] * (sel[:, None, 2] - sel[:, None, 0])
        I = np.floor((P.reshape(-1, 3) - lo) / vox).astype(int)
        I = np.clip(I, 0, dims - 1)
        occ[I[:, 0], I[:, 1], I[:, 2]] = True
    if ground is None:
        ground = abs(float(T[:, :, 1].min())) < 0.06
    out = []
    for m in meshes:
        if not len(m.f):
            out.append(np.ones(len(m.v))); continue
        # smoothed vertex normals (area weighted)
        t = m.v[m.f]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        vn = np.zeros_like(m.v)
        for c in range(3):
            np.add.at(vn, m.f[:, c], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        tb, bb = _frame(vn)
        D = DIRS[None, :, 0:1] * tb[:, None, :] + DIRS[None, :, 1:2] * bb[:, None, :] + DIRS[None, :, 2:3] * vn[:, None, :]
        hit = np.zeros((len(m.v), N_DIRS), bool)
        wsum = np.zeros((len(m.v), N_DIRS))
        start = m.v[:, None, :] + vn[:, None, :] * vox * 1.2
        for s in range(N_STEPS):
            dist = vox * (1.0 + s * 1.35)
            Pq = start + D * dist
            I = np.floor((Pq - lo) / vox).astype(int)
            inside = np.all((I >= 0) & (I < dims), axis=2)
            Ic = np.clip(I, 0, dims - 1)
            h = occ[Ic[..., 0], Ic[..., 1], Ic[..., 2]] & inside
            if ground:
                h |= Pq[..., 1] < -vox * 0.3
            new = h & ~hit
            wsum[new] = 1.0 / (1.0 + s * 0.35)
            hit |= h
        o = wsum.mean(1)
        # average over coincident vertices (pieces that touch blend their shading)
        key = np.round(m.v / (vox * 0.5)).astype(np.int64)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        acc = np.bincount(inv, o); cnt = np.bincount(inv)
        o = acc[inv] / cnt[inv]
        out.append(np.clip(1.0 - STRENGTH * o, FLOOR, 1.0))
    return out
