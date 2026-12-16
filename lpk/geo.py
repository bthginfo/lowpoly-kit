"""Tiny low-poly mesh toolkit: indexed triangles + one palette color per face.

Conventions: Y-up, 1 unit = 1 m, objects stand on y=0, faces wind CCW outward.
"""
from __future__ import annotations
import math
import numpy as np


class Mesh:
    def __init__(self, v=None, f=None, c=None):
        self.v = np.zeros((0, 3)) if v is None else np.asarray(v, float).reshape(-1, 3)
        self.f = np.zeros((0, 3), int) if f is None else np.asarray(f, int).reshape(-1, 3)
        self.c = np.zeros(len(self.f), int) if c is None else np.asarray(c, int).reshape(-1)

    # -- combining -------------------------------------------------------
    def copy(self):
        return Mesh(self.v.copy(), self.f.copy(), self.c.copy())

    def __add__(self, o: "Mesh"):
        return Mesh(np.vstack([self.v, o.v]), np.vstack([self.f, o.f + len(self.v)]),
                    np.concatenate([self.c, o.c]))

    # -- transforms (all return new meshes) --------------------------------
    def move(self, x=0.0, y=0.0, z=0.0):
        m = self.copy(); m.v += (x, y, z); return m

    def scale(self, sx, sy=None, sz=None):
        sy = sx if sy is None else sy; sz = sx if sz is None else sz
        m = self.copy(); m.v *= (sx, sy, sz)
        if sx * sy * sz < 0:  # mirrored: keep faces outward
            m.f = m.f[:, ::-1]
        return m

    def rot(self, axis, deg):
        a = math.radians(deg); c, s = math.cos(a), math.sin(a)
        R = {"x": [[1, 0, 0], [0, c, -s], [0, s, c]],
             "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
             "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis]
        m = self.copy(); m.v = m.v @ np.array(R).T; return m

    def jitter(self, rng, amount, axes=(1, 1, 1)):
        """Nudge shared vertices (no cracks) for a hand-made look."""
        m = self.copy(); m.v += rng.uniform(-amount, amount, m.v.shape) * axes; return m

    # -- color -------------------------------------------------------------
    def color(self, idx):
        m = self.copy(); m.c[:] = idx; return m

    def paint(self, fn):
        """fn(normal, centroid) -> color index or None (keep)."""
        m = self.copy(); n = m.face_normals(); cen = m.v[m.f].mean(axis=1)
        for i in range(len(m.f)):
            r = fn(n[i], cen[i])
            if r is not None:
                m.c[i] = r
        return m

    # -- queries -----------------------------------------------------------
    def face_normals(self):
        t = self.v[self.f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True); ln[ln == 0] = 1
        return n / ln

    def volume(self):
        t = self.v[self.f]
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)

    def bounds(self):
        return self.v.min(axis=0), self.v.max(axis=0)

    def ground(self, sink=0.0):
        """Put the lowest point at y = -sink."""
        return self.move(y=-self.v[:, 1].min() - sink)


def merge(*ms):
    out = Mesh()
    for m in ms:
        out = out + m
    return out


def _from_polys(v, polys, color=0):
    tris = []
    for p in polys:
        p = [x for i, x in enumerate(p) if x != p[i - 1]] if len(p) > 3 else list(p)
        for i in range(1, len(p) - 1):
            tris.append((p[0], p[i], p[i + 1]))
    return Mesh(v, tris, np.full(len(tris), color))


# -- primitives -------------------------------------------------------------
def box(w, h, d, color=0):
    """Box standing on y=0, centered in x/z."""
    x, z = w / 2, d / 2
    v = [(-x, 0, -z), (x, 0, -z), (x, 0, z), (-x, 0, z),
         (-x, h, -z), (x, h, -z), (x, h, z), (-x, h, z)]
    polys = [(0, 1, 2, 3), (4, 7, 6, 5), (3, 2, 6, 7), (1, 0, 4, 5), (2, 1, 5, 6), (0, 3, 7, 4)]
    return _from_polys(v, polys, color)


def lathe(profile, seg, color=0, phase=0.0):
    """Revolve [(radius, y), ...] (bottom to top) around Y. Radius 0 = pole."""
    v, rings = [], []
    for r, y in profile:
        if r <= 1e-9:
            rings.append([len(v)] * seg); v.append((0, y, 0))
        else:
            ring = []
            for j in range(seg):
                a = 2 * math.pi * j / seg + phase
                ring.append(len(v)); v.append((r * math.cos(a), y, r * math.sin(a)))
            rings.append(ring)
    polys = []
    for k in range(len(rings) - 1):
        lo, hi = rings[k], rings[k + 1]
        for j in range(seg):
            j1 = (j + 1) % seg
            q = [lo[j], hi[j], hi[j1], lo[j1]]
            q = [x for i, x in enumerate(q) if x != q[i - 1]]
            if len(set(q)) >= 3:
                polys.append(tuple(q))
    if profile[0][0] > 1e-9:
        polys.append(tuple(rings[0]))
    if profile[-1][0] > 1e-9:
        polys.append(tuple(reversed(rings[-1])))
    return _from_polys(v, polys, color)


def cylinder(r_bottom, r_top, h, seg=6, color=0, phase=0.0):
    return lathe([(r_bottom, 0), (r_top, h)], seg, color, phase)


def extrude(poly2d, depth, color=0):
    """Extrude a convex CCW polygon in the XY plane along Z (centered)."""
    n, d = len(poly2d), depth / 2
    v = [(x, y, d) for x, y in poly2d] + [(x, y, -d) for x, y in poly2d]
    polys = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
    for i in range(n):
        j = (i + 1) % n
        polys.append((n + i, n + j, j, i))
    return _from_polys(v, polys, color)


def icosphere(r, subdiv=1, color=0):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
         (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4),
         (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8),
         (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(subdiv):
        cache, nf = {}, []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                p = v[a] + v[b]; v.append(p / np.linalg.norm(p)); cache[k] = len(v) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    m = Mesh(np.array(v) * r, f, np.full(len(f), color))
    if m.volume() < 0:
        m.f = m.f[:, ::-1]
    return m
