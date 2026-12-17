"""Ring lofts: the modelling core for figures and creatures.

A body part is a stack of cross-section rings (superellipses, separate front and back depth) joined
by quads, so every surface is made of clean, regular facets in rows: that is what makes a low-poly
figure read as designed instead of as a scanned blob. Clothes are the same rings with a little ease
(allowance) on top; open ends get an inner rim so a sleeve or a hem has real thickness. Small
details (nose, eyes, ears, buckles) are convex hulls of a handful of points.

Skinning is automatic but anatomical: each vertex belongs to the nearest allowed bone segment and
blends into the parent or child only inside a window around the joint, so elbows and knees bend in
a clean band of quads.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial import ConvexHull

from .geo import Mesh

TAU = 2 * math.pi


# ---------------------------------------------------------------------------- profiles
def ring_xz(n_seg, rx, rzf, rzb=None, ex=2.4, zc=0.0, phase=0.0, a0=0.0, a1=TAU, closed=True):
    """Superellipse cross-section in the x/z plane. Angle 0 is the front (+z), growing towards +x.
    rzf / rzb: front and back depth. With closed=False the arc runs a0..a1 inclusive."""
    rzb = rzf if rzb is None else rzb
    if closed:
        a = a0 + (np.arange(n_seg) + phase) / n_seg * (a1 - a0)
    else:
        a = np.linspace(a0, a1, n_seg)
    s, c = np.sin(a), np.cos(a)
    e = 2.0 / ex
    x = rx * np.sign(s) * np.abs(s) ** e
    z = np.where(c >= 0, rzf, rzb) * np.sign(c) * np.abs(c) ** e + zc
    return np.stack([x, z], 1), a


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def frame(axis, front=(0, 0, 1)):
    """Orthonormal (side, front) for a ring whose normal is axis; front is kept as close as possible."""
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-12)
    f = np.asarray(front, float)
    f = f - a * (f @ a)
    if np.linalg.norm(f) < 1e-6:
        f = np.array((0.0, 1.0, 0.0)) - a * a[1]
    f = f / np.linalg.norm(f)
    s = np.cross(a, f)            # right-handed: side = axis x front
    return s, f


# ---------------------------------------------------------------------------- skinning
class Skel:
    """Bone segments for automatic weights. bones: [(name, parent, head)], tails: name -> tail point."""

    def __init__(self, bones, tails):
        self.names = [b[0] for b in bones]
        self.parent = {b[0]: b[1] for b in bones}
        self.head = {b[0]: np.array(b[2], float) for b in bones}
        self.children = {n: [m for m in self.names if self.parent[m] == n] for n in self.names}
        self.tail = {}
        for n in self.names:
            if n in tails:
                self.tail[n] = np.array(tails[n], float)
            elif len(self.children[n]) == 1:
                self.tail[n] = self.head[self.children[n][0]]
            else:
                self.tail[n] = self.head[n] + (0, 0.1, 0)

    def weights(self, P, allowed, window=0.05):
        """-> J (n,4) uint8, W (n,4) float. Nearest allowed segment, blended across its joints."""
        P = np.asarray(P, float)
        allowed = [b for b in allowed if b in self.head]
        idx = {n: i for i, n in enumerate(self.names)}
        D, S, L = [], [], []
        for b in allowed:
            a, t = self.head[b], self.tail[b]
            d = t - a; ln = max(np.linalg.norm(d), 1e-9); u = d / ln
            s = (P - a) @ u
            q = a + np.clip(s, 0, ln)[:, None] * u
            D.append(np.linalg.norm(P - q, axis=1)); S.append(s); L.append(ln)
        D = np.stack(D, 1); S = np.stack(S, 1)
        k = np.argmin(D, 1)
        J = np.zeros((len(P), 4), np.uint8); W = np.zeros((len(P), 4), np.float32)
        for i in range(len(P)):
            b = allowed[k[i]]; s = S[i, k[i]]; ln = L[k[i]]
            J[i, 0] = idx[b]; W[i, 0] = 1.0
            win = min(window, ln * 0.45)
            kids = [c for c in self.children[b] if c in allowed]
            par = self.parent[b] if self.parent[b] in allowed else None
            if kids and s > ln - win:
                c = min(kids, key=lambda c: np.linalg.norm(P[i] - self.head[c]))
                wc = float(smoothstep(ln - win, ln + win, s))         # 0.5 exactly at the joint
                J[i, 1] = idx[c]; W[i, 1] = wc; W[i, 0] = 1 - wc
            elif par is not None and s < win:
                wp = 1.0 - float(smoothstep(-win, win, s))
                J[i, 1] = idx[par]; W[i, 1] = wp; W[i, 0] = 1 - wp
        return J, W


# ---------------------------------------------------------------------------- builder
class Part:
    """Accumulates one mesh: vertices with weights, faces with palette colours."""

    def __init__(self, skel: Skel):
        self.skel = skel
        self.V, self.F, self.C, self.J, self.W = [], [], [], [], []
        self.n = 0
        self.pieces = []   # (convex-hull plane equations, colour) in drawing order, for fuse colour transfer

    def _verts(self, P, allowed, window):
        P = np.asarray(P, float).reshape(-1, 3)
        J, W = self.skel.weights(P, allowed, window)
        base = self.n
        self.V.append(P); self.J.append(J); self.W.append(W)
        self.n += len(P)
        return base

    def _faces(self, f, c):
        f = np.asarray(f, int).reshape(-1, 3)
        self.F.append(f)
        self.C.append(np.broadcast_to(np.asarray(c, int), (len(f),)).copy())

    # -- surfaces ----------------------------------------------------------
    def _grid_pieces(self, G, color):
        if callable(color):
            return
        G = np.asarray(G, float)
        for i in range(len(G) - 1):
            pts = np.concatenate([G[i], G[i + 1]])
            try:
                self.pieces.append((ConvexHull(pts).equations.copy(), color))
            except Exception:
                pass

    def grid(self, G, color, bones, closed=True, centers=None, window=0.05, cap0=False, cap1=False, flip=None):
        """G (K, N, 3): K rings of N points. Quads between rings, wrapping round if closed.
        color: int, or fn(centroid (m,3), normal (m,3)) -> ints. centers (K,3) orient faces outward.
        cap0 / cap1 close the first / last ring with a fan to its centre."""
        if closed:
            self._grid_pieces(G, color)
        G = np.asarray(G, float)
        K, N = G.shape[:2]
        base = self._verts(G.reshape(-1, 3), bones, window)
        vid = lambda k, i: base + k * N + (i % N)
        faces = []
        cols = N if closed else N - 1
        for k in range(K - 1):
            for i in range(cols):
                a, b, c, d = vid(k, i), vid(k, i + 1), vid(k + 1, i + 1), vid(k + 1, i)
                faces += [(a, b, c), (a, c, d)]
        faces = np.array(faces, int).reshape(-1, 3)
        caps = []
        for on, k in ((cap0, 0), (cap1, K - 1)):
            if on:
                cb = self._verts(G[k].mean(0)[None], bones, window)
                for i in range(N if closed else N - 1):
                    caps.append((cb, vid(k, i + 1), vid(k, i)) if k == 0 else (cb, vid(k, i), vid(k, i + 1)))
        caps = np.array(caps, int).reshape(-1, 3)
        V = np.concatenate(self.V)
        if flip is None and centers is not None and len(faces):
            t = V[faces]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ks = (faces[:, 0] - base) // N
            ctr = np.asarray(centers, float)[np.clip(ks, 0, K - 1)]
            flip = (np.einsum("ij,ij->i", n, t.mean(1) - ctr) < 0).mean() > 0.5
        if flip:
            faces = faces[:, ::-1]
        else:
            caps = caps[:, ::-1] if len(caps) else caps
        allf = np.vstack([faces, caps]) if len(caps) else faces
        self._add_colored(allf, color)
        return self

    def _add_colored(self, f, color):
        if len(f) == 0:
            return
        if callable(color):
            V = np.concatenate(self.V)
            t = V[f]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
            c = np.asarray(color(t.mean(1), n), int)
        else:
            c = color
        self._faces(f, c)

    def solid(self, Gout, Gin, color, bones, closed=True, window=0.05, rim_color=None, ends=(True, True)):
        """A shell with thickness: outer grid, inner grid (reversed), rims joining them at both ends
        (and along the sides when the arc is open). Orientation fixed by signed volume."""
        Gout, Gin = np.asarray(Gout, float), np.asarray(Gin, float)
        K, N = Gout.shape[:2]
        V = np.concatenate([Gout.reshape(-1, 3), Gin.reshape(-1, 3)])
        base = self._verts(V, bones, window)
        o = lambda k, i: base + k * N + (i % N)
        n_ = lambda k, i: base + K * N + k * N + (i % N)
        cols = N if closed else N - 1
        fo, fr = [], []
        for k in range(K - 1):
            for i in range(cols):
                fo += [(o(k, i), o(k, i + 1), o(k + 1, i + 1)), (o(k, i), o(k + 1, i + 1), o(k + 1, i))]
                fo += [(n_(k, i), n_(k + 1, i + 1), n_(k, i + 1)), (n_(k, i), n_(k + 1, i), n_(k + 1, i + 1))]
        for k, on in ((0, ends[0]), (K - 1, ends[1])):
            if not on:
                continue
            for i in range(cols):
                a, b, c, d = o(k, i), o(k, i + 1), n_(k, i + 1), n_(k, i)
                if k == 0:
                    fr += [(a, c, b), (a, d, c)]
                else:
                    fr += [(a, b, c), (a, c, d)]
        if not closed:
            for k in range(K - 1):
                for i, sg in ((0, 1), (N - 1, -1)):
                    a, b, c, d = o(k, i), o(k + 1, i), n_(k + 1, i), n_(k, i)
                    fr += [(a, b, c), (a, c, d)] if sg > 0 else [(a, c, b), (a, d, c)]
        fo = np.array(fo, int); fr = np.array(fr, int).reshape(-1, 3)
        allv = np.concatenate(self.V)
        f_all = np.vstack([fo, fr]) if len(fr) else fo
        t = allv[f_all]
        vol = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()
        if vol < 0:
            fo = fo[:, ::-1]; fr = fr[:, ::-1] if len(fr) else fr
        self._add_colored(fo, color)
        if len(fr):
            self._add_colored(fr, rim_color if rim_color is not None else color)
        return self

    def hull(self, pts, color, bones, window=0.05):
        """Convex hull of a point cloud: noses, ears, eyes, buckles, hooves."""
        pts = np.asarray(pts, float)
        h = ConvexHull(pts)
        if not callable(color):
            self.pieces.append((h.equations.copy(), color))
        f = h.simplices.copy()
        ctr = pts.mean(0)
        t = pts[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        bad = np.einsum("ij,ij->i", n, t.mean(1) - ctr) < 0
        f[bad] = f[bad][:, ::-1]
        used = np.unique(f)
        remap = -np.ones(len(pts), int); remap[used] = np.arange(len(used))
        base = self._verts(pts[used], bones, window)
        self._add_colored(remap[f] + base, color)
        return self

    def mesh(self, m: Mesh, bones, window=0.05):
        """Add a geo.Mesh (lathe, box ...) with its own face colours."""
        base = self._verts(m.v, bones, window)
        self._faces(m.f + base, m.c)
        return self

    def mesh_only(self):
        """All faces as one geo.Mesh (positions, faces, colours) - e.g. to hand to fuse()."""
        if not self.F:
            return Mesh(np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0, int))
        return Mesh(np.concatenate(self.V), np.concatenate(self.F), np.concatenate(self.C))

    def paint(self, fn, prio_mask=None):
        """Recolour faces: fn(centroid, normal, colour) -> new colours."""
        if not self.F:
            return self
        V = np.concatenate(self.V)
        for i, (f, c) in enumerate(zip(self.F, self.C)):
            t = V[f]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
            self.C[i] = np.asarray(fn(t.mean(1), n, c), int)
        return self

    def build(self):
        if not self.F:
            return Mesh(), (np.zeros((0, 3, 4), np.uint8), np.zeros((0, 3, 4), np.float32))
        V = np.concatenate(self.V); F = np.vstack(self.F); C = np.concatenate(self.C)
        J = np.concatenate(self.J); W = np.concatenate(self.W)
        W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
        # drop degenerate faces (zero area), they only add noise
        t = V[F]
        a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        keep = a > 1e-10
        F, C = F[keep], C[keep]
        return Mesh(V, F, C), (J[F], W[F])


# ---------------------------------------------------------------------------- tubes along a chain
def chain_rings(points, stations, n_seg, front=(0, 0, 1), ex=2.4, phase=0.0, axes_override=None):
    """Rings along a polyline of joints. stations: [(u, r_side, r_front, r_back)] where u runs
    0..len(points)-1 over the segments (negative or past the end extrapolates).
    -> grid (K, N, 3), centers (K, 3)."""
    P = [np.asarray(p, float) for p in points]
    seg_dir = [(P[i + 1] - P[i]) / (np.linalg.norm(P[i + 1] - P[i]) + 1e-12) for i in range(len(P) - 1)]
    G, Cs = [], []
    for st in stations:
        u, rs, rf = st[0], st[1], st[2]
        rb = st[3] if len(st) > 3 else rf
        i = int(np.clip(math.floor(u), 0, len(P) - 2))
        t = u - i
        c = P[i] + (P[i + 1] - P[i]) * t
        d = seg_dir[i]
        # smooth the axis across a joint
        if t < 0.25 and i > 0:
            w = 0.5 * (1 - t / 0.25)
            d = d * (1 - w) + seg_dir[i - 1] * w
        elif t > 0.75 and i < len(seg_dir) - 1:
            w = 0.5 * (t - 0.75) / 0.25
            d = d * (1 - w) + seg_dir[i + 1] * w
        s, f = frame(d, front)
        pts, _ = ring_xz(n_seg, rs, rf, rb, ex, 0.0, phase)
        G.append(c + pts[:, :1] * s + pts[:, 1:] * f)
        Cs.append(c)
    return np.array(G), np.array(Cs)


def offset_grid(G, centers, d):
    """Push every ring point away from its ring centre by d (positive = out)."""
    G = np.asarray(G, float); Cc = np.asarray(centers, float)[:, None, :]
    v = G - Cc
    ln = np.linalg.norm(v, axis=2, keepdims=True) + 1e-12
    return G + v / ln * d
