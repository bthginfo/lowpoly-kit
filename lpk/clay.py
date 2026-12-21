"""Digital clay: figures modelled as signed distance fields, delivered as low-poly meshes.

Why: thinning a mesh leaves random triangles. If shading and colour come from those triangles the
result looks dented and the colour borders fray. Here the *field* stays the source of truth:

  shape    pieces are built from primitives with smooth unions, cuts and shells (a vest really is a
           shell with an opening), meshed with surface nets and thinned to a triangle budget;
  normals  come from the field's gradient, not from the triangles: smooth where the clay is smooth,
           crisp where two forms meet;
  colour   is painted per texel from the 3D position, so a sock or a hem has a clean edge no matter
           how the triangles run; ambient occlusion and edge light are read from the field too;
  skin     every primitive belongs to a bone, weights follow the distance to each bone's primitives.
"""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh
from .palette import C


def V3(*a):
    return np.array(a if len(a) == 3 else a[0], float)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def sstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ------------------------------------------------------------------ operators
def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


def rot(ax=0, ay=0, az=0):
    """Rotation matrix, degrees, applied X, then Y, then Z."""
    a, b, c = (math.radians(t) for t in (ax, ay, az))
    X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Z @ Y @ X


FAR = 0.13        # beyond this a cheap lower bound of the distance is good enough


def near(f, pts, r):
    """Skip the exact evaluation for points far away from a ball around the primitive."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    c = (pts.min(0) + pts.max(0)) / 2; R = np.linalg.norm(pts - c, axis=1).max() + r

    def g(P):
        d = np.linalg.norm(P - c, axis=1) - R
        m = d < FAR
        if m.any():
            d[m] = f(P[m])
        return d
    g.ball = (c, R)
    return g


# ------------------------------------------------------------------ primitives: f(P) -> distance
def ell(c, r, R=None):
    c, r = V3(c), V3(r)

    def f(P):
        q = P - c
        if R is not None:
            q = q @ R
        k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / (r * r), axis=1)
        return np.where(k1 > 1e-9, k0 * (k0 - 1) / (k1 + 1e-12), -r.min())
    f.ball = (c, float(r.max()))
    return f


def cone(a, b, ra, rb, flat=None):
    """Round cone from a to b. flat=(direction, factor) squashes the section along a direction."""
    a, b = V3(a), V3(b)
    ba = b - a; L2 = ba @ ba; rr = ra - rb; a2 = max(L2 - rr * rr, 1e-9)      # exact, so the ends run in without a ring

    def f(P):
        q = P - a
        if flat is not None:
            d = unit(flat[0]); q = q + np.outer(q @ d, d) * (1 / flat[1] - 1)
        y = q @ ba; z = y - L2; x2 = ((q * L2 - y[:, None] * ba) ** 2).sum(1)
        k = np.sign(rr) * rr * rr * x2
        d = (np.sqrt(x2 * a2 / L2) + y * rr) / L2 - ra
        d = np.where(np.sign(y) * a2 * y * y * L2 < k, np.sqrt(x2 + y * y * L2) / L2 - ra, d)
        d = np.where(np.sign(z) * a2 * z * z * L2 > k, np.sqrt(x2 + z * z * L2) / L2 - rb, d)
        return d * (1 if flat is None else min(1, flat[1]))
    return f


class Curve:
    """Catmull-Rom curve with exact closest points, so surfaces swept along it have no rings."""

    def __init__(self, pts):
        p = np.asarray(pts, float)
        if len(p) == 2:
            p = np.array([p[0], (p[0] + p[1]) / 2, p[1]])
        q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]]); a, b, c, d = q[:-3], q[1:-2], q[2:-1], q[3:]
        self.k = np.stack([b, 0.5 * (c - a), 0.5 * (2 * a - 5 * b + 4 * c - d), 0.5 * (3 * b - a - 3 * c + d)], 1)
        self.m = len(self.k)

    def __call__(self, t, der=False):
        x = np.clip(t, 0, 1) * self.m; i = np.minimum(x.astype(int), self.m - 1); x = (x - i)[:, None]; k = self.k[i]
        p = k[:, 0] + x * (k[:, 1] + x * (k[:, 2] + x * k[:, 3]))
        return (p, (k[:, 1] + x * (2 * k[:, 2] + 3 * x * k[:, 3])) * self.m) if der else p

    def closest(self, P, n=20):
        t = np.linspace(0, 1, n); c = self(t)
        d = (P * P).sum(1)[:, None] - 2 * P @ c.T + (c * c).sum(1)
        t = t[d.argmin(1)]
        for _ in range(4):
            p, v = self(t, True)
            t = np.clip(t + ((P - p) * v).sum(1) / ((v * v).sum(1) + 1e-12), 0, 1)
        return t


def tube(pts, radii):
    """A round tube along a smooth curve through pts."""
    c, r = Curve(pts), Curve(np.asarray(radii, float)[:, None])

    def f(P):
        t = c.closest(P)
        return np.linalg.norm(P - c(t), axis=1) - r(t)[:, 0]
    return near(f, spline(pts, 12), max(radii))


def box(c, h, r=0.01, R=None):
    c, h = V3(c), V3(h) - r

    def f(P):
        q = P - c
        if R is not None:
            q = q @ R
        q = np.abs(q) - h
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r
    return f


def ring(c, R0, r, axis=(0, 1, 0), squash=(1, 1), rh=None):
    """Torus; squash scales the ring in its two directions, rh = section half height along axis."""
    c = V3(c); n = unit(V3(axis)); u = unit(np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0))); v = np.cross(n, u)
    rh = rh or r

    def f(P):
        q = P - c
        x, y, h = q @ u / squash[0], q @ v / squash[1], q @ n
        d = np.stack([(np.hypot(x, y) - R0) / r, h / rh], 1)
        return (np.linalg.norm(d, axis=1) - 1) * min(r, rh)
    return f


def spline(pts, n):
    """Catmull-Rom through pts, n samples."""
    p = np.asarray(pts, float)
    if len(p) == 2:
        return p[0] + np.linspace(0, 1, n)[:, None] * (p[1] - p[0])
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for t in np.linspace(0, len(p) - 1 - 1e-9, n):
        i = int(t); x = t - i
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
        out.append(0.5 * (2 * b + (c - a) * x + (2 * a - 5 * b + 4 * c - d) * x * x + (3 * b - a - 3 * c + d) * x ** 3))
    return np.array(out)


def lock(pts, w, h, up, tip=0.12, belly=0.35, ridge=1.45):
    """A lock of hair: a blade along a curve, widest at `belly`, pointed at the end, with a soft
    ridge on the outside. up: outward direction (one, or one per control point)."""
    c = Curve(pts)
    up = np.asarray(up, float)
    U_ = Curve(up if up.ndim == 2 else np.tile(up, (len(pts), 1)))

    def frame(P):
        t = c.closest(P); p, v = c(t, True); T = unit(v)
        U = U_(t); U = unit(U - (U * T).sum(1, keepdims=True) * T); S = np.cross(T, U)
        prof = np.where(t < belly, 0.62 + 0.38 * np.sin(np.minimum(t / belly, 1) * math.pi / 2),
                        np.maximum(np.cos(np.clip((t - belly) / (1 - belly), 0, 1) * math.pi / 2), 0) ** 0.8)
        prof = np.maximum(prof, tip * 0.5)
        W, H = w * prof, h * (0.35 + 0.65 * prof)
        r = P - p
        return t, W, np.minimum(H, W * 1.1), (r * S).sum(1), (r * U).sum(1), (r * T).sum(1)

    def f(P):
        t, W, H, a, b, l = frame(P)
        e = np.where(b > 0, ridge, 2.0)
        k = ((np.abs(a) / W) ** e + (np.abs(b) / H) ** e + (np.abs(l) / H) ** e) ** (1 / e)
        return (k - 1) * H
    g = near(f, spline(pts, 12), max(w, h))

    def uv(P):
        """Where on the lock: u across (-1..1), t from root to tip."""
        t, W, _, a, _, _ = frame(P)
        return a / W, t
    g.uv = uv

    def blade(cuts=None):
        """The same lock as a carved shard: four long planes that run into one point."""
        q = spline(pts, 41); L_ = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        cuts = cuts or ((0.0, 0.16, 0.4, 0.7) if L_ > 0.33 else (0.0, 0.3, 0.66) if L_ > 0.07 else (0.0, 0.5))
        uu = U_(np.linspace(0, 1, 41)); T = unit(np.gradient(q, axis=0))
        k = math.sin(pts[-1][0] * 91.7 + pts[-1][1] * 57.3) * 0.28          # every ridge sits a little off centre
        V, F, L = [], [], []
        for t in cuts:
            i = int(round(t * 40)); U = unit(uu[i] - (uu[i] @ T[i]) * T[i]); S = np.cross(T[i], U)
            wd = w * (0.72 + 0.28 * min(t / belly, 1) if t < belly else math.cos((t - belly) / (1 - belly) * math.pi / 2) ** 0.75)
            hh = min(h * 1.05, wd)
            V += [q[i] - S * wd, q[i] + U * hh + S * wd * k, q[i] + S * wd, q[i] - U * hh * 0.45]
        V.append(q[-1]); n = len(cuts)
        for a in range(n):
            for c_ in range(4):
                p0, p1 = a * 4 + c_, a * 4 + (c_ + 1) % 4; r = len(L) and L[-1] + 1
                if a < n - 1:
                    F += [(p0, p1, p1 + 4), (p0, p1 + 4, p0 + 4)]; L += [r, r]
                else:
                    F.append((p0, p1, 4 * n)); L.append(r)
        F += [(0, 2, 1), (0, 3, 2)]; L += [L[-1] + 1] * 2
        V, F = np.array(V, float), np.array(F, int); t = V[F]
        if np.einsum("ij,ij->i", t[:, 0] - V.mean(0), np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum() < 0:
            F = F[:, ::-1]
        return V, F, np.array(L)
    g.blade = blade
    return g


def poly(mesh):
    """A convex hard-edged solid (geo.Mesh): keeps its own few planes instead of being meshed from clay."""
    V, F = np.asarray(mesh.v, float), np.asarray(mesh.f, int)
    t = V[F]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); a = np.linalg.norm(n, axis=1)
    F, n, t = F[a > 1e-10], n[a > 1e-10] / a[a > 1e-10, None], t[a > 1e-10]
    if ((t.mean(1) - V.mean(0)) * n).sum() < 0:
        F, n = F[:, ::-1], -n
    d = (n * t[:, 0]).sum(1)
    key = np.round(np.concatenate([n, d[:, None] * 4], 1), 2) + 0.0
    _, first, L = np.unique(key, axis=0, return_index=True, return_inverse=True); L = L.reshape(-1)
    pn, pd = n[first], d[first]
    g = near(lambda P: (P @ pn.T - pd).max(1), V, 0.0)
    g.blade = lambda: (V.copy(), F.copy(), L.copy())
    return g


# ------------------------------------------------------------------ a piece of clay
class Piece:
    """One mesh of one material. add/cut in order; every added primitive belongs to a bone."""

    def __init__(self, name, color, tris=600, res=0.007, rough=0.85, metal=0.0, paint=None, ao=True, slot=C.CREAM, planar=0.0, bump=None, strands=0, uv=1.0, edge=1.0, facets=0, sym=False, soft=0.2, density=2.6, compact=0.35, round_=0.005, snap=0.05):
        self.name, self.tris, self.res, self.rough, self.metal = name, tris, res, rough, metal
        self.key = color                     # hex, rgb or the name of an option of the figure (skin, hair, ...)
        self.color = np.ones(3) if isinstance(color, str) and color[0] != "#" else rgb(color) if isinstance(color, str) else np.asarray(color, float)
        self.tint, self.rcol = [], None
        self.facets, self.sym, self.soft, self.density, self.compact, self.round, self.reg = facets, sym, soft, density, compact, round_, None
        self.shards, self.snap = True, snap
        self.bump, self.strands, self.uv, self.edge, self.bb = bump, strands, uv, edge, None
        self.paint, self.slot, self.ops, self.bones, self.ao, self.planar = paint, slot, [], {}, ao, planar

    def add(self, f, bone=None, k=0.0, col=None, rough=None, metal=None):
        self.ops.append(("add", f, k))
        if col is not None:
            self.tint.append((f, col, self.rough if rough is None else rough, self.metal if metal is None else metal))
        if bone:
            for b in ([bone] if isinstance(bone, str) else bone):
                self.bones.setdefault(b, []).append(f)
        return self

    def cut(self, f, k=0.0):
        self.ops.append(("cut", f, k)); return self

    def keep(self, f, k=0.0):
        self.ops.append(("keep", f, k)); return self

    def bind(self, bone, f):
        """Weight region only (no geometry): for shells made from another piece's field."""
        self.bones.setdefault(bone, []).append(f); return self

    def f(self, P):
        if len(self.ops) < 9 or len(P) < 2500:
            return self.f_all(P)
        # many primitives, many points: sort the points into cells and only ask the primitives nearby
        h = 0.11; c = np.floor(P / h).astype(np.int64); key = (c[:, 0] + 512) << 40 | (c[:, 1] + 512) << 20 | (c[:, 2] + 512)
        o = np.argsort(key, kind="stable"); ks = key[o]; st = np.nonzero(np.r_[True, ks[1:] != ks[:-1]])[0]; en = np.r_[st[1:], len(o)]
        mid = (c[o[st]] + 0.5) * h; out = np.full(len(P), FAR)
        reach = np.stack([np.linalg.norm(mid - g.ball[0], axis=1) - g.ball[1] - k if hasattr(g, "ball") and op == "add" else np.full(len(mid), -1.0) for op, g, k in self.ops], 1) < FAR + h * 0.87
        adds = np.array([op == "add" for op, _, _ in self.ops])
        for i in range(len(st)):
            use = np.nonzero(reach[i])[0]
            if (reach[i] & adds).any():
                m = o[st[i]:en[i]]; out[m] = self.f_all(P[m], [self.ops[j] for j in use])
        return out

    def f_all(self, P, ops=None):
        d = None
        for op, g, k in ops or self.ops:
            e = g(P)
            if d is None:
                if op != "add":
                    continue
                d = e
            elif op == "add":
                d = smin(d, e, k)
            elif op == "cut":
                d = smax(d, -e, k)
            else:
                d = smax(d, e, k)
        return d

    def grad(self, P, e=0.0015):
        g = np.stack([self.f(P + np.eye(3)[i] * e) - self.f(P - np.eye(3)[i] * e) for i in range(3)], 1) / (2 * e)
        return g

    def hair(self, P):
        """(u, t, lock number) of the lock every point lies on; lock number -1 = no lock."""
        L = [g for op, g, _ in self.ops if op == "add" and hasattr(g, "uv")]
        best = np.full(len(P), 0.05); idx = np.full(len(P), -1); u = np.zeros(len(P)); t = np.zeros(len(P))
        for i, g in enumerate(L):
            d = g(P); m = d < best; best[m] = d[m]; idx[m] = i
        for i, g in enumerate(L):
            m = idx == i
            if m.any():
                u[m], t[m] = g.uv(P[m])
        return u, t, idx

    # -- meshing
    def mesh(self, lo, hi):
        """Vertices, faces, corner normals. Chiselled pieces: locks become carved shards, the rest planes."""
        if not self.facets:
            return self.mesh_field(lo, hi)
        from . import chisel as ch
        blades = [g for op, g, _ in self.ops if op == "add" and hasattr(g, "blade")] if self.shards else []
        out = []
        if len(blades) < sum(op == "add" for op, _, _ in self.ops):
            ops = self.ops
            self.ops = [o for o in ops if o[1] not in blades]
            out.append(self.mesh_field(lo, hi)); self.ops = ops
        n = 0
        Vs, Fs, Ls, pn, pc = [], [], [], [], []
        tints = {id(f): i for i, (f, *_) in enumerate(self.tint)}; which = []
        for V, F, L, a, b in out:
            Vs.append(V); Fs.append(F); Ls.append(L); pn += list(a); pc += list(b); n += len(V); which += [-1] * len(a)
        for g in blades:
            V, F, L = g.blade(); c, nn, ar = ch._faces(V, F)
            Vs.append(V); Fs.append(F + n); Ls.append(L + len(pn)); n += len(V)
            which += [tints.get(id(g), -1)] * int(L.max() + 1)
            for r in range(L.max() + 1):
                m = L == r; pn.append(unit((nn[m] * ar[m, None]).sum(0))); pc.append((c[m] * ar[m, None]).sum(0) / ar[m].sum())
        V, F, L = np.round(np.concatenate(Vs), 6), np.concatenate(Fs), np.concatenate(Ls)
        ok = ch._faces(V, F)[2] > 1e-8; F, L = F[ok], L[ok]; pn, pc = np.array(pn), np.array(pc)
        self.bb = (V.min(0), V.max(0)); self.reg = (L, pn, pc, ch.borders(V, F, L)); self.rcol = np.array(which) if self.tint else None
        return V, F, np.repeat(pn[L][:, None], 3, 1)

    def mesh_field(self, lo, hi):
        lo, hi = V3(lo), V3(hi)
        # coarse pass: find where the surface is
        h = 0.03
        ax = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        near = G[self.f(G) < h * 1.2]
        if not len(near):
            raise ValueError(f"empty piece {self.name}")
        lo, hi = near.min(0) - h * 1.5, near.max(0) + h * 1.5
        V, Q = surface_nets(self.f, lo, hi, self.res)
        for _ in range(3):
            d = self.f(V); g = self.grad(V)
            V = V - (np.clip(d / ((g * g).sum(1) + 1e-6), -self.res, self.res))[:, None] * g
        if self.facets:
            from . import chisel as ch
            V, F = thin(V, Q, max(1500, min(7000, self.facets * 45)))
            V, F, lab, pn, pc = ch.chisel(V, F, self.facets, thin, self.sym, self.density, self.compact, self.snap)
            return V, F, lab, pn, pc
        V, F = thin(V, Q, self.tris, self.planar)
        d = self.f(V); g = self.grad(V)
        V = V - (np.clip(d / ((g * g).sum(1) + 1e-6), -self.res, self.res))[:, None] * g
        V = np.round(V, 6); self.bb = (V.min(0), V.max(0))
        t = V[F]; a = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        F = F[a > 1e-8]
        return V, F, self.normals(V, F)

    def normals(self, V, F, crease=40.0):
        """Per-corner normals from the field, sampled a little inside each face so that a crease
        gives two directions; corners of one vertex that agree are averaged."""
        t = V[F]; cen = t.mean(1, keepdims=True)
        P = (t + (cen - t) * 0.22).reshape(-1, 3)
        N = unit(self.grad(P, 0.002))
        fn = np.repeat(unit(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])), 3, axis=0)
        bad = (N * fn).sum(1) < 0.2
        N[bad] = fn[bad]
        out = N.copy(); cid = F.reshape(-1); order = np.argsort(cid, kind="stable"); s = cid[order]
        cc = math.cos(math.radians(crease))
        for grp in np.split(order, np.nonzero(np.diff(s))[0] + 1):
            M = N[grp]; ok = (M @ M.T) > cc
            out[grp] = ok.astype(float) @ M
        return unit(out).reshape(-1, 3, 3)

    def weights(self, V, names, tau=0.016):
        D = np.stack([np.min([g(V) for g in fs], axis=0) for fs in self.bones.values()], 1)
        idx = np.array([names.index(b) for b in self.bones])
        W = np.exp(-(D - D.min(1, keepdims=True)) / tau)
        if W.shape[1] < 4:
            W = np.pad(W, ((0, 0), (0, 4 - W.shape[1]))); idx = np.pad(idx, (0, 4 - len(idx)))
        o = np.argsort(-W, axis=1, kind="stable")[:, :4]
        J = idx[o]; W = np.take_along_axis(W, o, 1); W[W < 0.04] = 0
        W /= W.sum(1, keepdims=True)
        return J.astype(np.uint8), W


def surface_nets(f, lo, hi, h):
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + np.arange(n[i]) * h for i in range(3)]
    D = np.empty(n)
    B = 10                               # blocks far from the surface only get a sign
    st = [np.arange(0, n[i], B) for i in range(3)]
    I = np.stack(np.meshgrid(*st, indexing="ij"), -1).reshape(-1, 3)
    mid = f(lo + (I + (B - 1) / 2) * h)
    hot = np.abs(mid) < h * B * 1.5
    for i, m in zip(I[~hot], mid[~hot]):
        D[tuple(slice(a, a + B) for a in i)] = m
    o = np.stack(np.meshgrid(*[np.arange(B)] * 3, indexing="ij"), -1).reshape(-1, 3)
    H = I[hot]
    for a in range(0, len(H), 200):
        g = (H[a:a + 200, None] + o).reshape(-1, 3); g = g[(g < n).all(1)]
        D[tuple(g.T)] = f(lo + g * h)
    S = D < 0
    m = n - 1
    acc = np.zeros((*m, 3)); cnt = np.zeros(m)
    corner = lambda A, i, j, k: A[i:i + m[0], j:j + m[1], k:k + m[2]]
    for a in range(3):
        o = np.eye(3, dtype=int)[a]
        for u in (0, 1):
            for v in (0, 1):
                p = [0, 0, 0]; b, c = [x for x in range(3) if x != a]; p[b], p[c] = u, v
                d0 = corner(D, *p); d1 = corner(D, *(np.array(p) + o))
                x = (d0 < 0) != (d1 < 0)
                t = np.where(x, d0 / np.where(x, d0 - d1, 1), 0)
                e = np.stack([np.full(m, p[q], float) for q in range(3)], -1); e[..., a] += t
                acc += np.where(x[..., None], e, 0); cnt += x
    act = cnt > 0
    vid = -np.ones(m, int); vid[act] = np.arange(act.sum())
    I = np.argwhere(act)
    V = lo + (I + acc[act] / cnt[act][:, None]) * h
    quads = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        o = np.eye(3, dtype=int)
        s0 = S[tuple(slice(0, n[q] - (q == a)) for q in range(3))]
        s1 = S[tuple(slice(int(q == a), n[q]) for q in range(3))]
        E = np.argwhere(s0 != s1)
        E = E[(E[:, b] > 0) & (E[:, c] > 0) & (E[:, b] < m[b]) & (E[:, c] < m[c])]
        q = np.stack([vid[tuple((E - x * o[b] - y * o[c]).T)] for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
        flip = ~s0[tuple(E.T)]
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    return V, np.concatenate(quads)


def thin(V, Q, tris, planar=0.0, mirror=False):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new("clay"); me.from_pydata(V.tolist(), [], Q.tolist()); me.update()
    ob = bpy.data.objects.new("clay", me); bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    have = len(Q) * (len(Q[0]) - 2)
    if have > tris:
        d = ob.modifiers.new("d", "DECIMATE"); d.ratio = tris / have; d.use_collapse_triangulate = True; d.use_symmetry = mirror; d.symmetry_axis = "X"
        bpy.ops.object.modifier_apply(modifier="d")
    if planar:
        d = ob.modifiers.new("p", "DECIMATE"); d.decimate_type = "DISSOLVE"; d.angle_limit = math.radians(planar)
        bpy.ops.object.modifier_apply(modifier="p")
    ob.data.calc_loop_triangles()
    v = np.array([x.co[:] for x in ob.data.vertices], float)
    f = np.array([x.vertices[:] for x in ob.data.loop_triangles], int)
    t = v[f]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        f = f[:, ::-1]
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me)
    return v, f


# ------------------------------------------------------------------ a figure made of pieces
class Figure:
    shadow = (0.42, 0.40, 0.52)          # painted shadows keep the colour of the thing, a touch cooler
    ground = (0.86, 0.87, 0.97)

    def __init__(self, spec, lo, hi, o=None):
        self.o = o if o is not None else {}; self.scale = 1.0; self.cache = {}
        self.spec, self.names, self.lo, self.hi, self.pieces = spec, [s[0] for s in spec], lo, hi, []

    def piece(self, *a, **k):
        p = Piece(*a, **k); self.pieces.append(p); return p

    def scene(self, P):
        d = np.full(len(P), 1e9)
        for p in self.pieces:
            if p.ao:
                m = ((P > p.bb[0] - 0.12) & (P < p.bb[1] + 0.12)).all(1)
                if m.any():
                    d[m] = np.minimum(d[m], p.f(P[m]))
        return d

    def carve(self, p, P, fi, T):
        """Chiselled pieces: the normal is the plane's own, rounded over a few millimetres at its edges;
        also returns how close each point is to a convex (+) or concave (-) edge."""
        lab, pn, pc, nb = p.reg
        r = lab[fi]; N = pn[r].copy(); rim = np.zeros(len(P))
        for q in np.unique(r):
            m = np.nonzero(r == q)[0]
            for b, segs in nb.get(int(q), {}).items():
                a, e = segs[:, 0], segs[:, 1] - segs[:, 0]
                w = P[m][:, None] - a; t = np.clip((w * e).sum(-1) / ((e * e).sum(-1) + 1e-12), 0, 1)
                d = np.linalg.norm(w - t[..., None] * e, axis=-1).min(1)
                w = np.exp(-(d / p.round) ** 1.5); ang = math.acos(np.clip(pn[q] @ pn[b], -1, 1))
                N[m] += w[:, None] * pn[b]
                turn = float(sstep(0.2, 0.9, ang)); side = 1 if (pc[b] - pc[q]) @ pn[q] < 0 else -1
                rim[m] = np.where(np.abs(rim[m]) > w * turn, rim[m], w * turn * side)
        N = unit(N)
        return unit(N * (1 - p.soft) + T * p.soft), rim, r

    def paint(self, k, P, N, fi=None):
        """Texel colour of piece k at points P with normals N -> (rgb, roughness, metalness)."""
        from .texbake import vnoise
        p = self.pieces[k]; hx = lambda c: rgb(c if c[0] == "#" else self.o[c]) if isinstance(c, str) else np.asarray(c, float)
        base = hx(p.key); hit = self.cache.get(("shade", k))
        if hit is not None:
            return self.colour(p, base, hx, *hit)
        # leave the flat triangle: look at the clay itself, its gradient is the true normal
        e = 0.0045 if len(P) > 400 else 0.002
        hard = bool(p.facets) and p.soft == 0 and p.shards and all(hasattr(g, "blade") for op, g, _ in p.ops if op == "add")
        f0 = p.f(P) if not hard else np.zeros(len(P))
        tap = [[p.f(P + s * np.eye(3)[i] * e) if not hard else s * e * N[:, i] for s in (-1, 1)] for i in range(3)]
        G = np.stack([b - a for a, b in tap], 1) / (2 * e)
        g2 = (G * G).sum(1) + 1e-6
        P0 = P; lim = 0.03 if p.facets else 0.012
        P = P - np.clip(f0 / g2, -lim, lim)[:, None] * G
        T = unit(G); T = np.where(((T * N).sum(1) > 0.15)[:, None], T, N)
        lap = (sum(a + b for a, b in tap) - 6 * f0) / (e * e) * p.edge
        crease = np.zeros(len(P))
        if p.strands:                        # combed hair: grooves along every lock
            def comb(Q):
                u, t, i = p.hair(Q)
                w = np.cos((u + 0.13 * np.sin(t * 7 + i)) * math.pi * p.strands)
                return np.where(i < 0, 0, (0.5 + 0.5 * w) ** 0.8 * sstep(1.1, 0.75, np.abs(u))), t, i
            h0, tt, li = comb(P)
            gb = np.stack([comb(P + np.eye(3)[i] * 0.0012)[0] - h0 for i in range(3)], 1) / 0.0012
            gb = np.clip(gb * 0.0022, -0.9, 0.9)
            T = unit(T - (gb - (gb * T).sum(1, keepdims=True) * T))
            crease = np.where(li < 0, 0, 1 - h0) * 0.34
        if p.facets:
            Tf = T; T, rim, reg = self.carve(p, P0, fi, T)
        if p.bump:                           # height in metres: folds, stitches, knit
            b0 = p.bump(P)
            gb = np.clip(np.stack([p.bump(P + np.eye(3)[i] * 0.001) - b0 for i in range(3)], 1) / 0.001, -1.2, 1.2)
            T = unit(T - (gb - (gb * T).sum(1, keepdims=True) * T))
        N = T
        reg = None
        if p.facets:                         # painted on the plane, not on the hidden clay
            Pa, Na = np.where((f0 < 0)[:, None], P, P0), Tf; P = P0; reg_ = p.reg[0][fi]; reg = reg_
        else:
            Pa, Na = P, N
        # occlusion: how much closer is the nearest clay than the free distance along the normal
        occ = np.zeros(len(P))
        for h, w in ((0.012, 0.35), (0.03, 0.3), (0.06, 0.22), (0.11, 0.13)):
            Q = Pa + Na * h
            occ += w * np.clip(1 - np.minimum(self.scene(Q), np.maximum(Q[:, 1] + 0.004, 0) if self.floor else 9.0) / h, 0, 1)
        gain = np.ones((len(P), 3)); edge = np.clip((lap - 45) / 170, 0, 1); groove = np.clip((-lap - 15) / 110, 0, 1)
        if p.strands:
            gain = gain * (0.88 + 0.34 * np.where(li < 0, 0.2, tt))[:, None] * (1 + 0.1 * np.sin(li * 2.4))[:, None]
            gain = gain * (1 - crease[:, None] * np.array((0.8, 1.0, 1.1)))
        if p.facets:
            _, pn, pc, _ = p.reg
            edge = np.clip(rim, 0, 1) * 0.6; groove = np.clip(-rim, 0, 1) * 0.5
            # every plane is one brush stroke: its own tone, lighter at the top end
            ext = np.zeros(len(pn)); dy = P[:, 1] - pc[reg, 1]; np.maximum.at(ext, reg, np.abs(dy))
            gain = gain * (1 + ((np.sin(reg * 12.9898 + 4.1) * 43758.5453) % 1.0 - 0.5) * 0.09 + 0.075 * dy / (ext[reg] + 0.01))[:, None]
        sky = N[:, 1] * 0.5 + 0.5
        shade = np.clip(1 - 0.8 * occ, 0.25, 1) * (1 - 0.3 * groove)
        n = vnoise(P, 9.0, 5) * 0.65 + vnoise(P, 28.0, 6) * 0.35
        late = np.array(self.ground) + (np.array((1.05, 1.03, 0.99)) - np.array(self.ground)) * sky[:, None]
        late = late * (1 + 0.09 * (n - 0.5))[:, None]
        hit = tuple(np.asarray(x, np.float32) if x is not None and x.dtype != int else x for x in (P, N, T, gain, shade, late, edge, reg))
        if self.keep:
            self.cache[("shade", k)] = hit
        return self.colour(p, base, hx, *hit)
    keep, floor = False, True

    def colour(self, p, base, hx, P, N, T, gain, shade, late, edge, reg):
        """The cheap half of the painting: local colours, then the stored light."""
        P, N = P.astype(float), N.astype(float)
        col = np.tile(base, (len(P), 1)); rough = np.full(len(P), p.rough); metal = np.full(len(P), p.metal)
        if p.rcol is not None:
            w = p.rcol[reg]
            for i, (_, c, ro, me) in enumerate(p.tint):
                m = w == i
                if m.any():
                    col[m] = hx(c); rough[m] = ro; metal[m] = me
        if p.paint:
            col = p.paint(P, N, col)
        col = col * gain
        # shadows keep their colour: darker, more saturated, a touch cooler
        lum = col.mean(1, keepdims=True)
        deep = np.clip(lum + (col - lum) * 1.25, 0, 1) * np.array(self.shadow)
        col = deep + (col - deep) * shade[:, None]
        col = col * late
        col = col + (1 - col) * (edge * 0.2)[:, None]
        return np.clip(col, 0, 1), rough, metal, T.astype(float)

    def warp(self, V, J, W):
        """Proportions of a toy: bones listed in self.grow swell around their joint, legs get shorter.
        Applied to the finished mesh; painting still happens in the original pose."""
        out = V.copy(); head = {n: V3(h) for n, _, h in self.spec}
        for b, s in self.grow.items():
            w = (W * (J == self.names.index(b))).sum(1)[:, None]
            out += w * (V - head[b]) * (np.asarray(s, float) - 1)
        return self.squat(out)

    def squat(self, V):
        V = np.array(V, float)
        if self.legs:
            a, b, k = self.legs; y = V[..., 1]
            V[..., 1] = np.where(y < a, y, np.where(y < b, a + (y - a) * k, y - (b - a) * (1 - k)))
        return V
    grow, legs = {}, None

    def assemble(self):
        parts, skins, nrms, rest = [], [], [], []
        for p in self.pieces:
            V, F, N = p.mesh(self.lo, self.hi)
            J, W = p.weights(V, self.names)
            rest.append(V); V = self.warp(V, J, W) * self.scale
            parts.append((Mesh(V, F, np.full(len(F), p.slot)), "palette")); skins.append((J[F], W[F])); nrms.append(N)
        joints = [{"name": n, "parent": self.names.index(q) if q else -1, "head": tuple(self.squat(V3(h)) * self.scale)} for n, q, h in self.spec]
        n = len(parts)
        return {"parts": parts, "rig": {"joints": joints, "part_skin": skins, "part_joints": [None] * n, "part_soft": [1] * n,
                                        "part_tex": [512] * n, "part_normals": nrms, "part_rest": rest, "part_region": [p.reg[0] if p.reg else None for p in self.pieces], "part_uv": [p.uv for p in self.pieces], "paint": self.paint, "cache": self.cache if self.keep else None}}
