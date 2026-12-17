"""Organic modelling: signed-distance sculpting -> isosurface -> decimated flat-shaded mesh.

A Sculpt is a list of primitives (ellipsoids, tapered capsules, rounded boxes) that melt into each
other with a smooth union (or carve with a smooth subtraction). The field is sampled on a voxel grid
(each primitive only inside its own bounding box, so cost follows the volume of the parts, not of the
whole model), turned into a surface with marching cubes and reduced with quadric decimation to a
target triangle count. The result is one closed, faceted surface, like a hand-made low-poly sculpt.

Colour: every face takes the colour of the primitive whose surface it lies on (the one with the
smallest distance at the face centre), so clothes modelled as slightly inflated shells over the body
colour themselves. `paint` regions recolour faces without touching the shape (lips, stripes, eyes).

Skinning: every primitive belongs to a bone. Vertices blend the two closest bones (by distance to
their primitives), so elbows and knees bend smoothly instead of tearing.
"""
from __future__ import annotations
import hashlib
import json
import math
import pathlib
import numpy as np

from .geo import Mesh

VERSION = 5          # bump when the meshing changes (invalidates the cache)
REGION = -1          # colour placeholder: decided by the region function of build()
CACHE = pathlib.Path(__file__).resolve().parent.parent / ".cache" / "sculpt"


def _rot(euler):
    """Euler degrees (x, y, z), applied x then y then z -> 3x3 matrix."""
    x, y, z = (math.radians(a) for a in euler)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _len(v):
    return np.sqrt((v * v).sum(-1))


# ------------------------------------------------------------------ primitive SDFs (points: (n, 3))
def sd_ellipsoid(p, r):
    k0 = _len(p / r)
    k1 = _len(p / (r * r))
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)


def sd_round_cone(p, a, b, r1, r2):
    """Capsule from a (radius r1) to b (radius r2), Inigo Quilez's exact round cone."""
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pa = p - a
    y = pa @ ba
    z = y - l2
    xv = pa * l2 - np.outer(y, ba)
    x2 = (xv * xv).sum(-1)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    out = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - r1
    m1 = np.sign(z) * a2 * z2 > k
    m2 = np.sign(y) * a2 * y2 < k
    out = np.where(m1, np.sqrt(x2 + z2) * il2 - r2, out)
    out = np.where(m2 & ~m1, np.sqrt(x2 + y2) * il2 - r1, out)
    return out


def sd_capped_cone(p, a, b, ra, rb):
    """Exact capped cone / cylinder between a (radius ra) and b (radius rb), flat ends (Inigo Quilez)."""
    rba = rb - ra
    ba = b - a
    baba = float(ba @ ba)
    pa = p - a
    papa = (pa * pa).sum(-1)
    paba = (pa @ ba) / baba
    x = np.sqrt(np.maximum(papa - paba * paba * baba, 0.0))
    cax = np.maximum(0.0, x - np.where(paba < 0.5, ra, rb))
    cay = np.abs(paba - 0.5) - 0.5
    k = rba * rba + baba
    f = np.clip((rba * (x - ra) + paba * baba) / k, 0.0, 1.0)
    cbx = x - ra - f * rba
    cby = paba - f
    sgn = np.where((cbx < 0.0) & (cay < 0.0), -1.0, 1.0)
    return sgn * np.sqrt(np.minimum(cax * cax + cay * cay * baba, cbx * cbx + cby * cby * baba))


def sd_round_box(p, half, r):
    q = np.abs(p) - (half - r)
    return _len(np.maximum(q, 0.0)) + np.minimum(q.max(-1), 0.0) - r


def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smax(a, b, k):
    return -smin(-a, -b, k)


# ------------------------------------------------------------------ sculpt
class Sculpt:
    def __init__(self, voxel=0.006, name="sculpt"):
        self.voxel = voxel
        self.prims = []
        self.paints = []
        self.name = name
        self.groups = None          # bone -> group: smooth blends only inside a group (arm never melts into hip)
        self.cross_k = 0.0         # blend between groups

    # every primitive: kind, params, local frame, bbox, colour, bone, blend, op
    def _add(self, kind, params, lo, hi, color, bone, blend, op, R=None, c=None):
        self.prims.append({"kind": kind, "params": params, "lo": np.array(lo, float), "hi": np.array(hi, float),
                           "color": int(color), "bone": bone, "k": float(blend), "op": op,
                           "R": None if R is None else np.array(R, float), "c": None if c is None else np.array(c, float)})
        return self

    def ellipsoid(self, c, r, color, bone, blend=0.02, rot=None, op="add"):
        c, r = np.array(c, float), np.array(r, float) if np.ndim(r) else np.array([r, r, r], float)
        R = _rot(rot) if rot is not None else None
        ext = r.max() if R is not None else r
        return self._add("ell", {"r": r}, c - ext, c + ext, color, bone, blend, op, R, c)

    def capsule(self, a, b, r1, r2=None, color=0, bone=None, blend=0.02, op="add"):
        a, b = np.array(a, float), np.array(b, float)
        r2 = r1 if r2 is None else r2
        if r1 < r2:                                   # the round cone wants r1 >= r2 for stability
            a, b, r1, r2 = b, a, r2, r1
        m = max(r1, r2)
        return self._add("cone", {"a": a, "b": b, "r1": float(r1), "r2": float(r2)},
                         np.minimum(a, b) - m, np.maximum(a, b) + m, color, bone, blend, op)

    def disc(self, a, b, r1, r2=None, round_=0.004, color=0, bone=None, blend=0.01, op="add"):
        """Flat-ended cylinder or cone frustum from a to b (hat brims, bands, skirts, lamp shades)."""
        a, b = np.array(a, float), np.array(b, float)
        r2 = r1 if r2 is None else r2
        u = (b - a) / max(_len(b - a), 1e-9)
        rr = min(round_, _len(b - a) * 0.45, min(r1, r2) * 0.9)
        m = max(r1, r2)
        return self._add("cyl", {"a": a + u * rr, "b": b - u * rr, "r1": float(r1 - rr), "r2": float(r2 - rr), "rr": float(rr)},
                         np.minimum(a, b) - m, np.maximum(a, b) + m, color, bone, blend, op)

    def box(self, c, half, round_=0.01, color=0, bone=None, blend=0.01, rot=None, op="add"):
        c, half = np.array(c, float), np.array(half, float)
        R = _rot(rot) if rot is not None else None
        ext = np.full(3, _len(half)) if R is not None else half
        return self._add("box", {"h": half, "rr": float(round_)}, c - ext, c + ext, color, bone, blend, op, R, c)

    def chain(self, pts, radii, color, bone, blend=0.02):
        """Capsules through a list of points (spine of a tail, a neck, a scarf)."""
        bones = bone if isinstance(bone, (list, tuple)) else [bone] * (len(pts) - 1)
        for i in range(len(pts) - 1):
            self.capsule(pts[i], pts[i + 1], radii[i], radii[i + 1], color, bones[i], blend)
        return self

    def paint(self, fn, color, priority=0):
        """fn(points (n,3), normals (n,3)) -> bool mask; recolours faces, later paints win."""
        self.paints.append((fn, int(color), priority))
        return self

    # --------------------------------------------------------------
    def _eval(self, prim, p):
        if prim["R"] is not None:
            p = (p - prim["c"]) @ prim["R"]           # into the local frame
        elif prim["c"] is not None:
            p = p - prim["c"]
        k = prim["kind"]
        if k == "ell":
            return sd_ellipsoid(p, prim["params"]["r"])
        if k == "cone":
            q = prim["params"]
            return sd_round_cone(p, q["a"], q["b"], q["r1"], q["r2"])
        if k == "cyl":
            q = prim["params"]
            return sd_capped_cone(p, q["a"], q["b"], q["r1"], q["r2"]) - q["rr"]
        if k == "box":
            return sd_round_box(p, prim["params"]["h"], prim["params"]["rr"])
        raise ValueError(k)

    def field_at(self, p):
        """Full field at arbitrary points (primitives only evaluated near their bounding boxes)."""
        G = {}
        for pr in self.prims:
            m = pr["k"] + 0.02
            sel = np.all((p >= pr["lo"] - m) & (p <= pr["hi"] + m), 1)
            idx = np.where(sel)[0]
            if not len(idx):
                continue
            di = self._eval(pr, p[idx])
            if pr["op"] == "add":
                gid = self._group(pr)
                if gid not in G:
                    G[gid] = np.full(len(p), 1.0)
                G[gid][idx] = smin(G[gid][idx], di, pr["k"])
            else:
                for d in G.values():
                    d[idx] = smax(d[idx], -di, pr["k"])
        d = np.full(len(p), 1.0)
        for gid in sorted(G):
            d = smin(d, G[gid], self.cross_k)
        return d

    def _group(self, pr):
        if pr.get("g") is not None:
            return pr["g"]
        if self.groups is None:
            return ""
        return self.groups.get(pr["bone"], "")

    def in_group(self, g, n=1):
        """Put the last n primitives into group g (e.g. a leg's muscle that must melt into the body)."""
        for pr in self.prims[-n:]:
            pr["g"] = g
        return self

    def _key(self, target):
        def enc(v):
            if isinstance(v, np.ndarray):
                return np.round(v, 5).tolist()
            if isinstance(v, dict):
                return {k: enc(x) for k, x in sorted(v.items())}
            return v
        geo = [{k: enc(v) for k, v in pr.items() if k not in ("color", "bone")} for pr in self.prims]     # shape only
        grp = [self._group(pr) for pr in self.prims]
        blob = json.dumps([VERSION, self.voxel, target, geo, grp, self.cross_k], sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()

    def surface(self):
        """Fine marching-cubes surface (cached on disk by the primitive list)."""
        key = self._key(0)
        f = CACHE / f"{key}.npz"
        if f.exists():
            z = np.load(f)
            return z["v"], z["f"]
        from skimage.measure import marching_cubes
        lo = np.min([pr["lo"] for pr in self.prims if pr["op"] == "add"], 0)
        hi = np.max([pr["hi"] for pr in self.prims if pr["op"] == "add"], 0)
        vx = self.voxel
        pad = 4 * vx + max(pr["k"] for pr in self.prims)
        lo, hi = lo - pad, hi + pad
        n = np.ceil((hi - lo) / vx).astype(int) + 1
        G = {}
        for pr in self.prims:
            i0 = np.clip(np.floor((pr["lo"] - pr["k"] - 3 * vx - lo) / vx).astype(int), 0, n - 1)
            i1 = np.clip(np.ceil((pr["hi"] + pr["k"] + 3 * vx - lo) / vx).astype(int) + 1, 1, n)
            xs = [lo[a] + vx * np.arange(i0[a], i1[a]) for a in range(3)]
            g = np.stack(np.meshgrid(*xs, indexing="ij"), -1).reshape(-1, 3)
            di = self._eval(pr, g).astype(np.float32).reshape(*(i1 - i0))
            sl = (slice(i0[0], i1[0]), slice(i0[1], i1[1]), slice(i0[2], i1[2]))
            if pr["op"] == "add":
                gid = self._group(pr)
                if gid not in G:
                    G[gid] = np.full(tuple(n), 1.0, np.float32)
                G[gid][sl] = smin(G[gid][sl], di, pr["k"])
            else:
                for D in G.values():
                    D[sl] = smax(D[sl], -di, pr["k"])
        D = None
        for gid in sorted(G):
            D = G[gid] if D is None else smin(D, G[gid], self.cross_k)
        v, fc, _, _ = marching_cubes(D, 0.0, spacing=(vx, vx, vx))
        v = (v + lo).astype(np.float64)
        fc = fc.astype(np.int64)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, v=v, f=fc)
        return v, fc

    def _colorize(self, v, f, region):
        tri = v[f]
        cen = tri.mean(1)
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(_len(nrm)[:, None], 1e-12)
        adds = [pr for pr in self.prims if pr["op"] == "add"]
        best = np.full(len(f), np.inf); col = np.zeros(len(f), int); fbone = np.empty(len(f), object)
        for pr in adds:
            sel = np.all((cen >= pr["lo"] - pr["k"] - 0.01) & (cen <= pr["hi"] + pr["k"] + 0.01), 1)
            idx = np.where(sel)[0]
            if not len(idx):
                continue
            d = self._eval(pr, cen[idx])
            better = d < best[idx]
            ii = idx[better]
            best[ii] = d[better]; col[ii] = pr["color"]; fbone[ii] = pr["bone"]
        if region is not None and (col == REGION).any():                # colour by body region (clothes)
            m = col == REGION
            col[m] = region(cen[m], nrm[m], fbone[m])
        for fn, c, _ in sorted(self.paints, key=lambda t: t[2]):
            col = np.where(fn(cen, nrm), c, col)
        return col

    def build(self, target=4500, bones=None, blend_width=0.03, parents=None, region=None, cull=None):
        """Decimate the fine surface to `target` triangles, colour every face by the primitive it lies
        on (then paints), optionally drop faces hidden inside other sculpts (cull: list of Sculpt).
        -> Mesh, per-corner (joints (nf, 3, 4), weights (nf, 3, 4)) if bones given."""
        import fast_simplification
        v, f = self.surface()
        if len(f) > target:
            v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int64), 1 - target / len(f), agg=5)
            v, f = np.asarray(v, float), np.asarray(f, np.int64)
        if cull:
            cen = v[f].mean(1)
            hidden = np.zeros(len(f), bool)
            for other in cull:
                hidden |= other.field_at(cen) < -0.004
            f = f[~hidden]
        col = self._colorize(v, f, region)
        adds = [pr for pr in self.prims if pr["op"] == "add"]
        mesh = Mesh(v, f, col)
        if bones is None:
            return mesh, None
        # skinning: per vertex, distance to each bone's primitives -> two closest bones
        idx = {b: i for i, b in enumerate(bones)}
        bd = np.full((len(v), len(bones)), np.inf)
        for pr in adds:
            bi = idx[pr["bone"]]
            bd[:, bi] = np.minimum(bd[:, bi], self._eval(pr, v))
        if len(bones) == 1:
            J = np.zeros((len(v), 4), np.uint8); W = np.zeros((len(v), 4), np.float32); W[:, 0] = 1.0
            return mesh, (J[f], W[f])
        order = np.argsort(bd, 1)[:, :2]
        d0 = np.take_along_axis(bd, order[:, :1], 1)[:, 0]
        d1 = np.take_along_axis(bd, order[:, 1:2], 1)[:, 0]
        w1 = np.clip(0.5 - (d1 - d0) / (2 * blend_width), 0.0, 0.5)      # 0.5 at the seam, 0 a width away
        if parents is not None:                                         # only blend across real joints
            par = np.array([idx.get(parents.get(b), -1) for b in bones])
            a, b_ = order[:, 0], order[:, 1]
            ok = (par[a] == b_) | (par[b_] == a)
            w1 = np.where(ok, w1, 0.0)
        w0 = 1.0 - w1
        J = np.zeros((len(v), 4), np.uint8); W = np.zeros((len(v), 4), np.float32)
        J[:, 0] = order[:, 0]; J[:, 1] = np.where(w1 > 0, order[:, 1], 0); W[:, 0] = w0; W[:, 1] = w1
        return mesh, (J[f], W[f])
