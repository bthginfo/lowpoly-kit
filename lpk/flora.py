"""Plants and rocks in the carved style: leaf masses cut into a few big planes, leaves, needles and
fronds as thick pointed shards. Palette colours per plane, so seasons and biomes keep working."""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh, merge
from .palette import C
from . import clay, chisel as ch

TONES = (C.LEAF_LIGHT, C.LEAF, C.LEAF_DARK)


def tint(n, tones, rng, jitter=0.12, lo=-0.35, hi=0.42):
    y = n[:, 1] + rng.uniform(-jitter, jitter, len(n))
    return np.where(y > hi, tones[0], np.where(y < lo, tones[2], tones[1]))


def carved(f, lo, hi, facets, tones, rng, res=0.05, density=2.6, compact=0.5, color=None):
    """Field -> few flat planes, one palette tone per plane. color(normals, centres) -> palette slots."""
    V, Q = clay.surface_nets(f, np.asarray(lo, float), np.asarray(hi, float), res)
    V, F = clay.thin(V, Q, min(6000, max(900, facets * 40)))
    V, F, lab, pn, pc = ch.chisel(V, F, facets, clay.thin, False, density, compact, res * 1.6)
    col = tint(pn, tones, rng) if color is None else color(pn, pc)
    V, F, lab = tidy(V, F, lab, 0.28 * math.sqrt(_area(V, F) / max(facets, 1)))
    return Mesh(np.round(V, 5), F, np.asarray(col)[lab])


def _area(V, F):
    t = V[F]
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2)


def tidy(V, F, lab, d):
    """Pull tiny edges together: they only disturb the big planes and the chamfers."""
    V, F, lab = V.copy(), F.copy(), lab.copy()
    for _ in range(400):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        k = int(L.argmin())
        if L[k] >= d:
            break
        a, b = e[k]; V[a] = (V[a] + V[b]) / 2; F[F == b] = a
        ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0]); F, lab = F[ok], lab[ok]
        key = np.sort(F, axis=1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        ok = cnt[inv.reshape(-1)] == 1; F, lab = F[ok], lab[ok]       # flaps that folded onto each other
    return V, F, lab


def lumps(blobs, rng, k=0.12, amp=0.1):
    """Smooth union of squashed balls [(centre, radius, squash)], pushed in and out a little."""
    fs = [clay.ell(c, (r, r * s, r)) for c, r, s in blobs]
    ph = rng.uniform(0, 6.28, 6); sc = 2.4 / max(r for _, r, _ in blobs)

    def f(P):
        d = fs[0](P)
        for g in fs[1:]:
            d = clay.smin(d, g(P), k)
        q = P * sc
        w = np.sin(q[:, 0] + ph[0]) * np.sin(q[:, 1] * 1.2 + ph[1]) * np.sin(q[:, 2] + ph[2])
        return d - amp * w / sc
    return f


def box_of(blobs, pad=0.15):
    c = np.array([b[0] for b in blobs], float); r = np.array([b[1] for b in blobs])[:, None]
    return (c - r).min(0) - pad, (c + r).max(0) + pad


def shard(pts, w, h, up, tones=TONES, rng=None, cuts=None, belly=0.42, mono=False, snow=False):
    """One thick leaf: four long planes into a point."""
    V, F, L = clay.lock(pts, w, h, up, belly=belly).blade(cuts)
    m = Mesh(np.round(V, 5), F, 0)
    n = m.face_normals()
    reg = np.array([n[L == r].mean(0) for r in range(L.max() + 1)])
    col = np.where(reg[:, 1] > 0.3, tones[0], np.where(reg[:, 1] < -0.3, tones[2], tones[1])) if not mono else np.full(len(reg), tones[1])
    if snow:                                # snow lies on the upper planes, the tip stays green
        col = np.where((reg[:, 1] > 0.05) & (np.arange(len(reg)) < 4 * (len(cuts) - 1)), C.SNOW, col)
    m.c = col[L]
    return m


def leafy(blobs, rng, facets=46, tufts=12, size=0.3, tones=TONES, res=None, droop=1.0):
    """A crown: carved leaf mass, covered with broad pointed leaf clumps that lie on it like shingles."""
    lo, hi = box_of(blobs)
    R = max(b[1] for b in blobs)
    out = [carved(lumps(blobs, rng, k=R * 0.3), lo, hi, facets, tones, rng, res or R / 9)]
    cs = np.array([b[0] for b in blobs], float); rs = np.array([(b[1], b[1] * b[2], b[1]) for b in blobs])
    made, tries, pts = 0, 0, []
    mid = cs.mean(0)
    while made < tufts and tries < tufts * 40:
        tries += 1
        i = int(rng.integers(len(blobs))); a = rng.uniform(0, 2 * math.pi); y = rng.uniform(-0.3, 0.85)
        d = np.array((math.cos(a) * math.sqrt(1 - y * y), y, math.sin(a) * math.sqrt(1 - y * y)))
        p = cs[i] + d * rs[i]
        if any((((p - cs[j]) / rs[j]) ** 2).sum() < 0.95 for j in range(len(blobs)) if j != i):
            continue
        if any(np.linalg.norm(p - q) < size * 0.95 for q in pts):
            continue
        pts.append(p); made += 1
        n = clay.unit(d / rs[i]); out_ = clay.unit(np.array((p[0] - mid[0], 0, p[2] - mid[2])) + n * 0.4)
        t = clay.unit((out_ - n * (out_ @ n)) * (0.4 + 0.6 * abs(n[1])) - np.array((0, droop * (1 - abs(n[1]) * 0.6), 0)))
        t = clay.unit(t - n * (t @ n) * 0.8)
        s = size * rng.uniform(0.85, 1.2)
        out.append(shard([p - t * s * 0.5 - n * s * 0.06, p + t * s * 0.25 + n * s * 0.12, p + t * s * 0.95 + n * s * 0.16],
                         s * 0.46, s * 0.24, n, tones, cuts=(0.0, 0.48), belly=0.5))
    return out


def needles(y, r, h, n, rng, tones, droop=0.34, phase=0.0, thick=0.16, inner=0.12, snow=False):
    """One tier of a conifer: a ring of heavy pointed boughs."""
    out = []
    for k in range(n):
        a = phase + 2 * math.pi * (k + rng.uniform(-0.12, 0.12)) / n; R = r * rng.uniform(0.9, 1.1)
        d = np.array((math.cos(a), 0, math.sin(a)))
        p0 = d * r * inner + (0, y + h, 0); p1 = d * R * 0.62 + (0, y + h * 0.42, 0); p2 = d * R + (0, y - R * droop * 0.35, 0)
        out.append(shard([p0, p1, p2], r * math.sin(math.pi / n) * 1.12, r * thick, clay.unit(d * 0.55 + (0, 1, 0)), tones, cuts=(0.0, 0.62), belly=0.55, snow=snow))
    return out


def stone(rng, size, flat=0.75, facets=15, moss=True, tones=(C.STONE_LIGHT, C.STONE, C.STONE_DARK), res=None, spike=0.0):
    """A boulder: lumpy body, big carved planes, moss on what faces the sky."""
    r = size / 2
    blobs = [((0, 0, 0), r, flat)]
    for _ in range(2):
        a = rng.uniform(0, 2 * math.pi)
        blobs.append(((math.cos(a) * r * 0.45, rng.uniform(-0.25, 0.2) * r, math.sin(a) * r * 0.45), r * rng.uniform(0.5, 0.68), flat))
    lo, hi = box_of(blobs, size * 0.15)
    pn_ = clay.unit(rng.normal(size=(5, 3))); cut = [r * rng.uniform(0.5, 0.75) * (flat if abs(n[1]) > 0.7 else 1) for n in pn_]
    base = lumps(blobs, rng, k=r * 0.25, amp=0.12)

    def f(P):
        d = base(P)
        for n, c in zip(pn_, cut):
            d = np.maximum(d, P @ n - c)
        return d

    def color(n, c):
        col = tint(n, tones, rng, 0.16, -0.25, 0.4)
        if moss and size >= 0.5:
            y = (c[:, 1] - c[:, 1].min()) / max(np.ptp(c[:, 1]), 1e-6)
            col = np.where((n[:, 1] > 0.72) & (y > 0.5), C.CLIFF_MOSS, col)
        return col
    m = carved(f, lo, hi, facets, tones, rng, res or size / 16, density=2.4, compact=0.25, color=color)
    return m.ground(sink=size * 0.07)


def spire(rng, h, r, facets=22, tones=(C.STONE_LIGHT, C.STONE, C.STONE_DARK), snow=None):
    """A rock needle, thick at the foot, with a broken top."""
    lean = rng.uniform(-0.12, 0.12, 2) * h
    a = clay.cone((0, 0, 0), (lean[0] * 0.5, h * 0.55, lean[1] * 0.5), r, r * 0.66)
    b = clay.cone((lean[0] * 0.5, h * 0.5, lean[1] * 0.5), (lean[0], h * 0.94, lean[1]), r * 0.62, r * 0.16)
    sh = clay.ell((r * 0.5 * rng.choice((-1, 1)), h * 0.2, r * 0.4), (r * 0.75, h * 0.3, r * 0.7))
    ph = rng.uniform(0, 6.28, 3); s = 3.2 / r
    f = lambda P: clay.smin(clay.smin(a(P), b(P), r * 0.25), sh(P), r * 0.15) - r * 0.1 * np.sin(P[:, 0] * s + ph[0]) * np.sin(P[:, 1] * s * 0.6 + ph[1]) * np.sin(P[:, 2] * s + ph[2])

    def color(n, c):
        col = tint(n, tones, rng, 0.2, -0.2, 0.42)
        if snow:
            col = np.where((n[:, 1] > 0.3) & (c[:, 1] > h * snow) | (c[:, 1] > h * 0.8), C.SNOW, col)
        return col
    return carved(f, (-r * 2.4, -r * 0.6, -r * 2.4), (r * 2.4, h * 1.15, r * 2.4), facets, tones, rng, h / 26, compact=0.2, color=color)
