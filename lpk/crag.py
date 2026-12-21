"""Carved dressing for terrain tiles: big hewn rocks on cliff walls, thick turf over the lip, half-buried stones.

Everything here hangs on the plain tile geometry, which alone guarantees seamless borders. Rocks may reach a
little across a tile border: behind it there is always either the next piece of the same wall or solid ground."""
from __future__ import annotations
import math
import numpy as np
from scipy.spatial import ConvexHull

from .geo import Mesh, merge
from .palette import C
from . import flora


def hull(P, color):
    """Convex solid through points; color(normals, centres) -> palette slot per plane."""
    P = np.round(np.asarray(P, float), 5)
    h = ConvexHull(P)
    F = h.simplices.copy(); n = h.equations[:, :3]
    t = P[F]; flip = (np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * n).sum(1) < 0
    F[flip] = F[flip][:, ::-1]
    o = np.lexsort(np.sort(F, 1).T); F, n = F[o], n[o]
    use = np.unique(F); back = np.full(len(P), -1); back[use] = np.arange(len(use))
    return Mesh(P[use], back[F], color(n, P[F].mean(1)))


def pebble(rng, x, y, z, r, flat=0.55, tones=(C.STONE_LIGHT, C.STONE, C.STONE_DARK)):
    k = 7; a = rng.uniform(0, 6.28); pts = []
    for ring, (rr, yy) in enumerate(((1.0, 0.0), (0.92, 0.5), (0.5, 1.0))):
        for i in range(k - ring):
            t = a + 2 * math.pi * (i + rng.uniform(-0.2, 0.2) + ring * 0.4) / (k - ring); q = r * rr * rng.uniform(0.82, 1.08)
            pts.append((x + math.cos(t) * q, y + (yy + rng.uniform(-0.06, 0.06)) * r * flat * 1.2 - r * 0.25 * flat, z + math.sin(t) * q * 0.85))
    return hull(pts, lambda n, c: flora.tint(n, tones, rng, 0.1, -0.2, 0.5))


class Rail:
    """Arc-length view of the top line of a wall: cols = [(x, y_top, z, nx, nz, pinned)]."""
    def __init__(self, cols):
        self.p = np.array([c[:3] for c in cols], float); self.n = np.array([(c[3], 0, c[4]) for c in cols], float)
        d = np.linalg.norm(np.diff(self.p[:, [0, 2]], axis=0), axis=1)
        self.s = np.r_[0, np.cumsum(d)]; self.L = float(self.s[-1]); self.open = (bool(cols[0][5]), bool(cols[-1][5]))
        self.closed = np.linalg.norm(self.p[0] - self.p[-1]) < 1e-6

    def at(self, s):
        q = s % self.L if self.closed else min(max(s, 0.0), self.L)
        p = np.array([np.interp(q, self.s, self.p[:, k]) for k in range(3)]); n = np.array([np.interp(q, self.s, self.n[:, k]) for k in range(3)])
        n /= max(np.linalg.norm(n), 1e-9)
        if s != q and not self.closed:                       # beyond an open end: straight on
            t = self.p[-1] - self.p[-2] if s > q else self.p[1] - self.p[0]
            t[1] = 0; p = p + t / np.linalg.norm(t) * (s - q)
        return p, n


def rocks(cols, bottom, rng, lip):
    """Courses of big irregular blocks, set into the wall."""
    R = Rail(cols); out = []
    H = float(R.p[:, 1].max()) - bottom
    rows = max(1, int(round((H - 0.12) / 0.43)))
    cut = np.linspace(bottom, bottom + H - 0.1, rows + 1); cut[1:-1] += rng.uniform(-0.07, 0.07, rows - 1)
    for j in range(rows):
        s = -rng.uniform(0.02, 0.16) if R.open[0] else 0.03
        end = R.L + (rng.uniform(0.02, 0.16) if R.open[1] else -0.03)
        while s < end - 0.16:
            w = rng.uniform(0.3, 0.72)
            if end - s - w < 0.24:
                w = end - s
            a, b = s, min(s + w, end) - 0.018; s += w
            y0, y1 = cut[j] + rng.uniform(0, 0.02) - (0.05 if j == 0 else 0), cut[j + 1] - 0.018 + rng.uniform(-0.05, 0.02) * (j < rows - 1)
            top = min(R.at(a)[0][1], R.at(b)[0][1]) - 0.09
            if y1 > top:
                y1 = top
            if y1 - y0 < 0.12:
                continue
            dep = rng.uniform(0.03, 0.17) if rng.random() < 0.8 else rng.uniform(0.0, 0.03)
            pts = []
            n_ = 3 if w > 0.36 else 2
            for q in np.linspace(a, b, n_):
                p, n = R.at(q); mid = 0 < q - a < b - a - 1e-6
                base = p - n * lip; tan = np.array((-n[2], 0, n[0]))
                k = 1.0 if mid else rng.uniform(0.45, 0.95)
                for y, f in ((y0 + 0.02, rng.uniform(0.6, 1.0)), (y0 + (y1 - y0) * rng.uniform(0.5, 0.75), rng.uniform(0.95, 1.25)), (y1, rng.uniform(0.35, 0.8))):
                    e = base + n * (0.045 + dep * f * k) + tan * rng.uniform(-0.03, 0.03) * mid; e[1] = y + rng.uniform(-0.025, 0.025) * mid
                    pts.append(e)
                for y in (y0, y1):
                    e = base - n * 0.1; e[1] = y
                    pts.append(e)
            shade = rng.random(); hi = j == rows - 1 and rng.random() < 0.5
            tones = (C.STONE_LIGHT, C.STONE_LIGHT if shade > 0.8 else C.STONE, C.STONE_DARK) if shade > 0.22 else (C.STONE, C.STONE_DARK, C.STONE_DARK)
            try:
                out.append(hull(pts, lambda n, c: np.where((n[:, 1] > 0.45) & hi, C.CLIFF_MOSS, flora.tint(n, tones, rng, 0.06, -0.3, 0.3))))
            except Exception:                                # flat block at a very low ramp end
                continue
    return out


def turf(cols, rng, lip):
    """Thick tongues of the ground cover hang over the lip."""
    R = Rail(cols); out = []; s = 0.05
    while s < R.L - 0.03:
        p, n = R.at(s); l = rng.uniform(0.12, 0.2) if rng.random() < 0.7 else rng.uniform(0.24, 0.36)
        w = rng.uniform(0.1, 0.17); tan = np.array((-n[2], 0, n[0])) * rng.uniform(-0.05, 0.05)
        l = min(l, max(p[1] + 0.05, 0.0) if p[1] > 0.02 else l)          # ramps: not below the foot
        if l > 0.08:
            tones = (C.GROUND, C.GROUND, C.GROUND_DARK) if rng.random() < 0.65 else (C.GROUND, C.GROUND_DARK, C.GROUND_DARK)
            up = np.array((0, 1.0, 0))
            out.append(flora.shard([p - n * 0.09 - up * 0.045, p + n * 0.03 - up * (0.02 + l * 0.18), p + n * 0.05 + tan - up * l], w, 0.06, n + up * 0.6, tones, cuts=(0.0, 0.5), belly=0.45))
        s += w * rng.uniform(0.85, 1.35)
    return out


def dress(cols, bottom, rng, lip):
    return merge(*rocks(cols, bottom, rng, lip), *turf(cols, rng, lip))
