"""Creatures from ring lofts: four-leggers, birds, fish, bat, spider, slime.

Same method as the people (lpk/figure.py, lpk/loft.py): bodies are stacks of measured cross-sections
joined by quads, limbs are tubes along their joints, small parts (ears, hooves, eyes, beaks, fins)
are convex solids. Joint names stay those of the earlier rigs; four-leggers have a lower joint per
leg (leg_fl_lo ...) for knee and hock.
"""
from __future__ import annotations
import math
import numpy as np

from .palette import C
from .geo import icosphere, lathe
from .loft import Part, Skel, ring_xz, chain_rings, frame, TAU
from .fuse import fuse
from .geo import Mesh


# ---------------------------------------------------------------------------- shared
class Rig:
    def __init__(self, spec, tails=None):
        self.spec = spec
        self.names = [n for n, _, _ in spec]
        self.H = {n: np.array(h, float) for n, _, h in spec}
        self.skel = Skel(spec, tails or {})
        self.parts = {}
        self.soft = {}
        self.tex = {}

    def part(self, name, soft=0, tex=256):
        """soft: 0 flat facets, 1 smooth shading, 2 smooth + painted top-to-belly gradient.
        tex: size of a painted texture of its own (lpk/texbake.py), 0 = shared palette (default 256)."""
        if name not in self.parts:
            self.parts[name] = Part(self.skel)
            self.soft[name] = soft
            self.tex[name] = tex
        return self.parts[name]

    def assemble(self):
        parts, skins, soft, tex = [], [], [], []
        for name, P in self.parts.items():
            m, sk = P.build()
            if len(m.f):
                parts.append((m, "palette")); skins.append(sk); soft.append(self.soft[name]); tex.append(self.tex[name])
        joints = [{"name": n, "parent": self.names.index(p) if p else -1, "head": tuple(h)} for n, p, h in self.spec]
        rig = {"joints": joints, "part_skin": skins, "part_joints": [None] * len(parts)}
        if any(soft):
            rig["part_soft"] = soft
        if any(tex):
            rig["part_tex"] = tex
        return {"parts": parts, "rig": rig}


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def slab(center, u, v, ru, rv, w, depth, n=8):
    c = np.asarray(center, float); u, v, w = (np.asarray(x, float) for x in (u, v, w))
    a = np.arange(n) / n * TAU
    P = np.array([c + u * ru * math.cos(t) + v * rv * math.sin(t) for t in a])
    return np.vstack([P + w * depth / 2, P - w * depth / 2])


def eye(P, c, r, out, bones, iris=C.HAIR_BLACK, shine=True):
    """Glossy eye: a dark lens bulging out along `out`, a white catch-light towards the top."""
    out = _unit(out)
    u, v = frame(out, (0, 1, 0))
    P.hull(slab(c, u, v, r, r, out, r * 0.9, 8), iris, bones)
    if shine:
        P.hull(slab(np.asarray(c) + out * r * 0.5 + v * r * 0.35 + u * r * 0.2, u, v, r * 0.32, r * 0.32, out, r * 0.25, 5), C.FLOWER_WHITE, bones)


def shards(P, G, Cc, rng, cols, length, bones, rows=None, down=1.0, back=(0, 0, -0.6), width=None, every=1):
    """Fur as chunky faceted locks lying along the body like shingles: each lock is a flat pointed
    blade rooted on a ring point, running down-slope (and backwards), lifted a little off the skin."""
    G = np.asarray(G, float)
    K, N = G.shape[:2]
    rows = range(K) if rows is None else rows
    flow = np.array((0, -down, 0)) + np.asarray(back, float)
    for k in rows:
        w = width or 0.95 * np.linalg.norm(G[k, 1] - G[k, 0])
        for i in range(0, N, every):
            p = G[k, i]
            n = _unit(p - Cc[k])
            if n[1] < -0.8:
                continue
            g = flow - n * (flow @ n)
            if np.linalg.norm(g) < 1e-3:
                g = np.asarray(back, float) - n * (np.asarray(back, float) @ n)
            g = _unit(g)
            sd = _unit(np.cross(n, g))
            Lk = length * rng.uniform(0.85, 1.1) * (1.0 + 0.6 * max(0.0, -n[1]))
            wk = w * rng.uniform(0.9, 1.2)
            root = p - n * wk * 0.15 - g * wk * 0.3
            pts = [root + sd * wk, root - sd * wk, root + n * wk * 0.25,
                   p + g * Lk * 0.45 + n * wk * 0.38 + sd * wk * 0.35, p + g * Lk * 0.45 + n * wk * 0.38 - sd * wk * 0.35,
                   p + g * Lk + n * Lk * 0.12 + sd * wk * (0.3 + rng.uniform(-0.1, 0.1)),
                   p + g * Lk * 0.9 + n * Lk * 0.1 - sd * wk * (0.3 + rng.uniform(-0.1, 0.1))]
            c = cols[0] if rng.random() < 0.84 else cols[1 + int(rng.integers(len(cols) - 1))]
            P.hull(pts, c, bones)


def coat(P, G, Cc, rng, cols, length, bones, rows=None, **kw):
    """Two staggered layers of locks (ring points and the quad centres between them): a closed coat."""
    G = np.asarray(G, float); Cc = np.asarray(Cc, float)
    shards(P, G, Cc, rng, cols, length, bones, rows, **kw)
    Gm = (G[:-1] + np.roll(G[:-1], -1, axis=1) + G[1:] + np.roll(G[1:], -1, axis=1)) / 4
    Cm = (Cc[:-1] + Cc[1:]) / 2
    r2 = None if rows is None else [k for k in rows if k < len(Gm)]
    shards(P, Gm, Cm, rng, cols, length * 0.9, bones, r2, **kw)


def axis_loft(P, origin, axis, up, stations, color, bones, n=12, ex=2.3, cap0=True, cap1=True, window=0.05):
    """Loft along a straight axis. stations: (u, half width, up radius, down radius, up offset)."""
    a = _unit(axis); upv = np.asarray(up, float); upv = _unit(upv - a * (upv @ a))
    side = np.cross(a, upv)
    G, Cc = [], []
    for st in stations:
        u, w, ru, rd = st[:4]
        off = st[4] if len(st) > 4 else 0.0
        p, _ = ring_xz(n, w, ru, rd, ex, 0.0, 0.5)
        c = np.asarray(origin, float) + a * u + upv * off
        G.append(c + p[:, :1] * side + p[:, 1:] * upv); Cc.append(c)
    P.grid(np.array(G), color, bones, centers=np.array(Cc), cap0=cap0, cap1=cap1, window=window)
    return np.array(G), np.array(Cc)


# ---------------------------------------------------------------------------- four-leggers
QUAD_LEGS = ("fl", "fr", "bl", "br")
BODY_ST = [  # t along the body (rump -0.5 .. chest 0.5), width, up, down, y offset (fractions of bw/2, bh/2, bh/2, bh)
    (-0.5, 0.36, 0.42, 0.34, 0.06), (-0.45, 0.78, 0.82, 0.72, 0.05), (-0.32, 0.98, 0.98, 0.94, 0.04),
    (-0.12, 0.95, 0.93, 1.0, 0.0), (0.1, 0.96, 0.95, 1.0, 0.02), (0.28, 1.0, 1.0, 0.9, 0.05),
    (0.42, 0.84, 0.92, 0.76, 0.08), (0.5, 0.42, 0.52, 0.4, 0.12),
]


def quadruped(o, rng):
    o = dict(o)
    cute = o.get("cute", 1.0)                       # stylised: bigger head, shorter legs, softer snout
    o["hr"] = o.get("hr", 0.1) * (1 + 0.22 * cute)
    o["ml"] = o.get("ml", 0.1) * (1 - 0.15 * cute)
    if "muzzle_r" in o:
        o["muzzle_r"] *= 1 + 0.15 * cute
    o["leg"] = o["leg"] * (1 - 0.1 * cute)
    L, leg, bh, bw = o["L"], o["leg"], o["bh"], o["bw"]
    col, col2 = o.get("color", C.SOIL), o.get("color2", C.CREAM)
    cy = leg + bh / 2
    na = math.radians(o.get("neck_a", 40))
    nk = np.array((0, cy + bh * 0.25, L * 0.4))
    hd = nk + np.array((0, math.sin(na), math.cos(na))) * o.get("neck", 0.2)
    lx, lz = bw * 0.3, L * 0.33
    lr = o.get("leg_r", bw * 0.13)
    hoof_h = min(0.07, leg * 0.18) if o.get("hoof") else 0.0
    hr, ml = o.get("hr", 0.1), o.get("ml", 0.1)
    pt = math.radians(o.get("pitch", 20))
    fwd = np.array((0, -math.sin(pt), math.cos(pt)))
    up = np.array((0, math.cos(pt), math.sin(pt)))

    tops, lows, feet = {}, {}, {}
    for sd in QUAD_LEGS:
        sx = 1 if sd[1] == "l" else -1
        back = sd[0] == "b"
        top = np.array((sx * lx, leg + bh * 0.2, -lz if back else lz))
        if back:
            low = np.array((sx * lx * 1.02, max(leg * 0.36, lr * 2.2), top[2] - lr * 1.3))
            foot = np.array((sx * lx, 0.0, top[2] - lr * 0.3))
        else:
            low = np.array((sx * lx, max(leg * 0.3, lr * 2.0), top[2] + lr * 0.2))
            foot = np.array((sx * lx, 0.0, top[2] + lr * 0.35))
        if leg < lr * 4.5:
            low[1] = leg * 0.4
        tops[sd], lows[sd], feet[sd] = top, low, foot
    tb = np.array((0, cy + bh * 0.3, -L * 0.48))
    spec = [("body", None, (0, cy, 0)), ("neck", "body", tuple(nk)), ("head", "neck", tuple(hd)), ("tail", "body", tuple(tb))]
    for sd in QUAD_LEGS:
        spec.append((f"leg_{sd}", "body", tuple(tops[sd])))
    for sd in QUAD_LEGS:
        spec.append((f"leg_{sd}_lo", f"leg_{sd}", tuple(lows[sd])))
    tails = {"body": (0, cy, L * 0.45), "head": hd + fwd * (hr + ml), "tail": tb + (0, -0.1, -o.get("tail_len", L * 0.4))}
    for sd in QUAD_LEGS:
        tails[f"leg_{sd}_lo"] = feet[sd]
    R = Rig(spec, tails)
    P = R.part("body")
    shag = bool(o.get("shag"))
    CP = R.part("coat", 2, 512) if shag else P
    LC = R.part("legcoat", 2, 256) if shag else P
    BODY = ["body", "neck", "tail"]

    # --- torso
    hump = o.get("hump", 0)
    G, Cc = [], []
    for t, w, u_, d_, yo in BODY_ST:
        z = t * L
        upr = u_ * bh / 2 + 0.08 * bh * math.exp(-((t - 0.25) / 0.1) ** 2) + (bh * 0.5 * math.exp(-((t + 0.02) / 0.15) ** 2) if hump else 0)
        p, _ = ring_xz(14, w * bw / 2, upr, d_ * bh / 2, 2.3, 0.0, 0.5)
        c = np.array((0, cy + yo * bh, z))
        G.append(np.stack([c[0] + p[:, 0], c[1] + p[:, 1], np.full(len(p), z)], 1)); Cc.append(c)
    G, Cc = np.array(G), np.array(Cc)
    belly = o.get("belly", True) and col2 != col

    def body_col(cen, n):
        cc = np.full(len(cen), col)
        if belly:
            cc = np.where((n[:, 1] < -0.55) & (cen[:, 1] < cy - bh * 0.15), col2, cc)
        return cc
    P.grid(G, body_col, BODY, centers=Cc, cap0=True, cap1=True, window=L * 0.2)
    if o.get("shag"):
        scol, slen = o["shag"]
        coat(CP, G, Cc, rng, scol, slen, BODY, rows=range(1, len(G) - 1))
    if o.get("wool"):
        Gw = G.copy()
        K_, N_ = G.shape[:2]
        for k in range(K_):
            for i in range(N_):
                v = Gw[k, i] - Cc[k]
                bump = bw * (0.1 + 0.045 * math.sin(i * 2.1 + k * 1.7) * math.cos(i * 1.3 - k * 0.9))
                Gw[k, i] = Gw[k, i] + _unit(v) * bump * (0.4 if k in (0, K_ - 1) else 1.0)
        P.grid(Gw[1:-1], o["wool"], BODY, centers=Cc[1:-1], cap0=True, cap1=True, window=L * 0.2)
    if o.get("udder"):
        uc = np.array((0, cy - bh * 0.46, -L * 0.2))
        P.mesh(icosphere(bw * 0.17, 1, C.SKIN_LIGHT).scale(1, 0.65, 0.9).move(*uc), ["body"])
        for x in (-1, 1):
            for z in (-1, 1):
                a = uc + (x * bw * 0.06, -bw * 0.07, z * L * 0.03)
                P.hull([a + (0.012, 0, 0), a - (0.012, 0, 0), a + (0, 0, 0.012), a - (0, 0, 0.012), a + (0, -bw * 0.08, 0)], C.SKIN_LIGHT, ["body"])
    if o.get("spots"):
        cen = [np.array((rng.choice([-1, 1]) * bw * 0.5, cy + rng.uniform(-0.15, 0.4) * bh, rng.uniform(-0.4, 0.4) * L)) for _ in range(8)]
        cen += [np.array((0, cy + bh * 0.5, rng.uniform(-0.3, 0.3) * L))]
        rad = [rng.uniform(0.12, 0.2) * L for _ in cen]

        def spots(cc, n, c0, cen=cen, rad=rad):
            m = np.zeros(len(cc), bool)
            for q_, r_ in zip(cen, rad):
                m |= np.linalg.norm((cc - q_) * (1, 1.2, 1), axis=1) < r_
            return np.where(m & (np.abs(cc[:, 2]) < L * 0.5) & (cc[:, 1] > leg * 0.8) & (c0 == col), o["spots"], c0)
        P.paint(spots)

    # --- legs
    sock = o.get("sock", col)
    for sd in QUAD_LEGS:
        back = sd[0] == "b"
        top, low, foot = tops[sd], lows[sd], feet[sd]
        b, bl = f"leg_{sd}", f"leg_{sd}_lo"
        mr = lr * (o.get("haunch", 2.1) if back else 1.7)
        fet = foot + (0, max(hoof_h, lr * 0.55) + lr * 0.35, -lr * 0.15)
        if back:
            knee = top + (0, -(top[1] - low[1]) * 0.45, lr * 1.0)
            pts = [top + (0, mr * 0.55, 0), top, knee, low, fet]
            st = [(0.0, mr * 0.5, mr * 0.7, mr * 0.75), (0.6, mr * 0.62, mr * 0.88, mr * 0.8), (1.0, mr * 0.55, mr * 0.75, mr * 0.7),
                  (1.5, lr * 1.2, lr * 1.35, lr * 1.3), (2.0, lr * 1.0, lr * 1.05), (2.5, lr * 0.82, lr * 0.85), (3.0, lr * 0.68, lr * 0.85),
                  (3.5, lr * 0.6, lr * 0.62), (4.0, lr * 0.66, lr * 0.7)]
        else:
            elbow = top + (0, -(top[1] - low[1]) * 0.55, -lr * 0.35)
            pts = [top + (0, mr * 0.5, 0), top, elbow, low, fet]
            st = [(0.0, mr * 0.45, mr * 0.55), (0.6, mr * 0.58, mr * 0.78), (1.0, mr * 0.52, mr * 0.68),
                  (1.5, lr * 1.15, lr * 1.25), (2.0, lr * 0.95, lr * 1.0), (2.5, lr * 0.8, lr * 0.8), (3.0, lr * 0.74, lr * 0.72),
                  (3.5, lr * 0.6, lr * 0.6), (4.0, lr * 0.66, lr * 0.7)]
        G, Cc = chain_rings(pts, st, 9)
        legc = (lambda cen, n, low=low: np.where(cen[:, 1] < low[1], sock, col)) if sock != col else col
        P.grid(G, legc, ["body", b, bl], centers=Cc, cap0=True, cap1=True, window=lr * 1.5)
        if o.get("shag"):
            coat(LC, G, Cc, rng, o["shag"][0], o["shag"][1] * 0.7, ["body", b], rows=range(1, 5), back=(0, 0, 0))
        if o.get("hoof"):
            hc = o["hoof"]
            ring = lambda r, y, dz, foot=foot: [foot + (r * math.cos(a), y, dz + r * math.sin(a) * 1.1) for a in np.arange(8) / 8 * TAU]
            P.hull(ring(lr * 0.66, fet[1] - foot[1] + lr * 0.2, -lr * 0.12) + ring(lr * 0.7, hoof_h * 0.95, lr * 0.02), sock, [bl])
            P.hull(ring(lr * 0.72, hoof_h, lr * 0.02) + ring(lr * 0.82, 0.0, lr * 0.14), hc, [bl])
        else:
            P.hull([foot + (x * lr * 0.95, y, z) for x in (-1, 1) for y in (0.0, lr * 0.75) for z in (-lr * 0.55, lr * 1.25)]
                   + [foot + (0, lr * 0.95, lr * 0.2), foot + (0, 0, lr * 1.45)], sock, [bl])
            for t_ in (-1, 0, 1):
                tp = foot + (t_ * lr * 0.45, lr * 0.3, lr * 1.45)
                P.hull(slab(tp, (1, 0, 0), (0, 1, 0), lr * 0.3, lr * 0.28, (0, 0, 1), lr * 0.45, 6), sock, [bl])

    # --- neck and mane
    nr = o.get("neck_r", min(bw, bh) * 0.3)
    n0 = nk + (0, -bh * 0.15, -L * 0.08)
    nm = (nk + hd) / 2 + (0, 0, -nr * 0.15)
    G, Cc = chain_rings([n0, nk, nm, hd - fwd * hr * 0.2], [(0, nr * 1.45, nr * 1.4), (1, nr * 1.25, nr * 1.25), (2, nr * 1.0, nr * 1.05), (3, nr * 0.85, nr * 0.9)], 10, front=(0, 0, 1))
    P.grid(G, col, ["body", "neck", "head"], centers=Cc, cap0=True, window=nr * 2)
    shag = o.get("shag")
    if shag:
        scol, slen = shag
        coat(CP, G, Cc, rng, scol, slen * 0.8, ["neck", "head"], rows=range(1, len(G)), back=(0, 0, -0.3))
    if o.get("mane"):
        steps = 8
        for k in range(steps):
            t0, t1 = k / steps, min((k + 1.15) / steps, 1.0)
            a, b = nk + (hd - nk) * t0, nk + (hd - nk) * t1
            ax = _unit(b - a)
            sidev, upv = frame(ax, (0, 1, -0.3))
            pts = []
            for q in (a, b):
                base = q + upv * nr * 0.85
                pts += [base + sidev * nr * 0.3, base - sidev * nr * 0.3, base + upv * nr * (0.85 if k % 2 else 0.7) - ax * nr * 0.25]
            P.hull(pts, o["mane"], ["neck", "head"] if t0 > 0.8 else ["neck"])
        P.hull(slab(hd + up * hr * 0.85 + fwd * hr * 0.3, (1, 0, 0), _unit(fwd + up), hr * 0.18, hr * 0.35, up, hr * 0.15, 6), o["mane"], ["head"])

    # --- head
    hcol = o.get("head_color", col)
    mr = o.get("muzzle_r", hr * 0.62)
    sn = o.get("snout", 0.75)
    nose = o.get("nose", C.TRIM_DARK)
    mask = o.get("mask")
    tip_u = hr * 0.6 + ml
    st = [(-hr * 0.95, hr * 0.3, hr * 0.3, hr * 0.25, 0.0), (-hr * 0.6, hr * 0.78, hr * 0.8, hr * 0.7), (0.0, hr * 0.95, hr * 0.95, hr * 0.85),
          (hr * 0.45, hr * 0.82, hr * 0.72, hr * 0.85, -hr * 0.05), (hr * 0.6 + ml * 0.4, mr * 1.02, mr * 0.9, mr * 0.95, -hr * 0.15),
          (hr * 0.6 + ml * 0.85, mr * sn, mr * sn * 0.85, mr * sn * 0.9, -hr * 0.2), (tip_u, mr * sn * 0.82, mr * sn * 0.68, mr * sn * 0.75, -hr * 0.2)]
    trunk = o.get("trunk")
    if trunk:
        st = st[:4] + [(hr * 0.75, mr * 1.0, mr * 0.9, mr * 0.95, -hr * 0.25)]

    def head_col(cen, n):
        u = (cen - hd) @ fwd
        v = (cen - hd) @ up
        cc = np.full(len(cen), hcol)
        if mask is not None:
            cc = np.where((u > hr * 0.35) & (v < -hr * 0.2), mask, cc)
        if o.get("blaze"):
            cc = np.where((np.abs(cen[:, 0]) < hr * 0.22) & (u > -hr * 0.1) & (n @ up > 0.45), C.FLOWER_WHITE, cc)
        if not trunk:
            cc = np.where(u > tip_u - mr * sn * o.get("nose_len", 0.12), nose, cc)
        return cc
    axis_loft(P, hd, fwd, up, st, head_col, ["head"], n=12, window=0.03)
    side = np.cross(fwd, up)
    if not trunk:
        tipc = hd + fwd * tip_u + up * (-hr * 0.2)
        for sx in (-1, 1):
            P.hull(slab(tipc + fwd * 0.002 + side * sx * mr * sn * 0.33 + up * mr * sn * 0.05, side, up, mr * sn * 0.13, mr * sn * 0.1, fwd, mr * sn * 0.15, 5), C.HAIR_BLACK, ["head"])
    else:
        mid = hd + fwd * hr * 0.75 + up * (-hr * 0.25)
        pts = [mid, mid + (0, -trunk * 0.35, 0.05), mid + (0, -trunk * 0.7, 0.06), mid + (0, -trunk * 0.95, 0.12)]
        G, Cc = chain_rings(pts, [(0, mr * 0.95, mr * 0.9), (1, mr * 0.68, mr * 0.65), (2, mr * 0.52, mr * 0.5), (3, mr * 0.42, mr * 0.42)], 10, front=(0, 0, 1))
        P.grid(G, hcol, ["head"], centers=Cc, cap1=True)
    for sx in (-1, 1):
        ep = hd + fwd * hr * 0.42 + up * hr * 0.3 + side * sx * hr * 0.72
        eye(P, ep, hr * 0.15, fwd * 0.6 + side * sx, ["head"])
        if not o.get("shag"):
            P.hull(slab(ep + up * hr * 0.12 - fwd * hr * 0.02 - side * sx * hr * 0.02, side, fwd, hr * 0.15, hr * 0.14, up, hr * 0.06, 6), hcol, ["head"])
        ear = o.get("ears", "point")
        er = o.get("ear_size", 1.0) * hr
        ec = o.get("ear_color", col)
        base = hd + up * hr * 0.75 - fwd * hr * 0.25 + side * sx * hr * 0.5
        if ear == "point":
            tipp = base + up * er * 0.85 + side * sx * er * 0.25 - fwd * er * 0.1
            P.hull([base + fwd * er * 0.22, base - fwd * er * 0.22, base + side * sx * er * 0.25, base - side * sx * er * 0.05, tipp], ec, ["head"])
            inner = [base + up * er * 0.12 + side * sx * er * 0.08 + fwd * er * 0.12, base + up * er * 0.12 + side * sx * er * 0.08 - fwd * er * 0.05,
                     tipp - up * er * 0.2 + fwd * er * 0.06, base + up * er * 0.15 + fwd * er * 0.2]
            P.hull([q + fwd * er * 0.06 for q in inner], col2, ["head"])
        elif ear == "long":
            b2 = base + side * sx * er * 0.08
            P.hull(slab(b2 + up * er * 0.95 - fwd * er * 0.1, side, up, er * 0.25, er * 0.95, fwd, er * 0.14, 8), ec, ["head"])
            P.hull(slab(b2 + up * er * 0.95 - fwd * er * 0.04, side, up, er * 0.15, er * 0.78, fwd, er * 0.06, 8), C.SKIN_LIGHT, ["head"])
        elif ear == "floppy":
            p0 = hd + side * sx * hr * 0.88 + up * hr * 0.1 - fwd * hr * 0.15
            P.hull(slab(p0 - up * er * 0.3, fwd, up, er * 0.3, er * 0.5, side, er * 0.1, 8), ec, ["head"])
        elif ear == "side":
            p0 = hd + side * sx * (hr * 1.0 + er * 0.25) + up * hr * 0.32 - fwd * hr * 0.2
            P.hull(slab(p0, side, fwd, er * 0.45, er * 0.24, up, er * 0.12, 8), ec, ["head"])
            P.hull(slab(p0 + up * er * 0.05, side, fwd, er * 0.32, er * 0.15, up, er * 0.05, 8), C.SKIN_LIGHT, ["head"])
        elif ear == "round":
            p0 = hd + side * sx * hr * 0.6 + up * hr * 0.82 - fwd * hr * 0.2
            P.hull(slab(p0, side, up, er * 0.27, er * 0.27, fwd, er * 0.14, 8), ec, ["head"])
            P.hull(slab(p0 + fwd * er * 0.06, side, up, er * 0.15, er * 0.15, fwd, er * 0.05, 8), C.TRIM_DARK, ["head"])
        elif ear == "big":
            p0 = hd + side * sx * hr * 1.0 - fwd * hr * 0.35
            P.hull(slab(p0, fwd, up, er * 0.66, er * 0.78, side, er * 0.1, 10), ec, ["head"])
        horns = o.get("horns")
        if horns == "cow":
            p0 = hd + up * hr * 0.72 + side * sx * hr * 0.55 - fwd * hr * 0.1
            G, Cc = chain_rings([p0, p0 + side * sx * hr * 0.4 + up * hr * 0.12, p0 + side * sx * hr * 0.62 + up * hr * 0.42 + fwd * hr * 0.12],
                                [(0, hr * 0.12, hr * 0.12), (1, hr * 0.08, hr * 0.08), (2, hr * 0.025, hr * 0.025)], 7)
            P.grid(G, C.CREAM, ["head"], centers=Cc, cap1=True)
        elif horns == "goat":
            p0 = hd + up * hr * 0.82 + side * sx * hr * 0.3 - fwd * hr * 0.05
            pts = [p0, p0 + side * sx * hr * 0.12 + up * hr * 0.5 - fwd * hr * 0.4, p0 + side * sx * hr * 0.25 + up * hr * 0.42 - fwd * hr * 0.9,
                   p0 + side * sx * hr * 0.3 + up * hr * 0.12 - fwd * hr * 1.05]
            G, Cc = chain_rings(pts, [(0, hr * 0.15, hr * 0.13), (1, hr * 0.12, hr * 0.1), (2, hr * 0.08, hr * 0.07), (3, hr * 0.025, hr * 0.025)], 7)
            P.grid(G, C.STONE, ["head"], centers=Cc, cap1=True)
        elif horns == "tusk":
            if trunk:
                p0 = hd + fwd * hr * 0.7 - up * hr * 0.45 + side * sx * mr * 0.7
                pts = [p0, p0 + (sx * 0.02, -0.18, 0.2), p0 + (sx * 0.04, -0.12, 0.42)]
                rr = [(0, hr * 0.1, hr * 0.1), (1, hr * 0.08, hr * 0.08), (2, hr * 0.025, hr * 0.025)]
            else:
                p0 = hd + fwd * (tip_u - mr * sn * 0.3) - up * hr * 0.3 + side * sx * mr * sn * 0.75
                pts = [p0, p0 + up * hr * 0.25 + fwd * hr * 0.05 + side * sx * hr * 0.05, p0 + up * hr * 0.45 - fwd * hr * 0.05 + side * sx * hr * 0.05]
                rr = [(0, hr * 0.07, hr * 0.07), (1, hr * 0.05, hr * 0.05), (2, hr * 0.015, hr * 0.015)]
            G, Cc = chain_rings(pts, rr, 6)
            P.grid(G, C.FLOWER_WHITE, ["head"], centers=Cc, cap1=True)
        if o.get("antlers"):
            p0 = hd + up * hr * 0.85 + side * sx * hr * 0.42 - fwd * hr * 0.12
            p1 = p0 + side * sx * hr * 0.6 + up * hr * 1.3 - fwd * hr * 0.35
            p2 = p1 + side * sx * hr * 0.5 + up * hr * 1.2 - fwd * hr * 0.2
            G, Cc = chain_rings([p0, p1, p2], [(0, hr * 0.1, hr * 0.1), (1, hr * 0.075, hr * 0.075), (2, hr * 0.035, hr * 0.035)], 6)
            P.grid(G, C.WOOD_LIGHT, ["head"], centers=Cc, cap1=True)
            for q0, d in ((p0 + (p1 - p0) * 0.35, (sx * hr * 0.1, hr * 0.6, hr * 0.55)), (p1, (sx * hr * 0.35, hr * 0.7, hr * 0.35)),
                          (p1 + (p2 - p1) * 0.5, (sx * hr * 0.45, hr * 0.3, -hr * 0.45)), (p1 + (p2 - p1) * 0.7, (-sx * hr * 0.05, hr * 0.55, hr * 0.2))):
                G, Cc = chain_rings([q0, q0 + np.array(d)], [(0, hr * 0.06, hr * 0.06), (1, hr * 0.02, hr * 0.02)], 5)
                P.grid(G, C.WOOD_LIGHT, ["head"], centers=Cc, cap1=True)
    if o.get("shag"):                                                  # fringe falling over the brow
        scol, slen = o["shag"]
        for k in range(9):
            a = (k / 8 - 0.5) * 2.4
            root = hd + up * hr * 0.85 + side * math.sin(a) * hr * 0.75 - fwd * hr * (0.15 + 0.25 * abs(math.cos(a)))
            tip = root + fwd * hr * 0.55 - up * hr * rng.uniform(0.45, 0.75) + side * math.sin(a) * hr * 0.25
            w = hr * 0.18
            P.hull([root + side * w, root - side * w, root + up * w, root - fwd * w, tip], scol[k % len(scol)], ["head"])
    if o.get("horns") == "yak":
        hc = o.get("horn_color", C.ACCENT_DARK)
        for sx in (-1, 1):
            p0 = hd + up * hr * 0.55 + side * sx * hr * 0.55 - fwd * hr * 0.15
            pts = [p0, p0 + side * sx * hr * 0.75 + up * hr * 0.05, p0 + side * sx * hr * 1.35 + up * hr * 0.55, p0 + side * sx * hr * 1.3 + up * hr * 1.15 + fwd * hr * 0.25]
            G, Cc = chain_rings(pts, [(0, hr * 0.26, hr * 0.26), (1, hr * 0.21, hr * 0.21), (2, hr * 0.14, hr * 0.14), (3, hr * 0.03, hr * 0.03)], 8)
            P.grid(G, hc, ["head"], centers=Cc, cap1=True)
            if o.get("bells"):
                hang = p0 + side * sx * hr * 0.95 + up * hr * 0.15
                bell_top = hang - up * hr * 0.9
                Gs, Cs = chain_rings([hang + up * hr * 0.05, bell_top], [(0, hr * 0.07, hr * 0.03), (1, hr * 0.07, hr * 0.03)], 4, front=side)
                P.grid(Gs, o["bells"][1], ["head"], centers=Cs, cap0=True, cap1=True)
                ring = [bell_top + (math.cos(a) * hr * 0.12, math.sin(a) * hr * 0.12 * 0, 0) for a in ()]
                prof = [(0.0, 0.0), (0.42, 0.0), (0.5, -0.04), (0.47, -0.12), (0.34, -0.6), (0.22, -0.8), (0.0, -0.84)]
                bell = lathe([(r * hr * 1.05, y * hr * 1.05) for r, y in prof[::-1]], 10, o["bells"][0])
                if bell.volume() < 0:
                    bell.f = bell.f[:, ::-1]
                P.mesh(bell.move(*(bell_top - up * 0.0 + np.array((0, -hr * 0.88, 0)) * 0 + np.array((0, 0, 0)))).move(0, -hr * 0.0, 0), ["head"])
                P.mesh(icosphere(hr * 0.14, 1, o["bells"][1]).move(*(bell_top + np.array((0, -hr * 0.92, 0)))), ["head"])
    if o.get("beard"):
        b0 = hd + fwd * hr * 0.7 - up * hr * 0.6
        P.hull([b0 + side * hr * 0.12, b0 - side * hr * 0.12, b0 + fwd * hr * 0.15, b0 - fwd * hr * 0.1, b0 - up * hr * 0.6 + fwd * hr * 0.05], col2, ["head"])

    # --- tail
    tl = o.get("tail_len", L * 0.4); tcol = o.get("tail_color", col)
    tk = o.get("tail", "thin")
    root = tb + (0, -bh * 0.08, L * 0.08)
    if tk == "thin":
        pts = [root, tb, tb + (0, -tl * 0.2, -tl * 0.45), tb + (0, -tl * 0.65, -tl * 0.65)]
        G, Cc = chain_rings(pts, [(0, bw * 0.09, bw * 0.09), (1, bw * 0.07, bw * 0.07), (2, bw * 0.05, bw * 0.05), (3, bw * 0.03, bw * 0.03)], 7)
        P.grid(G, col, ["body", "tail"], centers=Cc, cap1=True)
        P.mesh(icosphere(bw * 0.06, 1, o.get("mane", C.TRIM_DARK)).scale(1, 1.8, 1).move(*(tb + (0, -tl * 0.7, -tl * 0.66))), ["tail"])
    elif tk == "bushy":
        r = bw * o.get("tail_w", 0.22)
        d = _unit((0, 0.35, -1.0))
        pts = [root] + [tb + d * tl * (0.05 + 0.9 * t) + (0, -tl * 0.2 * math.sin(math.pi * t), 0) for t in np.linspace(0, 1, 5)]
        G, Cc = chain_rings(pts, [(0, r * 0.4, r * 0.4), (1, r * 0.62, r * 0.62), (2, r * 0.92, r * 0.92), (3, r * 1.0, r * 1.0), (4, r * 0.78, r * 0.78), (5, r * 0.12, r * 0.12)], 9)
        tipc = o.get("tail_tip", col2)
        a0 = pts[4]
        P.grid(G, lambda cen, n: np.where(((cen - a0) @ d) > -r * 0.2, tipc, tcol), ["body", "tail"], centers=Cc, cap1=True, window=0.1)
    elif tk == "up":
        pts = [root, tb, tb + (0, tl * 0.45, -tl * 0.35), tb + (0, tl * 0.85, -tl * 0.2), tb + (0, tl * 1.0, -tl * 0.02)]
        G, Cc = chain_rings(pts, [(0, bw * 0.1, bw * 0.1), (1, bw * 0.09, bw * 0.09), (2, bw * 0.075, bw * 0.075), (3, bw * 0.06, bw * 0.06), (4, bw * 0.035, bw * 0.035)], 8)
        P.grid(G, tcol, ["body", "tail"], centers=Cc, cap1=True)
    elif tk == "hair":
        tc = o.get("tail_color", o.get("mane", col))
        pts = [root, tb, tb + (0, -tl * 0.08, -tl * 0.2), tb + (0, -tl * 0.4, -tl * 0.32), tb + (0, -tl * 0.95, -tl * 0.35)]
        G, Cc = chain_rings(pts, [(0, bw * 0.09, bw * 0.09), (1, bw * 0.08, bw * 0.08), (2, bw * 0.1, bw * 0.1), (3, bw * 0.13, bw * 0.12), (4, bw * 0.04, bw * 0.04)], 8)
        P.grid(G, lambda cen, n: np.where(cen[:, 2] < tb[2] - tl * 0.12, tc, col), ["body", "tail"], centers=Cc, cap1=True)
    elif tk == "curl":
        a = tb + (0, bw * 0.08, -bw * 0.1)
        pts = [tb, a, a + (bw * 0.08, bw * 0.06, -bw * 0.02), a + (bw * 0.06, bw * 0.12, bw * 0.06)]
        G, Cc = chain_rings(pts, [(0, bw * 0.04, bw * 0.04), (1, bw * 0.035, bw * 0.035), (2, bw * 0.03, bw * 0.03), (3, bw * 0.02, bw * 0.02)], 6)
        P.grid(G, col, ["tail"], centers=Cc, cap1=True)
    elif tk == "stub":
        P.mesh(icosphere(bw * 0.14, 1, o.get("tail_tip", col2)).scale(1, 1.05, 0.9).move(*(tb + (0, 0, -bw * 0.03))), ["tail"])

    # --- saddle
    if o.get("saddle"):
        S = R.part("saddle")
        sc = o["saddle"]
        rows = []
        for z in np.linspace(-L * 0.12, L * 0.18, 4):
            t = z / L
            upr = bh / 2 + 0.08 * bh * math.exp(-((t - 0.25) / 0.1) ** 2) + 0.012
            yc = cy + float(np.interp(t, [b[0] for b in BODY_ST], [b[4] for b in BODY_ST])) * bh
            row = []
            for a in np.linspace(-1.35, 1.35, 9):
                p, _ = ring_xz(3, bw / 2 + 0.012, upr, bh / 2, 2.3, 0.0, a0=a, a1=a + 1e-6, closed=False)
                row.append((p[0, 0], yc + p[0, 1], z))
            rows.append(row)
        rows = np.array(rows)
        inner = rows.copy(); inner[:, :, 1] -= 0.012
        S.solid(rows, inner, sc, ["body"], closed=False)
        topy = rows[:, 4, 1].max()
        seat = [(x, topy + h, z) for x in (-bw * 0.26, bw * 0.26) for z in (-L * 0.1, L * 0.12) for h in (0.0, 0.025)]
        seat += [(0, topy + 0.07, L * 0.14), (0, topy + 0.05, -L * 0.11)]
        S.hull(seat, C.WOOD, ["body"])
        for sx in (-1, 1):
            G, Cc = chain_rings([(sx * bw * 0.52, cy + bh * 0.35, L * 0.02), (sx * bw * 0.56, cy - bh * 0.3, L * 0.02)], [(0, 0.008, 0.004), (1, 0.008, 0.004)], 4)
            S.grid(G, C.TRIM_DARK, ["body"], centers=Cc)
            S.hull(slab((sx * bw * 0.57, cy - bh * 0.34, L * 0.02), (0, 1, 0), (0, 0, 1), 0.03, 0.035, (1, 0, 0), 0.012, 6), C.METAL, ["body"])
    # shaggy coats: melt the locks into one mass of big shards, like the hero yak
    if shag:
        cols = o["shag"][0]
        legs_all = [f"leg_{sd}" for sd in QUAD_LEGS] + [f"leg_{sd}_lo" for sd in QUAD_LEGS]
        for name, budget, bones in (("coat", 1600, ["body", "neck", "head", "tail"]), ("legcoat", 600, legs_all)):
            out = fuse(R.parts[name].mesh_only(), voxel=min(0.012, L * 0.012), tris=budget, planar=math.radians(7))
            if out is None:
                continue
            V, F = out
            t = V[F]
            nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ny = nrm[:, 1] / (np.linalg.norm(nrm, axis=1) + 1e-12)
            col = np.where(ny < -0.4, cols[-1], cols[0])
            NP = Part(R.skel)
            NP.mesh(Mesh(V, F, col), bones, window=0.08)
            R.parts[name] = NP
    return R.assemble()


# ---------------------------------------------------------------------------- birds
def bird(o, rng):
    s = o.get("size", 1.0)
    col, col2 = o.get("color", C.CREAM), o.get("color2", C.FLOWER_WHITE)
    wc, tc = o.get("wing_color", col), o.get("tail_color", col)
    spec = [("body", None, (0, 0.21 * s, 0)), ("head", "body", (0, 0.35 * s, 0.1 * s)),
            ("leg_l", "body", (0.045 * s, 0.14 * s, 0.0)), ("leg_r", "body", (-0.045 * s, 0.14 * s, 0.0)),
            ("wing_l", "body", (0.085 * s, 0.27 * s, 0.03 * s)), ("wing_r", "body", (-0.085 * s, 0.27 * s, 0.03 * s)),
            ("tail", "body", (0, 0.25 * s, -0.12 * s))]
    hd = np.array((0, 0.385 * s, 0.11 * s))
    R = Rig(spec, {"head": hd + (0, 0, 0.08 * s), "body": (0, 0.24 * s, 0.1 * s), "tail": (0, 0.28 * s, -0.25 * s),
                   "leg_l": (0.045 * s, 0.0, 0.02 * s), "leg_r": (-0.045 * s, 0.0, 0.02 * s),
                   "wing_l": (0.1 * s, 0.22 * s, -0.12 * s), "wing_r": (-0.1 * s, 0.22 * s, -0.12 * s)})
    P = R.part("body")
    ax = _unit((0, 0.2, 1.0))
    breast = lambda cen, n: np.where((n[:, 2] > 0.3) & (n[:, 1] < 0.4) & (cen[:, 1] < 0.3 * s), col2, col)
    axis_loft(P, (0, 0.235 * s, -0.02 * s), ax, (0, 1, 0), [
        (-0.16 * s, 0.025 * s, 0.02 * s, 0.02 * s, 0.01 * s), (-0.11 * s, 0.065 * s, 0.06 * s, 0.06 * s), (-0.03 * s, 0.095 * s, 0.09 * s, 0.1 * s),
        (0.05 * s, 0.098 * s, 0.09 * s, 0.1 * s), (0.11 * s, 0.075 * s, 0.075 * s, 0.07 * s, 0.01 * s), (0.15 * s, 0.03 * s, 0.03 * s, 0.03 * s, 0.03 * s)],
        breast, ["body", "tail"], n=12, window=0.03 * s)
    G, Cc = chain_rings([(0, 0.27 * s, 0.07 * s), (0, 0.33 * s, 0.1 * s), hd + (0, -0.01 * s, -0.01 * s)],
                        [(0, 0.055 * s, 0.06 * s), (1, 0.045 * s, 0.048 * s), (2, 0.04 * s, 0.04 * s)], 10)
    P.grid(G, col, ["body", "head"], centers=Cc, window=0.03 * s)
    axis_loft(P, hd, (0, 0, 1), (0, 1, 0), [(-0.06 * s, 0.02 * s, 0.02 * s, 0.02 * s), (-0.035 * s, 0.045 * s, 0.05 * s, 0.045 * s),
                                           (0.01 * s, 0.05 * s, 0.055 * s, 0.05 * s), (0.045 * s, 0.035 * s, 0.035 * s, 0.035 * s, -0.005 * s),
                                           (0.06 * s, 0.015 * s, 0.015 * s, 0.015 * s, -0.008 * s)], col, ["head"], n=10)
    bc = o.get("beak", C.FIRE)
    if o.get("bill"):
        P.hull([hd + (x * s, y * s, z * s) for x in (-0.024, 0.024) for y, z in ((0.0, 0.045), (-0.018, 0.045), (-0.004, 0.11), (-0.012, 0.11))], bc, ["head"])
    else:
        P.hull([hd + (x * s, y * s, 0.045 * s) for x in (-0.017, 0.017) for y in (0.01, -0.022)] + [hd + (0, -0.014 * s, 0.1 * s)], bc, ["head"])
    for sx in (-1, 1):
        eye(P, hd + (sx * 0.042 * s, 0.012 * s, 0.022 * s), 0.011 * s, (sx, 0.15, 0.5), ["head"])
    if o.get("comb"):
        P.hull([hd + (x * s, y * s, z * s) for x in (-0.006, 0.006) for y, z in ((0.045, 0.04), (0.075, 0.03), (0.07, -0.02), (0.08, 0.005), (0.04, -0.04))], C.RED, ["head"])
        P.hull([hd + (x * s, y * s, z * s) for x in (-0.006, 0.006) for y, z in ((-0.025, 0.05), (-0.065, 0.045), (-0.04, 0.03))], C.RED, ["head"])
    flyer = bool(o.get("span"))
    T = [R.H["tail"] + (x * s, y * s, z * s) for x, y, z in ((-0.05, 0.0 if flyer else 0.03, -0.13), (0.05, 0.0 if flyer else 0.03, -0.13),
                                                               (0.0, 0.006 if flyer else 0.05, -0.15))]
    base = R.H["tail"] + (0, 0, 0.02 * s)
    P.hull([base + (0.025 * s, 0, 0), base - (0.025 * s, 0, 0), base + (0, 0.006 * s, 0)] + [t + (0, 0.004 * s, 0) for t in T] + [t - (0, 0.004 * s, 0) for t in T], tc, ["tail"])
    W = R.part("wings")
    span = o.get("span", 0.0) * s
    for sx, sd in ((1, "l"), (-1, "r")):
        w0 = R.H[f"wing_{sd}"]
        out = np.array((sx, 0, 0))
        if flyer:
            pts = [w0 + (0.0, 0.0, 0.04 * s), w0 + (0, 0, -0.05 * s), w0 + (sx * span * 0.5, 0.01 * s, 0.03 * s), w0 + (sx * span * 0.95, -0.005 * s, -0.03 * s),
                   w0 + (sx * span * 0.75, -0.005 * s, -0.09 * s), w0 + (sx * span * 0.3, 0.0, -0.1 * s)]
            W.hull([p + (0, 0.006 * s, 0) for p in pts] + [p - (0, 0.006 * s, 0) for p in pts], wc, [f"wing_{sd}"])
            tip = [w0 + (sx * span * 0.8, 0.0, -0.01 * s), w0 + (sx * span * 1.0, 0.0, -0.035 * s), w0 + (sx * span * 0.8, 0.0, -0.08 * s)]
            W.hull([p + (0, 0.005 * s, 0) for p in tip] + [p - (0, 0.005 * s, 0) for p in tip], C.TRIM_DARK, [f"wing_{sd}"])
        else:
            pts = [w0 + (sx * 0.012 * s, 0.005 * s, 0.045 * s), w0 + (sx * 0.02 * s, -0.06 * s, 0.03 * s), w0 + (sx * 0.024 * s, -0.035 * s, -0.08 * s),
                   w0 + (sx * 0.018 * s, -0.06 * s, -0.15 * s), w0 + (sx * 0.015 * s, 0.0, -0.1 * s)]
            W.hull(pts + [p - out * 0.018 * s for p in pts], wc, [f"wing_{sd}"])
    G_ = R.part("legs")
    lc = o.get("legs", C.FIRE)
    for sx, sd in ((1, "l"), (-1, "r")):
        lg = R.H[f"leg_{sd}"]
        G, Cc = chain_rings([lg + (0, 0.03 * s, 0), lg, lg * (1, 0, 1) + (0, 0.012 * s, 0)], [(0, 0.026 * s, 0.028 * s), (1, 0.01 * s, 0.01 * s), (2, 0.0075 * s, 0.0075 * s)], 6)
        G_.grid(G, lambda cen, n, lg=lg: np.where(cen[:, 1] > lg[1] - 0.005 * s, col, lc), [f"leg_{sd}"], centers=Cc, cap0=True)
        f0 = lg * (1, 0, 1) + (0, 0.008 * s, 0)
        for a in (-30, 0, 30, 180):
            d = np.array((math.sin(math.radians(a)), 0, math.cos(math.radians(a))))
            L_ = 0.045 * s if a != 180 else 0.022 * s
            G, Cc = chain_rings([f0, f0 + d * L_ + (0, -0.006 * s, 0)], [(0, 0.006 * s, 0.005 * s), (1, 0.003 * s, 0.003 * s)], 5)
            G_.grid(G, lc, [f"leg_{sd}"], centers=Cc, cap1=True)
    return R.assemble()


# ---------------------------------------------------------------------------- fish
def fish(o, rng):
    s = o.get("size", 1.0)
    col, fin = o.get("color", C.STONE_LIGHT), o.get("fin", C.ACCENT)
    R = Rig([("body", None, (0, 0.0, 0.05 * s)), ("tail", "body", (0, 0.0, -0.06 * s))], {"body": (0, 0, -0.06 * s), "tail": (0, 0, -0.2 * s)})
    P = R.part("body")
    belly = C.FLOWER_WHITE if col != C.FLOWER_WHITE else C.CREAM
    spots = o.get("spots", col == C.FIRE)

    def fcol(cen, n):
        c0 = np.where(n[:, 1] < -0.4, belly, col)
        if spots:
            c0 = np.where((np.sin(cen[:, 2] / s * 70) * np.sin(cen[:, 1] / s * 60 + 1) > 0.5) & (cen[:, 2] < 0.1 * s) & (n[:, 1] > -0.4), C.FLOWER_WHITE, c0)
        else:
            c0 = np.where((np.abs(np.sin(cen[:, 2] / s * 40)) < 0.2) & (n[:, 1] > -0.4) & (cen[:, 2] < 0.09 * s), fin, c0)
        return c0
    axis_loft(P, (0, 0, 0), (0, 0, 1), (0, 1, 0), [
        (-0.17 * s, 0.006 * s, 0.012 * s, 0.012 * s), (-0.13 * s, 0.012 * s, 0.022 * s, 0.022 * s), (-0.06 * s, 0.024 * s, 0.045 * s, 0.042 * s),
        (0.02 * s, 0.032 * s, 0.06 * s, 0.055 * s), (0.09 * s, 0.028 * s, 0.045 * s, 0.045 * s, -0.004 * s), (0.135 * s, 0.018 * s, 0.025 * s, 0.026 * s, -0.008 * s),
        (0.155 * s, 0.008 * s, 0.01 * s, 0.012 * s, -0.01 * s)], fcol, ["body", "tail"], n=12, window=0.04 * s)
    for sx in (-1, 1):
        eye(P, (sx * 0.024 * s, 0.01 * s, 0.11 * s), 0.008 * s, (sx, 0.1, 0.4), ["body"])
        P.hull([(sx * 0.028 * s, -0.022 * s, 0.07 * s), (sx * 0.028 * s, -0.03 * s, 0.07 * s), (sx * 0.05 * s, -0.045 * s, 0.03 * s), (sx * 0.035 * s, -0.04 * s, 0.035 * s)], fin, ["body"])
    th = 0.003 * s
    P.hull([(x, y * s, z * s) for x in (-th, th) for y, z in ((0.055, 0.05), (0.09, -0.01), (0.05, -0.04))], fin, ["body"])
    P.hull([(x, y * s, z * s) for x in (-th, th) for y, z in ((-0.045, -0.02), (-0.065, -0.06), (-0.035, -0.08))], fin, ["tail"])
    P.hull([(x, y * s, z * s) for x in (-th, th) for y, z in ((0.006, -0.15), (0.06, -0.22), (0.0, -0.19), (-0.06, -0.22), (-0.006, -0.15))], fin, ["tail"])
    return R.assemble()


# ---------------------------------------------------------------------------- bat, spider, slime
def bat(o, rng):
    col, wing = o.get("color", C.TRIM_DARK), o.get("wing", C.SOIL_DARK)
    R = Rig([("body", None, (0, 1.6, 0)), ("wing_l", "body", (0.05, 1.63, 0)), ("wing_r", "body", (-0.05, 1.63, 0))],
            {"body": (0, 1.75, 0), "wing_l": (0.3, 1.66, 0), "wing_r": (-0.3, 1.66, 0)})
    P = R.part("body")
    axis_loft(P, (0, 1.53, 0), (0, 1, 0), (0, 0, 1), [(0.0, 0.015, 0.015, 0.015), (0.03, 0.04, 0.042, 0.045), (0.09, 0.05, 0.05, 0.055),
                                                  (0.14, 0.045, 0.045, 0.048), (0.17, 0.042, 0.045, 0.045), (0.21, 0.04, 0.045, 0.042), (0.235, 0.02, 0.02, 0.02)], col, ["body"], n=10)
    P.hull([(x, 1.68 + y, 0.05 + z) for x in (-0.018, 0.018) for y in (-0.015, 0.015) for z in (0.0, 0.025)] + [(0, 1.675, 0.088)], col, ["body"])
    for sx in (-1, 1):
        P.hull([(sx * 0.018, 1.75, 0.0), (sx * 0.045, 1.75, -0.005), (sx * 0.04, 1.82, -0.01), (sx * 0.03, 1.75, 0.012)], col, ["body"])
        eye(P, (sx * 0.02, 1.7, 0.045), 0.008, (sx * 0.3, 0.1, 1), ["body"], iris=C.LAVA, shine=False)
        P.hull([(sx * 0.008, 1.668, 0.07), (sx * 0.004, 1.668, 0.07), (sx * 0.006, 1.645, 0.072), (sx * 0.006, 1.668, 0.066)], C.FLOWER_WHITE, ["body"])
        P.hull([(sx * 0.02, 1.54, 0.0), (sx * 0.035, 1.54, 0.0), (sx * 0.03, 1.49, -0.01), (sx * 0.025, 1.54, 0.012)], col, ["body"])
    W = R.part("wings")
    for sx, sd in ((1, "l"), (-1, "r")):
        b = f"wing_{sd}"
        sh = R.H[b]
        el = sh + (sx * 0.15, 0.08, -0.01)
        wr = el + (sx * 0.1, -0.04, -0.01)
        G, Cc = chain_rings([sh, el, wr], [(0, 0.012, 0.012), (1, 0.009, 0.009), (2, 0.007, 0.007)], 6)
        W.grid(G, col, ["body", b], centers=Cc, cap1=True)
        tips = [wr + (sx * 0.16, 0.02, -0.02), wr + (sx * 0.13, -0.1, -0.03), wr + (sx * 0.04, -0.15, -0.03)]
        for t in tips:
            G, Cc = chain_rings([wr, t], [(0, 0.006, 0.006), (1, 0.0025, 0.0025)], 5)
            W.grid(G, col, [b], centers=Cc, cap1=True)
        hub = wr
        ring_pts = [el, tips[0], tips[1], tips[2], sh + (sx * 0.02, -0.11, -0.02), sh + (0, -0.02, -0.01)]
        for a_, b_ in zip(ring_pts[:-1], ring_pts[1:]):
            mid = (a_ + b_) / 2
            inset = mid + (hub - mid) * 0.22
            tri = [hub, a_, inset, b_]
            W.hull([p + (0, 0, 0.002) for p in tri] + [p - (0, 0, 0.002) for p in tri], wing, [b])
        W.hull([p + d for p in (sh, sh + (sx * 0.02, -0.11, -0.02), wr, el) for d in ((0, 0, 0.002), (0, 0, -0.002))], wing, [b])
    return R.assemble()


def spider(o, rng):
    s = o.get("size", 1.0)
    col = o.get("color", C.TRIM_DARK)
    spec = [("body", None, (0, 0.25 * s, 0))] + [(f"leg_{k}", "body", ((1 if k < 4 else -1) * 0.07 * s, 0.27 * s, (0.12 - (k % 4) * 0.075) * s)) for k in range(8)]
    tails = {"body": (0, 0.28 * s, -0.3 * s)}
    knees, feet = {}, {}
    for k in range(8):
        hp = np.array(spec[k + 1][2]); sx = 1 if k < 4 else -1; spread = 0.6 - (k % 4) * 0.4
        knees[k] = hp + (sx * 0.15 * s, 0.13 * s, spread * 0.1 * s)
        feet[k] = np.array((hp[0] + sx * 0.28 * s, 0.0, hp[2] + spread * 0.2 * s))
        tails[f"leg_{k}"] = feet[k]
    R = Rig(spec, tails)
    P = R.part("body")
    dark = C.SOIL_DARK if col != C.SOIL_DARK else C.TRIM_DARK
    mark = o.get("mark")

    def ab_col(cen, n):
        c0 = np.where((np.sin(cen[:, 2] / s * 55 + 1) > 0.7) & (n[:, 1] > -0.2), dark, col)
        if mark:
            c0 = np.where((np.abs(cen[:, 0]) < 0.05 * s) & (n[:, 1] > 0.4) & (cen[:, 2] < -0.1 * s) & (cen[:, 2] > -0.3 * s), mark, c0)
        return c0
    axis_loft(P, (0, 0.3 * s, -0.04 * s), _unit((0, 0.25, -1)), (0, 1, 0.25), [
        (0.0, 0.03 * s, 0.03 * s, 0.03 * s), (0.04 * s, 0.1 * s, 0.09 * s, 0.08 * s), (0.12 * s, 0.15 * s, 0.13 * s, 0.12 * s),
        (0.22 * s, 0.15 * s, 0.13 * s, 0.12 * s), (0.31 * s, 0.11 * s, 0.09 * s, 0.09 * s), (0.36 * s, 0.03 * s, 0.03 * s, 0.03 * s)], ab_col, ["body"], n=14)
    axis_loft(P, (0, 0.27 * s, -0.05 * s), (0, 0, 1), (0, 1, 0), [
        (0.0, 0.04 * s, 0.03 * s, 0.03 * s), (0.04 * s, 0.09 * s, 0.065 * s, 0.06 * s), (0.12 * s, 0.095 * s, 0.07 * s, 0.06 * s),
        (0.19 * s, 0.065 * s, 0.055 * s, 0.05 * s, 0.01 * s), (0.23 * s, 0.03 * s, 0.03 * s, 0.03 * s, 0.015 * s)], col, ["body"], n=12)
    for x, y, z, r in ((-0.022, 0.32, 0.165, 0.013), (0.022, 0.32, 0.165, 0.013), (-0.05, 0.305, 0.15, 0.009), (0.05, 0.305, 0.15, 0.009),
                       (-0.035, 0.33, 0.135, 0.008), (0.035, 0.33, 0.135, 0.008)):
        eye(P, (x * s, y * s, z * s), r * s, (x * 4, 0.6, 1), ["body"], iris=C.LAVA, shine=False)
    for sx in (-1, 1):
        G, Cc = chain_rings([(sx * 0.022 * s, 0.25 * s, 0.165 * s), (sx * 0.02 * s, 0.215 * s, 0.185 * s), (sx * 0.012 * s, 0.185 * s, 0.17 * s)],
                            [(0, 0.016 * s, 0.016 * s), (1, 0.01 * s, 0.01 * s), (2, 0.003 * s, 0.003 * s)], 6)
        P.grid(G, C.HAIR_BLACK, ["body"], centers=Cc, cap1=True)
    for k in range(8):
        hp = R.H[f"leg_{k}"]
        G, Cc = chain_rings([hp, knees[k], feet[k] + (0, 0.01 * s, 0)], [(0, 0.02 * s, 0.02 * s), (0.9, 0.015 * s, 0.015 * s), (1.1, 0.014 * s, 0.014 * s), (2, 0.004 * s, 0.004 * s)], 6, front=(0, 1, 0))
        P.grid(G, lambda cen, n, kk=knees[k]: np.where(np.linalg.norm(cen - kk, axis=1) < 0.03 * s, dark, col), [f"leg_{k}"], centers=Cc, cap0=True, cap1=True)
        P.mesh(icosphere(0.02 * s, 1, dark).move(*knees[k]), [f"leg_{k}"])
    return R.assemble()


def slime(o, rng):
    col = o.get("color", C.ACCENT)
    R = Rig([("body", None, (0, 0.0, 0))], {"body": (0, 0.5, 0)})
    P = R.part("body")
    G, Cc = [], []
    prof = [(0.0, 0.4, 0.42), (0.06, 0.45, 0.46), (0.16, 0.43, 0.43), (0.28, 0.36, 0.36), (0.38, 0.25, 0.25), (0.45, 0.12, 0.12), (0.48, 0.04, 0.04)]
    N = 16
    for k, (y, rx, rz) in enumerate(prof):
        a = np.arange(N) / N * TAU
        wob = 1 + (0.06 * np.sin(a * 3 + 1) if k < 2 else 0.0)
        G.append(np.stack([np.sin(a) * rx * wob, np.full(N, y), np.cos(a) * rz * wob], 1)); Cc.append((0, y, 0))
    P.grid(np.array(G), col, ["body"], centers=np.array(Cc), cap0=True, cap1=True)
    P.mesh(icosphere(0.07, 1, col).scale(1, 1.2, 1).move(0, 0.5, -0.04), ["body"])
    for sx in (-1, 1):
        P.hull(slab((sx * 0.13, 0.3, 0.335), (1, 0, 0), (0, 1, 0), 0.07, 0.085, (0, 0, 1), 0.03, 10), C.FLOWER_WHITE, ["body"])
        P.hull(slab((sx * 0.12, 0.29, 0.355), (1, 0, 0), (0, 1, 0), 0.035, 0.045, (0, 0, 1), 0.02, 8), C.HAIR_BLACK, ["body"])
        P.hull(slab((sx * 0.105, 0.315, 0.366), (1, 0, 0), (0, 1, 0), 0.012, 0.012, (0, 0, 1), 0.006, 5), C.FLOWER_WHITE, ["body"])
    P.hull(slab((0, 0.17, 0.425), (1, 0, 0), (0, 1, 0), 0.08, 0.03, (0, 0, 1), 0.02, 10), C.ACCENT_DARK, ["body"])
    P.hull(slab((-0.18, 0.4, 0.18), (1, 0, 0), (0, 0.7, 0.7), 0.06, 0.035, (0, 0.7, -0.7), 0.012, 8), C.FLOWER_WHITE, ["body"])
    return R.assemble()


# ---------------------------------------------------------------------------- hero yak
def _fur_col(main, shade, deep):
    def f(cen, n):
        ny = n[:, 1]
        return np.where(ny < -0.55, deep, np.where(ny < -0.05, shade, main))
    return f


def _lock(P, p, n, g, L, w, col, bones, rng, lift=1.0, curl=1.0):
    """One lock of fur as a small loft: a broad blade with a raised centre ridge (two lit halves),
    rooted under the skin at p, running along g and curling back towards the body at the tip."""
    n = _unit(n); g = _unit(g - n * (g @ n)); sd = _unit(np.cross(n, g))
    L *= rng.uniform(0.85, 1.15); w *= rng.uniform(0.85, 1.15)
    bend = rng.uniform(-0.25, 0.25)
    G, spine = [], []
    T = (0.0, 0.22, 0.45, 0.7, 0.88, 1.0)
    for t in T:
        lift_t = w * 0.32 * lift * math.sin(math.pi * min(t, 0.85) / 0.85 * 0.5) - curl * L * 0.22 * t * t
        c = p - n * w * 0.28 + g * L * t + n * (lift_t + w * 0.28 * (1 - (1 - t) ** 2)) + sd * bend * L * t * t * 0.4
        hw = w * 0.5 * max(1 - t ** 1.6, 0.0) * (1 + 0.25 * math.sin(math.pi * t))
        th = w * 0.3 * max(1 - t, 0.0) + 0.002
        bh = w * 0.08 * max(1 - t, 0.0) + 0.001
        if t == 1.0:
            hw = 0.002
        G.append([c + sd * hw, c + n * th, c - sd * hw, c - n * bh]); spine.append(c)
    P.grid(np.array(G), col, bones, closed=True, centers=np.array(spine), cap0=True, cap1=True)


def _bevel_box(c, hx, hy, hz, b):
    c = np.asarray(c, float); pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                q = c + (sx * hx, sy * hy, sz * hz)
                pts += [q - (sx * b, 0, 0), q - (0, sy * b, 0), q - (0, 0, sz * b)]
    return pts


def yak(o, rng):
    """Stylised hero yak, built like a sculpt: big pieces (fur capes, a flame-like crown, cheek wings,
    a long V beard) are melted into closed masses and thinned to large flat shards (lpk/fuse.py).
    Value plan: face, beard and crown brightest, body light blue-grey, legs darker. Slate-blue
    angular muzzle with sunk nostrils, slit eyes under a heavy brow, thick crescent horns, big
    embossed cowbells on turquoise straps, cloven hooves."""
    WHITE, MID, DARK = C.SNOW, C.FUR_MID, C.FUR_DARK
    BLUE, PERI, STRAP, GOLD, GOLD2 = C.NAVY, C.PERIWINKLE, C.TURQUOISE, C.GOLD, C.GOLD_DARK
    fur = WHITE
    lx, lz = 0.25, 0.3
    spec = [("body", None, (0, 0.72, 0)), ("neck", "body", (0, 0.86, 0.34)), ("head", "neck", (0, 0.82, 0.56)), ("tail", "body", (0, 0.9, -0.56))]
    tops, lows, feet = {}, {}, {}
    for sd in QUAD_LEGS:
        sx = 1 if sd[1] == "l" else -1
        z = -lz if sd[0] == "b" else lz
        tops[sd] = np.array((sx * lx, 0.46, z)); lows[sd] = np.array((sx * lx, 0.2, z + (-0.03 if sd[0] == "b" else 0.02))); feet[sd] = np.array((sx * lx, 0.0, z))
        spec.append((f"leg_{sd}", "body", tuple(tops[sd])))
    for sd in QUAD_LEGS:
        spec.append((f"leg_{sd}_lo", f"leg_{sd}", tuple(lows[sd])))
    tails = {"body": (0, 0.72, 0.5), "head": (0, 0.64, 0.92), "tail": (0, 0.55, -0.78)}
    for sd in QUAD_LEGS:
        tails[f"leg_{sd}_lo"] = feet[sd]
    R = Rig(spec, tails)
    P = R.part("fur", 2, 512); FF = R.part("facefur", 2, 512); LF = R.part("legfur", 2, 256)
    S = R.part("soft", 1, 512); H = R.part("hard", 0, 256)

    # --- body: hidden core + capes over a front-heavy ellipsoid, lower and behind the head
    c0 = np.array((0, 0.68, -0.08)); rx, ry, rz = 0.5, 0.36, 0.6

    def surf(s, a):
        f = 1 + 0.14 * s
        hump = 0.08 * math.exp(-((s - 0.35) / 0.35) ** 2)
        r = math.sqrt(max(1 - s * s, 0))
        q = c0 + (rx * f * r * math.sin(a), ry * f * r * math.cos(a) + hump * math.cos(a) ** 2, rz * s)
        n = _unit(((q[0] - c0[0]) / rx ** 2, (q[1] - c0[1]) / ry ** 2, (q[2] - c0[2]) / rz ** 2))
        return q, n

    core = [surf(s, a)[0] - surf(s, a)[1] * 0.05 for s in np.linspace(-0.95, 0.95, 9) for a in np.linspace(0, TAU, 12, endpoint=False)]
    P.hull(core, fur, ["body"])

    def tier(Pt, srf, s0, s1, A, off, ns, na, bones, tooth_a=0.34, tooth_s=0.12, front=False, thick=0.05, droop=0.0):
        """A thick cape of fur over a surface, bulging into clumps, free edges cut into big uneven teeth."""
        Go, Gi = [], []
        bump = rng.uniform(0.0, 0.05, na)
        bump[::2] *= 0.3
        for k, sv in enumerate(np.linspace(s1, s0, ns)):
            ro, ri = [], []
            for i, av in enumerate(np.linspace(-A, A, na)):
                side = i in (0, na - 1)
                aa, ss = av, sv
                tip = False
                if side:
                    big = k % 2 == 0
                    aa = av + (-1 if i == 0 else 1) * tooth_a * (rng.uniform(0.9, 1.6) if big else 0.15)
                    tip = big
                if k == ns - 1:
                    big = i % 2 == 0
                    ss = sv - tooth_s * (rng.uniform(0.9, 1.5) if big else 0.15); tip = tip or big
                if front and k == 0:
                    big = i % 2 == 0
                    ss = sv + tooth_s * (rng.uniform(0.9, 1.5) if big else 0.15); tip = tip or big
                q, n = srf(ss, aa)
                o_ = off + bump[i] * (0.6 + 0.4 * math.sin(k * 1.7 + i)) + (0.02 if tip else 0.0)
                if not front and k < 2:
                    o_ = (o_ - thick) * (0.15 if k == 0 else 0.7) + (thick if k else 0.0) * 0.5
                p_ = q + n * o_
                if tip and droop:
                    p_ = p_ + np.array((0, -droop, 0))
                ro.append(p_); ri.append(p_ - n * (0.012 if tip else thick))
            Go.append(ro); Gi.append(ri)
        Pt.solid(np.array(Go), np.array(Gi), fur, bones, closed=False)

    for A, off, s0, s1, na in ((2.55, 0.04, -0.9, 0.9, 13), (2.0, 0.08, -0.88, 0.88, 11), (1.4, 0.12, -0.85, 0.85, 9), (0.8, 0.16, -0.8, 0.8, 5)):
        tier(P, surf, s0, s1, A, off, 9, na, ["body"], tooth_a=0.55 if A > 2.4 else 0.42, tooth_s=0.16, droop=0.06)

    # --- mane over neck and shoulders, rising towards the head
    mc = np.array((0, 0.84, 0.3)); mrx, mry, mrz = 0.42, 0.36, 0.32

    def msurf(s_, a_):
        r = math.sqrt(max(1 - s_ * s_, 0))
        q = mc + (mrx * r * math.sin(a_), mry * r * math.cos(a_), mrz * s_)
        return q, _unit(((q[0] - mc[0]) / mrx ** 2, (q[1] - mc[1]) / mry ** 2, (q[2] - mc[2]) / mrz ** 2))

    tier(P, msurf, -0.75, 0.75, 2.5, 0.03, 7, 11, ["neck", "body"], tooth_a=0.55, tooth_s=0.2, droop=0.06)

    # --- head (its fur is a separate, brighter mass)
    hc = np.array((0, 0.8, 0.66)); hrx, hry, hrz = 0.25, 0.23, 0.21
    FF.hull([hc + _unit(v) * (hrx, hry, hrz) for v in rng.normal(size=(48, 3))], fur, ["head"])

    def hsurf(s_, a_):
        c = hc + (0, 0.05, -0.04); r = math.sqrt(max(1 - s_ * s_, 0))
        q = c + (0.28 * r * math.sin(a_), 0.25 * r * math.cos(a_), 0.24 * s_)
        return q, _unit(((q[0] - c[0]) / 0.28 ** 2, (q[1] - c[1]) / 0.25 ** 2, (q[2] - c[2]) / 0.24 ** 2))

    for side in (-1, 1):
        def half(s_, a_, side=side):
            return hsurf(s_, side * (0.55 + a_ * 0.5 + 0.5))
        tier(FF, half, -0.55, 0.62, 1.2, 0.03, 6, 5, ["head"], tooth_a=0.6, tooth_s=0.24, front=True, droop=0.07)
    # flame-like crown: big shards rising from the brow, swept up and back
    for x, h, w_, zz, lean in ((0.0, 0.5, 0.15, 0.66, 0.0), (-0.13, 0.36, 0.12, 0.62, -0.25), (0.13, 0.38, 0.12, 0.62, 0.25),
                               (-0.07, 0.3, 0.12, 0.52, -0.12), (0.08, 0.32, 0.12, 0.5, 0.15), (0.0, 0.28, 0.13, 0.42, 0.0)):
        b0 = np.array((x, 0.98, zz))
        tipp = b0 + (lean * h, h, -h * 0.5)
        mid = b0 + (lean * h * 0.4, h * 0.5, w_ * 0.5)
        FF.hull([b0 + (dx, 0, dz) for dx in (-w_, w_) for dz in (-w_ * 0.8, w_ * 0.8)] + [tipp, mid, b0 + (lean * h * 0.3, h * 0.45, -w_ * 0.9)], fur, ["head"])
    # cheek wings flaring out under the horns, pointing down and out
    for sx in (-1, 1):
        for dy, out, dn, wz in ((0.02, 0.24, 0.14, 0.07), (-0.08, 0.2, 0.22, 0.06), (-0.16, 0.12, 0.24, 0.05)):
            r0 = hc + (sx * 0.19, -0.04 + dy, 0.07)
            FF.hull([r0 + (0, 0.06, wz), r0 + (0, 0.06, -0.07), r0 + (0, -0.06, wz), r0 + (-sx * 0.05, -0.02, 0.0),
                     r0 + (sx * out, -dn, 0.0), r0 + (sx * out * 0.55, -dn * 0.4, wz * 0.8)], fur, ["head"])
    # beard: a long white V of wedges, the middle one longest
    mz = np.array((0, 0.63, 0.9))
    for x, tip_y, w_ in ((-0.16, 0.38, 0.085), (-0.085, 0.28, 0.09), (0.0, 0.17, 0.11), (0.085, 0.28, 0.09), (0.16, 0.38, 0.085)):
        top = mz + (x, -0.1, -0.03)
        tip = np.array((x * 1.1, tip_y, top[2] + 0.03))
        FF.hull([top + (-w_, 0.04, 0.0), top + (w_, 0.04, 0.0), top + (0, 0.04, -0.09), top + (-w_ * 0.8, -0.06, 0.04), top + (w_ * 0.8, -0.06, 0.04),
                 tip, (top + tip) / 2 + (0, 0, 0.045)], fur, ["head"])
    # heavy brow ridge overhanging the eyes, sloping down to the nose
    for sx in (-1, 1):
        ec = np.array((sx * 0.125, 0.81, 0.83))
        FF.hull([ec + (sx * 0.09, 0.085, -0.03), ec + (-sx * 0.075, 0.03, 0.035), ec + (sx * 0.095, 0.035, 0.05), ec + (-sx * 0.07, 0.0, 0.06),
                 ec + (sx * 0.085, 0.075, -0.08), ec + (-sx * 0.07, 0.03, -0.06)], fur, ["head"])
        # angry almond eye just above the muzzle, tucked under the brow
        ep = np.array((sx * 0.125, 0.795, 0.845))
        out = _unit((sx * 0.35, 0.05, 1))
        u = _unit(np.array((sx * 1.0, 0.32, 0)) - out * (out @ np.array((sx * 1.0, 0.32, 0))))
        v = _unit(np.cross(out, u))
        H.hull(slab(ep, u, v, 0.05, 0.024, out, 0.024, 8), C.HAIR_BLACK, ["head"])
        H.hull(slab(ep + u * 0.018 + v * 0.008 + out * 0.012, u, v, 0.009, 0.007, out, 0.006, 5), C.SNOW, ["head"])

    # --- muzzle: an angular trapezoid block, narrower on top, sunk nostrils with a rim above
    rings, cs = [], []
    for dz, hw, up, dn, dy in ((-0.2, 0.14, 0.1, 0.09, 0.02), (-0.08, 0.17, 0.105, 0.1, 0.0), (0.02, 0.178, 0.104, 0.105, -0.005),
                               (0.065, 0.168, 0.096, 0.098, -0.008), (0.085, 0.148, 0.084, 0.086, -0.008)):
        c = mz + (0, dy, dz); ring = []
        for j in range(8):
            a = TAU * (j + 0.5) / 8
            ca, sa = math.cos(a), math.sin(a)
            wtop = hw * (0.82 if sa > 0 else 1.0)
            ring.append(c + (wtop * math.copysign(abs(ca) ** 0.5, ca), (up if sa > 0 else dn) * math.copysign(abs(sa) ** 0.5, sa), 0))
        rings.append(ring); cs.append(c)
    H.grid(np.array(rings), PERI, ["head"], centers=np.array(cs), cap0=True, cap1=False)
    H.hull(list(rings[-1]) + list(rings[-2]) + [cs[-1] + (0, 0, 0.004)], PERI, ["head"])
    H.hull(_bevel_box(mz + (0, 0.1, -0.12), 0.075, 0.05, 0.08, 0.02) + [mz + (0, 0.17, -0.17)], PERI, ["head"])
    for sx in (-1, 1):
        # nostrils: dark slots sunk into the front, a lit lip of the muzzle overhanging each
        nc = mz + (sx * 0.065, -0.012, 0.086)
        ang = -0.2
        uu = (math.cos(ang) * sx, math.sin(ang), 0); vv = (-math.sin(ang) * sx, math.cos(ang), 0)
        H.hull(slab(nc, uu, vv, 0.034, 0.024, (sx * 0.08, 0, 1), 0.01, 8), C.HAIR_BLACK, ["head"])
        H.hull(slab(nc + np.array(vv) * 0.026 + (0, 0, 0.006), uu, vv, 0.048, 0.01, (sx * 0.08, 0.4, 1), 0.016, 4), PERI, ["head"])

    # --- horns: thick, chunky crescents, tips turning in
    for sx in (-1, 1):
        pts = [(sx * 0.16, 0.88, 0.62), (sx * 0.35, 0.85, 0.62), (sx * 0.51, 0.89, 0.6), (sx * 0.6, 1.01, 0.58),
               (sx * 0.59, 1.15, 0.56), (sx * 0.51, 1.26, 0.56), (sx * 0.41, 1.31, 0.57)]
        G, Cc = chain_rings(pts, [(0, 0.135, 0.1), (1, 0.13, 0.098), (2, 0.12, 0.09), (3, 0.104, 0.08), (4, 0.083, 0.064), (5, 0.052, 0.042), (6, 0.008, 0.008)], 7, front=(0, 0, 1))
        H.grid(G, BLUE, ["head"], centers=Cc, cap0=True, cap1=True)
        hp = np.array((sx * 0.42, 0.865, 0.61))
        zf, zb = hp[2] + 0.11, hp[2] - 0.11
        band = lambda pts: S.hull(pts, STRAP, ["head"])
        for (y0, y1, z0, z1) in ((0.12, 0.145, zb, zf),            # over the top of the horn
                                 (-0.27, 0.145, zf - 0.018, zf),    # down the front to the ring
                                 (-0.02, 0.145, zb, zb + 0.018)):   # a short tail at the back
            band([np.array((hp[0] + dx, hp[1] + y, z)) for dx in (-0.04, 0.04) for y in (y0, y1) for z in (z0, z1)])
        ring = lathe([(0.06 + 0.02 * math.cos(t), 0.02 * math.sin(t)) for t in np.linspace(-math.pi, math.pi, 7)][::-1], 12, STRAP)
        if ring.volume() < 0:
            ring.f = ring.f[:, ::-1]
        S.mesh(ring.rot("z", 90).move(*(hp + (0, -0.3, 0.1))), ["head"])
        # big cowbell: truncated cone, rolled lip, dark mouth, deep key-pattern relief on the front
        k = 1.0
        bt = hp + (0, -0.34, 0.1)
        prof = [(0.0, -0.3), (0.152, -0.31), (0.19, -0.33), (0.213, -0.335), (0.222, -0.318), (0.205, -0.3), (0.172, -0.18), (0.14, -0.04), (0.12, 0.0), (0.0, 0.0)]
        prof = [(r * k, y * k) for r, y in prof]
        bell = lathe(prof, 18, GOLD)
        if bell.volume() < 0:
            bell.f = bell.f[:, ::-1]
        bell = bell.paint(lambda nn, cen: C.TRIM_DARK if cen[1] < -0.302 * k and math.hypot(cen[0], cen[2]) < 0.19 * k else None)
        S.mesh(bell.move(*bt), ["head"])
        band = lathe([(0.2 * k, -0.288 * k), (0.206 * k, -0.274 * k), (0.2 * k, -0.26 * k)], 18, GOLD2)
        S.mesh(band.move(*bt), ["head"])
        a_ = math.atan2(0.8, sx * 0.6)
        rad = np.array((math.cos(a_), 0, math.sin(a_))); tan = np.array((-math.sin(a_), 0, math.cos(a_))); up_ = np.array((0, 1.0, 0))

        def plate(u0, u1, v0, v1, d=0.011, col=GOLD):
            ym = -0.16 * k + (v0 + v1) / 2
            r0 = (0.155 + 0.035 * ((0.16 * k - (v0 + v1) / 2 * 0) / (0.3 * k)) ) * k
            c = bt + rad * (float(np.interp(ym, [-0.3 * k, -0.04 * k], [0.205 * k, 0.14 * k])) - 0.006) + up_ * (-0.16 * k)
            S.hull([c + tan * u + up_ * v + rad * dd for u in (u0, u1) for v in (v0, v1) for dd in (-0.01, d)], col, ["head"])
        P2 = 0.085
        for u0, u1, v0, v1 in ((-P2, P2, P2 - 0.02, P2), (-P2, P2, -P2, -P2 + 0.02), (-P2, -P2 + 0.02, -P2, P2), (P2 - 0.02, P2, -P2, P2),
                               (-0.048, 0.048, 0.034, 0.05), (0.032, 0.048, -0.048, 0.05), (-0.048, 0.0, -0.048, -0.032), (-0.048, -0.032, -0.048, 0.034),
                               (-0.016, 0.0, -0.016, 0.034)):
            plate(u0, u1, v0, v1)
        S.mesh(icosphere(0.062, 1, STRAP).scale(1, 1.5, 1).move(*(bt + (0, -0.37, 0))), ["head"])
        S.hull([bt + (dx, y, dz) for dx in (-0.016, 0.016) for dz in (-0.016, 0.016) for y in (-0.06, -0.32)], STRAP, ["head"])

    # --- stubby legs, fur skirts down to the hooves, cloven hooves
    for sd in QUAD_LEGS:
        lb = [f"leg_{sd}", f"leg_{sd}_lo"]
        G, Cc = chain_rings([tops[sd], lows[sd], feet[sd] + (0, 0.1, 0)], [(0, 0.1, 0.1), (1, 0.09, 0.09), (2, 0.085, 0.085)], 8, front=(0, 0, 1))
        LF.grid(G, fur, lb, centers=Cc, cap0=True, cap1=True)
        cx, cz = tops[sd][0], tops[sd][2]
        Go, Gi = [], []
        for k_, (y, r) in enumerate(((0.46, 0.13), (0.36, 0.14), (0.26, 0.15), (0.17, 0.158))):
            ro, ri = [], []
            for j in range(8):
                a_ = TAU * j / 8
                d = np.array((math.cos(a_), 0, math.sin(a_)))
                tooth = k_ == 3 and j % 2 == 0
                yy = y - (0.08 if tooth else 0.0) + (0.012 if j % 2 else 0.0) * (k_ < 3)
                rr = r + (0.025 if tooth else 0.0) + (0.014 if j % 2 else 0.0)
                ro.append(np.array((cx, yy, cz)) + d * rr); ri.append(np.array((cx, yy, cz)) + d * (rr - (0.012 if tooth else 0.045)))
            Go.append(ro); Gi.append(ri)
        LF.solid(np.array(Go), np.array(Gi), fur, lb, closed=True)
        f = feet[sd]
        for tx in (-1, 1):
            c = f + (tx * 0.057, 0.0, 0.02)
            H.hull([c + (dx, 0.0, dz) for dx in (-0.062, 0.062) for dz in (-0.1, 0.11)] + [c + (tx * 0.014 + dx, 0.0, 0.14) for dx in (-0.03, 0.03)] +
                   [c + (dx, 0.15, dz) for dx in (-0.045, 0.045) for dz in (-0.08, 0.07)], BLUE, [f"leg_{sd}_lo"])

    # --- tail tuft
    tb = np.array((0, 0.9, -0.62))
    for x in (-0.06, 0.06, 0.0):
        b0 = tb + (x, 0, 0)
        P.hull([b0 + (dx, dy, 0) for dx in (-0.06, 0.06) for dy in (-0.05, 0.05)] + [b0 + (x, -0.42, -0.18), b0 + (0, -0.2, -0.12)], fur, ["tail"])

    # --- melt each fur group into one mass, thin it to big flat shards, then paint values
    legs_all = [f"leg_{sd}" for sd in QUAD_LEGS] + [f"leg_{sd}_lo" for sd in QUAD_LEGS]
    groups = (("fur", 1800, ["body", "neck", "tail"] + [f"leg_{sd}" for sd in QUAD_LEGS], (MID, MID, DARK)),
              ("facefur", 1100, ["head", "neck"], (WHITE, WHITE, MID)),
              ("legfur", 700, legs_all, (MID, DARK, DARK)))
    for name, budget, bones, (top_c, side_c, low_c) in groups:
        out = fuse(R.parts[name].mesh_only(), voxel=0.012, tris=budget, planar=math.radians(7))
        if out is None:
            continue
        V, F = out
        t = V[F]
        nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ny = nrm[:, 1] / (np.linalg.norm(nrm, axis=1) + 1e-12)
        col = np.where(ny > 0.45, top_c, np.where(ny < -0.35, low_c, side_c))
        if name == "fur":           # the crest of the back catches the light
            col = np.where((ny > 0.75) & (t.mean(1)[:, 1] > 1.0), WHITE, col)
        NP = Part(R.skel)
        NP.mesh(Mesh(V, F, col), bones, window=0.08)
        R.parts[name] = NP
    return R.assemble()
