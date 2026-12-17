"""People built from ring lofts (v3 figures).

Realistic proportions (1.78 m adult). The body is a stack of measured cross-sections: torso
stations from crotch to neck, limb stations from shoulder to wrist and hip to ankle, a head of 12
rings. Every surface is rows of clean quads. Clothes are the same stations with ease (allowance)
on top and a rim at every open end, so sleeves, hems and collars have real thickness; skin hidden
under clothes is not built at all. Face details are small convex solids (nose, lids, eyes, brows,
lips, ears). Hair, beards and hoods are shells over the head surface with a hairline that runs
round the face; hats are lathes. Smooth two-bone weights from joint windows, on the 16-joint rig
of the earlier figures, so every clip applies. Held items stay crisp meshes on the hand bones.
"""
from __future__ import annotations
import math
import numpy as np

from .palette import C
from .geo import lathe, cylinder, icosphere
from .loft import Part, Skel, ring_xz, chain_rings, frame, lerp, TAU
from . import characters as K

SKELETON = [  # name, parent, head
    ("hips", None, (0, 0.96, 0)), ("spine", "hips", (0, 1.09, 0)), ("chest", "spine", (0, 1.28, 0)),
    ("head", "chest", (0, 1.535, 0.0)),
    ("upperarm_l", "chest", (0.185, 1.435, -0.01)), ("forearm_l", "upperarm_l", (0.215, 1.155, -0.025)), ("hand_l", "forearm_l", (0.235, 0.915, -0.005)),
    ("upperarm_r", "chest", (-0.185, 1.435, -0.01)), ("forearm_r", "upperarm_r", (-0.215, 1.155, -0.025)), ("hand_r", "forearm_r", (-0.235, 0.915, -0.005)),
    ("thigh_l", "hips", (0.095, 0.925, 0)), ("shin_l", "thigh_l", (0.1, 0.515, 0.012)), ("foot_l", "shin_l", (0.105, 0.085, -0.015)),
    ("thigh_r", "hips", (-0.095, 0.925, 0)), ("shin_r", "thigh_r", (-0.1, 0.515, 0.012)), ("foot_r", "shin_r", (-0.105, 0.085, -0.015)),
]
NAMES = [n for n, _, _ in SKELETON]
PARENT = {n: p for n, p, _ in SKELETON}
HEAD = {n: np.array(h, float) for n, _, h in SKELETON}
LIPS = {C.SKIN_LIGHT: C.SKIN_MID, C.SKIN_MID: C.SKIN_TAN, C.SKIN_TAN: C.SKIN_DARK, C.SKIN_DARK: C.TRIM_DARK}
SIDES = ((1, "l"), (-1, "r"))

# torso stations: y, half width, front depth, back depth, z centre
TORSO = np.array([
    (0.835, 0.06, 0.045, 0.05, -0.012), (0.87, 0.128, 0.072, 0.09, -0.014), (0.92, 0.153, 0.083, 0.104, -0.012),
    (0.98, 0.157, 0.087, 0.099, -0.007), (1.04, 0.148, 0.088, 0.088, 0.0), (1.10, 0.137, 0.088, 0.083, 0.004),
    (1.17, 0.142, 0.094, 0.085, 0.004), (1.24, 0.153, 0.102, 0.089, 0.0), (1.31, 0.163, 0.104, 0.092, -0.004),
    (1.37, 0.17, 0.094, 0.092, -0.008), (1.415, 0.172, 0.08, 0.088, -0.012), (1.445, 0.15, 0.066, 0.076, -0.014),
    (1.468, 0.1, 0.058, 0.064, -0.014), (1.482, 0.064, 0.054, 0.058, -0.012),
])
TY = TORSO[:, 0]
FEM = {  # y -> (width, front-depth add, back factor)
    0.87: (1.1, 0.0, 1.08), 0.92: (1.12, 0.0, 1.1), 0.98: (1.1, 0.0, 1.06), 1.04: (1.0, 0.0, 1.0), 1.10: (0.86, 0.0, 0.95),
    1.17: (0.87, 0.012, 0.95), 1.24: (0.9, 0.032, 0.95), 1.31: (0.9, 0.03, 0.95), 1.37: (0.88, 0.006, 0.95),
    1.415: (0.88, 0.0, 0.95), 1.445: (0.88, 0.0, 0.95), 1.468: (0.9, 0.0, 0.95),
}

# head stations relative to the head centre: dy, half width, front depth, back depth, z centre
HEADST = np.array([
    (-0.118, 0.02, 0.016, 0.014, 0.052), (-0.108, 0.04, 0.03, 0.028, 0.048), (-0.088, 0.058, 0.046, 0.05, 0.03),
    (-0.065, 0.067, 0.061, 0.07, 0.018), (-0.04, 0.074, 0.072, 0.08, 0.008), (-0.012, 0.079, 0.08, 0.088, 0.0),
    (0.015, 0.082, 0.082, 0.095, -0.004), (0.045, 0.081, 0.078, 0.098, -0.008), (0.075, 0.074, 0.066, 0.092, -0.012),
    (0.10, 0.064, 0.054, 0.078, -0.014), (0.115, 0.047, 0.04, 0.058, -0.014), (0.124, 0.025, 0.02, 0.031, -0.014),
    (0.128, 0.0, 0.0, 0.0, -0.014),
])
HEX = 2.3          # head superellipse exponent
TEX = 2.5          # torso exponent

ARM_ST = [  # u (segments from shoulder), side, front, back radius
    (-0.11, 0.024, 0.026), (-0.05, 0.043, 0.047), (0.06, 0.05, 0.053), (0.25, 0.047, 0.05), (0.5, 0.043, 0.045),
    (0.85, 0.036, 0.038), (1.0, 0.034, 0.036), (1.15, 0.037, 0.04), (1.4, 0.035, 0.036), (1.75, 0.028, 0.026), (2.03, 0.025, 0.021),
]
LEG_ST = [
    (-0.12, 0.082, 0.085, 0.09), (0.0, 0.086, 0.088, 0.093), (0.3, 0.077, 0.08, 0.083), (0.65, 0.06, 0.062, 0.06),
    (0.92, 0.05, 0.053, 0.05), (1.0, 0.049, 0.054, 0.05), (1.12, 0.05, 0.05, 0.062), (1.3, 0.05, 0.047, 0.064),
    (1.6, 0.04, 0.039, 0.045), (1.88, 0.032, 0.033, 0.034), (2.02, 0.03, 0.034, 0.036),
]
FOOT_ST = [  # dz from ankle, half width, half height
    (-0.068, 0.024, 0.024), (-0.05, 0.033, 0.038), (-0.015, 0.036, 0.05), (0.035, 0.04, 0.04),
    (0.09, 0.043, 0.027), (0.135, 0.04, 0.019), (0.162, 0.026, 0.012),
]

TORSO_B = ["hips", "spine", "chest"]
HEAD_B = ["head"]


def ARM_B(sd):
    return ["chest", f"upperarm_{sd}", f"forearm_{sd}", f"hand_{sd}"]


def LEG_B(sd):
    return ["hips", f"thigh_{sd}", f"shin_{sd}", f"foot_{sd}"]


class Fig:
    def __init__(self, o):
        self.o = o
        self.fem = o.get("female", False)
        self.bulk = o.get("bulk", 1.0)
        self.belly = float(bool(o.get("belly")))
        self.sw = (0.9 if self.fem else 1.0) * (1 + (self.bulk - 1) * 0.6)
        self.ar = (0.9 if self.fem else 1.0) * (1 + (self.bulk - 1) * 0.5)
        self.lr = (1.04 if self.fem else 1.0) * (1 + (self.bulk - 1) * 0.5)
        self.k = 0.95 if self.fem else 1.0                  # head width
        self.H = {}
        lw = 1 + (self.bulk - 1) * 0.35
        for n, h in HEAD.items():
            h = h.copy()
            kind = n.split("_")[0]
            if kind in ("upperarm", "forearm", "hand"):
                h[0] *= max(self.sw, 0.97)
                h[0] += np.sign(h[0]) * {"upperarm": 0.0, "forearm": 0.012, "hand": 0.03}[kind]   # slight A-pose
            elif kind in ("thigh", "shin", "foot"):
                h[0] *= lw
            self.H[n] = h
        self.c = np.array((0, 1.655, 0.0))
        tails = {"head": self.c + (0, 0.14, 0)}
        for s, sd in SIDES:
            d = self.H[f"hand_{sd}"] - self.H[f"forearm_{sd}"]
            tails[f"hand_{sd}"] = self.H[f"hand_{sd}"] + d / np.linalg.norm(d) * 0.18
            tails[f"foot_{sd}"] = self.H[f"foot_{sd}"] + (0, -0.07, 0.15)
        self.skel = Skel([(n, p, self.H[n]) for n, p, _ in SKELETON], tails)
        self.parts = {}
        self.cover = {"torso": [], "arm_l": [], "arm_r": [], "leg_l": [], "leg_r": [], "feet": False}
        self.acc = K.Body(SKELETON)
        self.skirt = None            # (top, bottom, flare) once a skirt is worn

    def part(self, name):
        if name not in self.parts:
            self.parts[name] = Part(self.skel)
        return self.parts[name]

    # -- torso profile ----------------------------------------------------
    def torso_at(self, y, ease=0.0):
        rx = np.interp(y, TY, TORSO[:, 1]); rf = np.interp(y, TY, TORSO[:, 2])
        rb = np.interp(y, TY, TORSO[:, 3]); zc = np.interp(y, TY, TORSO[:, 4])
        if self.fem:
            ky = sorted(FEM)
            rx *= np.interp(y, ky, [FEM[q][0] for q in ky])
            rf += np.interp(y, ky, [FEM[q][1] for q in ky])
            rb *= np.interp(y, ky, [FEM[q][2] for q in ky])
        b = self.bulk - 1
        rx *= 1 + b * (0.6 if y > 1.2 else 0.42)
        rf *= 1 + b * 0.35; rb *= 1 + b * 0.35
        if self.belly:
            rf += 0.045 * math.exp(-((y - 1.1) / 0.07) ** 2)
            rx += 0.012 * math.exp(-((y - 1.08) / 0.08) ** 2)
        return rx + ease, rf + ease, rb + ease, zc

    def torso_grid(self, ys, ease=0.0, n=16, arc=None):
        G, Cc = [], []
        for y in ys:
            rx, rf, rb, zc = self.torso_at(y, ease if not callable(ease) else ease(y))
            if arc is None:
                p, _ = ring_xz(n, rx, rf, rb, TEX, zc)
            else:
                a0 = arc(y)
                p, _ = ring_xz(n, rx, rf, rb, TEX, zc, a0=a0, a1=TAU - a0, closed=False)
            G.append(np.stack([p[:, 0], np.full(len(p), y), p[:, 1]], 1))
            Cc.append((0, y, zc))
        return np.array(G), np.array(Cc)

    def torso_front(self, y, x, ease=0.0):
        rx, rf, rb, zc = self.torso_at(y, ease)
        t = min(abs(x) / rx, 0.999)
        return zc + rf * (1 - t ** TEX) ** (1 / TEX)

    def torso_back(self, y, x, ease=0.0):
        rx, rf, rb, zc = self.torso_at(y, ease)
        t = min(abs(x) / rx, 0.999)
        return -zc + rb * (1 - t ** TEX) ** (1 / TEX)

    # -- limbs ------------------------------------------------------------
    def arm_chain(self, sd):
        return [self.H[f"upperarm_{sd}"], self.H[f"forearm_{sd}"], self.H[f"hand_{sd}"]]

    def leg_chain(self, sd):
        return [self.H[f"thigh_{sd}"], self.H[f"shin_{sd}"], self.H[f"foot_{sd}"]]

    def arm_st(self, ease=0.0, u0=-9, u1=9, k=None):
        k = self.ar if k is None else k
        return [(u, rs * k + ease, rf * k + ease) for u, rs, rf in ARM_ST if u0 - 1e-6 <= u <= u1 + 1e-6]

    def leg_st(self, ease=0.0, u0=-9, u1=9, straight=None):
        out = []
        for u, rs, rf, rb in LEG_ST:
            if not (u0 - 1e-6 <= u <= u1 + 1e-6):
                continue
            rs, rf, rb = rs * self.lr, rf * self.lr, rb * self.lr
            if straight is not None and u > 0.95:
                rs, rf, rb = max(rs, straight), max(rf, straight), max(rb, straight)
            out.append((u, rs + ease, rf + ease, rb + ease))
        return out

    # -- head profile -----------------------------------------------------
    def head_at(self, dy):
        dy = float(np.clip(dy, HEADST[0, 0], HEADST[-1, 0]))
        r = [np.interp(dy, HEADST[:, 0], HEADST[:, i]) for i in range(1, 5)]
        rx = r[0] * self.k
        jaw = self.o.get("jaw", 1.0)
        if jaw != 1.0:
            rx *= 1 + (jaw - 1) * math.exp(-((dy + 0.075) / 0.03) ** 2)
        return rx, r[1], r[2], r[3]

    def head_pt(self, dy, a, ease=0.0):
        """Point on the head surface at height dy (from the head centre) and angle a (0 = front)."""
        rx, rf, rb, zc = self.head_at(dy)
        s, c = math.sin(a), math.cos(a)
        e = 2.0 / HEX
        x = rx * math.copysign(abs(s) ** e, s)
        z = (rf if c >= 0 else rb) * math.copysign(abs(c) ** e, c) + zc
        p = self.c + (x, dy, z)
        if ease:
            d = p - (self.c + (0, -0.01, -0.005))
            p = p + d / (np.linalg.norm(d) + 1e-9) * ease
        return p

    def face_z(self, dy, x):
        rx, rf, rb, zc = self.head_at(dy)
        t = min(abs(x) / max(rx, 1e-6), 0.999)
        return self.c[2] + zc + rf * (1 - t ** HEX) ** (1 / HEX)


# ---------------------------------------------------------------------------- helpers
def _runs(params, covers, margin):
    """Split a station list into runs of bands that are not hidden under clothes."""
    keep = []
    for i in range(len(params) - 1):
        a, b = params[i], params[i + 1]
        hid = any(c0 + margin <= a and b <= c1 - margin for c0, c1 in covers)
        keep.append(not hid)
    runs, cur = [], None
    for i, k in enumerate(keep):
        if k:
            cur = [i, i + 1] if cur is None else [cur[0], i + 1]
        else:
            if cur:
                runs.append(cur); cur = None
    if cur:
        runs.append(cur)
    return runs


def _ellipse_pts(c, u, v, ru, rv, n, z_off=None):
    a = np.arange(n) / n * TAU
    return np.array([c + u * ru * math.cos(t) + v * rv * math.sin(t) for t in a])


def _slab(center, u, v, w, ru, rv, depth, n=8):
    """Points of a flat elliptic slab: n around, front and back faces (for hull)."""
    c = np.asarray(center, float)
    P = _ellipse_pts(c, u, v, ru, rv, n)
    return np.vstack([P + w * depth / 2, P - w * depth / 2])


def _shell(F, part, color, bones, dys_fn, angles, ease_out, ease_in=0.001, closed=False, rim=None, ends=(True, True)):
    """Shell over the head: rows from dys_fn(a) -> list of dy per angle."""
    rows = None
    cols_out, cols_in = [], []
    for a in angles:
        dys = dys_fn(a)
        eo = [ease_out(dy, a) if callable(ease_out) else ease_out for dy in dys]
        cols_out.append([F.head_pt(dy, a, e) for dy, e in zip(dys, eo)])
        cols_in.append([F.head_pt(dy, a, ease_in) for dy in dys])
    Go = np.array(cols_out).transpose(1, 0, 2)
    Gi = np.array(cols_in).transpose(1, 0, 2)
    part.solid(Go, Gi, color, bones, closed=closed, rim_color=rim, ends=ends)


# ---------------------------------------------------------------------------- body (skin)
def body(F):
    o = F.o; sk = o.get("skin", C.SKIN_MID)
    P = F.part("skin")
    # torso: only the bands not covered by clothes
    ys = list(TY)
    for r0, r1 in _runs(ys, F.cover["torso"], 0.012):
        sub = ys[r0:r1 + 1]
        G, Cc = F.torso_grid(sub, 0.0, 16)
        P.grid(G, sk, TORSO_B, centers=Cc, cap0=(r0 == 0), window=0.07)
    # neck
    nr = 0.056 if not F.fem else 0.047
    nr *= 1 + (F.bulk - 1) * 0.5
    G, Cc = chain_rings([(0, 1.44, -0.014), (0, 1.62, -0.004)], [(0.0, nr, nr * 0.95, nr), (0.55, nr * 0.95, nr * 0.92, nr * 0.95), (1.0, nr * 0.92, nr * 0.9)], 10, front=(0, 0, 1))
    P.grid(G, sk, ["chest", "head"], centers=Cc, window=0.05)
    for s, sd in SIDES:
        st = F.arm_st()
        us = [x[0] for x in st]
        for r0, r1 in _runs(us, F.cover[f"arm_{sd}"], 0.03):
            G, Cc = chain_rings(F.arm_chain(sd), st[r0:r1 + 1], 10)
            P.grid(G, sk, ARM_B(sd), centers=Cc, cap0=(r0 == 0), window=0.06)
        hand(F, F.part("hands"), s, sd, o.get("gloves", sk))
        st = F.leg_st()
        us = [x[0] for x in st]
        for r0, r1 in _runs(us, F.cover[f"leg_{sd}"], 0.03):
            G, Cc = chain_rings(F.leg_chain(sd), st[r0:r1 + 1], 10)
            P.grid(G, sk, LEG_B(sd), centers=Cc, window=0.08)
        if not F.cover["feet"]:
            foot(F, P, sd, sk)


def foot(F, P, sd, col, ease=0.0, sole=None, stations=None):
    an = F.H[f"foot_{sd}"]
    G, Cc = [], []
    for dz, w, h in (stations or FOOT_ST):
        w, h = w + ease, h + ease
        cy = h + 0.001
        p, _ = ring_xz(8, w, h, h, 2.6, 0.0, 0.5)
        # ring in the x/y plane: x = side, z-of-profile = up
        G.append(np.stack([an[0] + p[:, 0], cy + p[:, 1], np.full(len(p), an[2] + dz)], 1))
        Cc.append((an[0], cy, an[2] + dz))
    color = col if sole is None else (lambda cen, n, col=col, sole=sole: np.where(cen[:, 1] < 0.011 + 0.0 * ease, sole, col))
    P.grid(np.array(G), color, [f"shin_{sd}", f"foot_{sd}"], centers=np.array(Cc), cap0=True, cap1=True, window=0.04)


def hand(F, P, s, sd, col):
    wr = F.H[f"hand_{sd}"]
    d = wr - F.H[f"forearm_{sd}"]; d = d / np.linalg.norm(d)
    side, fr = frame(d, (0, 0, 1))                    # fr ~ +z: palm width, side ~ x: thickness
    inward = np.array((-s, 0.0, 0.0))
    bones = [f"forearm_{sd}", f"hand_{sd}"]
    k = F.ar
    st = [(-0.012, 0.013, 0.02), (0.02, 0.016, 0.03), (0.055, 0.016, 0.036), (0.082, 0.013, 0.034)]
    G, Cc = [], []
    for u, t, w in st:
        p, _ = ring_xz(8, t * k, w * k, w * k, 2.8, 0.0, 0.5)
        c = wr + d * u
        G.append(c + p[:, :1] * side + p[:, 1:] * fr); Cc.append(c)
    P.grid(np.array(G), col, bones, centers=np.array(Cc), cap1=True, window=0.03)
    # fingers, slightly curled towards the palm
    for j, (z, L) in enumerate(((-0.024, 0.066), (-0.008, 0.078), (0.008, 0.075), (0.023, 0.06))):
        b0 = wr + d * 0.074 + fr * z * k
        pts = [b0, b0 + d * L * 0.5 + inward * 0.006, b0 + d * L * 0.95 + inward * 0.02]
        G, Cc = chain_rings(pts, [(0.0, 0.0085 * k, 0.0085 * k), (1.0, 0.0078 * k, 0.0078 * k), (2.0, 0.0065 * k, 0.0065 * k)], 6, front=fr)
        P.grid(G, col, [f"hand_{sd}"], centers=Cc, cap1=True)
    b0 = wr + d * 0.022 + fr * 0.03 * k
    pts = [b0, b0 + d * 0.03 + fr * 0.018 + inward * 0.006, b0 + d * 0.058 + fr * 0.022 + inward * 0.016]
    G, Cc = chain_rings(pts, [(0.0, 0.011 * k, 0.011 * k), (1.0, 0.0095 * k, 0.0095 * k), (2.0, 0.0075 * k, 0.0075 * k)], 6, front=inward)
    P.grid(G, col, [f"hand_{sd}"], centers=Cc, cap1=True)


# ---------------------------------------------------------------------------- clothes
def shirt(F):
    o = F.o
    col = o.get("shirt", C.CLOTH); sl = o.get("sleeve", col)
    ls = o.get("long_sleeve", True)
    P = F.part("shirt")
    y0 = 0.99 if not o.get("tunic") else 0.86
    ys = [y0] + [y for y in TY if y0 < y < 1.476] + [1.476]
    eo = lambda y: 0.009 if y < 1.45 else 0.012
    Go, Cc = F.torso_grid(ys, eo, 16)
    Gi, _ = F.torso_grid(ys, 0.0, 16)
    collar = o.get("collar", col)
    P.solid(Go, Gi, col, TORSO_B, rim_color=collar)
    F.cover["torso"].append((y0, 1.476))
    for s, sd in SIDES:
        u1 = 1.88 if ls else 0.52
        sto = F.arm_st(0.01, -9, u1); sti = F.arm_st(0.0, -9, u1)
        if ls:
            sto[-1] = (sto[-1][0], sto[-1][1] + 0.003, sto[-1][2] + 0.003)
        sleeve(P, F, sd, sto, sti, sl, o.get("cuff", sl))
        F.cover[f"arm_{sd}"].append((-0.3, u1))


def sleeve(P, F, sd, sto, sti, col, cuff):
    """Sleeve: closed round the shoulder, a rim with thickness at the cuff."""
    Go, Cc = chain_rings(F.arm_chain(sd), sto, 10)
    Gi, _ = chain_rings(F.arm_chain(sd), sti, 10)
    P.grid(Go, col, ARM_B(sd), centers=Cc, cap0=True, window=0.06)
    P.solid(Go[-2:], Gi[-2:], col, ARM_B(sd), window=0.06, rim_color=cuff, ends=(False, True))


def trousers(F):
    o = F.o; col = o.get("pants", C.TRIM)
    tr = o.get("trousers", "long")
    P = F.part("pants")
    ys = [y for y in TY if y <= 1.04] + [1.04]
    Go, Cc = F.torso_grid(ys[:-1] + [1.035], 0.008, 16)
    Gi, _ = F.torso_grid(ys[:-1] + [1.035], 0.0, 16)
    P.grid(Go, col, TORSO_B + ["thigh_l", "thigh_r"], centers=Cc, cap0=True, window=0.07)
    F.cover["torso"].append((0.8, 1.035))
    u1 = {"shorts": 0.58, "knee": 1.25}.get(tr, 1.93)
    for s, sd in SIDES:
        sto = F.leg_st(0.009, -9, u1, straight=0.056 if tr == "long" else None)
        sti = F.leg_st(0.0, -9, u1)
        Go, Cc = chain_rings(F.leg_chain(sd), sto, 10)
        Gi, _ = chain_rings(F.leg_chain(sd), sti, 10)
        P.solid(Go, Gi, col, LEG_B(sd), window=0.08, ends=(False, True))
        F.cover[f"leg_{sd}"].append((-0.3, u1))


def shoes(F):
    o = F.o; col = o.get("shoes", C.TRIM_DARK); boots = o.get("boots"); kind = o.get("shoe_kind", "shoe")
    if kind == "bare":
        return
    P = F.part("shoes")
    sole = C.TRIM_DARK if col != C.TRIM_DARK else C.SOIL_DARK
    for s, sd in SIDES:
        an = F.H[f"foot_{sd}"]
        if kind == "sandal":
            pts = []
            for dz, w, h in FOOT_ST:
                for sx in (-1, 1):
                    for y in (0.0, 0.01):
                        pts.append((an[0] + sx * (w + 0.004), y, an[2] + dz))
            P.hull(pts, col, [f"foot_{sd}"])
            G, Cc = chain_rings([an + (-0.045, -0.04, 0.07), an + (0.045, -0.04, 0.07)], [(0, 0.008, 0.012), (1, 0.008, 0.012)], 6, front=(0, 1, 0))
            P.grid(G, col, [f"foot_{sd}"], centers=Cc, cap0=True, cap1=True)
            continue
        F.cover["feet"] = True
        foot(F, P, sd, boots if boots is not None else col, ease=0.008, sole=sole)
        u0 = 1.45 if boots is not None else 1.86
        sto = F.leg_st(0.011, u0, 2.1); sti = F.leg_st(0.0, u0, 2.1)
        if boots is not None:
            sto[0] = (sto[0][0], sto[0][1] + 0.006, sto[0][2] + 0.006, sto[0][3] + 0.006)
        Go, Cc = chain_rings(F.leg_chain(sd), sto, 10)
        Gi, _ = chain_rings(F.leg_chain(sd), sti, 10)
        P.solid(Go, Gi, boots if boots is not None else col, [f"shin_{sd}", f"foot_{sd}"], window=0.04, ends=(True, False))
        F.cover[f"leg_{sd}"].append((u0, 2.3))
    # bare legs under boots are covered; feet under shoes are not built


def belt(F, col, buckle=C.FLOWER_YELLOW, y=1.012, h=0.018, extra=0.0):
    P = F.part("belt")
    ys = [y - h, y, y + h]
    Go, Cc = F.torso_grid(ys, lambda yy: 0.016 + extra + (0.002 if yy == y else 0.0), 18)
    Gi, _ = F.torso_grid(ys, 0.004, 18)
    P.solid(Go, Gi, col, TORSO_B, window=0.07)
    if buckle is not None:
        z = F.torso_front(y, 0, 0.016 + extra)
        P.hull(_slab((0, y, z + 0.004), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.02, h * 0.95, 0.008, 4), buckle, ["hips"])
    return P


def sheet(F, P, rows, color, bones, thick=0.008, window=0.07):
    """Panel from a grid of outer points (K, N, 3); thickness pushed inwards along -normal of the panel."""
    G = np.asarray(rows, float)
    Gi = G.copy()
    # inward = towards the body axis in x/z
    for k in range(G.shape[0]):
        for i in range(G.shape[1]):
            v = G[k, i] * (1, 0, 1)
            ln = np.linalg.norm(v) + 1e-9
            Gi[k, i] = G[k, i] - v / ln * thick
    P.solid(G, Gi, color, bones, closed=False, window=window)


def skirt_r(F, y):
    top, bot, flare = F.skirt
    yy = max(y, 0.93)
    rx, rf, rb, zc = F.torso_at(min(yy, top), 0.012)
    t = max(0.0, (min(top, 0.98) - y))
    return rx + flare * t, rf + flare * t * 0.9, rb + flare * t * 0.95, zc


def garment(F, w):
    o = F.o
    kind = w[0]; col = w[1] if len(w) > 1 else C.CLOTH
    if kind == "skirt":
        L = w[2] if len(w) > 2 else 0.6
        top, bot = 1.03, max(0.04, 1.03 - L * 1.05)
        flare = 0.11 if L > 0.7 else 0.2
        F.skirt = (top, bot, flare)
        P = F.part("skirt")
        ys = list(np.linspace(top, bot + 0.03, max(4, int((top - bot) / 0.09) + 2))) + [bot]
        Go, Gi, Cc = [], [], []
        for y in ys:
            rx, rf, rb, zc = skirt_r(F, y)
            p, _ = ring_xz(18, rx, rf, rb, TEX, zc)
            q, _ = ring_xz(18, rx - 0.008, rf - 0.008, rb - 0.008, TEX, zc)
            Go.append(np.stack([p[:, 0], np.full(18, y), p[:, 1]], 1))
            Gi.append(np.stack([q[:, 0], np.full(18, y), q[:, 1]], 1))
            Cc.append((0, y, zc))
        hem = C.TRIM_DARK if col != C.TRIM_DARK else C.TRIM
        P.solid(np.array(Go[::-1]), np.array(Gi[::-1]), lambda cen, n: np.where(cen[:, 1] < bot + 0.028, hem, col), ["hips", "thigh_l", "thigh_r", "spine"], window=0.12, rim_color=hem)
        F.cover["torso"].append((0.8, top))
    elif kind == "apron":
        P = F.part("apron")
        wb = 0.09 if F.fem else 0.1
        xs = np.linspace(-wb, wb, 5)
        rows = []
        for y in np.linspace(1.38 if not F.fem else 1.36, 1.15, 4):
            rows.append([(x, y, F.torso_front(y, x, 0.016 + (0.01 if F.fem else 0))) for x in xs])
        sheet(F, P, rows, col, ["chest", "spine"])
        xs = np.linspace(-0.16, 0.16, 7)
        rows = []
        for y in np.linspace(1.03, 0.62 if F.skirt is None else max(F.skirt[1] + 0.12, 0.45), 5):
            row = []
            for x in xs:
                if F.skirt is not None:
                    rx, rf, rb, zc = skirt_r(F, y)
                    t = min(abs(x) / rx, 0.99)
                    z = zc + rf * (1 - t ** TEX) ** (1 / TEX) + 0.006
                else:
                    z = F.torso_front(max(y, 0.95), x, 0.018) + max(0.0, 0.95 - y) * 0.06
                row.append((x, y, z))
            rows.append(row)
        sheet(F, P, rows, col, ["hips", "thigh_l", "thigh_r"], window=0.12)
        belt(F, col, None, 1.03, 0.01, 0.004)
    elif kind in ("vest", "hivis", "jacket", "mail", "segmented"):
        P = F.part(kind)
        if kind == "jacket":
            ys = [0.9] + [y for y in TY if 0.9 < y < 1.47] + [1.47]
            arc = lambda y: float(np.interp(y, [0.9, 1.2, 1.47], [0.03, 0.03, 0.42]))
            ease, base, cc = 0.022, 0.01, col
        elif kind == "mail":
            ys = [0.76, 0.84] + [y for y in TY if 0.84 < y < 1.47] + [1.47]
            arc, ease, base, cc = None, 0.017, 0.009, C.STONE_LIGHT
        elif kind == "segmented":
            ys = [1.0] + [y for y in TY if 1.0 < y < 1.47] + [1.47]
            arc, ease, base, cc = None, 0.022, 0.009, C.STONE_LIGHT
        else:
            ys = [1.0] + [y for y in TY if 1.0 < y < 1.455] + [1.455]
            arc = (lambda y: float(np.interp(y, [1.0, 1.2, 1.455], [0.06, 0.12, 0.5]))) if kind == "vest" else (lambda y: 0.035)
            ease, base, cc = 0.018, 0.009, (C.FIRE if kind == "hivis" else col)
        ef = (lambda y: ease + max(0.0, 0.88 - y) * 0.3) if kind == "mail" else ease
        Go, Cc = F.torso_grid(ys, ef, 18, arc)
        Gi, _ = F.torso_grid(ys, base, 18, arc)
        color = cc
        if kind == "hivis":
            color = lambda cen, n: np.where((np.abs(cen[:, 1] - 1.16) < 0.018) | (np.abs(cen[:, 1] - 1.3) < 0.018), C.CREAM, C.FIRE)
        elif kind == "mail":
            color = lambda cen, n: np.where(cen[:, 1] < 0.79, C.METAL, C.STONE_LIGHT)
        P.solid(Go, Gi, color, TORSO_B + (["thigh_l", "thigh_r"] if kind == "mail" else []), closed=arc is None, window=0.08)
        F.cover["torso"].append((ys[0], 1.46))
        if kind in ("jacket", "mail"):
            u1 = 1.8 if kind == "jacket" else 0.6
            for s, sd in SIDES:
                e = 0.02 if kind == "jacket" else 0.018
                sleeve(P, F, sd, F.arm_st(e, -9, u1), F.arm_st(0.011, -9, u1), cc, cc)
                F.cover[f"arm_{sd}"].append((-0.3, u1))
        if kind == "jacket":
            for y in (1.17, 1.07, 0.97):
                z = F.torso_front(y, 0, 0.022)
                P.hull(_slab((0.0, y, z + 0.002), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.007, 0.007, 0.006, 6), C.TRIM_DARK, ["spine"])
        if kind == "segmented":
            for i, y in enumerate(np.arange(1.04, 1.25, 0.045)):
                yy = [y - 0.02, y, y + 0.02]
                Go, Cc = F.torso_grid(yy, lambda q, y=y: 0.026 + (0.012 if abs(q - y) < 1e-6 else 0.0), 18)
                Gi, _ = F.torso_grid(yy, 0.02, 18)
                P.solid(Go, Gi, C.METAL if i % 2 == 0 else C.STONE_LIGHT, TORSO_B, window=0.08)
            plates = 3
        else:
            plates = 2 if kind == "mail" else 0
        for s, sd in SIDES:
            for j in range(plates):
                sh = F.H[f"upperarm_{sd}"]
                dome = lathe([(0.0, 0.034), (0.045, 0.028), (0.068, 0.012), (0.076, -0.004), (0.072, -0.012)], 10, C.METAL if j % 2 == 0 else C.STONE_LIGHT)
                if dome.volume() < 0:
                    dome.f = dome.f[:, ::-1]
                dome = dome.scale(1.0 - j * 0.06, 1.0, 1.05 - j * 0.06).rot("z", -s * (40 + j * 18)).move(sh[0] + s * (0.012 + j * 0.026), sh[1] + 0.012 - j * 0.04, sh[2])
                F.part("pauldrons").mesh(dome, [f"upperarm_{sd}"])
    elif kind == "tabard":
        P = F.part("tabard")
        xs = np.linspace(-0.13, 0.13, 6)
        for sg in (1, -1):
            rows = []
            for y in np.linspace(1.43, 0.66, 7):
                row = []
                for x in xs:
                    yy = max(y, 0.96)
                    z = (F.torso_front(yy, x, 0.032) if sg > 0 else -F.torso_back(yy, x, 0.032))
                    z += sg * max(0.0, 0.96 - y) * 0.05
                    row.append((x, y, z))
                rows.append(row)
            em = lambda cen, n, sg=sg: np.where((np.abs(cen[:, 1] - 0.69) < 0.02) | ((np.abs(cen[:, 0]) < 0.045) & (np.abs(cen[:, 1] - 1.25) < 0.05) & (sg > 0)), C.FLOWER_YELLOW, col)
            sheet(F, P, rows, em, ["chest", "spine", "hips", "thigh_l", "thigh_r"], 0.008, 0.12)
        for s in (-1, 1):
            G, Cc = chain_rings([(s * 0.1, 1.42, F.torso_front(1.42, 0.1, 0.03)), (s * 0.12, 1.475, 0.0), (s * 0.1, 1.42, -F.torso_back(1.42, 0.1, 0.03))],
                                [(0, 0.012, 0.004), (1, 0.014, 0.004), (2, 0.012, 0.004)], 6, front=(0, 1, 0))
            P.grid(G, col, ["chest"], centers=Cc)
    elif kind == "sash":
        P = belt(F, col, None, 1.012, 0.026, 0.006)
        rows = [[(0.08 + dx, y, F.torso_front(1.0, 0.08 + dx, 0.03) + (1.0 - y) * 0.05) for dx in (0.0, 0.025, 0.05)] for y in np.linspace(1.0, 0.82, 3)]
        sheet(F, P, rows, col, ["hips"], 0.006)
    elif kind == "obi":
        P = belt(F, col, None, 1.06, 0.055, 0.004)
        z = -F.torso_back(1.06, 0, 0.03)
        pts = []
        for x in (-0.09, 0.09):
            for y in (1.02, 1.1):
                for dz in (0.0, -0.05):
                    pts.append((x * (0.7 if dz else 1.0), y, z + dz))
        P.hull(pts, col, ["spine"])
    elif kind == "backpack":
        P = F.part("backpack")
        zb = -F.torso_back(1.25, 0, 0.0)
        pts = []
        for x in (-0.13, 0.13):
            for y in (1.06, 1.4):
                for z in (zb - 0.01, zb - 0.13):
                    for e in ((0.02, 0, 0), (0, 0.02, 0), (0, 0, 0.02)):
                        pts.append((x - np.sign(x) * e[0], y - np.sign(y - 1.23) * e[1], z - np.sign(z - zb + 0.07) * e[2]))
        P.hull(pts, col, ["chest"])
        P.hull(_slab((0, 1.16, zb - 0.14), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, -1)), 0.09, 0.05, 0.02, 6), C.TRIM, ["chest"])
        G, Cc = chain_rings([(-0.14, 1.44, zb - 0.07), (0.14, 1.44, zb - 0.07)], [(0, 0.045, 0.045), (1, 0.045, 0.045)], 10, front=(0, 1, 0))
        P.grid(G, C.REED, ["chest"], centers=Cc, cap0=True, cap1=True)
        for s in (-1, 1):
            pts = [(s * 0.09, 1.4, zb - 0.01), (s * 0.1, 1.47, -0.02), (s * 0.1, 1.38, F.torso_front(1.38, 0.1, 0.012)), (s * 0.11, 1.15, F.torso_front(1.15, 0.11, 0.012))]
            G, Cc = chain_rings(pts, [(0, 0.016, 0.004), (1, 0.016, 0.004), (2, 0.016, 0.004), (3, 0.016, 0.004)], 4)
            P.grid(G, C.TRIM, ["chest", "spine"], centers=Cc)
    elif kind == "cape":
        P = F.part("cape")
        rows = []
        bot = 0.5
        for y in np.linspace(1.47, bot, 8):
            w = float(np.interp(y, [bot, 1.2, 1.47], [0.3, 0.22, 0.12]))
            row = []
            for x in np.linspace(-w, w, 9):
                yy = max(y, 1.15)
                z = -F.torso_back(yy, x * 0.9, 0.035) - max(0.0, 1.15 - y) * 0.16
                row.append((x, y, z))
            rows.append(row)
        rows = np.array(rows)
        sheet(F, P, rows[:, ::-1], col, ["chest", "spine"], 0.009, 0.15)
        belt(F, col, C.FLOWER_YELLOW, 1.452, 0.012, 0.012)


TOPS = {"jacket", "vest", "tabard", "mail", "segmented", "hivis", "apron", "sash", "obi", "backpack", "cape", "skirt"}
COVERING = {"helmet", "crest_helmet", "cap", "hood", "headscarf", "turban", "helmet_work", "scholar_hat", "wizard_hat", "kasa", "straw_hat"}
HEADWEAR = COVERING | {"crown", "headband", "veil", "glow_eyes"}


# ---------------------------------------------------------------------------- head and face
def head(F):
    o = F.o
    sk = o.get("skin", C.SKIN_MID)
    hair = o.get("hair", C.HAIR_BROWN)
    P = F.part("head")
    G, Cc = [], []
    for dy in HEADST[:-1, 0]:
        rx, rf, rb, zc = F.head_at(dy)
        p, _ = ring_xz(16, rx, rf, rb, HEX, zc)
        G.append(np.stack([p[:, 0], np.full(16, F.c[1] + dy), p[:, 1]], 1))
        Cc.append((0, F.c[1] + dy, zc))
    P.grid(np.array(G), sk, HEAD_B, centers=np.array(Cc), cap0=True, cap1=True)
    face(F, P, sk, hair)
    hair_layer(F)
    for piece in o.get("wear", []):
        headwear(F, piece)


def face(F, P, sk, hair):
    o = F.o; c = F.c; k = F.k
    X, Y, Z = np.eye(3)
    fz = lambda dy, x: F.face_z(dy, x)
    glow = o.get("glow")
    eye_col = o.get("eye_color", C.TRIM_DARK)
    for s in (-1, 1):
        ex, ey = s * 0.031 * k, -0.004
        z0 = fz(ey, ex)
        a = np.arange(8) / 8 * TAU
        alm = [(ex + 0.016 * math.cos(t), ey + 0.0075 * math.sin(t) * (1.15 if math.sin(t) > 0 else 0.85), 0.0) for t in a]
        pts = [(x, c[1] + y, fz(y, x) + 0.0012) for x, y, _ in alm] + [(x, c[1] + y, fz(y, x) - 0.006) for x, y, _ in alm]
        P.hull(pts, C.LAVA if glow else C.FLOWER_WHITE, HEAD_B)
        if not glow:
            ir = [(ex + 0.0058 * math.cos(t), ey - 0.0005 + 0.0062 * math.sin(t)) for t in np.arange(6) / 6 * TAU]
            pts = [(x, c[1] + y, fz(y, x) + 0.0028) for x, y in ir] + [(x, c[1] + y, fz(y, x) - 0.003) for x, y in ir]
            P.hull(pts, eye_col, HEAD_B)
        # upper lid: skin over the top of the eye, gives the almond and a crease
        lid = [(ex + 0.0185 * math.cos(t), ey + 0.002 + 0.0095 * math.sin(t)) for t in np.linspace(0.05, math.pi - 0.05, 6)]
        lid += [(ex + 0.017, ey + 0.004), (ex - 0.017, ey + 0.004)]
        pts = [(x, c[1] + y, fz(y, x) + 0.0042) for x, y in lid] + [(x, c[1] + y + 0.004, fz(y, x) - 0.004) for x, y in lid]
        P.hull(pts, sk, HEAD_B)
        if not o.get("no_brows"):
            bc = o.get("brow", hair)
            br = [(ex + dx, ey + 0.024 + 0.004 * (1 - (dx / 0.018) ** 2) - s * dx * 0.08) for dx in np.linspace(-0.018, 0.018, 4)]
            pts = [(x, c[1] + y + 0.0028, fz(y, x) + 0.004) for x, y in br] + [(x, c[1] + y - 0.0028, fz(y, x) + 0.0035) for x, y in br]
            pts += [(x, c[1] + y, fz(y, x) - 0.003) for x, y in br]
            P.hull(pts, bc, HEAD_B)
        # ear
        rx = F.head_at(-0.012)[0]
        ez = -0.01
        if o.get("ears") == "pointy":
            pts = [(s * (rx - 0.004), c[1] - 0.04, ez + 0.015), (s * (rx - 0.004), c[1] + 0.012, ez - 0.012), (s * (rx - 0.004), c[1] - 0.03, ez - 0.02),
                   (s * (rx + 0.012), c[1] - 0.03, ez + 0.006), (s * (rx + 0.014), c[1] + 0.0, ez - 0.012), (s * (rx + 0.06), c[1] + 0.045, ez - 0.035),
                   (s * (rx + 0.004), c[1] - 0.045, ez + 0.004)]
        else:
            pts = []
            for t in np.arange(8) / 8 * TAU:
                yy = 0.028 * math.sin(t); zz = 0.016 * math.cos(t) - 0.004 * math.sin(t)
                pts.append((s * (rx - 0.004), c[1] - 0.012 + yy, ez + zz))
                pts.append((s * (rx + 0.012 - 0.004 * abs(math.sin(t))), c[1] - 0.012 + yy * 0.92, ez - 0.004 + zz * 0.8))
        P.hull(pts, sk, HEAD_B)
    # nose
    ns = o.get("nose", 1.0)
    pts = [(0, c[1] + 0.004, fz(0.004, 0) - 0.003), (0.007, c[1] - 0.004, fz(-0.004, 0.007) - 0.002), (-0.007, c[1] - 0.004, fz(-0.004, 0.007) - 0.002),
           (0, c[1] - 0.033, fz(-0.033, 0) + 0.016 * ns), (0.0045, c[1] - 0.036, fz(-0.036, 0) + 0.014 * ns), (-0.0045, c[1] - 0.036, fz(-0.036, 0) + 0.014 * ns),
           (0.016 * ns, c[1] - 0.041, fz(-0.041, 0.016) + 0.004), (-0.016 * ns, c[1] - 0.041, fz(-0.041, 0.016) + 0.004),
           (0, c[1] - 0.044, fz(-0.044, 0) + 0.008 * ns), (0.012, c[1] - 0.046, fz(-0.046, 0.012) - 0.004), (-0.012, c[1] - 0.046, fz(-0.046, 0.012) - 0.004),
           (0, c[1] - 0.01, fz(-0.01, 0) - 0.006)]
    P.hull(pts, sk, HEAD_B)
    # lips
    lip = o.get("lip_color", LIPS.get(sk, C.SKIN_DARK))
    for top, (ya, yb) in ((True, (-0.0605, -0.0655)), (False, (-0.0665, -0.0725))):
        pts = []
        for x in np.linspace(-0.018, 0.018, 5):
            t = 1 - (x / 0.018) ** 2
            y1 = ya - (0.0 if top else 0.0) + (0.0015 * t if top else 0.0)
            y2 = yb - (0.0 if top else 0.002 * t)
            pts += [(x, c[1] + y1, fz(y1, x) + 0.0015 + 0.002 * t), (x, c[1] + y2, fz(y2, x) + 0.003 * t + (0.002 if not top else 0.0015)),
                    (x, c[1] + (y1 + y2) / 2, fz((y1 + y2) / 2, x) - 0.005)]
        P.hull(pts, lip, HEAD_B)
    if o.get("tusks"):
        for s in (-1, 1):
            b = np.array((s * 0.022, c[1] - 0.074, fz(-0.074, 0.022) - 0.002))
            pts = [b + (0.004, 0, 0), b - (0.004, 0, 0), b + (0, 0, 0.004), b + (s * 0.006, 0.03, 0.012)]
            P.hull(pts, C.CREAM, HEAD_B)


def _hairline(a, style):
    a = abs((a + math.pi) % TAU - math.pi)
    back = {"long": -0.11, "pony": -0.085, "bun": -0.08, "braid": -0.085}.get(style, -0.088)
    return float(np.interp(a, [0, 0.45, 0.95, 1.35, 1.7, 2.2, math.pi], [0.044, 0.042, 0.026, 0.012, -0.004, -0.05, back]))


def hair_layer(F):
    o = F.o
    hair = o.get("hair", C.HAIR_BROWN); hs = o.get("hair_style", "short")
    covered = any(w[0] in COVERING for w in o.get("wear", []))
    fringe = hs == "bald" and hair == C.HAIR_GREY
    P = F.part("hair")
    N = 22
    angles = list(np.linspace(0, TAU, N, endpoint=False))
    if hs not in ("bald", "none"):
        top = 0.128
        if covered:
            dys_fn = lambda a: list(np.linspace(_hairline(a, hs), max(_hairline(a, hs) + 0.02, 0.04), 3))
            _shell(F, P, hair, HEAD_B, dys_fn, angles, 0.008, closed=True)
        else:
            def dys_fn(a):
                h = _hairline(a, hs)
                fa = abs((a + math.pi) % TAU - math.pi)
                j = int(round(a / TAU * N))
                if fa < 2.0:                                     # locks: every other column hangs lower
                    h -= (0.011 if j % 2 else 0.0) * (1.0 if hs != "short" else 0.7)
                t = np.sin(np.linspace(0, 1, 7) * math.pi / 2) ** 1.2
                return list(h + (top - h) * t)

            vol = {"short": 0.006, "long": 0.01, "pony": 0.006, "bun": 0.006, "braid": 0.006, "topknot": 0.005}.get(hs, 0.007)

            def ease(dy, a):
                fa = abs((a + math.pi) % TAU - math.pi)
                e = 0.005 + vol * np.clip((dy + 0.02) / 0.1, 0, 1)
                if hs == "short" and fa < 0.9 and dy > 0.05:
                    e += 0.008 * (1 - fa / 0.9)
                return e
            _shell(F, P, hair, HEAD_B, dys_fn, angles, ease, closed=True)
        c = F.c
        if hs == "long":
            # curtain down the back to the shoulders
            ang = list(np.linspace(1.85, TAU - 1.85, 11))
            Go, Gi = [], []
            for dy in np.linspace(-0.07, -0.25, 5):
                ro, ri = [], []
                for a in ang:
                    if dy > -0.1:
                        po, pi = F.head_pt(dy, a, 0.012), F.head_pt(dy, a, 0.0)
                    else:
                        t = (-0.1 - dy) / 0.15
                        q0, q1 = F.head_pt(-0.1, a, 0.012), F.head_pt(-0.1, a, 0.0)
                        out = np.array((math.sin(a) * (0.1 + 0.02 * t), 0, math.cos(a) * 0.085 - 0.02))
                        po = lerp(q0, c + (out[0], dy, out[2]), min(1, t)); po[1] = c[1] + dy
                        pi = po - np.array((math.sin(a), 0, math.cos(a))) * 0.014; pi[1] = c[1] + dy
                    ro.append(po); ri.append(pi)
                Go.append(ro); Gi.append(ri)
            P.solid(np.array(Go), np.array(Gi), hair, ["head", "chest"], closed=False, window=0.1)
        elif hs == "pony":
            pts = [c + (0, 0.02, -0.105), c + (0, -0.05, -0.13), c + (0, -0.16, -0.12)]
            G, Cc = chain_rings(pts, [(0, 0.024, 0.022), (1, 0.02, 0.018), (2, 0.008, 0.008)], 8)
            P.grid(G, hair, ["head"], centers=Cc, cap0=True, cap1=True)
        elif hs == "bun":
            P.mesh(icosphere(0.04, 1, hair).scale(1, 0.9, 0.85).move(*(c + (0, 0.045, -0.1))), ["head"])
        elif hs == "braid":
            for i in range(5):
                P.mesh(icosphere(0.022 - i * 0.002, 1, hair).scale(1, 1.25, 1).move(*(c + (0, -0.03 - i * 0.045, -0.105 + i * 0.002))), ["head", "chest"])
        elif hs == "topknot":
            P.mesh(icosphere(0.026, 1, hair).scale(1, 1.2, 1).move(*(c + (0, 0.14, -0.02))), ["head"])
    elif fringe:
        ang = list(np.linspace(1.3, TAU - 1.3, 14))
        _shell(F, P, hair, HEAD_B, lambda a: [-0.07, -0.03, 0.01, 0.03], ang, 0.008, closed=False)
    if o.get("beard"):
        beard(F, P, o.get("beard_color", hair), o.get("beard"))


def beard(F, P, bc, kind):
    c = F.c
    ang = list(np.linspace(-1.75, 1.75, 15))

    def dys_fn(a):
        fa = abs(a)
        top = float(np.interp(fa, [0, 0.35, 0.7, 1.2, 1.75], [-0.08, -0.08, -0.06, -0.02, -0.005]))
        return list(np.linspace(-0.117, top, 5))

    def ease(dy, a):
        return 0.006 + 0.012 * np.clip((-dy - 0.07) / 0.045, 0, 1) * math.cos(a * 0.8) ** 2

    _shell(F, P, bc, HEAD_B, dys_fn, ang, ease, closed=False)
    # moustache
    pts = []
    for x in np.linspace(-0.026, 0.026, 6):
        t = abs(x) / 0.026
        y1, y2 = -0.05 - 0.008 * t, -0.058 - 0.012 * t
        pts += [(x, c[1] + y1, F.face_z(y1, x) + 0.002), (x, c[1] + y2, F.face_z(y2, x) + 0.007), (x, c[1] + y2, F.face_z(y2, x) - 0.004)]
    P.hull(pts, bc, HEAD_B)
    # chin mass
    P.mesh(icosphere(0.032, 1, bc).scale(1.3, 0.9, 0.8).move(*(c + (0, -0.11, 0.05))), HEAD_B)
    if kind == "long":
        pts = [c + (0, -0.11, 0.055), c + (0, -0.18, 0.06), c + (0, -0.25, 0.05)]
        G, Cc = chain_rings(pts, [(0, 0.04, 0.026), (1, 0.03, 0.02), (2, 0.008, 0.008)], 8, front=(0, 0, 1))
        P.grid(G, bc, ["head", "chest"], centers=Cc, cap1=True, window=0.08)


def _lathe(F, profile, seg, color, sz=1.08, dy=0.0, dz=-0.008):
    m = lathe(profile, seg, color)
    if m.volume() < 0:
        m.f = m.f[:, ::-1]
    return m.scale(1.0 * F.k, 1.0, sz).move(F.c[0], F.c[1] + dy, F.c[2] + dz)


def headwear(F, piece):
    kind = piece[0]; col = piece[1] if len(piece) > 1 else C.CLOTH
    if kind not in HEADWEAR:
        return
    P = F.part("hat")
    c = F.c; B = HEAD_B
    if kind == "straw_hat":
        P.mesh(_lathe(F, [(0.205, -0.004), (0.2, 0.004), (0.104, 0.012), (0.1, 0.07), (0.088, 0.092), (0.0, 0.098)], 16, C.WOOD_LIGHT, dy=0.045), B)
        P.mesh(_lathe(F, [(0.1035, 0.0), (0.1035, 0.024), (0.0, 0.024)], 16, col, dy=0.059), B)
    elif kind == "kasa":
        P.mesh(_lathe(F, [(0.235, 0.0), (0.232, 0.01), (0.12, 0.075), (0.0, 0.14)], 16, C.WOOD_LIGHT, dy=0.035), B)
        P.mesh(_lathe(F, [(0.0, -0.002), (0.233, -0.002), (0.233, 0.004), (0.0, 0.004)], 16, C.WOOD, dy=0.035), B)
    elif kind in ("helmet", "crest_helmet"):
        P.mesh(_lathe(F, [(0.103, -0.02), (0.106, 0.02), (0.098, 0.07), (0.072, 0.115), (0.035, 0.138), (0.0, 0.142)], 14, C.STONE_LIGHT), B)
        P.mesh(_lathe(F, [(0.108, -0.024), (0.11, -0.006), (0.0, -0.006)], 14, C.METAL), B)
        z = F.face_z(-0.01, 0) + 0.012
        P.hull([(x, c[1] + y, z + dz) for x in (-0.007, 0.007) for y in (-0.045, 0.0) for dz in (0.0, -0.016)], C.STONE_LIGHT, B)
        for s in (-1, 1):
            pts = [(s * x, c[1] + y, zz) for x in (0.084, 0.096) for y, zz in ((-0.01, 0.02), (-0.01, 0.06), (-0.085, 0.03), (-0.085, 0.07))]
            P.hull(pts, C.STONE_LIGHT, B)
        if kind == "crest_helmet":
            pts = [(x, c[1] + y, z) for x in (-0.009, 0.009) for y, z in ((0.13, 0.08), (0.19, 0.06), (0.2, -0.06), (0.15, -0.12), (0.12, -0.1))]
            P.hull(pts, col, B)
    elif kind == "turban":
        P.mesh(_lathe(F, [(0.1, -0.005), (0.116, 0.025), (0.118, 0.06), (0.104, 0.095), (0.07, 0.122), (0.0, 0.13)], 14, col, sz=1.1, dy=0.025), B)
        z = F.face_z(0.08, 0)
        P.hull(_slab((0, c[1] + 0.08, z + 0.03), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.014, 0.018, 0.01, 6), C.ACCENT, B)
    elif kind in ("headscarf", "hood"):
        hood = kind == "hood"
        ang = list(np.linspace(0.95, TAU - 0.95, 17))
        Go, Gi = [], []
        for dy in np.linspace(0.14, -0.24, 9):
            ro, ri = [], []
            for a in ang:
                e = 0.02 if hood else 0.012
                if dy >= -0.1:
                    po, pi = F.head_pt(min(dy, 0.129), a, e), F.head_pt(min(dy, 0.129), a, e - 0.01)
                    if dy > 0.129:
                        po = po + (0, dy - 0.129, 0); pi = pi + (0, dy - 0.129, 0)
                else:
                    t = (-0.1 - dy) / 0.14
                    q = F.head_pt(-0.1, a, e)
                    r = lerp(0.085, 0.15 if hood else 0.11, t)
                    po = np.array((math.sin(a) * r * 1.05, c[1] + dy, math.cos(a) * r * 0.85 - 0.03))
                    po = lerp(q, po, min(1, t * 1.5)); po[1] = c[1] + dy
                    pi = po - np.array((math.sin(a), 0, math.cos(a))) * 0.01
                ro.append(po); ri.append(pi)
            Go.append(ro); Gi.append(ri)
        P.solid(np.array(Go), np.array(Gi), col, ["head", "chest"], closed=False, window=0.12)
        # forehead band closing the top over the face
        ang2 = list(np.linspace(-1.0, 1.0, 9))
        _shell(F, P, col, B, lambda a: [0.05, 0.09, 0.129], ang2, 0.02 if hood else 0.012, closed=False)
        if hood:
            pts = [c + (x, y, z) for x in (-0.04, 0.04) for y, z in ((0.1, -0.06), (0.14, -0.12), (0.02, -0.14), (0.06, -0.17))]
            P.hull(pts, col, B)
    elif kind == "crown":
        P.mesh(_lathe(F, [(0.094, 0.0), (0.098, 0.035), (0.09, 0.035), (0.0866, 0.0)], 12, C.FLOWER_YELLOW, dy=0.062), B)
        for i in range(7):
            a = TAU * i / 7
            b = c + (math.sin(a) * 0.092 * F.k, 0.094, math.cos(a) * 0.092 * 1.08 - 0.008)
            t = np.array((math.cos(a), 0, -math.sin(a)))
            P.hull([b + t * 0.013, b - t * 0.013, b + (0, 0.04, 0), b - np.array((math.sin(a), 0, math.cos(a))) * 0.006], C.FLOWER_YELLOW, B)
        z = F.face_z(0.08, 0) + 0.012
        P.hull(_slab((0, c[1] + 0.08, z), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.011, 0.011, 0.008, 6), C.RED, B)
    elif kind == "wizard_hat":
        P.mesh(_lathe(F, [(0.2, -0.003), (0.196, 0.006), (0.104, 0.014), (0.0, 0.014)], 16, col, dy=0.058), B)
        pts = [c + (0, 0.065, -0.01), c + (0, 0.18, -0.025), c + (0, 0.28, -0.06), c + (0, 0.345, -0.13)]
        G, Cc = chain_rings(pts, [(0, 0.1, 0.106), (1, 0.065, 0.068), (2, 0.034, 0.034), (2.9, 0.008, 0.008)], 12)
        P.grid(G, col, B, centers=Cc, cap1=True)
        P.mesh(_lathe(F, [(0.1005, 0.0), (0.098, 0.02), (0.0, 0.02)], 16, C.FLOWER_YELLOW, dy=0.074), B)
    elif kind == "cap":
        P.mesh(_lathe(F, [(0.098, 0.0), (0.098, 0.03), (0.085, 0.07), (0.05, 0.095), (0.0, 0.102)], 14, col, dy=0.03), B)
        z = F.face_z(0.04, 0)
        P.hull([(x * w, c[1] + 0.036 + y, z + dz) for x in (-1, 1) for w, dz in ((0.07, -0.01), (0.06, 0.06)) for y in (0.0, 0.006)], col, B)
    elif kind == "helmet_work":
        P.mesh(_lathe(F, [(0.103, 0.0), (0.104, 0.04), (0.09, 0.09), (0.05, 0.118), (0.0, 0.123)], 14, C.FLOWER_YELLOW, dy=0.02), B)
        P.mesh(_lathe(F, [(0.124, -0.002), (0.12, 0.008), (0.0, 0.008)], 14, C.FLOWER_YELLOW, dy=0.016), B)
        P.hull([(x, c[1] + y, z) for x in (-0.012, 0.012) for y, z in ((0.12, 0.08), (0.145, 0.02), (0.14, -0.08), (0.115, -0.1))], C.FLOWER_YELLOW, B)
    elif kind == "scholar_hat":
        P.mesh(_lathe(F, [(0.097, 0.0), (0.092, 0.1), (0.0, 0.1)], 12, C.TRIM_DARK, dy=0.04), B)
        P.hull([(x, c[1] + y, z) for x in (-0.17, 0.17) for y in (0.14, 0.15) for z in (-0.045, -0.015)], C.TRIM_DARK, B)
    elif kind == "headband":
        P.mesh(_lathe(F, [(0.0985, 0.0), (0.099, 0.022), (0.094, 0.022), (0.094, 0.0)], 14, col, dy=0.03), B)
    elif kind == "veil":
        _shell(F, P, col, B, lambda a: list(np.linspace(-0.12, -0.022, 4)), list(np.linspace(-1.5, 1.5, 11)), 0.01, closed=False)


# ---------------------------------------------------------------------------- assembly
def human(o, rng, scale_tris=1.0):
    """-> {"parts", "rig"}; the caller adds clips."""
    if any(w[0] == "glow_eyes" for w in o.get("wear", [])):
        o = dict(o, glow=True)
    F = Fig(o)
    wear = o.get("wear", [])
    robe = any(w[0] == "skirt" and (len(w) < 3 or w[2] > 0.7) for w in wear)
    kinds = [w[0] for w in wear]
    # clothes first (they register what they cover), skin last
    for w in wear:                      # skirts first so aprons can follow them
        if w[0] == "skirt":
            garment(F, w)
    if not o.get("no_top"):
        shirt(F)
    if not robe or o.get("pants_under"):
        trousers(F)
    shoes(F)
    if o.get("belt", C.TRIM_DARK) is not None and "sash" not in kinds and "obi" not in kinds:
        belt(F, o.get("belt", C.TRIM_DARK))
    for w in wear:
        if w[0] in TOPS and w[0] != "skirt":
            garment(F, w)
    body(F)
    head(F)
    for piece in wear:
        if piece[0] not in TOPS and piece[0] not in HEADWEAR:
            K._wear(F.acc, piece, o, lambda n: F.H[n], rng)
    if o.get("bandage"):
        bandage(F)
    return assemble(F, o)


def bandage(F):
    """Mummy wrapping: diagonal bands across every part."""
    def fn(cen, n, col):
        a = ((cen[:, 1] * 34 + cen[:, 0] * 9 + cen[:, 2] * 6) % 2) < 0.55
        b = ((cen[:, 1] * 11 - cen[:, 0] * 5) % 7) < 0.25
        return np.where(b, C.DIRT, np.where(a, C.SAND, col))
    for name, P in F.parts.items():
        if name not in ("hair",):
            P.paint(fn)


def skeleton(o, rng):
    """Bone figure on the same rig: skull, spine, ribs, pelvis, knobbly limb bones."""
    F = Fig(dict(o, female=False))
    bc = o.get("bone", C.CREAM)
    P = F.part("bones")
    c = F.c
    # skull: narrow head rings
    G, Cc = [], []
    for dy, rx, rf, rb, zc in HEADST[:-1]:
        if dy < -0.1:
            continue
        sc = 0.93 if dy > -0.05 else 0.8
        p, _ = ring_xz(14, rx * sc, rf * sc, rb * sc, HEX, zc)
        G.append(np.stack([p[:, 0], np.full(14, c[1] + dy), p[:, 1]], 1)); Cc.append((0, c[1] + dy, zc))
    P.grid(np.array(G), bc, HEAD_B, centers=np.array(Cc), cap0=True, cap1=True)
    for s in (-1, 1):
        ex = s * 0.03
        z = F.face_z(-0.005, ex) * 0.93
        P.hull(_slab((ex, c[1] - 0.005, z + 0.002), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.019, 0.017, 0.012, 8), C.TRIM_DARK, HEAD_B)
        P.hull(_slab((ex, c[1] - 0.005, z + 0.007), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.006, 0.006, 0.004, 6), C.LAVA, HEAD_B)
    P.hull(_slab((0, c[1] - 0.04, F.face_z(-0.04, 0) * 0.85 + 0.002), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.008, 0.012, 0.01, 3), C.TRIM_DARK, HEAD_B)
    jaw = []
    for x in (-0.05, -0.035, 0.035, 0.05):
        for y in (-0.06, -0.1):
            for z in (0.0, 0.065 - abs(x) * 0.5):
                jaw.append((x, c[1] + y, c[2] + z))
    P.hull(jaw, bc, HEAD_B)
    for i in range(7):
        x = (i - 3) * 0.009
        P.hull(_slab((x, c[1] - 0.064, 0.072), np.array((1, 0, 0)), np.array((0, 1, 0)), np.array((0, 0, 1)), 0.0035, 0.006, 0.004, 4), C.FLOWER_WHITE, HEAD_B)
    # spine
    for i in range(15):
        y = 0.97 + i * 0.037
        z = -0.05 + 0.018 * math.sin((y - 0.95) * 5)
        P.hull(_slab((0, y, z), np.array((1, 0, 0)), np.array((0, 0, 1)), np.array((0, 1, 0)), 0.022, 0.018, 0.022, 6), bc, TORSO_B + ["head"])
    # ribs
    for i in range(6):
        y = 1.39 - i * 0.042
        w = 0.125 - abs(i - 1.5) * 0.008
        for s in (-1, 1):
            pts = [(s * 0.02, y + 0.01, -0.055), (s * w * 0.85, y + 0.004, -0.045), (s * w, y - 0.012, 0.02), (s * w * 0.7, y - 0.03, 0.07), (s * 0.02, y - 0.04, 0.085)]
            G, Cc = chain_rings(pts, [(u, 0.007, 0.005) for u in range(5)], 5)
            P.grid(G, bc, TORSO_B, centers=Cc, cap0=True, cap1=True)
    P.hull([(x, y, 0.085) for x in (-0.013, 0.013) for y in (1.19, 1.38)] + [(x, y, 0.07) for x in (-0.013, 0.013) for y in (1.19, 1.38)], bc, ["chest"])
    pelvis = []
    for s in (-1, 1):
        for x, y, z in ((0.03, 1.0, -0.05), (0.13, 1.02, -0.02), (0.12, 0.94, 0.03), (0.04, 0.9, 0.05), (0.06, 0.96, -0.06)):
            pelvis.append((s * x, y, z))
    P.hull(pelvis, bc, ["hips"])
    for s, sd in SIDES:
        P.hull([(0.0, 1.452, 0.04), (s * 0.16, 1.455, -0.01), (0.0, 1.445, 0.03), (s * 0.16, 1.445, -0.02)], bc, ["chest"])
        for chain, bones, r0, r1 in ((F.arm_chain(sd), ARM_B(sd), 0.016, 0.012), (F.leg_chain(sd), LEG_B(sd), 0.02, 0.016)):
            for i in range(2):
                a, b = chain[i], chain[i + 1]
                G, Cc = chain_rings([a, b], [(0.06, r0, r0), (0.5, r0 * 0.75, r0 * 0.75), (0.94, r1, r1)], 6)
                P.grid(G, bc, bones, centers=Cc, cap0=True, cap1=True)
                P.mesh(icosphere(r0 * 1.6, 1, bc).move(*a), bones)
            P.mesh(icosphere(r1 * 1.5, 1, bc).move(*chain[2]), bones)
        wr = F.H[f"hand_{sd}"]
        P.hull([wr + (x, y, z) for x in (-0.008, 0.008) for y in (-0.01, -0.07) for z in (-0.024, 0.024)], bc, [f"hand_{sd}"])
        for j in range(4):
            G, Cc = chain_rings([wr + (0, -0.07, -0.018 + j * 0.012), wr + (-s * 0.004, -0.12, -0.018 + j * 0.013)], [(0, 0.005, 0.005), (1, 0.0035, 0.0035)], 5)
            P.grid(G, bc, [f"hand_{sd}"], centers=Cc, cap1=True)
        an = F.H[f"foot_{sd}"]
        P.hull([(an[0] + x, y, an[2] + z) for x in (-0.03, 0.03) for y in (0.0, 0.04) for z in (-0.05, 0.13)], bc, [f"foot_{sd}"])
    for piece in o.get("wear", []):
        if piece[0] in HEADWEAR:
            headwear(F, piece)
        elif piece[0] == "cape":
            garment(F, piece)
        elif piece[0] not in TOPS:
            K._wear(F.acc, piece, o, lambda n: F.H[n], rng)
    return assemble(F, o)


def assemble(F, o):
    parts, skins = [], []
    for name, P in F.parts.items():
        m, sk = P.build()
        if len(m.f):
            parts.append((m, "palette")); skins.append(sk)
    part_joints = [None] * len(parts)
    if F.acc.parts:
        am, afj = F.acc.build()
        parts.append((am, "palette")); skins.append(None); part_joints.append(afj)
    s = o.get("scale", 1.0)
    if s != 1.0:
        parts = [(pm.scale(s, s, s), k) for pm, k in parts]
    joints = [{"name": n, "parent": NAMES.index(p) if p else -1, "head": tuple(F.H[n] * s)} for n, p, h in SKELETON]
    # every part gets a painted texture of its own (lpk/texbake.py)
    return {"parts": parts, "rig": {"joints": joints, "part_skin": skins, "part_joints": part_joints, "part_tex": [256] * len(parts)}}
