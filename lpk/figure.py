"""Sculpted people (v2 figures).

Realistic proportions (1.78 m adult), built in layers like a real outfit: a skin body, then garments
as their own closed sculpts slightly larger than the body (shirt, trousers, shoes, belt, vest, armour,
skirt, cape ...), a finer head sculpt with face, a separate hair sculpt and headwear. Every layer is a
signed-distance sculpt (lpk/sculpt.py) decimated to a faceted low-poly surface; where layers meet,
the seam is a real crease. Faces hidden under an outer layer are dropped, so no triangles are wasted.
Smooth two-bone skinning on the 16-joint skeleton of the v1 figures, so every clip applies. Held items
(weapons, tools, baskets) stay crisp hard-surface meshes on the hand bones.
"""
from __future__ import annotations
import math
import numpy as np

from .palette import C
from .sculpt import Sculpt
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

TORSO = [  # y, half width, half depth, z offset, bone
    (0.875, 0.135, 0.085, -0.035, "hips"), (0.95, 0.155, 0.1, -0.008, "hips"), (1.03, 0.148, 0.094, 0.0, "hips"),
    (1.1, 0.136, 0.09, 0.004, "spine"), (1.18, 0.143, 0.094, 0.002, "spine"), (1.26, 0.158, 0.1, -0.004, "chest"),
    (1.34, 0.166, 0.102, -0.006, "chest"), (1.41, 0.158, 0.088, -0.012, "chest"),
]
FEM_W = {0.875: 1.08, 0.95: 1.1, 1.03: 1.0, 1.1: 0.88, 1.18: 0.9, 1.26: 0.92, 1.34: 0.9, 1.41: 0.88}


GROUPS = {}
for _sd in ("l", "r"):
    for _b in ("upperarm", "forearm", "hand"):
        GROUPS[f"{_b}_{_sd}"] = "arm_" + _sd
    for _b in ("thigh", "shin", "foot"):
        GROUPS[f"{_b}_{_sd}"] = "leg_" + _sd


class Fig:
    def __init__(self, o):
        self.o = o
        self.fem = o.get("female", False)
        self.bulk = o.get("bulk", 1.0)
        self.belly = 1.0 + 0.3 * float(bool(o.get("belly")))
        self.sw = (0.9 if self.fem else 1.0) * (1 + (self.bulk - 1) * 0.6)       # shoulder width
        self.ar = (0.9 if self.fem else 1.0) * (1 + (self.bulk - 1) * 0.5)       # arm thickness
        self.lr = (1.04 if self.fem else 1.0) * (1 + (self.bulk - 1) * 0.5)      # leg thickness
        self.H = {}
        lw = 1 + (self.bulk - 1) * 0.35
        for n, h in HEAD.items():
            h = h.copy()
            if n.split("_")[0] in ("upperarm", "forearm", "hand"):
                h[0] *= max(self.sw, 0.97)
                h[0] += np.sign(h[0]) * {"upperarm": 0.0, "forearm": 0.012, "hand": 0.03}[n.split("_")[0]]   # slight A-pose
            elif n.split("_")[0] in ("thigh", "shin", "foot"):
                h[0] *= lw
            self.H[n] = h
        self.layers = []         # [name, Sculpt, target tris]
        self.acc = K.Body(SKELETON)

    def layer(self, name, voxel=0.0055, target=800):
        S = Sculpt(voxel, name)
        S.groups = GROUPS
        self.layers.append([name, S, target])
        return S

    def get(self, name):
        for n, S, _ in self.layers:
            if n == name:
                return S
        return None

    def sh(self, sd):
        return self.H[f"upperarm_{sd}"]


# ---------------------------------------------------------------------------- shared shapes
def torso(F, S, col, inflate=0.0, y0=0.0, y1=9.0, k=0.07):
    for y, w, d, z, bone in TORSO:
        if not (y0 <= y <= y1):
            continue
        ww, dd = w, d
        if F.fem:
            ww *= FEM_W[y]
        ww *= 1 + (F.bulk - 1) * (0.6 if y > 1.2 else 0.4)
        if 1.03 <= y <= 1.2:
            ww *= F.belly ** 0.5; dd *= F.belly; z += 0.025 * (F.belly - 1)
        S.ellipsoid((0, y, z), (ww + inflate, 0.075, dd + inflate), col, bone, k)


def shoulders(F, S, col, inflate=0.0):
    for s, sd in SIDES:
        S.capsule((0, 1.46, -0.022), (s * 0.15 * F.sw, 1.43, -0.022), 0.05 + inflate, 0.042 + inflate, col, "chest", 0.05)
        S.ellipsoid((s * 0.168 * F.sw, 1.41, -0.012), (0.055 + inflate, 0.06 + inflate, 0.056 + inflate), col, f"upperarm_{sd}", 0.04)


def chest_shape(F, S, col, inflate=0.0):
    if F.fem:
        for s in (-1, 1):
            S.ellipsoid((s * 0.056, 1.3, 0.072), (0.056 + inflate, 0.055 + inflate, 0.048 + inflate), col, "chest", 0.04)
    else:
        for s in (-1, 1):
            S.ellipsoid((s * 0.064 * F.sw, 1.33, 0.045), (0.068 * F.sw + inflate, 0.046 + inflate, 0.038 + inflate), col, "chest", 0.04)


def upper_arm(F, S, sd, col, inflate=0.0, frac=1.0):
    sh, el = F.sh(sd), F.H[f"forearm_{sd}"]
    end = sh + (el - sh) * frac
    S.capsule(sh, end, 0.047 * F.ar + inflate, (0.047 + (0.037 - 0.047) * frac) * F.ar + inflate, col, f"upperarm_{sd}", 0.035)
    S.ellipsoid(sh + (el - sh) * min(0.42, frac * 0.6) + (0, 0, 0.012), (0.036 * F.ar + inflate, 0.07 * min(1, frac + 0.3), 0.035 * F.ar + inflate), col, f"upperarm_{sd}", 0.03)


def fore_arm(F, S, sd, col, inflate=0.0, frac=1.0):
    el, wr = F.H[f"forearm_{sd}"], F.H[f"hand_{sd}"]
    end = el + (wr + (0, 0.01, 0) - el) * frac
    S.capsule(el, end, 0.037 * F.ar + inflate, (0.037 + (0.025 - 0.037) * frac) * F.ar + inflate, col, f"forearm_{sd}", 0.03)
    S.ellipsoid(el + (wr - el) * 0.27, (0.037 * F.ar + inflate, 0.065, 0.034 * F.ar + inflate), col, f"forearm_{sd}", 0.03)


def thigh(F, S, sd, col, inflate=0.0, frac=1.0):
    hp, kn = F.H[f"thigh_{sd}"], F.H[f"shin_{sd}"]
    s = 1 if sd == "l" else -1
    end = hp + (kn - hp) * frac
    S.capsule(hp + (0, 0.02, 0), end, 0.08 * F.lr + inflate, (0.08 + (0.052 - 0.08) * frac) * F.lr + inflate, col, f"thigh_{sd}", 0.05)
    S.ellipsoid(hp + (kn - hp) * 0.33 * min(1, frac + 0.2) + (s * 0.01, 0, 0.01), (0.068 * F.lr + inflate, 0.14 * min(1, frac + 0.2), 0.07 * F.lr + inflate), col, f"thigh_{sd}", 0.04)


def shin(F, S, sd, col, inflate=0.0, frac=1.0):
    kn, an = F.H[f"shin_{sd}"], F.H[f"foot_{sd}"]
    end = kn + (an + (0, 0.02, 0) - kn) * frac
    S.ellipsoid(kn + (0, 0.0, 0.018), (0.046 + inflate, 0.046 + inflate, 0.042 + inflate), col, f"shin_{sd}", 0.03)
    S.capsule(kn, end, 0.048 + inflate, 0.048 + (0.031 - 0.048) * frac + inflate, col, f"shin_{sd}", 0.035)
    S.ellipsoid(kn + (an - kn) * 0.3 + (0, 0, -0.022), (0.044 + inflate, 0.09, 0.046 + inflate), col, f"shin_{sd}", 0.035)


def pelvis(F, S, col, inflate=0.0):
    torso(F, S, col, inflate, 0.0, 1.04)
    S.ellipsoid((0, 0.88, -0.06), (0.125 * (1.1 if F.fem else 1) + inflate, 0.07, 0.06 + inflate), col, "hips", 0.05)


def hand(F, S, sd, col):
    s = 1 if sd == "l" else -1
    k = 0.9 if F.fem else 1.0
    wr = F.H[f"hand_{sd}"]; b = f"hand_{sd}"
    S.capsule(wr + (0, 0.025, 0), wr + (s * 0.004, -0.02, 0.0), 0.026 * k, 0.025 * k, col, b, 0.02)
    palm = wr + (s * 0.005, -0.055 * k, 0.002)
    S.ellipsoid(palm, (0.017 * k, 0.045 * k, 0.04 * k), col, b, 0.02)
    S.box(palm + (s * 0.001, -0.058 * k, 0.006), (0.012 * k, 0.034 * k, 0.034 * k), 0.011 * k, col, b, 0.015, rot=(-10, 0, s * 3))
    S.capsule(palm + (s * 0.006, 0.01, 0.03 * k), palm + (s * 0.01, -0.035 * k, 0.05 * k), 0.012 * k, 0.009 * k, col, b, 0.012)


# ---------------------------------------------------------------------------- layers
def skin_body(F):
    o = F.o; sk = o.get("skin", C.SKIN_MID)
    S = F.layer("skin", 0.0055, 2400)
    torso(F, S, sk); shoulders(F, S, sk); chest_shape(F, S, sk)
    S.ellipsoid((0, 0.88, -0.06), (0.125 * (1.1 if F.fem else 1), 0.07, 0.06), sk, "hips", 0.05)
    S.capsule((0, 1.42, -0.012), (0, 1.57, -0.004), 0.052 if not F.fem else 0.044, 0.046 if not F.fem else 0.04, sk, "chest", 0.04)
    for s, sd in SIDES:
        upper_arm(F, S, sd, sk); fore_arm(F, S, sd, sk); hand(F, S, sd, o.get("gloves", sk))
        thigh(F, S, sd, sk); shin(F, S, sd, sk)
        an = F.H[f"foot_{sd}"]
        bare = o.get("shoe_kind") in ("bare", "sandal")
        S.ellipsoid(an + (0, -0.04 if bare else -0.05, 0.045), (0.04, 0.035, 0.1) if bare else (0.034, 0.026, 0.085), sk, f"foot_{sd}", 0.03)


def shirt(F):
    o = F.o
    col = o.get("shirt", C.CLOTH); sl = o.get("sleeve", col)
    ls = o.get("long_sleeve", True)
    S = F.layer("shirt", 0.0055, 1500)
    torso(F, S, col, 0.009, 1.0, 9); shoulders(F, S, col, 0.009); chest_shape(F, S, col, 0.009)
    S.ellipsoid((0, 1.46, -0.008), (0.064, 0.02, 0.06), o.get("collar", col), "chest", 0.015)       # collar
    for s, sd in SIDES:
        upper_arm(F, S, sd, sl, 0.009, 1.0 if ls else 0.5)
        if ls:
            fore_arm(F, S, sd, sl, 0.01, 0.82)
            wr = F.H[f"hand_{sd}"]
            S.disc(wr + (0, 0.075, 0), wr + (0, 0.045, 0), 0.031 * F.ar + 0.011, 0.03 * F.ar + 0.01, 0.006, o.get("cuff", sl), f"forearm_{sd}", 0.008)


def trousers(F):
    o = F.o; col = o.get("pants", C.TRIM)
    tr = o.get("trousers", "long")
    S = F.layer("pants", 0.0055, 1200)
    pelvis(F, S, col, 0.008)
    for s, sd in SIDES:
        if tr == "shorts":
            thigh(F, S, sd, col, 0.01, 0.6)
            continue
        thigh(F, S, sd, col, 0.008)
        if tr == "knee":
            shin(F, S, sd, col, 0.01, 0.25)
        else:
            kn, an = F.H[f"shin_{sd}"], F.H[f"foot_{sd}"]
            S.ellipsoid(kn + (0, 0.0, 0.018), (0.054, 0.05, 0.05), col, f"shin_{sd}", 0.03)
            S.capsule(kn, an + (0, 0.055, 0.0), 0.054, 0.05, col, f"shin_{sd}", 0.04)                 # falls straight


def shoes(F):
    o = F.o; col = o.get("shoes", C.TRIM_DARK); boots = o.get("boots"); kind = o.get("shoe_kind", "shoe")
    if kind == "bare":
        return
    S = F.layer("shoes", 0.0045, 700)
    for s, sd in SIDES:
        an = F.H[f"foot_{sd}"]; b = f"foot_{sd}"
        if kind == "sandal":
            S.box(an + (0, -0.078, 0.045), (0.045, 0.008, 0.115), 0.006, col, b, 0.005)
            S.capsule(an + (-0.04, -0.07, 0.07), an + (0.04, -0.07, 0.07), 0.008, 0.008, col, b, 0.004)
            continue
        S.box(an + (s * 0.003, -0.045, 0.035), (0.045, 0.036, 0.095), 0.03, col, b, 0.03)
        S.ellipsoid(an + (s * 0.004, -0.05, 0.11), (0.044, 0.034, 0.045), col, b, 0.03)
        S.box(an + (s * 0.003, -0.079, 0.036), (0.046, 0.007, 0.1), 0.006, C.TRIM_DARK if col != C.TRIM_DARK else C.SOIL_DARK, b, 0.004)
        S.capsule(an + (0, -0.01, -0.012), an + (0, 0.045, -0.01), 0.042, 0.037, col, b, 0.03)
    if boots is not None:
        B = F.layer("boots", 0.0055, 500)
        for s, sd in SIDES:
            an, kn = F.H[f"foot_{sd}"], F.H[f"shin_{sd}"]
            B.capsule(an + (0, 0.0, -0.006), an + (kn - an) * 0.62, 0.052, 0.058, boots, f"shin_{sd}", 0.03)
            B.disc(an + (kn - an) * 0.58, an + (kn - an) * 0.68, 0.06, 0.066, 0.008, boots, f"shin_{sd}", 0.006)
            B.box(an + (s * 0.003, -0.045, 0.035), (0.047, 0.038, 0.097), 0.03, boots, f"foot_{sd}", 0.03)


def belt(F, col, buckle=C.FLOWER_YELLOW, y=1.012, h=0.02, extra=0.0):
    S = F.layer("belt", 0.0045, 300)
    bw = 0.155 * (1.06 if F.fem else 1)
    S.ellipsoid((0, y, -0.004), (bw + 0.02 + extra, h, 0.1 + 0.02 + extra + 0.012 * (F.belly - 1)), col, "hips", 0.004)
    if buckle is not None:
        S.box((0, y, 0.122 + extra + 0.014 * (F.belly - 1)), (0.022, h * 0.85, 0.008), 0.004, buckle, "hips", 0.002)
    return S


# ---------------------------------------------------------------------------- head, face, hair
def head(F):
    o = F.o
    sk = o.get("skin", C.SKIN_MID)
    hair = o.get("hair", C.HAIR_BROWN)
    k = 0.96 if F.fem else 1.0
    c = np.array((0, 1.655, 0.0))
    B = "head"
    S = F.layer("head", 0.003, 1500)
    S.capsule((0, 1.49, -0.012), (0, 1.6, 0.0), 0.048 * k, 0.045 * k, sk, B, 0.02)                       # neck
    S.ellipsoid(c + (0, 0.012, -0.012), (0.083 * k, 0.1, 0.098), sk, B, 0.03)                           # cranium
    S.ellipsoid(c + (0, -0.045, 0.028), (0.066 * k, 0.07, 0.072), sk, B, 0.035)                         # face / jaw
    S.ellipsoid(c + (0, -0.095, 0.058), (0.03 * k, 0.024, 0.026), sk, B, 0.025)                         # chin
    jaw = o.get("jaw", 1.0)
    for s in (-1, 1):
        S.ellipsoid(c + (s * 0.05 * k, -0.07, 0.025), (0.022 * jaw, 0.03, 0.035), sk, B, 0.025)
        S.ellipsoid(c + (s * 0.047 * k, -0.025, 0.058), (0.024, 0.016, 0.018), sk, B, 0.02)               # cheekbones
    S.ellipsoid(c + (0, 0.022, 0.07), (0.058 * k, 0.014, 0.022), sk, B, 0.02)                           # brow ridge
    ns = o.get("nose", 1.0)
    S.capsule(c + (0, 0.012, 0.086), c + (0, -0.03, 0.1 + 0.008 * ns), 0.009 * ns, 0.012 * ns, sk, B, 0.012)
    S.ellipsoid(c + (0, -0.036, 0.098 + 0.008 * ns), (0.016 * ns, 0.012, 0.012), sk, B, 0.01)
    for s in (-1, 1):
        S.ellipsoid(c + (s * 0.011 * ns, -0.04, 0.094), (0.01 * ns, 0.008, 0.009), sk, B, 0.008)
    lip = o.get("lip_color", LIPS.get(sk, C.SKIN_DARK))
    S.ellipsoid(c + (0, -0.062, 0.086), (0.021, 0.0065, 0.009), lip, B, 0.005)
    S.ellipsoid(c + (0, -0.072, 0.084), (0.019, 0.0075, 0.009), lip, B, 0.005)
    S.box(c + (0, -0.067, 0.095), (0.02, 0.0013, 0.006), 0.001, sk, B, 0.003, op="sub")
    eye_col = o.get("eye_color", C.TRIM_DARK)
    glow = o.get("glow")
    for s in (-1, 1):
        e = c + (s * 0.031 * k, 0.0, 0.074)
        S.ellipsoid(e + (0, 0.0, 0.006), (0.017, 0.01, 0.01), sk, B, 0.008, op="sub")                    # socket
        S.ellipsoid(e, (0.0125, 0.0095, 0.009), C.LAVA if glow else C.FLOWER_WHITE, B, 0.0)
        if not glow:
            S.ellipsoid(e + (0, -0.0005, 0.0068), (0.0068, 0.0072, 0.0035), eye_col, B, 0.0)           # iris
        S.ellipsoid(e + (0, 0.0095, 0.003), (0.016, 0.0042, 0.0085), sk, B, 0.004)                         # upper lid
        if not o.get("no_brows"):
            S.ellipsoid(c + (s * 0.033 * k, 0.023, 0.087), (0.019, 0.0048, 0.0065), o.get("brow", hair), B, 0.003, rot=(0, 0, -s * 8))
        ear = c + (s * 0.083 * k, -0.012, -0.01)
        if o.get("ears") == "pointy":
            S.capsule(ear, ear + (s * 0.06, 0.045, -0.025), 0.017, 0.004, sk, B, 0.01)
        else:
            S.ellipsoid(ear, (0.011, 0.027, 0.017), sk, B, 0.008, rot=(0, -s * 15, 0))
    if o.get("tusks"):
        for s in (-1, 1):
            S.capsule(c + (s * 0.022, -0.075, 0.084), c + (s * 0.03, -0.045, 0.1), 0.006, 0.002, C.CREAM, B, 0.002)
    hair_layer(F, c, k)
    for piece in o.get("wear", []):
        headwear(F, piece, c, k)


COVERING = {"helmet", "crest_helmet", "cap", "hood", "headscarf", "turban", "helmet_work", "scholar_hat", "wizard_hat", "kasa", "straw_hat"}


def hair_layer(F, c, k):
    o = F.o
    hair = o.get("hair", C.HAIR_BROWN); hs = o.get("hair_style", "short")
    B = "head"
    covered = any(w[0] in COVERING for w in o.get("wear", []))
    fringe = hs == "bald" and hair == C.HAIR_GREY
    if hs in ("bald", "none") and not o.get("beard") and not fringe:
        return
    S = F.layer("hair", 0.0035, 700)
    if hs not in ("bald", "none"):
        if covered:
            S.ellipsoid(c + (0, -0.03, -0.06), (0.088 * k, 0.055, 0.058), hair, B, 0.015)
            for s in (-1, 1):
                S.ellipsoid(c + (s * 0.08 * k, -0.01, 0.02), (0.013, 0.03, 0.028), hair, B, 0.01)
        else:
            S.ellipsoid(c + (0, 0.032, -0.016), (0.091 * k, 0.09, 0.105), hair, B, 0.012, rot=(-14, 0, 0))
            S.ellipsoid(c + (0, -0.02, -0.056), (0.088 * k, 0.07, 0.062), hair, B, 0.015)
            for s in (-1, 1):
                S.ellipsoid(c + (s * 0.08 * k, -0.005, 0.02), (0.013, 0.035, 0.03), hair, B, 0.01)
            if hs == "short":
                S.ellipsoid(c + (0.015, 0.078, 0.035), (0.072, 0.03, 0.062), hair, B, 0.015, rot=(0, 0, -10))
            elif hs in ("long", "pony", "bun", "braid"):
                S.ellipsoid(c + (0, 0.062, 0.02), (0.09 * k, 0.05, 0.082), hair, B, 0.015)
                for s in (-1, 1):
                    S.capsule(c + (s * 0.072, 0.045, 0.045), c + (s * 0.084, -0.03, 0.03), 0.022, 0.016, hair, B, 0.01)
            elif hs == "topknot":
                S.ellipsoid(c + (0, 0.108, -0.02), (0.022, 0.032, 0.022), hair, B, 0.01)
        if hs == "long":
            S.box(c + (0, -0.1, -0.078), (0.086, 0.13, 0.03), 0.025, hair, B, 0.03, rot=(-8, 0, 0))
            for s in (-1, 1):
                S.capsule(c + (s * 0.082, -0.01, 0.0), c + (s * 0.092, -0.17, -0.03), 0.024, 0.016, hair, B, 0.02)
        elif hs == "pony":
            S.ellipsoid(c + (0, 0.02, -0.108), (0.022, 0.022, 0.02), hair, B, 0.01)
            S.chain([c + (0, 0.015, -0.118), c + (0, -0.06, -0.138), c + (0, -0.16, -0.122)], [0.024, 0.02, 0.008], hair, B, 0.01)
        elif hs == "bun":
            S.ellipsoid(c + (0, 0.05, -0.108), (0.042, 0.04, 0.038), hair, B, 0.012)
        elif hs == "braid":
            S.chain([c + (0, -0.02, -0.1), c + (0, -0.1, -0.12), c + (0, -0.2, -0.11), c + (0, -0.28, -0.1)], [0.022, 0.02, 0.017, 0.01], hair, B, 0.004)
    elif fringe:
        S.ellipsoid(c + (0, -0.015, -0.047), (0.09 * k, 0.04, 0.076), hair, B, 0.01)
    if o.get("beard"):
        bc = o.get("beard_color", hair)
        S.ellipsoid(c + (0, -0.08, 0.052), (0.062 * k, 0.05, 0.05), bc, B, 0.02)
        S.ellipsoid(c + (0, -0.105, 0.067), (0.036, 0.04, 0.03), bc, B, 0.02)
        for s in (-1, 1):
            S.ellipsoid(c + (s * 0.052 * k, -0.05, 0.032), (0.022, 0.04, 0.036), bc, B, 0.015)
            S.ellipsoid(c + (s * 0.014, -0.053, 0.095), (0.017, 0.006, 0.009), bc, B, 0.004, rot=(0, 0, s * 12))
        if o.get("beard") == "long":
            S.capsule(c + (0, -0.11, 0.072), c + (0, -0.23, 0.062), 0.04, 0.012, bc, B, 0.02)
        S.box(c + (0, -0.066, 0.1), (0.017, 0.006, 0.02), 0.004, bc, B, 0.004, op="sub")                   # mouth opening


def headwear(F, piece, c, k):
    kind = piece[0]; col = piece[1] if len(piece) > 1 else C.CLOTH
    B = "head"
    if kind not in COVERING and kind not in ("crown", "headband", "veil"):
        return
    S = F.layer("hat_" + kind, 0.0035, 600)
    if kind == "straw_hat":
        S.ellipsoid(c + (0, 0.075, -0.01), (0.1, 0.07, 0.112), C.WOOD_LIGHT, B, 0.01)
        S.disc(c + (0, 0.048, -0.01), c + (0, 0.062, -0.01), 0.2, 0.17, 0.006, C.WOOD_LIGHT, B, 0.012)
        S.disc(c + (0, 0.068, -0.01), c + (0, 0.094, -0.01), 0.101, 0.099, 0.003, col, B, 0.002)
    elif kind == "kasa":
        S.disc(c + (0, 0.04, -0.01), c + (0, 0.17, -0.01), 0.23, 0.012, 0.006, C.WOOD_LIGHT, B, 0.004)
        S.ellipsoid(c + (0, 0.035, -0.01), (0.1, 0.06, 0.11), C.WOOD_LIGHT, B, 0.01, op="sub")
        S.paint(lambda p, n: (p[:, 1] - c[1] < 0.05) & (n[:, 1] < 0.2), C.WOOD, 1)
    elif kind in ("helmet", "crest_helmet"):
        S.ellipsoid(c + (0, 0.035, -0.012), (0.1 * k, 0.1, 0.112), C.STONE_LIGHT, B, 0.006)
        S.disc(c + (0, -0.012, -0.012), c + (0, 0.008, -0.012), 0.108, 0.105, 0.004, C.METAL, B, 0.004)
        S.box(c + (0, -0.002, 0.11), (0.008, 0.045, 0.01), 0.004, C.STONE_LIGHT, B, 0.004)
        for s in (-1, 1):
            S.box(c + (s * 0.086, -0.055, 0.03), (0.01, 0.045, 0.035), 0.008, C.STONE_LIGHT, B, 0.006)
        if kind == "crest_helmet":
            S.box(c + (0, 0.135, -0.02), (0.012, 0.04, 0.12), 0.01, col, B, 0.01)
    elif kind == "turban":
        for i, y in enumerate((0.03, 0.062, 0.094)):
            S.ellipsoid(c + (0, y, -0.01), (0.112 - i * 0.012, 0.036, 0.118 - i * 0.012), col, B, 0.02, rot=(0, 0, (i - 1) * 8))
        S.ellipsoid(c + (0, 0.07, 0.104), (0.018, 0.022, 0.01), C.ACCENT, B, 0.004)
    elif kind in ("headscarf", "hood"):
        hood = kind == "hood"
        S.ellipsoid(c + (0, 0.022 + (0.01 if hood else 0), -0.025), (0.103 * k, 0.123, 0.123), col, B, 0.01)
        S.capsule(c + (0, -0.06, -0.05), (0, 1.44, -0.05), 0.092, 0.13 if hood else 0.102, col, B, 0.03)
        S.ellipsoid(c + (0, -0.02, 0.085), (0.074, 0.097, 0.062), col, B, 0.006, op="sub")
        if hood:
            S.ellipsoid(c + (0, 0.1, -0.075), (0.062, 0.062, 0.072), col, B, 0.03)
    elif kind == "crown":
        S.disc(c + (0, 0.065, -0.01), c + (0, 0.1, -0.01), 0.092, 0.097, 0.004, C.FLOWER_YELLOW, B, 0.003)
        for i in range(7):
            a = 2 * math.pi * i / 7
            S.capsule(c + (math.sin(a) * 0.09, 0.095, -0.01 + math.cos(a) * 0.09), c + (math.sin(a) * 0.094, 0.135, -0.01 + math.cos(a) * 0.094), 0.012, 0.004, C.FLOWER_YELLOW, B, 0.003)
        S.ellipsoid(c + (0, 0.085, 0.087), (0.012, 0.012, 0.008), C.RED, B, 0.002)
    elif kind == "wizard_hat":
        S.disc(c + (0, 0.058, -0.01), c + (0, 0.07, -0.01), 0.2, 0.16, 0.005, col, B, 0.012)
        S.chain([c + (0, 0.072, -0.01), c + (0, 0.2, -0.03), c + (0, 0.3, -0.07), c + (0, 0.36, -0.13)], [0.097, 0.06, 0.03, 0.008], col, B, 0.02)
        S.disc(c + (0, 0.075, -0.01), c + (0, 0.098, -0.012), 0.1, 0.094, 0.003, C.FLOWER_YELLOW, B, 0.002)
    elif kind == "cap":
        S.ellipsoid(c + (0, 0.058, -0.008), (0.096 * k, 0.07, 0.106), col, B, 0.006)
        S.box(c + (0, 0.055, 0.118), (0.07, 0.006, 0.04), 0.005, col, B, 0.004, rot=(-10, 0, 0))
    elif kind == "helmet_work":
        S.ellipsoid(c + (0, 0.052, -0.01), (0.102 * k, 0.09, 0.114), C.FLOWER_YELLOW, B, 0.006)
        S.disc(c + (0, 0.014, 0.0), c + (0, 0.026, 0.0), 0.124, 0.112, 0.004, C.FLOWER_YELLOW, B, 0.006)
        S.box(c + (0, 0.135, -0.01), (0.012, 0.015, 0.09), 0.008, C.FLOWER_YELLOW, B, 0.01)
    elif kind == "scholar_hat":
        S.disc(c + (0, 0.04, -0.01), c + (0, 0.14, -0.01), 0.096, 0.086, 0.006, C.TRIM_DARK, B, 0.004)
        S.box(c + (0, 0.15, -0.03), (0.17, 0.006, 0.025), 0.005, C.TRIM_DARK, B, 0.003)
    elif kind == "headband":
        S.disc(c + (0, 0.03, -0.01), c + (0, 0.052, -0.01), 0.097 * k, 0.095 * k, 0.004, col, B, 0.003)
    elif kind == "veil":
        S.ellipsoid(c + (0, -0.06, 0.062), (0.077, 0.056, 0.056), col, B, 0.01)


# ---------------------------------------------------------------------------- garments from the outfit list
TOPS = {"jacket", "vest", "tabard", "mail", "segmented", "hivis", "apron", "sash", "obi", "backpack", "cape", "skirt"}
HEADWEAR = COVERING | {"crown", "headband", "veil", "glow_eyes"}


def garment(F, w):
    kind = w[0]; col = w[1] if len(w) > 1 else C.CLOTH
    if kind == "skirt":
        L = w[2] if len(w) > 2 else 0.6
        S = F.layer("skirt", 0.0065, 900)
        wdt = 0.168 * (1.08 if F.fem else 1)
        top, bot = 1.02, 1.02 - L * 1.05
        flare = 0.12 if L > 0.7 else 0.2
        S.disc((0, top, -0.005), (0, bot, -0.012), wdt * (1 + (F.bulk - 1) * 0.4), wdt * (1 + (F.bulk - 1) * 0.4) + L * flare, 0.012, col, "hips", 0.02)
        S.ellipsoid((0, top + 0.02, -0.004), (wdt + 0.004, 0.06, 0.112 + 0.012 * (F.belly - 1)), col, "hips", 0.03)
        S.paint(lambda p, n: p[:, 1] < bot + 0.03, C.TRIM_DARK if col != C.TRIM_DARK else C.TRIM, 1)
    elif kind == "apron":
        S = F.layer("apron", 0.005, 400)
        sk = next((w2 for w2 in F.o.get("wear", []) if w2[0] == "skirt"), None)
        if F.fem:
            S.box((0, 1.24, 0.15), (0.1, 0.1, 0.01), 0.008, col, "chest", 0.02, rot=(-14, 0, 0))
        else:
            S.box((0, 1.25, 0.132 + 0.02 * (F.belly - 1) + 0.03 * (F.bulk - 1)), (0.105, 0.12, 0.01), 0.01, col, "chest", 0.02, rot=(-6, 0, 0))
        if sk is not None:
            L = sk[2] if len(sk) > 2 else 0.6
            slope = (0.12 if L > 0.7 else 0.2) / 1.05
            ang = math.degrees(math.atan(slope))
            top_r = 0.168 * (1.08 if F.fem else 1) + 0.014
            hl = min(0.3, L * 0.45)
            S.box((0, 1.0 - hl, top_r + slope * hl + 0.006), (0.15, hl, 0.008), 0.008, col, "hips", 0.02, rot=(-ang, 0, 0))
        else:
            S.box((0, 0.79, 0.135 + 0.02 * (F.belly - 1)), (0.165, 0.23, 0.012), 0.01, col, "hips", 0.02, rot=(-5, 0, 0))
        S.ellipsoid((0, 1.012, -0.004), (0.195 * (1.04 if F.fem else 1), 0.014, 0.125 + 0.012 * (F.belly - 1)), col, "hips", 0.004)
        for s in (-1, 1):
            S.capsule((s * 0.08, 1.37, 0.1), (s * 0.06, 1.47, -0.02), 0.008, 0.008, col, "chest", 0.004)
    elif kind in ("vest", "hivis"):
        vc = C.FIRE if kind == "hivis" else col
        S = F.layer(kind, 0.0045, 1100)
        torso(F, S, vc, 0.02, 1.03, 1.41)
        chest_shape(F, S, vc, 0.02)
        for s, sd in SIDES:
            S.capsule((s * 0.15 * F.sw, 1.44, -0.02), (s * 0.06, 1.445, -0.02), 0.036, 0.036, vc, "chest", 0.03)
        if kind == "vest":
            S.box((0, 1.3, 0.13), (0.035, 0.2, 0.05), 0.0, vc, "chest", 0.004, rot=(0, 45, 0), op="sub")       # V opening
        else:
            S.paint(lambda p, n: (np.abs(p[:, 1] - 1.16) < 0.016) | (np.abs(p[:, 1] - 1.3) < 0.016), C.CREAM, 2)
    elif kind == "jacket":
        S = F.layer("jacket", 0.0055, 1500)
        torso(F, S, col, 0.022, 0.94, 9); shoulders(F, S, col, 0.022); chest_shape(F, S, col, 0.022)
        S.ellipsoid((0, 0.93, -0.005), (0.18, 0.06, 0.12), col, "hips", 0.04)
        for s, sd in SIDES:
            upper_arm(F, S, sd, col, 0.02); fore_arm(F, S, sd, col, 0.021, 0.8)
        S.box((0, 1.33, 0.14), (0.04, 0.16, 0.06), 0.0, col, "chest", 0.012, rot=(0, 45, 0), op="sub")
        for y in (1.16, 1.06):
            S.ellipsoid((0.0, y, 0.118 + 0.03 * (F.belly - 1)), (0.008, 0.008, 0.006), C.TRIM_DARK, "spine", 0.0)
    elif kind == "tabard":
        S = F.layer("tabard", 0.0055, 600)
        torso(F, S, col, 0.026, 1.18, 1.41)
        for z, sg in ((0.125, 1), (-0.12, -1)):
            S.box((0, 0.86, z), (0.125, 0.22, 0.012), 0.01, col, "hips", 0.02, rot=(sg * 4, 0, 0))
        S.paint(lambda p, n: (np.abs(p[:, 1] - 0.66) < 0.014), C.FLOWER_YELLOW, 1)
        S.paint(lambda p, n: (np.abs(p[:, 0]) < 0.04) & (np.abs(p[:, 1] - 1.26) < 0.045) & (p[:, 2] > 0.1), C.FLOWER_YELLOW, 3)
    elif kind == "mail":
        S = F.layer("mail", 0.0055, 1300)
        torso(F, S, C.STONE_LIGHT, 0.018, 0.94, 9); shoulders(F, S, C.STONE_LIGHT, 0.018); chest_shape(F, S, C.STONE_LIGHT, 0.018)
        S.ellipsoid((0, 0.9, -0.005), (0.165 * (1 + (F.bulk - 1) * 0.4), 0.06, 0.11), C.STONE_LIGHT, "hips", 0.05)
        S.paint(lambda p, n: p[:, 1] < 0.88, C.METAL, 1)
        for s, sd in SIDES:
            upper_arm(F, S, sd, C.STONE_LIGHT, 0.02, 0.8)
            P = F.layer(f"pauldron_{sd}", 0.0045, 250)
            P.ellipsoid((s * 0.175 * F.sw, 1.435, -0.012), (0.074, 0.048, 0.074), C.METAL, f"upperarm_{sd}", 0.01)
            P.ellipsoid((s * 0.19 * F.sw, 1.405, -0.012), (0.07, 0.04, 0.07), C.METAL, f"upperarm_{sd}", 0.01)
    elif kind == "segmented":
        S = F.layer("lorica", 0.005, 1400)
        torso(F, S, C.METAL, 0.026, 1.25, 9); chest_shape(F, S, C.METAL, 0.026)
        torso(F, S, C.STONE_LIGHT, 0.02, 1.03, 1.2)
        shoulders(F, S, C.METAL, 0.024)
        for i, y in enumerate(np.arange(1.04, 1.25, 0.042)):                    # overlapping hoops, real ridges
            w = np.interp(y, [t[0] for t in TORSO], [t[1] for t in TORSO]) * (1 + (F.bulk - 1) * 0.4)
            if F.fem:
                w *= 0.92
            d = np.interp(y, [t[0] for t in TORSO], [t[2] for t in TORSO]) * (F.belly if 1.03 <= y <= 1.2 else 1)
            S.ellipsoid((0, y, 0.004), (w + 0.042, 0.03, d + 0.04), C.STONE_LIGHT if i % 2 else C.METAL, "spine" if y < 1.2 else "chest", 0.008)
        for s, sd in SIDES:
            P = F.layer(f"pauldron_{sd}", 0.0045, 300)
            for j in range(3):
                P.ellipsoid((s * (0.172 + j * 0.012) * F.sw, 1.445 - j * 0.035, -0.012), (0.074, 0.03, 0.074), C.METAL if j % 2 == 0 else C.STONE_LIGHT, f"upperarm_{sd}", 0.006)
    elif kind == "sash":
        S = belt(F, col, None, 1.012, 0.03, 0.006)
        S.capsule((0.09, 1.0, 0.125), (0.1, 0.85, 0.14), 0.02, 0.015, col, "hips", 0.01)
    elif kind == "obi":
        S = belt(F, col, None, 1.06, 0.06, 0.004)
        S.box((0, 1.06, -0.16), (0.09, 0.05, 0.035), 0.025, col, "spine", 0.01)
    elif kind == "backpack":
        S = F.layer("backpack", 0.0055, 500)
        S.box((0, 1.24, -0.17), (0.13, 0.17, 0.07), 0.05, col, "chest", 0.02)
        S.box((0, 1.15, -0.236), (0.1, 0.06, 0.02), 0.015, C.TRIM, "chest", 0.01)
        S.capsule((-0.13, 1.42, -0.17), (0.13, 1.42, -0.17), 0.045, 0.045, C.REED, "chest", 0.01)
        for s in (-1, 1):
            S.capsule((s * 0.09, 1.45, -0.06), (s * 0.1, 1.15, 0.115), 0.013, 0.013, C.TRIM, "chest", 0.006)
    elif kind == "cape":
        S = F.layer("cape", 0.006, 700)
        S.box((0, 1.0, -0.15), (0.22, 0.45, 0.018), 0.015, col, "chest", 0.01, rot=(-8, 0, 0))
        S.box((0, 0.68, -0.2), (0.27, 0.2, 0.018), 0.015, col, "chest", 0.05, rot=(-14, 0, 0))
        for s in (-1, 1):
            S.ellipsoid((s * 0.17 * F.sw, 1.44, -0.02), (0.078, 0.036, 0.082), col, "chest", 0.03)
        S.ellipsoid((0, 1.47, -0.03), (0.092, 0.03, 0.078), col, "chest", 0.03)


# ---------------------------------------------------------------------------- assemble
def human(o, rng, scale_tris=1.0):
    """-> {"parts", "rig"}; the caller adds clips."""
    if any(w[0] == "glow_eyes" for w in o.get("wear", [])):
        o = dict(o, glow=True)
    F = Fig(o)
    skin_body(F)
    robe = any(w[0] == "skirt" and (len(w) < 3 or w[2] > 0.7) for w in o.get("wear", []))
    if not o.get("no_top"):
        shirt(F)
    if not robe or o.get("pants_under"):
        trousers(F)
    shoes(F)
    kinds = [w[0] for w in o.get("wear", [])]
    if o.get("belt", C.TRIM_DARK) is not None and "sash" not in kinds and "obi" not in kinds:
        belt(F, o.get("belt", C.TRIM_DARK))
    for w in o.get("wear", []):
        if w[0] in TOPS:
            garment(F, w)
    head(F)
    for piece in o.get("wear", []):
        if piece[0] not in TOPS and piece[0] not in HEADWEAR:
            K._wear(F.acc, piece, o, lambda n: F.H[n], rng)
    # culling: every layer loses the faces hidden inside the layers worn over it
    names = [L[0] for L in F.layers]
    garments = ("shirt", "pants", "boots", "shoes", "belt", "skirt", "apron", "vest", "hivis", "jacket", "mail", "lorica", "tabard", "cape", "backpack")
    over = {
        "skin": [n for n in names if n in garments or n.startswith("pauldron")],
        "pants": [n for n in names if n in ("shirt", "boots", "skirt", "jacket", "mail", "belt", "tabard", "apron")],
        "shirt": [n for n in names if n in ("vest", "hivis", "jacket", "mail", "lorica", "belt", "tabard", "apron", "skirt") or n.startswith("pauldron")],
        "head": ["hair"] + [n for n in names if n.startswith("hat_")],
        "hair": [n for n in names if n.startswith("hat_")],
        "mail": [n for n in names if n in ("tabard", "belt") or n.startswith("pauldron")],
        "shoes": [n for n in names if n == "boots"],
    }
    if o.get("bandage"):
        bandage(F)
    return assemble(F, o, over)


# ---------------------------------------------------------------------------- undead
def skeleton(o, rng):
    """Bone figure on the same rig: skull with sockets, spine, rib cage, pelvis, knobbly limb bones."""
    F = Fig(dict(o, female=False))
    bone_c = o.get("bone", C.CREAM)
    S = F.layer("bones", 0.0045, 3200)
    c = np.array((0, 1.655, 0.0)); B = "head"
    S.ellipsoid(c + (0, 0.015, -0.01), (0.078, 0.092, 0.092), bone_c, B, 0.02)
    S.ellipsoid(c + (0, -0.035, 0.03), (0.06, 0.055, 0.065), bone_c, B, 0.03)
    S.box(c + (0, -0.09, 0.045), (0.042, 0.018, 0.04), 0.012, bone_c, B, 0.015)                      # jaw
    for s in (-1, 1):
        S.ellipsoid(c + (s * 0.03, -0.005, 0.078), (0.021, 0.019, 0.03), bone_c, B, 0.006, op="sub")    # eye sockets
        S.ellipsoid(c + (s * 0.03, -0.005, 0.07), (0.008, 0.008, 0.006), C.LAVA, B, 0.0)               # glow
        S.capsule(c + (s * 0.06, -0.05, 0.02), c + (s * 0.045, -0.095, 0.03), 0.012, 0.01, bone_c, B, 0.01)
    S.ellipsoid(c + (0, -0.04, 0.098), (0.008, 0.012, 0.02), bone_c, B, 0.004, op="sub")                  # nose hole
    for i in range(6):
        S.box(c + ((i - 2.5) * 0.011, -0.07, 0.085), (0.004, 0.008, 0.004), 0.002, C.FLOWER_WHITE, B, 0.0)  # teeth
    for i in range(14):                                                                                  # spine
        y = 0.98 + i * 0.04
        b = "hips" if y < 1.06 else ("spine" if y < 1.25 else ("chest" if y < 1.53 else "head"))
        S.ellipsoid((0, y, -0.05 + 0.02 * math.sin(i * 0.4)), (0.024, 0.016, 0.022), bone_c, b, 0.012)
    for i in range(6):                                                                                   # ribs
        y = 1.38 - i * 0.045
        w = 0.13 - abs(i - 1.5) * 0.008
        for s in (-1, 1):
            pts = [np.array((s * 0.02, y + 0.01, -0.06)), np.array((s * w, y, -0.03)), np.array((s * (w + 0.005), y - 0.02, 0.04)),
                   np.array((s * 0.03, y - 0.035, 0.085))]
            S.chain(pts, [0.008, 0.009, 0.009, 0.007], bone_c, "chest" if y > 1.25 else "spine", 0.006)
    S.box((0, 1.27, 0.09), (0.014, 0.08, 0.008), 0.006, bone_c, "chest", 0.008)                          # sternum
    for s in (-1, 1):
        sd = "l" if s > 0 else "r"
        S.capsule((0.0, 1.44, 0.04), (s * 0.16, 1.45, -0.01), 0.008, 0.008, bone_c, "chest", 0.006)       # clavicle
        S.ellipsoid((s * 0.11, 1.39, -0.07), (0.05, 0.06, 0.012), bone_c, "chest", 0.01)                  # shoulder blade
        S.ellipsoid((s * 0.08, 0.97, -0.01), (0.06, 0.045, 0.05), bone_c, "hips", 0.02)                   # pelvis wings
        sh, el, wr = F.H[f"upperarm_{sd}"], F.H[f"forearm_{sd}"], F.H[f"hand_{sd}"]
        for a, b_, bn, r in ((sh, el, f"upperarm_{sd}", 0.016), (el, wr, f"forearm_{sd}", 0.012)):
            S.capsule(a, b_, r, r * 0.8, bone_c, bn, 0.01)
            S.ellipsoid(a, (r * 1.7,) * 3, bone_c, bn, 0.008); S.ellipsoid(b_, (r * 1.5,) * 3, bone_c, bn, 0.008)
        hp, kn, an = F.H[f"thigh_{sd}"], F.H[f"shin_{sd}"], F.H[f"foot_{sd}"]
        for a, b_, bn, r in ((hp, kn, f"thigh_{sd}", 0.02), (kn, an, f"shin_{sd}", 0.016)):
            S.capsule(a, b_, r, r * 0.85, bone_c, bn, 0.01)
            S.ellipsoid(a, (r * 1.6,) * 3, bone_c, bn, 0.008); S.ellipsoid(b_, (r * 1.5,) * 3, bone_c, bn, 0.008)
        S.box(wr + (0, -0.05, 0), (0.012, 0.045, 0.028), 0.008, bone_c, f"hand_{sd}", 0.01)
        for j in range(4):
            S.capsule(wr + (0, -0.08, -0.018 + j * 0.012), wr + (s * 0.004, -0.12, -0.018 + j * 0.013), 0.005, 0.004, bone_c, f"hand_{sd}", 0.004)
        S.box(an + (0, -0.06, 0.05), (0.035, 0.02, 0.085), 0.015, bone_c, f"foot_{sd}", 0.015)
    for piece in o.get("wear", []):
        headwear(F, piece, c, 0.95)
        if piece[0] == "cape":
            garment(F, piece)
        elif piece[0] not in TOPS and piece[0] not in HEADWEAR:
            K._wear(F.acc, piece, o, lambda n: F.H[n], rng)
    return assemble(F, o)


def bandage(F):
    """Mummy wrapping: diagonal bands across every layer."""
    for name, S, _ in F.layers:
        S.paint(lambda p, n: ((p[:, 1] * 34 + p[:, 0] * 9 + p[:, 2] * 6) % 2) < 0.55, C.SAND, 0)
        S.paint(lambda p, n: ((p[:, 1] * 11 - p[:, 0] * 5) % 7) < 0.25, C.DIRT, 1)


def assemble(F, o, over=None):
    over = over or {}
    lookup = {L[0]: L[1] for L in F.layers}
    parts, skins = [], []
    for name, S, target in F.layers:
        cull = [lookup[n] for n in over.get(name, []) if n in lookup and n != name]
        m, sk = S.build(target, NAMES, 0.035 if name not in ("head", "bones") else 0.02, PARENT, cull=cull)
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
    return {"parts": parts, "rig": {"joints": joints, "part_skin": skins, "part_joints": part_joints}}
