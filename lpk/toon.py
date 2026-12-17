"""Stylised characters and animals in the hero style (see the yak in creature.py).

Proportions are pushed, not measured: people are about four heads tall with big hands and boots,
animals are round barrels on short thick legs with big heads. Shapes are few and bold; colour
comes in clear blocks; faces are big and readable. Joint names match the old rigs, so every
existing clip (characters.human_clips / quad_clips) plays on them unchanged.
"""
from __future__ import annotations
import math
import numpy as np

from .palette import C
from .geo import Mesh, lathe
from .loft import Part, chain_rings, TAU
from .creature import Rig, _unit, slab, QUAD_LEGS
from .fuse import fuse


def blob(c, r, n=40, rng=None, squash=(1, 1, 1), jitter=0.0):
    """Points of an ellipsoid (for a convex hull): soft round masses."""
    rng = rng or np.random.default_rng(0)
    g = (1 + 5 ** 0.5) / 2
    pts = []
    for i in range(n):
        y = 1 - 2 * (i + 0.5) / n
        rr = math.sqrt(max(0, 1 - y * y)); th = TAU * i / g
        p = np.array((math.cos(th) * rr, y, math.sin(th) * rr))
        p *= 1 + jitter * rng.uniform(-1, 1)
        pts.append(np.asarray(c, float) + p * np.asarray(r, float) * np.asarray(squash, float))
    return pts


def tube(P, pts, radii, color, bones, seg=8):
    G, Cc = chain_rings([tuple(p) for p in pts], [(i, r, r) for i, r in enumerate(radii)], seg, front=(0, 0, 1))
    P.grid(G, color, bones, centers=Cc, cap0=True, cap1=True)


def eye(P, c, r, out, bones, iris=C.HAIR_BLACK, white=C.SNOW, angry=0.0, side=1):
    """Big readable cartoon eye: white almond, large dark iris, white catch light, optional lid slant."""
    out = _unit(out)
    u = _unit(np.cross((0, 1, 0), out)) * side
    v = _unit(np.cross(out, u))
    P.hull(slab(c, u, v, r * 1.0, r * 1.15, out, r * 0.5, 10), white, bones)
    P.hull(slab(np.asarray(c) + out * r * 0.2 - v * r * 0.1, u, v, r * 0.66, r * 0.8, out, r * 0.42, 10), iris, bones)
    P.hull(slab(np.asarray(c) + out * r * 0.42 + v * r * 0.35 + u * r * 0.25, u, v, r * 0.2, r * 0.2, out, r * 0.12, 6), white, bones)
    if angry:
        # heavy upper lid in skin colour, slanting down to the nose
        return u, v
    return u, v


def sculpt(R, name, bones, tris, voxel=0.01, planar=6.0, window=0.06, colors=True):
    """The yak recipe: melt every piece of a part into one closed form (voxel remesh), thin it to
    big facets, carry the piece colours over and re-skin it."""
    src = R.parts[name].mesh_only()
    out = fuse(src, voxel=voxel, tris=tris, planar=math.radians(planar))
    if out is None:
        return
    V, F = out
    from .fuse import transfer_colors, piece_colors
    if colors:
        col = transfer_colors(src, V, F, smooth=0)
        col = piece_colors(R.parts[name].pieces, V, F, col)
        col = _smooth_cols(F, col, 2)
    else:
        col = np.full(len(F), src.c[0])
    NP = Part(R.skel)
    NP.mesh(Mesh(V, F, col), bones, window=window)
    R.parts[name] = NP


def _smooth_cols(F, col, rounds):
    from .fuse import transfer_colors  # noqa: F401  (same neighbour majority as there)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((e[:, 1], e[:, 0])); e, fi = e[o], fi[o]
    same = np.all(e[1:] == e[:-1], axis=1)
    nb = [[] for _ in range(len(F))]
    for x, y in zip(fi[:-1][same], fi[1:][same]):
        nb[x].append(y); nb[y].append(x)
    col = np.asarray(col).copy()
    for _ in range(rounds):
        new = col.copy()
        for i, nn in enumerate(nb):
            if len(nn) >= 3:
                vals = col[nn]
                m = np.bincount(vals).argmax()
                if (vals == m).sum() >= 2 and m != col[i]:
                    new[i] = m
        col = new
    return col


def oval_eye(P, c, out, w, h, bones, side=1, color=C.HAIR_BLACK, shine=True):
    """Simple stylised eye: a dark upright oval with a small catch light."""
    out = _unit(out)
    u = _unit(np.cross((0, 1, 0), out)) * side
    v = _unit(np.cross(out, u))
    P.hull(slab(c, u, v, w, h, out, w * 0.5, 10), color, bones)
    if shine:
        P.hull(slab(np.asarray(c) + out * w * 0.35 + v * h * 0.4 + u * w * 0.25, u, v, w * 0.32, w * 0.32, out, w * 0.2, 6), C.SNOW, bones)


# --------------------------------------------------------------------------- people
HUMAN = [  # name, parent, head (about 1.25 m, three and a half heads tall)
    ("hips", None, (0, 0.5, 0)), ("spine", "hips", (0, 0.58, 0)), ("chest", "spine", (0, 0.68, 0)),
    ("head", "chest", (0, 0.84, 0.0)),
    ("upperarm_l", "chest", (0.19, 0.76, 0)), ("forearm_l", "upperarm_l", (0.235, 0.6, 0.02)), ("hand_l", "forearm_l", (0.26, 0.46, 0.04)),
    ("upperarm_r", "chest", (-0.19, 0.76, 0)), ("forearm_r", "upperarm_r", (-0.235, 0.6, 0.02)), ("hand_r", "forearm_r", (-0.26, 0.46, 0.04)),
    ("thigh_l", "hips", (0.09, 0.47, 0)), ("shin_l", "thigh_l", (0.095, 0.28, 0.015)), ("foot_l", "shin_l", (0.1, 0.09, 0.0)),
    ("thigh_r", "hips", (-0.09, 0.47, 0)), ("shin_r", "thigh_r", (-0.095, 0.28, 0.015)), ("foot_r", "shin_r", (-0.1, 0.09, 0.0)),
]
ALL_HUMAN = [n for n, _, _ in HUMAN]


def person(o, rng):
    """A stylised villager, sculpted: all body and clothing pieces melt into one form (soft
    shoulders, neck and hips), the clothing colours sit on it as clean blocks. Big head, chunky
    hands and boots, a simple bold face."""
    skin = o.get("skin", C.SKIN_LIGHT); hair = o.get("hair", C.HAIR_BROWN)
    shirt = o.get("shirt", C.CLOTH); vest = o.get("vest"); trousers = o.get("trousers", C.SOIL_DARK)
    boots = o.get("boots", C.TRIM_DARK); belt = o.get("belt", C.TRIM)
    H = {n: np.array(h, float) for n, _, h in HUMAN}
    tails = {"head": (0, 1.25, 0.02), "hand_l": (0.28, 0.38, 0.06), "hand_r": (-0.28, 0.38, 0.06),
             "foot_l": (0.1, 0.02, 0.12), "foot_r": (-0.1, 0.02, 0.12)}
    R = Rig(HUMAN, tails)
    B = R.part("body", 1, 512); F = R.part("face", 0, 512); HR = R.part("hair", 2, 512)

    # torso: a bean, slightly pear-shaped, shirt / vest / belt / trousers
    B.hull(blob((0, 0.66, 0), (0.19, 0.15, 0.14), 60, rng), shirt, ["chest", "spine"])
    B.hull(blob((0, 0.56, 0.0), (0.18, 0.08, 0.135), 40, rng), shirt, ["spine"])
    if vest:
        B.hull(blob((0, 0.65, -0.005), (0.205, 0.165, 0.155), 60, rng), vest, ["chest", "spine"])
        B.hull(blob((0, 0.6, 0.0), (0.195, 0.07, 0.15), 30, rng), vest, ["spine"])
        # the open front: a strip of shirt between the vest panels, and the shirt on the shoulders
        B.hull([(x, y, z) for x in (-0.045, 0.045) for y in (0.56, 0.8) for z in (0.0, 0.163)], shirt, ["chest", "spine"])
    B.hull(blob((0, 0.53, 0), (0.185, 0.03, 0.14), 30, rng), belt, ["spine", "hips"])
    B.hull(blob((0, 0.47, 0), (0.175, 0.07, 0.13), 40, rng), trousers, ["hips"])
    # arms: chunky, sleeves to the wrist, mitten hands
    for sx, sd in ((1, "l"), (-1, "r")):
        sh, el, wr = H[f"upperarm_{sd}"], H[f"forearm_{sd}"], H[f"hand_{sd}"]
        B.hull(blob(sh, (0.075, 0.075, 0.075), 24, rng), shirt, ["chest", f"upperarm_{sd}"])
        tube(B, [sh, el, wr + (0, 0.03, 0)], [0.066, 0.06, 0.056], shirt, [f"upperarm_{sd}", f"forearm_{sd}"])
        hc_ = wr + (sx * 0.008, -0.045, 0.01)
        B.hull(blob(hc_, (0.06, 0.07, 0.055), 30, rng), skin, [f"hand_{sd}"])
        B.hull(blob(hc_ + (-sx * 0.04, 0.02, 0.035), (0.025, 0.035, 0.025), 12, rng), skin, [f"hand_{sd}"])
    # legs: short, thick, big round-toed boots
    for sx, sd in ((1, "l"), (-1, "r")):
        hp, kn, an = H[f"thigh_{sd}"], H[f"shin_{sd}"], H[f"foot_{sd}"]
        tube(B, [hp, kn, an + (0, 0.09, 0)], [0.085, 0.08, 0.075], trousers, [f"thigh_{sd}", f"shin_{sd}"])
        B.hull(blob(an + (0, 0.02, 0.025), (0.085, 0.085, 0.13), 40, rng, squash=(1, 0.9, 1)), boots, [f"foot_{sd}"])
        B.hull(blob(an + (0, 0.1, 0), (0.088, 0.04, 0.088), 20, rng), boots, [f"shin_{sd}"])
    # head: big, with cheeks, ears and a nose melted in
    hc = np.array((0, 1.0, 0.01))
    B.hull(blob(hc, (0.2, 0.19, 0.18), 90, rng), skin, ["head"])
    B.hull(blob(hc + (0, -0.07, 0.04), (0.17, 0.11, 0.14), 40, rng), skin, ["head"])
    B.hull(blob((0, 0.82, 0), (0.07, 0.06, 0.07), 20, rng), skin, ["head", "chest"])
    for sx in (-1, 1):
        B.hull(blob(hc + (sx * 0.195, -0.01, -0.01), (0.03, 0.05, 0.035), 16, rng), skin, ["head"])
    B.hull(blob(hc + (0, -0.03, 0.18), (0.035, 0.035, 0.03), 16, rng), skin, ["head"])
    sculpt(R, "body", ALL_HUMAN, 2600, voxel=0.009, planar=5)

    # face: dark upright ovals with a catch light, thick brows, a small mouth
    for sx in (-1, 1):
        ec = hc + (sx * 0.075, 0.01, 0.168)
        oval_eye(F, ec, (sx * 0.3, 0.0, 1), 0.024, 0.036, ["head"], side=sx)
        bu = _unit((sx * 1.0, -0.1, 0)); bo = _unit((sx * 0.3, 0.1, 1)); bv = _unit(np.cross(bo, bu))
        F.hull(slab(ec + (0, 0.062, 0.006), bu, bv, 0.04, 0.012, bo, 0.02, 6), hair, ["head"])
    F.hull(slab(hc + (0, -0.095, 0.168), (1, 0, 0), (0, 1, 0.3), 0.03, 0.009, (0, -0.25, 1), 0.012, 8), C.SKIN_DARK, ["head"])

    # hair: a sculpted cap with big locks, melted into one mass, face left open
    top = hc + (0, 0.05, -0.02)
    HR.hull(blob(top, (0.215, 0.19, 0.2), 60, rng, jitter=0.03), hair, ["head"])
    for k in range(6):
        a = -0.95 + 1.9 * k / 5
        base = hc + (math.sin(a) * 0.15, 0.13, math.cos(a) * 0.14)
        tip = base + (math.sin(a) * 0.04, -0.09 - 0.03 * rng.random(), 0.045)
        HR.hull(blob(base, (0.06, 0.04, 0.04), 10, rng) + [tip], hair, ["head"])
    for sx in (-1, 1):   # side locks over the ears
        HR.hull(blob(hc + (sx * 0.19, 0.04, -0.02), (0.05, 0.08, 0.07), 12, rng) + [hc + (sx * 0.21, -0.06, 0.02)], hair, ["head"])
    if o.get("beard"):
        HR.hull(blob(hc + (0, -0.12, 0.11), (0.14, 0.08, 0.08), 24, rng) + [hc + (0, -0.24, 0.14)], o["beard"], ["head"])
    out = fuse(HR.mesh_only(), voxel=0.008, tris=1200, planar=math.radians(6))
    if out is not None:
        V, Fh = out
        rel = V[Fh].mean(1) - hc
        open_face = (rel[:, 2] > 0.1) & (rel[:, 1] < 0.075) & (np.abs(rel[:, 0]) < 0.155) & (rel[:, 1] > (-0.06 if o.get("beard") else -0.2))
        keep = ~open_face
        NP = Part(R.skel)
        NP.mesh(Mesh(V, Fh[keep], np.full(int(keep.sum()), hair)), ["head"], window=0.05)
        R.parts["hair"] = NP
    return R.assemble()


# --------------------------------------------------------------------------- animals
def horse(o, rng):
    """Hero-style horse, sculpted like the yak: barrel, chest, rump, neck, head and legs melt into
    one form; socks and muzzle are colour blocks on it; mane and tail are a separate melted mass."""
    coat, mane_c = o.get("color", C.SOIL), o.get("mane", C.HAIR_BLACK)
    muzzle_c, hoof_c, sock_c = o.get("muzzle", C.CREAM), o.get("hoof", C.TRIM_DARK), o.get("sock", C.FLOWER_WHITE)
    lx, lz = 0.19, 0.33
    spec = [("body", None, (0, 0.64, 0)), ("neck", "body", (0, 0.82, 0.4)), ("head", "neck", (0, 1.04, 0.58)), ("tail", "body", (0, 0.82, -0.56))]
    tops, lows, feet = {}, {}, {}
    for sd in QUAD_LEGS:
        sx = 1 if sd[1] == "l" else -1
        z = -lz if sd[0] == "b" else lz
        tops[sd] = np.array((sx * lx, 0.46, z)); lows[sd] = np.array((sx * lx, 0.22, z + (-0.02 if sd[0] == "b" else 0.02))); feet[sd] = np.array((sx * lx, 0.0, z))
        spec.append((f"leg_{sd}", "body", tuple(tops[sd])))
    for sd in QUAD_LEGS:
        spec.append((f"leg_{sd}_lo", f"leg_{sd}", tuple(lows[sd])))
    tails = {"body": (0, 0.64, 0.55), "head": (0, 0.9, 0.98), "tail": (0, 0.36, -0.85)}
    for sd in QUAD_LEGS:
        tails[f"leg_{sd}_lo"] = feet[sd]
    R = Rig(spec, tails)
    allb = [n for n, _, _ in spec]
    B = R.part("body", 1, 512); F = R.part("face", 0, 512); M = R.part("mane", 2, 512); HF = R.part("hooves", 1, 512)

    B.hull(blob((0, 0.66, 0.0), (0.3, 0.27, 0.48), 90, rng), coat, ["body"])
    B.hull(blob((0, 0.68, 0.27), (0.285, 0.28, 0.25), 40, rng), coat, ["body"])
    B.hull(blob((0, 0.7, -0.29), (0.3, 0.26, 0.25), 40, rng), coat, ["body"])
    B.hull(blob((0, 0.55, 0.0), (0.24, 0.12, 0.38), 30, rng), coat, ["body"])                      # belly
    tube(B, [(0, 0.76, 0.34), (0, 0.92, 0.48), (0, 1.02, 0.56)], [0.18, 0.15, 0.13], coat, ["neck", "head"], seg=10)
    hc = np.array((0, 1.06, 0.66))
    B.hull(blob(hc, (0.155, 0.16, 0.17), 60, rng), coat, ["head"])
    B.hull(blob(hc + (0, -0.09, 0.19), (0.125, 0.105, 0.12), 40, rng), muzzle_c, ["head"])
    for sx in (-1, 1):
        eb = hc + (sx * 0.08, 0.14, -0.05)
        B.hull(blob(eb, (0.045, 0.035, 0.035), 12, rng) + [eb + (sx * 0.035, 0.13, -0.02)], coat, ["head"])   # ears
    for sd in QUAD_LEGS:
        lb = [f"leg_{sd}", f"leg_{sd}_lo"]
        tube(B, [tops[sd] + (0, 0.12, 0), lows[sd], feet[sd] + (0, 0.14, 0)], [0.12, 0.09, 0.08], coat, lb)
        tube(B, [feet[sd] + (0, 0.18, 0), feet[sd] + (0, 0.07, 0)], [0.09, 0.095], sock_c, [f"leg_{sd}_lo"])
    sculpt(R, "body", allb, 2400, voxel=0.012, planar=6)
    for sd in QUAD_LEGS:
        f = feet[sd]
        HF.hull(blob(f + (0, 0.05, 0.01), (0.1, 0.055, 0.11), 30, rng, squash=(1, 1, 1)) + [f + (dx, 0, dz) for dx in (-0.09, 0.09) for dz in (-0.09, 0.11)], hoof_c, [f"leg_{sd}_lo"])
    for sx in (-1, 1):
        F.hull(slab(hc + (sx * 0.055, -0.1, 0.305), (1, 0, 0), (0, 1, 0), 0.024, 0.016, (sx * 0.2, 0, 1), 0.012, 8), C.TRIM_DARK, ["head"])  # nostrils
        oval_eye(F, hc + (sx * 0.12, 0.03, 0.1), (sx * 0.8, 0.05, 0.55), 0.024, 0.036, ["head"], side=sx)

    # mane, forelock and tail: big shards, melted
    for k in range(8):
        t = k / 7
        base = np.array((0, 0.86 + 0.24 * t, 0.3 + 0.32 * t)) + (0, 0.13, -0.08)
        side = 1 if k % 2 else -1
        tip = base + (side * 0.16, -0.2 - 0.06 * rng.random(), -0.12)
        M.hull(blob(base, (0.09, 0.08, 0.09), 12, rng) + [tip, tip + (0, 0.09, 0.07)], mane_c, ["neck", "head"])
    for sx in (-1, 0, 1):
        base = hc + (sx * 0.05, 0.15, 0.0)
        M.hull(blob(base, (0.06, 0.05, 0.06), 10, rng) + [base + (sx * 0.05, -0.05, 0.17)], mane_c, ["head"])
    tb = np.array((0, 0.84, -0.56))
    for k in range(5):
        a = -0.5 + k * 0.25
        M.hull(blob(tb, (0.08, 0.08, 0.08), 10, rng) + [tb + (math.sin(a) * 0.16, -0.48 - 0.05 * rng.random(), -0.25)], mane_c, ["tail"])
    sculpt(R, "mane", ["neck", "head", "tail", "body"], 900, voxel=0.012, planar=7, window=0.08, colors=False)
    return R.assemble()
