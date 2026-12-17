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


# --------------------------------------------------------------------------- people
HUMAN = [  # name, parent, head (about 1.3 m, four heads tall)
    ("hips", None, (0, 0.6, 0)), ("spine", "hips", (0, 0.7, 0)), ("chest", "spine", (0, 0.84, 0)),
    ("head", "chest", (0, 0.99, 0.0)),
    ("upperarm_l", "chest", (0.2, 0.92, 0)), ("forearm_l", "upperarm_l", (0.25, 0.74, 0.01)), ("hand_l", "forearm_l", (0.28, 0.57, 0.02)),
    ("upperarm_r", "chest", (-0.2, 0.92, 0)), ("forearm_r", "upperarm_r", (-0.25, 0.74, 0.01)), ("hand_r", "forearm_r", (-0.28, 0.57, 0.02)),
    ("thigh_l", "hips", (0.09, 0.58, 0)), ("shin_l", "thigh_l", (0.095, 0.33, 0.01)), ("foot_l", "shin_l", (0.1, 0.09, 0.0)),
    ("thigh_r", "hips", (-0.09, 0.58, 0)), ("shin_r", "thigh_r", (-0.095, 0.33, 0.01)), ("foot_r", "shin_r", (-0.1, 0.09, 0.0)),
]


def person(o, rng):
    """A stylised villager. o: skin, hair, shirt, vest, trousers, boots, belt, hair_style, beard."""
    skin = o.get("skin", C.SKIN_LIGHT); hair = o.get("hair", C.HAIR_BROWN)
    shirt = o.get("shirt", C.CLOTH); vest = o.get("vest"); trousers = o.get("trousers", C.SOIL_DARK)
    boots = o.get("boots", C.TRIM_DARK); belt = o.get("belt", C.TRIM)
    H = {n: np.array(h, float) for n, _, h in HUMAN}
    tails = {"head": (0, 1.3, 0.02), "hand_l": (0.3, 0.48, 0.04), "hand_r": (-0.3, 0.48, 0.04),
             "foot_l": (0.1, 0.02, 0.12), "foot_r": (-0.1, 0.02, 0.12)}
    R = Rig(HUMAN, tails)
    B = R.part("body", 1, 512)        # smooth shapes, painted atlas
    F = R.part("face", 0, 512)        # crisp facial features
    HR = R.part("hair", 2, 512)       # hair melted into one sculpted mass

    # --- torso: a soft bean, shirt on top, trousers below the belt
    B.hull(blob((0, 0.82, 0), (0.2, 0.17, 0.15), 60, rng), shirt, ["chest", "spine"])
    B.hull(blob((0, 0.66, 0), (0.17, 0.1, 0.13), 40, rng), trousers, ["hips", "spine"])
    B.hull(blob((0, 0.7, 0), (0.185, 0.03, 0.145), 32, rng), belt, ["spine"])
    B.hull([(dx, 0.7 + dy, 0.143) for dx in (-0.03, 0.03) for dy in (-0.025, 0.025)] + [(0, 0.7, 0.16)], C.GOLD, ["spine"])
    if vest:
        for sx in (-1, 1):
            B.hull(blob((sx * 0.1, 0.82, 0.02), (0.11, 0.155, 0.15), 30, rng), vest, ["chest", "spine"])
    # collar
    B.hull(blob((0, 0.95, 0), (0.1, 0.035, 0.085), 24, rng), shirt, ["chest"])

    # --- arms: thick tubes, shirt sleeves, big mitten hands
    for sx, s in ((1, "l"), (-1, "r")):
        sh, el, wr = H[f"upperarm_{s}"], H[f"forearm_{s}"], H[f"hand_{s}"]
        B.hull(blob(sh + (sx * 0.0, -0.01, 0), (0.075, 0.075, 0.075), 30, rng), shirt, ["chest", f"upperarm_{s}"])
        tube(B, [sh, el, wr + (0, 0.04, 0)], [0.062, 0.056, 0.05], shirt, [f"upperarm_{s}", f"forearm_{s}"])
        B.hull(blob(wr + (sx * 0.005, 0.03, 0), (0.058, 0.03, 0.058), 20, rng), shirt, [f"forearm_{s}"])   # cuff
        hc = wr + (sx * 0.01, -0.04, 0.01)
        B.hull(blob(hc, (0.05, 0.065, 0.045), 30, rng), skin, [f"hand_{s}"])
        B.hull(blob(hc + (-sx * 0.035, 0.01, 0.03), (0.022, 0.035, 0.02), 14, rng), skin, [f"hand_{s}"])   # thumb

    # --- legs: short and thick, chunky boots
    for sx, s in ((1, "l"), (-1, "r")):
        hp, kn, an = H[f"thigh_{s}"], H[f"shin_{s}"], H[f"foot_{s}"]
        tube(B, [hp, kn, an + (0, 0.06, 0)], [0.088, 0.08, 0.072], trousers, [f"thigh_{s}", f"shin_{s}"])
        B.hull([an + (dx, dy, dz) for dx in (-0.065, 0.065) for dy in (-0.09, 0.07) for dz in (-0.08, 0.06)] +
               [an + (dx, -0.09, 0.16) for dx in (-0.055, 0.055)] + [an + (dx, -0.02, 0.15) for dx in (-0.05, 0.05)], boots, [f"foot_{s}"])
        B.hull(blob(an + (0, 0.075, 0), (0.078, 0.025, 0.078), 20, rng), boots, [f"shin_{s}"])   # boot cuff

    # --- head: big, slightly wider at the cheeks
    hc = np.array((0, 1.13, 0.01))
    B.hull(blob(hc, (0.165, 0.165, 0.155), 80, rng), skin, ["head"])
    B.hull(blob(hc + (0, -0.06, 0.03), (0.14, 0.1, 0.13), 40, rng), skin, ["head"])     # jaw / cheeks
    B.hull(blob((0, 0.99, 0), (0.06, 0.05, 0.06), 20, rng), skin, ["head", "chest"])    # neck
    for sx in (-1, 1):                                                                    # ears
        B.hull(blob(hc + (sx * 0.16, -0.01, -0.01), (0.025, 0.045, 0.035), 16, rng), skin, ["head"])
    # face: big eyes, brows, nose, mouth, cheeks
    for sx in (-1, 1):
        ec = hc + (sx * 0.062, 0.0, 0.145)
        eye(F, ec, 0.032, (sx * 0.28, 0.0, 1), ["head"], side=sx)
        bc = ec + (sx * 0.0, 0.052, 0.012)
        bu = _unit((sx * 1.0, -0.12, 0)); bv = _unit(np.cross(_unit((sx * 0.25, 0.1, 1)), bu))
        F.hull(slab(bc, bu, bv, 0.038, 0.011, _unit((sx * 0.25, 0.1, 1)), 0.018, 6), hair, ["head"])
        F.hull(slab(ec + (sx * 0.02, -0.055, -0.004), (1, 0, 0), (0, 1, 0), 0.022, 0.013, (sx * 0.3, 0, 1), 0.006, 8), C.CORAL_LIGHT, ["head"])
    F.hull(blob(hc + (0, -0.035, 0.155), (0.022, 0.024, 0.02), 16, rng), skin, ["head"])                    # nose
    F.hull(slab(hc + (0, -0.085, 0.15), (1, 0, 0), (0, 1, 0.3), 0.028, 0.01, (0, -0.2, 1), 0.012, 8), C.SKIN_DARK, ["head"])   # mouth

    # --- hair: a sculpted cap with a few big locks, melted into one mass
    style = o.get("hair_style", "short")
    top = hc + (0, 0.045, -0.015)
    HR.hull(blob(top, (0.178, 0.16, 0.17), 60, rng, jitter=0.03), hair, ["head"])
    for k in range(7):                                          # fringe locks over the forehead
        a = -0.9 + 1.8 * k / 6
        base = hc + (math.sin(a) * 0.13, 0.11, math.cos(a) * 0.12 + 0.01)
        tip = base + (math.sin(a) * 0.03, -0.075 - 0.02 * rng.random(), 0.035)
        HR.hull(blob(base, (0.045, 0.03, 0.03), 10, rng) + [tip], hair, ["head"])
    if style == "long":
        HR.hull(blob(hc + (0, -0.06, -0.08), (0.17, 0.17, 0.09), 30, rng), hair, ["head"])
    if o.get("beard"):
        HR.hull(blob(hc + (0, -0.11, 0.1), (0.12, 0.07, 0.07), 24, rng) + [hc + (0, -0.21, 0.13)], o["beard"], ["head"])
    # sculpt: cut the hair mass away from the face region before fusing (keeps the face open)
    out = fuse(HR.mesh_only(), voxel=0.008, tris=1400, planar=math.radians(6))
    if out is not None:
        V, Fh = out
        t = V[Fh].mean(1)
        rel = t - hc
        open_face = (rel[:, 2] > 0.09) & (rel[:, 1] < 0.065) & (np.abs(rel[:, 0]) < 0.14) & (rel[:, 1] > -0.16 if not o.get("beard") else rel[:, 1] > -0.06)
        keep = ~open_face
        NP = Part(R.skel)
        NP.mesh(Mesh(V, Fh[keep], np.full(int(keep.sum()), o["beard"] if False else hair)), ["head"], window=0.05)
        R.parts["hair"] = NP
    return R.assemble()


# --------------------------------------------------------------------------- animals
def horse(o, rng):
    """Hero-style horse: round barrel body, big head, short thick legs, a fluffy melted mane and
    tail, big hooves, cheeky eyes."""
    coat, mane_c = o.get("color", C.SOIL), o.get("mane", C.HAIR_BLACK)
    muzzle_c, hoof_c, sock_c = o.get("muzzle", C.CREAM), o.get("hoof", C.TRIM_DARK), o.get("sock", C.FLOWER_WHITE)
    lx, lz = 0.2, 0.34
    spec = [("body", None, (0, 0.64, 0)), ("neck", "body", (0, 0.82, 0.4)), ("head", "neck", (0, 1.06, 0.6)), ("tail", "body", (0, 0.82, -0.58))]
    tops, lows, feet = {}, {}, {}
    for sd in QUAD_LEGS:
        sx = 1 if sd[1] == "l" else -1
        z = -lz if sd[0] == "b" else lz
        tops[sd] = np.array((sx * lx, 0.44, z)); lows[sd] = np.array((sx * lx, 0.2, z + (-0.02 if sd[0] == "b" else 0.02))); feet[sd] = np.array((sx * lx, 0.0, z))
        spec.append((f"leg_{sd}", "body", tuple(tops[sd])))
    for sd in QUAD_LEGS:
        spec.append((f"leg_{sd}_lo", f"leg_{sd}", tuple(lows[sd])))
    tails = {"body": (0, 0.64, 0.55), "head": (0, 0.92, 0.98), "tail": (0, 0.36, -0.85)}
    for sd in QUAD_LEGS:
        tails[f"leg_{sd}_lo"] = feet[sd]
    R = Rig(spec, tails)
    B = R.part("body", 1, 512); F = R.part("face", 0, 512); M = R.part("mane", 2, 512)

    # body: a round barrel, chest a little deeper than the rump
    B.hull(blob((0, 0.68, 0.02), (0.31, 0.28, 0.5), 90, rng), coat, ["body"])
    B.hull(blob((0, 0.7, 0.28), (0.29, 0.28, 0.25), 40, rng), coat, ["body", "neck"])
    B.hull(blob((0, 0.72, -0.3), (0.3, 0.26, 0.25), 40, rng), coat, ["body"])
    # neck: thick, arched forward
    tube(B, [(0, 0.8, 0.36), (0, 0.95, 0.5), (0, 1.04, 0.58)], [0.19, 0.16, 0.14], coat, ["neck", "head"], seg=10)
    # head: big, short, rounded muzzle in a lighter colour
    hc = np.array((0, 1.08, 0.68))
    B.hull(blob(hc, (0.16, 0.16, 0.18), 60, rng), coat, ["head"])
    B.hull(blob(hc + (0, -0.1, 0.2), (0.12, 0.1, 0.12), 40, rng), muzzle_c, ["head"])
    for sx in (-1, 1):
        F.hull(slab(hc + (sx * 0.05, -0.1, 0.315), (1, 0, 0), (0, 1, 0), 0.022, 0.016, (sx * 0.2, 0, 1), 0.01, 8), C.TRIM_DARK, ["head"])  # nostril
        eye(F, hc + (sx * 0.105, 0.035, 0.11), 0.042, (sx * 0.75, 0.05, 0.65), ["head"], side=sx)
        # ears: leaf shapes standing up
        eb = hc + (sx * 0.08, 0.14, -0.04)
        B.hull(blob(eb, (0.04, 0.03, 0.03), 10, rng) + [eb + (sx * 0.03, 0.12, -0.01)], coat, ["head"])
    # (no blaze: a flat decal reads better as a colour block in the painted texture)

    # legs: short, thick, socks and big hooves
    for sd in QUAD_LEGS:
        lb = [f"leg_{sd}", f"leg_{sd}_lo"]
        tube(B, [tops[sd] + (0, 0.12, 0), lows[sd], feet[sd] + (0, 0.12, 0)], [0.12, 0.09, 0.08], coat, lb)
        tube(B, [feet[sd] + (0, 0.17, 0), feet[sd] + (0, 0.09, 0)], [0.088, 0.09], sock_c, [f"leg_{sd}_lo"])
        f = feet[sd]
        B.hull([f + (dx, 0, dz) for dx in (-0.095, 0.095) for dz in (-0.09, 0.11)] + [f + (dx, 0.1, dz) for dx in (-0.08, 0.08) for dz in (-0.075, 0.085)], hoof_c, [f"leg_{sd}_lo"])

    # mane and forelock: big shards along the neck, melted into one mass
    for k in range(8):
        t = k / 7
        base = np.array((0, 0.86 + 0.24 * t, 0.3 + 0.32 * t)) + (0, 0.13, -0.08)
        side = 1 if k % 2 else -1
        tip = base + (side * 0.16, -0.2 - 0.06 * rng.random(), -0.12)
        M.hull(blob(base, (0.09, 0.08, 0.09), 12, rng) + [tip, tip + (0, 0.09, 0.07)], mane_c, ["neck", "head"])
    for sx in (-1, 0, 1):
        base = hc + (sx * 0.05, 0.15, 0.0)
        M.hull(blob(base, (0.06, 0.05, 0.06), 10, rng) + [base + (sx * 0.05, -0.05, 0.17)], mane_c, ["head"])
    # tail: a big fluffy plume
    tb = np.array((0, 0.84, -0.58))
    for k in range(5):
        a = -0.5 + k * 0.25
        M.hull(blob(tb, (0.08, 0.08, 0.08), 10, rng) + [tb + (math.sin(a) * 0.16, -0.48 - 0.05 * rng.random(), -0.25)], mane_c, ["tail"])
    for name, budget in (("mane", 900),):
        out = fuse(R.parts[name].mesh_only(), voxel=0.012, tris=budget, planar=math.radians(7))
        if out is None:
            continue
        V, Fm = out
        NP = Part(R.skel)
        NP.mesh(Mesh(V, Fm, np.full(len(Fm), mane_c)), ["neck", "head", "tail", "body"], window=0.08)
        R.parts[name] = NP
    return R.assemble()
