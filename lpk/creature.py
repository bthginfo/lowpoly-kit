"""Sculpted creatures: four-leggers with two-segment legs, birds, fish, bat, spider, slime.

Same pipeline as the human figures (lpk/figure.py): SDF primitives per body part, marching cubes,
decimation to a triangle budget, colour by primitive, smooth two-bone skin weights. Every creature
keeps the joint names of the old rigs so clips and game code stay valid; four-leggers gain a lower
joint per leg (leg_fl_lo ...) for knees and hocks.
"""
from __future__ import annotations
import math
import numpy as np

from .palette import C
from .sculpt import Sculpt


# ---------------------------------------------------------------------------- shared
class Rig:
    def __init__(self, spec):
        self.spec = spec                                       # [(name, parent, head)]
        self.names = [n for n, _, _ in spec]
        self.parent = {n: p for n, p, _ in spec}
        self.H = {n: np.array(h, float) for n, _, h in spec}
        self.layers = []                                       # [name, Sculpt, target, cull-by names]

    def layer(self, name, voxel, target, groups=None, cross_k=0.0, cull=()):
        S = Sculpt(voxel, name)
        S.groups = groups
        S.cross_k = cross_k
        self.layers.append([name, S, target, list(cull)])
        return S

    def eyes(self, vox):
        """Eyes get their own fine little sculpt so decimation never turns them into splinters."""
        for L in self.layers:
            if L[0] == "eyes":
                return L[1]
        return self.layer("eyes", max(0.0012, vox * 0.35), 240)

    def assemble(self, blend):
        look = {L[0]: L[1] for L in self.layers}
        parts, skins = [], []
        for name, S, target, cull in self.layers:
            m, sk = S.build(target, self.names, blend, self.parent, cull=[look[c] for c in cull if c in look])
            if len(m.f):
                parts.append((m, "palette")); skins.append(sk)
        joints = [{"name": n, "parent": self.names.index(p) if p else -1, "head": tuple(h)} for n, p, h in self.spec]
        return {"parts": parts, "rig": {"joints": joints, "part_skin": skins, "part_joints": [None] * len(parts)}}


def _unit(v):
    v = np.array(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def eye(S, c, r, out, bone, iris=C.HAIR_BLACK, shine=True):
    """Glossy animal eye: dark ball, a white catch-light towards the front-top."""
    c = np.array(c, float)
    S.ellipsoid(c, (r, r, r), iris, bone, 0.0)
    if shine:
        S.ellipsoid(c + _unit(out) * r * 0.55 + (0, r * 0.45, 0), (r * 0.32,) * 3, C.FLOWER_WHITE, bone, 0.0)


# ---------------------------------------------------------------------------- four-leggers
QUAD_LEGS = ("fl", "fr", "bl", "br")


def quadruped(o, rng):
    """o: L (body length), leg (ground to belly), bh/bw (body height/width), neck, neck_a, hr (skull),
    ml (muzzle length), pitch, colours and features (ears, horns, antlers, mane, tail, wool, hump,
    spots, udder, saddle, trunk, mask, blaze, beard, sock, hoof)."""
    L, leg, bh, bw = o["L"], o["leg"], o["bh"], o["bw"]
    col, col2 = o.get("color", C.SOIL), o.get("color2", C.CREAM)
    cy = leg + bh / 2
    na = math.radians(o.get("neck_a", 40))
    nk = np.array((0, cy + bh * 0.25, L * 0.4))
    hd = nk + np.array((0, math.sin(na), math.cos(na))) * o.get("neck", 0.2)
    lx, lz = bw * 0.3, L * 0.33
    lr = o.get("leg_r", bw * 0.13)
    hoof_h = min(0.07, leg * 0.18) if o.get("hoof") else 0.0

    # leg joints: top (shoulder / hip) and lower joint (carpus / hock)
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
        if leg < lr * 4.5:                                     # stubby legs (pig, rabbit): lower joint sits low
            low[1] = leg * 0.4
        tops[sd], lows[sd], feet[sd] = top, low, foot
    spec = [("body", None, (0, cy, 0)), ("neck", "body", tuple(nk)), ("head", "neck", tuple(hd)),
            ("tail", "body", (0, cy + bh * 0.3, -L * 0.48))]
    for sd in QUAD_LEGS:
        spec.append((f"leg_{sd}", "body", tuple(tops[sd])))
    for sd in QUAD_LEGS:
        spec.append((f"leg_{sd}_lo", f"leg_{sd}", tuple(lows[sd])))
    R = Rig(spec)

    size = max(L, leg + bh)
    vox = float(np.clip(size / 230, 0.0035, 0.012))
    groups = {}
    for sd in QUAD_LEGS:
        groups[f"leg_{sd}"] = groups[f"leg_{sd}_lo"] = "leg_" + sd
    target = int(np.clip(2600 * (1.25 if o.get("wool") else 1.0), 1800, 3600))
    S = R.layer("body", vox, target, groups, cross_k=lr * 0.35, cull=("saddle",))
    kb = min(bw, bh) * 0.28

    # --- torso: barrel, chest, haunch, withers, belly tuck
    S.ellipsoid((0, cy, 0), (bw * 0.47, bh * 0.45, L * 0.42), col, "body", kb)
    S.ellipsoid((0, cy + bh * 0.04, L * 0.25), (bw * 0.5, bh * 0.49, L * 0.24), col, "body", kb)
    S.ellipsoid((0, cy + bh * 0.05, -L * 0.27), (bw * 0.49, bh * 0.47, L * 0.22), col, "body", kb)
    S.ellipsoid((0, cy + bh * 0.36, L * 0.2), (bw * 0.28, bh * 0.16, L * 0.14), col, "body", kb)
    if o.get("belly", True) and col2 != col:
        S.paint(lambda p, n: (p[:, 1] < cy - bh * 0.2) & (p[:, 1] > leg * 0.97) & (np.abs(p[:, 2]) < L * 0.4) & (n[:, 1] < -0.55), col2, 0)
    if o.get("hump"):
        S.ellipsoid((0, cy + bh * 0.48, -L * 0.02), (bw * 0.32, bh * 0.4, L * 0.17), col, "body", kb)
    if o.get("udder"):
        S.ellipsoid((0, cy - bh * 0.47, -L * 0.2), (bw * 0.17, bh * 0.1, L * 0.08), C.SKIN_LIGHT, "body", 0.02)
        for x in (-1, 1):
            for z in (-1, 1):
                S.capsule((x * bw * 0.06, cy - bh * 0.52, -L * 0.2 + z * L * 0.03), (x * bw * 0.06, cy - bh * 0.6, -L * 0.2 + z * L * 0.03),
                          bw * 0.022, bw * 0.017, C.SKIN_LIGHT, "body", 0.006)
    if o.get("wool"):
        n = int(60 * max(1, L / 0.8))
        for _ in range(n):
            a = rng.uniform(-0.5, math.pi + 0.5); z = rng.uniform(-L * 0.47, L * 0.36)
            rr = max(0.05, 1 - (z / (L * 0.52)) ** 2) ** 0.5
            c = (math.cos(a) * bw * 0.47 * rr, cy + math.sin(a) * bh * 0.46 * rr, z)
            S.ellipsoid(c, (bw * rng.uniform(0.13, 0.17),) * 3, o["wool"], "body", bw * 0.05)
    if o.get("spots"):
        cen = [np.array((rng.choice([-1, 1]) * bw * 0.5, cy + rng.uniform(-0.15, 0.4) * bh, rng.uniform(-0.4, 0.4) * L)) for _ in range(8)]
        cen += [np.array((0, cy + bh * 0.5, rng.uniform(-0.3, 0.3) * L))]
        rad = [rng.uniform(0.1, 0.18) * L for _ in cen]

        def spots(p, n, cen=cen, rad=rad):
            m = np.zeros(len(p), bool)
            for q_, r_ in zip(cen, rad):
                d = (p - q_) * (1, 1.2, 1)
                wob = 1 + 0.18 * np.sin(p[:, 2] * 31 + p[:, 1] * 17)
                m |= np.sqrt((d * d).sum(1)) < r_ * wob
            return m & (np.abs(p[:, 2]) < L * 0.5) & (p[:, 1] > leg * 0.8)
        S.paint(spots, o["spots"], 1)

    # --- legs: muscle blob in the body group, upper and lower segment, hoof or paw
    sock = o.get("sock", col)
    for sd in QUAD_LEGS:
        back = sd[0] == "b"
        top, low, foot = tops[sd], lows[sd], feet[sd]
        sx = 1 if sd[1] == "l" else -1
        b, bl = f"leg_{sd}", f"leg_{sd}_lo"
        mr = lr * (o.get("haunch", 2.1) if back else 1.7)
        S.ellipsoid(top + (sx * lr * 0.1, mr * 0.35, 0), (mr * 0.72, mr * 1.45, mr * 1.05), col, b, kb * 0.7).in_group("core")
        if back:
            knee = top + (0, -(top[1] - low[1]) * 0.45, lr * 1.1)                    # stifle forward
            S.capsule(top, knee, lr * 1.35, lr * 1.1, col, b, lr * 0.6)
            S.capsule(knee, low, lr * 1.05, lr * 0.75, col, b, lr * 0.5)
            S.ellipsoid(low + (0, 0, -lr * 0.25), (lr * 0.7, lr * 0.85, lr * 0.75), col, bl, lr * 0.3)   # hock point
        else:
            elbow = top + (0, -(top[1] - low[1]) * 0.55, -lr * 0.35)
            S.capsule(top, elbow, lr * 1.2, lr * 1.0, col, b, lr * 0.6)
            S.capsule(elbow, low, lr * 0.95, lr * 0.78, col, b, lr * 0.5)
            S.ellipsoid(low, (lr * 0.78, lr * 0.7, lr * 0.8), sock, bl, lr * 0.25)           # knee knob
        fet = foot + (0, max(hoof_h, lr * 0.55) + lr * 0.4, -lr * 0.15)
        S.capsule(low, fet, lr * 0.7, lr * 0.62, sock, bl, lr * 0.35)
        if o.get("hoof"):
            S.ellipsoid(fet, (lr * 0.78, lr * 0.75, lr * 0.8), sock, bl, lr * 0.3)
            S.disc(foot + (0, 0.0, lr * 0.12), foot + (0, hoof_h, lr * 0.02), lr * 0.85, lr * 0.7, lr * 0.12, o["hoof"], bl, lr * 0.15)
        else:
            S.ellipsoid(foot + (0, lr * 0.45, lr * 0.45), (lr * 0.95, lr * 0.55, lr * 1.35), sock, bl, lr * 0.4)
            for t in (-1, 0, 1):                                                       # toes
                S.ellipsoid(foot + (t * lr * 0.45, lr * 0.32, lr * 1.45), (lr * 0.32, lr * 0.3, lr * 0.36), sock, bl, lr * 0.15)

    # --- neck and mane
    nr = o.get("neck_r", min(bw, bh) * 0.3)
    S.capsule(nk + (0, -bh * 0.12, -L * 0.06), hd + (0, -nr * 0.1, 0), nr * 1.3, nr * 0.85, col, "neck", kb)
    S.capsule(nk + (0, -bh * 0.12, -L * 0.06), (nk + hd) / 2, nr * 1.25, nr * 1.0, col, "neck", kb)
    if o.get("mane"):
        steps = 9
        for k in range(steps):
            t = 0.95 * k / (steps - 1)
            pnt = nk + (hd - nk) * t + (0, nr * 0.95, -nr * 0.35)
            S.ellipsoid(pnt, (nr * 0.28, nr * 0.55, nr * 0.5), o["mane"], "neck" if t < 0.85 else "head", nr * 0.2, rot=(-20, 0, 0))
        S.ellipsoid(hd + (0, o.get("hr", 0.1) * 0.75, o.get("hr", 0.1) * 0.35), (nr * 0.25, nr * 0.35, nr * 0.45), o["mane"], "head", nr * 0.15)   # forelock

    # --- head
    hr, ml = o.get("hr", 0.1), o.get("ml", 0.1)
    pt = math.radians(o.get("pitch", 20))
    fwd = np.array((0, -math.sin(pt), math.cos(pt)))
    up = np.array((0, math.cos(pt), math.sin(pt)))
    hcol = o.get("head_color", col)
    kh = hr * 0.35
    S.ellipsoid(hd, (hr * 0.92, hr * 0.95, hr * 1.05), hcol, "head", kh)
    S.ellipsoid(hd + fwd * hr * 0.25 - up * hr * 0.3, (hr * 0.8, hr * 0.62, hr * 0.85), hcol, "head", kh)        # cheeks / jaw
    mr = o.get("muzzle_r", hr * 0.62)
    sn = o.get("snout", 0.75)
    tip = hd + fwd * (hr * 0.6 + ml)
    if o.get("trunk"):
        mid = hd + fwd * hr * 0.9 + (0, -0.04, 0.05)
        pts = [hd + fwd * hr * 0.4, mid, mid + (0, -o["trunk"] * 0.5, 0.06), mid + (0, -o["trunk"] * 0.85, 0.05), mid + (0, -o["trunk"], 0.11)]
        S.chain(pts, [mr * 1.05, mr * 0.85, mr * 0.62, mr * 0.5, mr * 0.42], hcol, "head", mr * 0.3)
        S.paint(lambda p, n, mid=mid: (p[:, 1] < mid[1] - 0.05) & (np.sin(p[:, 1] * 140) > 0.55) & (p[:, 2] > mid[2] - 0.2), C.STONE_DARK, 1)
        tip = pts[-1]
    else:
        S.capsule(hd + fwd * hr * 0.15, tip, mr, mr * sn, hcol, "head", kh)
        jaw_c = o.get("mask", hcol)
        S.capsule(hd + fwd * hr * 0.2 - up * mr * 0.45, tip - up * mr * sn * 0.5 - fwd * mr * 0.2, mr * 0.8, mr * sn * 0.7, jaw_c, "head", mr * 0.25)
        nose = o.get("nose", C.TRIM_DARK)
        S.ellipsoid(tip + fwd * mr * sn * 0.72, (mr * sn * 0.88, mr * sn * 0.66, mr * sn * 0.42), nose, "head", mr * 0.1)
        for sx in (-1, 1):
            S.ellipsoid(tip + fwd * mr * sn * 1.12 + (sx * mr * sn * 0.36, 0, 0), (mr * sn * 0.15,) * 3, nose, "head", 0.002, op="sub")
    if o.get("blaze"):
        S.paint(lambda p, n: (np.abs(p[:, 0]) < hr * 0.2) & (((p - hd) @ fwd) > hr * 0.1) & (((p - hd) @ up) > -hr * 0.1)
                & (np.linalg.norm(p - hd, axis=1) < hr * 0.7 + ml) & ((n @ (up + fwd * 0.3)) > 0.4), C.FLOWER_WHITE, 2)
    for sx in (-1, 1):
        ep = hd + fwd * hr * 0.5 + (sx * hr * 0.66, 0, 0) + up * hr * 0.3
        S.ellipsoid(ep + up * hr * 0.12 - fwd * hr * 0.02, (hr * 0.2, hr * 0.09, hr * 0.2), hcol, "head", hr * 0.08)   # brow
        eye(R.eyes(vox), ep, hr * 0.15, fwd + (sx * 0.8, 0, 0), "head")
        # ears
        ear = o.get("ears", "point")
        er = o.get("ear_size", 1.0) * hr
        base = hd + (sx * hr * 0.55, hr * 0.72, -hr * 0.2)
        ec = o.get("ear_color", col)
        if ear == "point":
            etip = base + (sx * er * 0.25, er * 0.85, -er * 0.08)
            S.capsule(base, etip, er * 0.3, er * 0.035, ec, "head", hr * 0.1)
            S.capsule(base + (0, er * 0.08, er * 0.12), etip + (0, -er * 0.1, er * 0.08), er * 0.2, er * 0.02, col2, "head", 0.0, op="sub")
            S.capsule(base + (0, er * 0.08, er * 0.04), etip + (0, -er * 0.12, er * 0.0), er * 0.19, er * 0.02, col2, "head", 0.0)
        elif ear == "long":
            S.ellipsoid(base + (sx * er * 0.15, er * 0.95, -er * 0.1), (er * 0.27, er * 0.95, er * 0.12), ec, "head", hr * 0.12, rot=(-12, 0, -sx * 8))
            S.ellipsoid(base + (sx * er * 0.15, er * 0.95, -er * 0.02), (er * 0.17, er * 0.8, er * 0.06), C.SKIN_LIGHT, "head", 0.0, rot=(-12, 0, -sx * 8))
        elif ear == "floppy":
            S.ellipsoid(hd + (sx * hr * 0.9, hr * 0.12, -hr * 0.12), (er * 0.12, er * 0.52, er * 0.33), ec, "head", hr * 0.15, rot=(0, 0, sx * 18))
        elif ear == "side":
            S.ellipsoid(hd + (sx * hr * 1.05, hr * 0.35, -hr * 0.18), (er * 0.48, er * 0.15, er * 0.25), ec, "head", hr * 0.12, rot=(0, 0, sx * 16))
            S.ellipsoid(hd + (sx * hr * 1.08, hr * 0.32, -hr * 0.12), (er * 0.34, er * 0.06, er * 0.15), C.SKIN_LIGHT, "head", 0.0, rot=(0, 0, sx * 16))
        elif ear == "round":
            S.ellipsoid(hd + (sx * hr * 0.62, hr * 0.8, -hr * 0.2), (er * 0.27, er * 0.27, er * 0.15), ec, "head", hr * 0.12)
            S.ellipsoid(hd + (sx * hr * 0.62, hr * 0.8, -hr * 0.1), (er * 0.15, er * 0.15, er * 0.08), C.TRIM_DARK, "head", 0.0)
        elif ear == "big":
            S.ellipsoid(hd + (sx * hr * 1.0, -hr * 0.05, -hr * 0.4), (er * 0.1, er * 0.78, er * 0.66), ec, "head", hr * 0.1, rot=(0, sx * 28, 0))
        # horns, tusks, antlers
        horns = o.get("horns")
        if horns == "cow":
            p0 = hd + (sx * hr * 0.55, hr * 0.72, -hr * 0.1)
            S.chain([p0, p0 + (sx * hr * 0.4, hr * 0.12, 0), p0 + (sx * hr * 0.62, hr * 0.42, hr * 0.12)], [hr * 0.12, hr * 0.08, hr * 0.03], C.CREAM, "head", hr * 0.05)
        elif horns == "goat":
            p0 = hd + (sx * hr * 0.3, hr * 0.82, -hr * 0.05)
            S.chain([p0, p0 + (sx * hr * 0.12, hr * 0.5, -hr * 0.4), p0 + (sx * hr * 0.25, hr * 0.42, -hr * 0.9), p0 + (sx * hr * 0.3, hr * 0.12, -hr * 1.05)],
                    [hr * 0.15, hr * 0.12, hr * 0.08, hr * 0.03], C.STONE, "head", hr * 0.05)
        elif horns == "tusk":
            p0 = (hd + fwd * hr * 0.85 if not o.get("trunk") else hd + fwd * hr * 0.75 - up * hr * 0.35) + (sx * mr * 0.75, -mr * 0.45, 0)
            if o.get("trunk"):
                S.chain([p0, p0 + (sx * 0.02, -0.18, 0.22), p0 + (sx * 0.04, -0.12, 0.45)], [hr * 0.1, hr * 0.08, hr * 0.03], C.FLOWER_WHITE, "head", 0.01)
            else:
                S.chain([p0, p0 + (sx * 0.01, hr * 0.25, hr * 0.2), p0 + (sx * 0.0, hr * 0.42, hr * 0.12)], [hr * 0.07, hr * 0.05, hr * 0.02], C.FLOWER_WHITE, "head", 0.004)
        if o.get("antlers"):
            p0 = hd + (sx * hr * 0.42, hr * 0.85, -hr * 0.12)
            p1 = p0 + (sx * hr * 0.6, hr * 1.3, -hr * 0.35)
            p2 = p1 + (sx * hr * 0.5, hr * 1.2, -hr * 0.2)
            S.chain([p0, p1, p2], [hr * 0.1, hr * 0.08, hr * 0.04], C.WOOD_LIGHT, "head", hr * 0.06)
            for q0, d in ((p0 + (p1 - p0) * 0.35, (sx * hr * 0.1, hr * 0.6, hr * 0.55)), (p1, (sx * hr * 0.35, hr * 0.7, hr * 0.35)),
                          (p1 + (p2 - p1) * 0.5, (sx * hr * 0.45, hr * 0.3, -hr * 0.45)), (p1 + (p2 - p1) * 0.7, (-sx * hr * 0.05, hr * 0.55, hr * 0.2))):
                S.capsule(q0, q0 + np.array(d), hr * 0.065, hr * 0.025, C.WOOD_LIGHT, "head", hr * 0.04)
    if o.get("beard"):
        S.chain([hd + fwd * hr * 0.75 - up * mr * 0.8, hd + fwd * hr * 0.7 - up * (mr + hr * 0.35), hd + fwd * hr * 0.62 - up * (mr + hr * 0.6)],
                [hr * 0.14, hr * 0.12, hr * 0.03], col2, "head", hr * 0.06)

    # --- tail
    tb = R.H["tail"]; tl = o.get("tail_len", L * 0.4); tcol = o.get("tail_color", col)
    tk = o.get("tail", "thin")
    if tk not in ("stub",):                                               # root grows out of the rump
        S.capsule(tb + (0, -bh * 0.1, L * 0.1), tb + (0, 0, -bw * 0.02), bw * 0.1, bw * 0.08, col, "tail", bw * 0.06)
    if tk == "thin":
        S.chain([tb, tb + (0, -tl * 0.2, -tl * 0.45), tb + (0, -tl * 0.65, -tl * 0.65)], [bw * 0.07, bw * 0.05, bw * 0.03], col, "tail", bw * 0.04)
        S.ellipsoid(tb + (0, -tl * 0.68, -tl * 0.66), (bw * 0.05, bw * 0.1, bw * 0.05), o.get("mane", C.TRIM_DARK), "tail", bw * 0.02)
    elif tk == "bushy":
        r = bw * o.get("tail_w", 0.22)
        d = _unit((0, 0.35, -1.0))
        pts = [tb + d * tl * (0.05 + 0.9 * t) + (0, -tl * 0.2 * math.sin(math.pi * t), 0) for t in np.linspace(0, 1, 6)]
        S.chain(pts, [r * 0.4, r * 0.85, r * 1.0, r * 0.95, r * 0.7, r * 0.25], tcol, "tail", r * 0.4)
        tipc = o.get("tail_tip", col2)
        S.paint(lambda p, n, a=pts[4] - d * r * 0.3: ((p - a) @ d) > 0, tipc, 1)
    elif tk == "up":
        S.chain([tb, tb + (0, tl * 0.45, -tl * 0.35), tb + (0, tl * 0.85, -tl * 0.2), tb + (0, tl * 1.0, -tl * 0.02)],
                [bw * 0.09, bw * 0.075, bw * 0.06, bw * 0.04], tcol, "tail", bw * 0.04)
    elif tk == "hair":
        tc = o.get("tail_color", o.get("mane", col))
        S.chain([tb, tb + (0, -tl * 0.08, -tl * 0.2)], [bw * 0.08, bw * 0.07], col, "tail", bw * 0.04)
        S.chain([tb + (0, -tl * 0.08, -tl * 0.2), tb + (0, -tl * 0.4, -tl * 0.32), tb + (0, -tl * 0.95, -tl * 0.35)],
                [bw * 0.1, bw * 0.13, bw * 0.05], tc, "tail", bw * 0.05)
    elif tk == "curl":
        a = tb + (0, bw * 0.08, -bw * 0.1)
        S.chain([tb, a, a + (bw * 0.08, bw * 0.06, -bw * 0.02), a + (bw * 0.06, bw * 0.12, bw * 0.06)], [bw * 0.04, bw * 0.035, bw * 0.03, bw * 0.02], col, "tail", bw * 0.02)
    elif tk == "stub":
        S.ellipsoid(tb + (0, 0, -bw * 0.04), (bw * 0.13, bw * 0.15, bw * 0.12), o.get("tail_tip", col2), "tail", bw * 0.05)

    # --- saddle
    if o.get("saddle"):
        Sd = R.layer("saddle", vox, 700)
        sc = o["saddle"]
        Sd.ellipsoid((0, cy + bh * 0.47, L * 0.02), (bw * 0.42, bh * 0.1, L * 0.17), C.WOOD, "body", 0.02)
        Sd.ellipsoid((0, cy + bh * 0.5, L * 0.13), (bw * 0.16, bh * 0.12, L * 0.05), C.WOOD, "body", 0.02)
        Sd.ellipsoid((0, cy + bh * 0.49, -L * 0.1), (bw * 0.3, bh * 0.1, L * 0.05), C.WOOD, "body", 0.02)
        for i, (w_, z_) in enumerate(((0.53, 0.02),)):
            Sd.box((0, cy + bh * 0.18, L * z_), (bw * w_, bh * 0.3, L * 0.16), 0.02, sc, "body", 0.02)
            Sd.ellipsoid((0, cy, 0), (bw * 0.47 - 0.004, bh * 0.45 + 0.002, L * 0.42), sc, "body", 0.0, op="sub")
        for sx in (-1, 1):
            Sd.capsule((sx * bw * 0.5, cy + bh * 0.4, L * 0.02), (sx * bw * 0.55, cy - bh * 0.25, L * 0.02), 0.008, 0.008, C.TRIM_DARK, "body", 0.004)
            Sd.disc((sx * bw * 0.56, cy - bh * 0.3, L * 0.02 - 0.03), (sx * bw * 0.56, cy - bh * 0.3, L * 0.02 + 0.03), 0.035, 0.035, 0.008, C.METAL, "body", 0.004)
            Sd.disc((sx * bw * 0.56, cy - bh * 0.3, L * 0.02 - 0.03), (sx * bw * 0.56, cy - bh * 0.3, L * 0.02 + 0.03), 0.022, 0.022, 0.0, C.METAL, "body", 0.0, op="sub")
    return R.assemble(blend=lr * 0.9)


# ---------------------------------------------------------------------------- birds
def bird(o, rng):
    s = o.get("size", 1.0)
    col, col2 = o.get("color", C.CREAM), o.get("color2", C.FLOWER_WHITE)
    wc, tc = o.get("wing_color", col), o.get("tail_color", col)
    spec = [("body", None, (0, 0.21 * s, 0)), ("head", "body", (0, 0.35 * s, 0.1 * s)),
            ("leg_l", "body", (0.045 * s, 0.14 * s, 0.0)), ("leg_r", "body", (-0.045 * s, 0.14 * s, 0.0)),
            ("wing_l", "body", (0.085 * s, 0.27 * s, 0.03 * s)), ("wing_r", "body", (-0.085 * s, 0.27 * s, 0.03 * s)),
            ("tail", "body", (0, 0.25 * s, -0.12 * s))]
    R = Rig(spec)
    vox = 0.0032 * max(0.8, s)
    S = R.layer("body", vox, 1700)
    k = 0.05 * s
    S.ellipsoid((0, 0.23 * s, 0.0), (0.1 * s, 0.1 * s, 0.14 * s), col, "body", k, rot=(-12, 0, 0))
    S.ellipsoid((0, 0.21 * s, 0.065 * s), (0.08 * s, 0.085 * s, 0.075 * s), col2, "body", k)                     # breast
    S.ellipsoid((0, 0.25 * s, -0.11 * s), (0.065 * s, 0.06 * s, 0.07 * s), col, "body", k)
    hd = R.H["head"] + (0, 0.035 * s, 0.01 * s)
    S.capsule((0, 0.27 * s, 0.07 * s), hd + (0, -0.02 * s, -0.01 * s), 0.055 * s, 0.045 * s, col, "head", 0.03 * s)
    S.ellipsoid(hd, (0.052 * s, 0.056 * s, 0.062 * s), col, "head", 0.025 * s)
    bc = o.get("beak", C.FIRE)
    if o.get("bill"):
        S.box(hd + (0, -0.008 * s, 0.085 * s), (0.026 * s, 0.009 * s, 0.045 * s), 0.008 * s, bc, "head", 0.008 * s, rot=(6, 0, 0))
    else:
        S.capsule(hd + (0, -0.005 * s, 0.045 * s), hd + (0, -0.018 * s, 0.1 * s), 0.02 * s, 0.003 * s, bc, "head", 0.006 * s)
    for sx in (-1, 1):
        eye(R.eyes(vox), hd + (sx * 0.04 * s, 0.012 * s, 0.03 * s), 0.011 * s, (sx, 0.2, 0.6), "head")
    if o.get("comb"):
        for i in range(4):
            S.ellipsoid(hd + (0, 0.055 * s + 0.01 * s * math.sin(i * 1.1), 0.03 * s - i * 0.022 * s), (0.008 * s, 0.022 * s, 0.014 * s), C.RED, "head", 0.006 * s)
        S.ellipsoid(hd + (0, -0.045 * s, 0.05 * s), (0.01 * s, 0.022 * s, 0.012 * s), C.RED, "head", 0.006 * s)
    # tail fan
    for i, a in enumerate((-30, -10, 10, 30)):
        d = np.array((math.sin(math.radians(a)) * 0.35, 0.75 if not o.get("span") else 0.25, -1.0))
        c = R.H["tail"] + _unit(d) * 0.07 * s
        S.ellipsoid(c, (0.03 * s, 0.012 * s, 0.075 * s), tc, "tail", 0.012 * s, rot=(-40 if not o.get("span") else -12, a * 0.6, 0))
    # wings: own layer so a flap never pulls the body
    W = R.layer("wings", vox, 900)
    span = o.get("span", 0.13) * s
    for sx, sd in ((1, "l"), (-1, "r")):
        w0 = R.H[f"wing_{sd}"]
        W.ellipsoid(w0 + (sx * 0.012 * s, -0.025 * s, -0.04 * s), (0.022 * s, 0.07 * s, 0.1 * s), wc, f"wing_{sd}", 0.02 * s, rot=(-15, 0, sx * 8))
        if o.get("span"):                                       # flyer: long primaries reaching out
            for j in range(4):
                tip = w0 + (sx * span * (0.45 + 0.16 * j), -0.03 * s - 0.008 * j * s, -0.02 * s - 0.035 * j * s)
                W.capsule(w0 + (sx * 0.02 * s, -0.02 * s, -0.02 * s), tip, 0.016 * s, 0.006 * s, wc if j < 3 else C.TRIM_DARK, f"wing_{sd}", 0.012 * s)
        else:
            for j in range(3):
                W.ellipsoid(w0 + (sx * 0.018 * s, -0.04 * s - j * 0.01 * s, -0.09 * s - j * 0.025 * s), (0.014 * s, 0.03 * s, 0.05 * s), wc, f"wing_{sd}", 0.01 * s, rot=(-25, 0, 0))
    # legs and feet
    G = R.layer("legs", vox * 0.8, 500)
    lc = o.get("legs", C.FIRE)
    for sx, sd in ((1, "l"), (-1, "r")):
        lg = R.H[f"leg_{sd}"]
        G.ellipsoid(lg + (0, 0.02 * s, 0), (0.028 * s, 0.035 * s, 0.03 * s), col, f"leg_{sd}", 0.01 * s)
        G.capsule(lg, lg * (1, 0, 1) + (0, 0.012 * s, 0), 0.009 * s, 0.007 * s, lc, f"leg_{sd}", 0.004 * s)
        f0 = lg * (1, 0, 1) + (0, 0.008 * s, 0)
        for a in (-28, 0, 28):
            d = np.array((math.sin(math.radians(a)), 0, math.cos(math.radians(a))))
            G.capsule(f0, f0 + d * 0.045 * s + (0, -0.004 * s, 0), 0.006 * s, 0.004 * s, lc, f"leg_{sd}", 0.003 * s)
        G.capsule(f0, f0 + (0, -0.002 * s, -0.025 * s), 0.005 * s, 0.003 * s, lc, f"leg_{sd}", 0.003 * s)
    return R.assemble(blend=0.02 * s)


# ---------------------------------------------------------------------------- fish
def fish(o, rng):
    s = o.get("size", 1.0)
    col, fin = o.get("color", C.STONE_LIGHT), o.get("fin", C.ACCENT)
    R = Rig([("body", None, (0, 0.0, 0.05 * s)), ("tail", "body", (0, 0.0, -0.06 * s))])
    S = R.layer("body", 0.0022 * s, 1100)
    S.ellipsoid((0, 0, 0.03 * s), (0.032 * s, 0.06 * s, 0.12 * s), col, "body", 0.02 * s)
    S.ellipsoid((0, 0.0, -0.08 * s), (0.02 * s, 0.038 * s, 0.07 * s), col, "tail", 0.03 * s)
    S.ellipsoid((0, -0.01 * s, 0.125 * s), (0.022 * s, 0.03 * s, 0.03 * s), col, "body", 0.015 * s, op="add")
    S.ellipsoid((0, -0.012 * s, 0.155 * s), (0.012 * s, 0.006 * s, 0.01 * s), col, "body", 0.004 * s, op="sub")    # mouth
    S.paint(lambda p, n: (p[:, 1] < -0.02 * s) & (n[:, 1] < -0.2), C.FLOWER_WHITE if col != C.FLOWER_WHITE else C.CREAM, 0)
    if o.get("spots", col == C.FIRE):
        S.paint(lambda p, n: (np.sin(p[:, 2] / s * 70) * np.sin(p[:, 1] / s * 60) > 0.45) & (p[:, 2] < 0.1 * s), C.FLOWER_WHITE, 1)
    else:
        S.paint(lambda p, n: np.abs(np.sin(p[:, 2] / s * 45)) < 0.12, fin, 1)
    for sx in (-1, 1):
        eye(R.eyes(0.0022 * s), (sx * 0.024 * s, 0.012 * s, 0.11 * s), 0.009 * s, (sx, 0.2, 0.5), "body")
        S.ellipsoid((sx * 0.032 * s, -0.025 * s, 0.07 * s), (0.004 * s, 0.012 * s, 0.025 * s), fin, "body", 0.004 * s, rot=(30, sx * 30, 0))   # pectoral
    S.ellipsoid((0, 0.065 * s, 0.0), (0.004 * s, 0.03 * s, 0.06 * s), fin, "body", 0.008 * s, rot=(-20, 0, 0))     # dorsal
    S.ellipsoid((0, -0.05 * s, -0.04 * s), (0.004 * s, 0.018 * s, 0.03 * s), fin, "tail", 0.006 * s, rot=(25, 0, 0))
    for a in (1, -1):
        S.ellipsoid((0, a * 0.032 * s, -0.17 * s), (0.004 * s, 0.045 * s, 0.03 * s), fin, "tail", 0.012 * s, rot=(a * 40, 0, 0))
    return R.assemble(blend=0.02 * s)


# ---------------------------------------------------------------------------- bat, spider, slime
def bat(o, rng):
    col, wing = o.get("color", C.TRIM_DARK), o.get("wing", C.SOIL_DARK)
    R = Rig([("body", None, (0, 1.6, 0)), ("wing_l", "body", (0.05, 1.63, 0)), ("wing_r", "body", (-0.05, 1.63, 0))])
    S = R.layer("body", 0.003, 1300)
    S.ellipsoid((0, 1.6, 0), (0.05, 0.075, 0.05), col, "body", 0.02)
    S.ellipsoid((0, 1.69, 0.02), (0.045, 0.042, 0.045), col, "body", 0.02)
    S.capsule((0, 1.68, 0.05), (0, 1.675, 0.075), 0.022, 0.016, col, "body", 0.01)                  # snout
    S.ellipsoid((0, 1.68, 0.09), (0.01, 0.006, 0.005), C.SKIN_MID, "body", 0.004)
    for sx in (-1, 1):
        S.ellipsoid((sx * 0.028, 1.75, 0.0), (0.016, 0.04, 0.008), col, "body", 0.008, rot=(-10, 0, -sx * 18))
        S.ellipsoid((sx * 0.028, 1.75, 0.006), (0.009, 0.028, 0.004), C.SKIN_MID, "body", 0.0, rot=(-10, 0, -sx * 18))
        S.ellipsoid((sx * 0.02, 1.7, 0.06), (0.009,) * 3, C.LAVA, "body", 0.0)
        S.capsule((sx * 0.008, 1.665, 0.07), (sx * 0.008, 1.645, 0.072), 0.004, 0.0015, C.FLOWER_WHITE, "body", 0.002)
        S.capsule((sx * 0.025, 1.53, 0.0), (sx * 0.03, 1.49, -0.01), 0.008, 0.005, col, "body", 0.006)    # feet
    W = R.layer("wings", 0.003, 1200)
    for sx, sd in ((1, "l"), (-1, "r")):
        b = f"wing_{sd}"
        sh = R.H[b]
        el = sh + (sx * 0.15, 0.08, -0.01)
        wr = el + (sx * 0.1, -0.04, -0.01)
        W.chain([sh, el, wr], [0.012, 0.009, 0.007], col, b, 0.006)
        tips = [wr + (sx * 0.16, 0.02, -0.02), wr + (sx * 0.13, -0.1, -0.03), wr + (sx * 0.04, -0.15, -0.03)]
        for t in tips:
            W.capsule(wr, t, 0.006, 0.0025, col, b, 0.004)
        # membrane: flat ellipsoids between the fingers, scalloped by subtraction
        poly = [sh + (0, -0.02, -0.01), el, wr, tips[0], tips[1], tips[2], sh + (sx * 0.02, -0.11, -0.02)]
        for a_, b_ in zip(poly[:-1], poly[1:]):
            c = (a_ + b_ + (sh + (sx * 0.13, -0.03, -0.02))) / 3
            W.ellipsoid(c, (0.075, 0.06, 0.004), wing, b, 0.02)
        for a_, b_ in ((tips[0], tips[1]), (tips[1], tips[2]), (tips[2], poly[-1])):
            m = (a_ + b_) / 2
            out = _unit(m - (sh + (sx * 0.13, -0.03, -0.02))) * np.array((1, 1, 0))
            W.ellipsoid(m + out * 0.03, (0.045, 0.045, 0.02), wing, b, 0.008, op="sub")
    return R.assemble(blend=0.02)


def spider(o, rng):
    s = o.get("size", 1.0)
    col = o.get("color", C.TRIM_DARK)
    spec = [("body", None, (0, 0.25 * s, 0))] + [(f"leg_{k}", "body", ((1 if k < 4 else -1) * 0.07 * s, 0.27 * s, (0.12 - (k % 4) * 0.075) * s)) for k in range(8)]
    R = Rig(spec)
    groups = {f"leg_{k}": f"leg_{k}" for k in range(8)}
    S = R.layer("body", 0.0045 * s, 2600, groups, cross_k=0.0)
    S.ellipsoid((0, 0.31 * s, -0.19 * s), (0.15 * s, 0.13 * s, 0.19 * s), col, "body", 0.04 * s, rot=(-15, 0, 0))     # abdomen
    S.ellipsoid((0, 0.27 * s, 0.05 * s), (0.095 * s, 0.07 * s, 0.11 * s), col, "body", 0.04 * s)                      # cephalothorax
    S.ellipsoid((0, 0.29 * s, 0.13 * s), (0.06 * s, 0.05 * s, 0.05 * s), col, "body", 0.03 * s)
    S.capsule((0, 0.28 * s, -0.06 * s), (0, 0.3 * s, -0.02 * s), 0.035 * s, 0.03 * s, col, "body", 0.02 * s)
    mark = o.get("mark")
    if mark:
        S.paint(lambda p, n: (np.abs(p[:, 0]) < 0.05 * s) & (p[:, 2] < -0.05 * s) & (n[:, 1] > 0.3) & (np.sin(p[:, 2] / s * 40) > -0.3), mark, 1)
    S.paint(lambda p, n: (p[:, 2] < -0.08 * s) & (np.sin(p[:, 2] / s * 55 + 1) > 0.75) & (n[:, 1] > -0.2), C.SOIL_DARK if col != C.SOIL_DARK else C.TRIM_DARK, 0)
    for x, y, z, r in ((-0.022, 0.325, 0.165, 0.014), (0.022, 0.325, 0.165, 0.014), (-0.05, 0.31, 0.15, 0.01), (0.05, 0.31, 0.15, 0.01),
                       (-0.035, 0.335, 0.13, 0.008), (0.035, 0.335, 0.13, 0.008)):
        S.ellipsoid((x * s, y * s, z * s), (r * s,) * 3, C.LAVA, "body", 0.0)
    for sx in (-1, 1):
        S.capsule((sx * 0.022 * s, 0.25 * s, 0.17 * s), (sx * 0.016 * s, 0.19 * s, 0.185 * s), 0.016 * s, 0.006 * s, C.HAIR_BLACK, "body", 0.008 * s)   # fangs
    for k in range(8):
        hp = R.H[f"leg_{k}"]
        sx = 1 if k < 4 else -1
        j = k % 4
        spread = (0.6 - j * 0.4)
        knee = hp + (sx * 0.15 * s, 0.13 * s, spread * 0.1 * s)
        foot = np.array((hp[0] + sx * 0.28 * s, 0.0, hp[2] + spread * 0.2 * s))
        b = f"leg_{k}"
        S.chain([hp, knee, foot + (0, 0.012 * s, 0)], [0.018 * s, 0.014 * s, 0.005 * s], col, b, 0.006 * s)
        S.ellipsoid(knee, (0.018 * s,) * 3, col, b, 0.006 * s)
        S.paint(lambda p, n, kk=knee: np.linalg.norm(p - kk, axis=1) < 0.03 * s, C.SOIL_DARK if col != C.SOIL_DARK else C.TRIM_DARK, 2)
    return R.assemble(blend=0.02 * s)


def slime(o, rng):
    col = o.get("color", C.ACCENT)
    R = Rig([("body", None, (0, 0.0, 0))])
    S = R.layer("body", 0.006, 1600)
    S.ellipsoid((0, 0.17, 0), (0.43, 0.3, 0.42), col, "body", 0.1)
    S.ellipsoid((0, 0.3, -0.02), (0.3, 0.2, 0.3), col, "body", 0.12)
    S.ellipsoid((0.0, 0.47, -0.04), (0.08, 0.07, 0.08), col, "body", 0.1)                                  # little peak
    for _ in range(6):                                                                                     # drips round the foot
        a = rng.uniform(0, 2 * math.pi)
        S.ellipsoid((math.cos(a) * 0.4, 0.04, math.sin(a) * 0.4), (0.09, 0.05, 0.09), col, "body", 0.08)
    S.box((0, -0.25, 0), (0.8, 0.25, 0.8), 0.0, col, "body", 0.03, op="sub")                               # flat base
    for sx in (-1, 1):
        S.ellipsoid((sx * 0.13, 0.31, 0.3), (0.075, 0.085, 0.05), C.FLOWER_WHITE, "body", 0.0)
        S.ellipsoid((sx * 0.12, 0.3, 0.345), (0.035, 0.045, 0.02), C.HAIR_BLACK, "body", 0.0)
        S.ellipsoid((sx * 0.105, 0.325, 0.36), (0.012,) * 3, C.FLOWER_WHITE, "body", 0.0)
    S.ellipsoid((0, 0.17, 0.4), (0.09, 0.035, 0.05), C.ACCENT_DARK, "body", 0.01, op="sub")                # mouth
    S.ellipsoid((0, 0.165, 0.37), (0.085, 0.03, 0.03), C.ACCENT_DARK, "body", 0.0)
    S.ellipsoid((-0.15, 0.42, 0.12), (0.06, 0.035, 0.05), C.FLOWER_WHITE, "body", 0.0, rot=(30, 0, 30))   # shine
    return R.assemble(blend=0.05)
