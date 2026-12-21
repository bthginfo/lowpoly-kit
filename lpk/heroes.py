"""Hero characters modelled in clay (see clay.py). Four heads tall, big hands and boots, one clear
idea per figure. Joint names match the older rigs, so all existing clips play on them."""
from __future__ import annotations
import math
import numpy as np

from .clay import Figure, Piece, V3, ell, cone, tube, box, ring, lock, rot, rgb, sstep, smax, smin, unit
from .palette import C

HUMAN = [
    ("hips", None, (0, 0.53, 0)), ("spine", "hips", (0, 0.61, 0)), ("chest", "spine", (0, 0.72, 0)), ("head", "chest", (0, 0.945, 0)),
    ("upperarm_l", "chest", (0.158, 0.855, 0)), ("forearm_l", "upperarm_l", (0.235, 0.685, -0.012)), ("hand_l", "forearm_l", (0.285, 0.53, 0.02)),
    ("upperarm_r", "chest", (-0.158, 0.855, 0)), ("forearm_r", "upperarm_r", (-0.235, 0.685, -0.012)), ("hand_r", "forearm_r", (-0.285, 0.53, 0.02)),
    ("thigh_l", "hips", (0.078, 0.51, 0)), ("shin_l", "thigh_l", (0.09, 0.29, 0.01)), ("foot_l", "shin_l", (0.095, 0.085, -0.01)),
    ("thigh_r", "hips", (-0.078, 0.51, 0)), ("shin_r", "thigh_r", (-0.09, 0.29, 0.01)), ("foot_r", "shin_r", (-0.095, 0.085, -0.01)),
]
SIDES = ((1, "l"), (-1, "r"))


def front(f, x, y, z0=0.3):
    """z of the surface in front of (x, y): ray march along -z."""
    P = np.array([[x, y, z0]], float)
    for _ in range(80):
        P[0, 2] -= max(float(f(P)[0]) * 0.8, 1e-5)
    return float(P[0, 2])


def villager(o=None):
    o = dict(dict(skin="#eeb58c", hair="#8d4a26", shirt="#e9dcc0", vest="#8c4a2c", trim="#e0a83a", scarf="#c9402f", trousers="#3f6480",
                  belt="#5a3420", boots="#6b4128", sole="#33231b"), **(o or {}))
    J = {n: V3(h) for n, _, h in HUMAN}
    F = Figure(HUMAN, (-0.45, -0.02, -0.32), (0.45, 1.5, 0.34))
    F.grow = {"head": 1.14, "hand_l": 1.3, "hand_r": 1.3, "foot_l": 1.18, "foot_r": 1.18}; F.legs = (0.16, 0.5, 0.76)

    # ---------------------------------------------------------------- head
    def face(P, N, col):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        cheek = np.exp(-(((x - 0.088) / 0.03) ** 2 + ((y - 1.052) / 0.024) ** 2)) * (z > 0.05)
        nose = np.exp(-((P[:, 0] / 0.024) ** 2 + ((y - 1.066) / 0.022) ** 2)) * (z > 0.14)
        ear = np.exp(-(((x - 0.155) / 0.018) ** 2 + ((y - 1.075) / 0.035) ** 2))
        k = np.clip(0.55 * cheek + 0.5 * nose + 0.4 * ear, 0, 1)[:, None]
        col = col * (1 - k) + rgb("#e0705a") * k
        socket = np.exp(-(((x - 0.056) / 0.036) ** 2 + ((y - 1.106) / 0.03) ** 2)) * (z > 0.08)
        col = col * (1 - 0.13 * socket[:, None])
        xx = np.clip(P[:, 0], -0.05, 0.05); my = 1.014 + 6.5 * xx * xx                  # smile line, thinner at the corners
        d = np.hypot(P[:, 0] - xx, (y - my) / np.sqrt(1 + (13 * xx) ** 2))
        t = (1 - sstep(0.0, 0.0042, d - 0.002 * (1 - (xx / 0.05) ** 2)))[:, None] * (z[:, None] > 0.05)
        return col * (1 - t) + rgb("#6a2a24") * t
    head = F.piece("head", o["skin"], 1100, 0.006, rough=0.7, paint=face, uv=1.9, facets=54, sym=True, soft=0.3)
    head.add(ell((0, 1.125, -0.004), (0.145, 0.148, 0.146)), "head")
    head.add(ell((0, 1.035, 0.03), (0.112, 0.082, 0.104)), "head", 0.06)                       # jaw
    head.add(ell((0, 0.985, 0.062), (0.05, 0.03, 0.045)), "head", 0.04)                       # chin
    for sx, _ in SIDES:
        head.add(ell((sx * 0.078, 1.05, 0.085), (0.045, 0.036, 0.04)), "head", 0.04)          # cheek
        head.cut(ell((sx * 0.06, 1.104, 0.172), (0.04, 0.03, 0.03)), 0.035)                    # eye socket
        head.add(ell((sx * 0.152, 1.076, -0.004), (0.02, 0.042, 0.032), rot(0, sx * 22, sx * -10)), "head", 0.014)
        head.cut(ell((sx * 0.17, 1.078, 0.008), (0.012, 0.024, 0.017), rot(0, sx * 22, sx * -10)), 0.012)
    head.add(cone((0, 1.105, 0.135), (0, 1.072, 0.164), 0.013, 0.0235), "head", 0.024)          # nose
    for sx, _ in SIDES:
        head.add(ell((sx * 0.018, 1.064, 0.153), (0.0135, 0.012, 0.015)), "head", 0.012)
    head.add(cone((0, 0.88, -0.012), (0, 1.0, -0.006), 0.05, 0.05), "chest", 0.03)
    # smile: a groove with a darker line, corners pulled up
    hf = head.f
    mouth = [(x, 1.014 + 6.5 * x * x, 0) for x in (-0.05, -0.027, 0, 0.027, 0.05)]
    mouth = [(x, y, front(hf, x, y)) for x, y, _ in mouth]
    eyes = [(sx, V3(sx * 0.057, 1.103, front(hf, sx * 0.057, 1.103))) for sx, _ in SIDES]
    brows = [(sx, [V3(x * sx, y, front(hf, x * sx, y) + 0.004) for x, y in ((0.03, 1.163), (0.06, 1.171), (0.093, 1.152))]) for sx, _ in SIDES]
    head.cut(tube(mouth, [0.003, 0.0055, 0.0065, 0.0055, 0.003]), 0.006)
    for sx, c in eyes:
        def iris(P, N, col, c=c):
            t = sstep(c[1] + 0.004, c[1] - 0.03, P[:, 1])[:, None]
            return col * (1 - t) + rgb("#7b4a2c") * t
        e = F.piece("eye", "#1d1512", 170, 0.004, rough=0.18, paint=iris, ao=False, uv=2.0)
        e.add(ell(c - V3(0, 0, 0.004), (0.0205, 0.0295, 0.012), rot(0, sx * 16, 0)), "head")
        g = F.piece("glint", "#ffffff", 60, 0.002, rough=0.2, ao=False)
        g.add(ell(c + V3(0.007, 0.0115, 0.0068), (0.0062, 0.0072, 0.004)), "head")
    brow = F.piece("brows", o["hair"], 150, 0.004, ao=False, facets=8)
    for sx, pts in brows:
        brow.add(lock(pts, 0.0095, 0.01, (sx * 0.2, 0, 1), belly=0.35, ridge=2), "head")

    # ---------------------------------------------------------------- hair: a cap plus big swept locks
    def strands(P, N, col):
        t = sstep(1.12, 1.33, P[:, 1])[:, None]
        return col * (0.92 + 0.2 * t)
    hair = F.piece("hair", o["hair"], 1700, 0.006, rough=0.6, paint=strands, facets=46)
    hair.add(ell((0, 1.135, -0.016), (0.163, 0.165, 0.158)), "head")
    hair.add(ell((-0.045, 1.235, 0.02), (0.125, 0.085, 0.115), rot(0, 0, 14)), "head", 0.03)
    hair.cut(box((0, 1.05, 0.17), (0.126, 0.19, 0.13), 0.05, rot(-14, 0, 0)), 0.015)
    hair.cut(box((0, 0.93, -0.02), (0.3, 0.11, 0.3), 0.02, rot(10, 0, 0)), 0.02)
    for sx, _ in SIDES:
        hair.cut(ell((sx * 0.165, 1.07, 0.004), (0.045, 0.052, 0.04)), 0.015)
    K = 0.008
    # parting on his left: the fringe sweeps across and up to his right
    for pts, w, h, up in (
        # fringe: fans out from the parting, every tip visible
        ([(0.07, 1.262, 0.075), (0.02, 1.262, 0.142), (-0.055, 1.228, 0.166), (-0.128, 1.152, 0.122)], 0.036, 0.03, (0, 0.6, 0.8)),
        ([(0.072, 1.25, 0.088), (0.045, 1.24, 0.142), (0.005, 1.213, 0.164), (-0.035, 1.176, 0.166)], 0.032, 0.026, (0, 0.4, 0.9)),
        ([(0.065, 1.28, 0.055), (0.0, 1.302, 0.118), (-0.085, 1.272, 0.135), (-0.172, 1.178, 0.09)], 0.04, 0.034, (0, 0.8, 0.5)),
        ([(0.06, 1.29, 0.03), (-0.015, 1.335, 0.078), (-0.105, 1.308, 0.085), (-0.196, 1.222, 0.052)], 0.044, 0.038, (-0.1, 0.9, 0.3)),
        ([(0.055, 1.29, -0.01), (-0.025, 1.343, 0.02), (-0.12, 1.3, 0.025), (-0.195, 1.185, 0.0)], 0.048, 0.038, (-0.3, 0.9, 0.0)),
        ([(0.05, 1.28, -0.06), (-0.03, 1.335, -0.05), (-0.12, 1.27, -0.05), (-0.17, 1.15, -0.05)], 0.056, 0.036, (-0.4, 0.8, -0.2)),
        ([(0.075, 1.25, 0.1), (0.115, 1.242, 0.118), (0.147, 1.2, 0.1), (0.155, 1.14, 0.07)], 0.036, 0.028, (0.6, 0.3, 0.7)),
        ([(0.07, 1.275, 0.04), (0.125, 1.262, 0.04), (0.168, 1.2, 0.03), (0.165, 1.11, 0.035)], 0.045, 0.03, (0.8, 0.5, 0.1)),
        ([(0.07, 1.275, -0.03), (0.13, 1.25, -0.04), (0.17, 1.17, -0.05), (0.15, 1.05, -0.055)], 0.05, 0.03, (0.8, 0.4, -0.3)),
        ([(-0.13, 1.2, 0.07), (-0.162, 1.16, 0.055), (-0.158, 1.1, 0.045)], 0.026, 0.022, (-1, 0.2, 0.4)),
        ([(0.03, 1.29, -0.08), (0.05, 1.25, -0.155), (0.06, 1.13, -0.182), (0.07, 1.0, -0.15)], 0.056, 0.034, (0.2, 0.2, -1)),
        ([(-0.03, 1.29, -0.08), (-0.05, 1.25, -0.15), (-0.045, 1.12, -0.182), (-0.03, 0.985, -0.15)], 0.056, 0.036, (-0.1, 0.2, -1)),
        ([(-0.08, 1.27, -0.07), (-0.12, 1.21, -0.125), (-0.13, 1.1, -0.135), (-0.12, 1.0, -0.11)], 0.05, 0.034, (-0.6, 0.2, -0.8)),
        ([(0.0, 1.31, -0.05), (0.03, 1.352, -0.09), (0.05, 1.352, -0.145), (0.05, 1.32, -0.185)], 0.03, 0.026, (0, 0.8, -0.6)),
    ):
        hair.add(lock(pts, w * 1.22, h * 1.15, up), "head", K)

    # ---------------------------------------------------------------- shirt
    def folds(P):                            # soft creases towards elbow and waist
        from .texbake import vnoise
        x = np.abs(P[:, 0])
        q = np.stack([P[:, 0] * 0.35, P[:, 1] * 1.6 + x * 0.7, P[:, 2] * 0.35], 1)
        return 0.0075 * (vnoise(q, 26.0, 3) - 0.5) * (0.25 + 0.75 * np.maximum(sstep(0.15, 0.2, x), sstep(0.7, 0.62, P[:, 1])))

    def torso(P):
        d = ell((0, 0.8, 0.0), (0.158, 0.125, 0.112))(P)
        d = smin(d, ell((0, 0.665, 0.012), (0.142, 0.115, 0.118))(P), 0.07)
        for sx, _ in SIDES:
            d = smin(d, ell((sx * 0.128, 0.85, -0.002), (0.062, 0.056, 0.062))(P), 0.05)
        return d
    shirt = F.piece("shirt", o["shirt"], 1000, 0.007, facets=60, sym=True)
    shirt.add(lambda P: torso(P) + 0.02 * sstep(0.0, 0.016, edge(P)))       # tucked in where the vest covers it
    shirt.bind("chest", ell((0, 0.82, 0), (0.16, 0.1, 0.11))).bind("spine", ell((0, 0.665, 0), (0.14, 0.06, 0.11))).bind("hips", ell((0, 0.56, 0), (0.14, 0.04, 0.11)))
    for sx, s in SIDES:
        a, b = J[f"upperarm_{s}"], J[f"forearm_{s}"]
        d = unit(b - a)
        shirt.add(cone(a + d * 0.01, b - d * 0.012, 0.058, 0.06), f"upperarm_{s}", 0.035)
        shirt.add(ell(b - d * 0.03 + V3(sx * 0.006, 0, -0.004), (0.064, 0.04, 0.062), rot(0, 0, sx * 24)), f"upperarm_{s}", 0.02)
    cuffs = F.piece("cuffs", "#d9c9a6", 260, 0.006, facets=11, sym=True)
    for sx, s in SIDES:
        a, b = J[f"upperarm_{s}"], J[f"forearm_{s}"]; d = unit(b - a)
        cuffs.add(lambda P, c=b + d * 0.01, d=d: smax(np.linalg.norm((P - c) - ((P - c) @ d)[:, None] * d, axis=1) - 0.066, np.abs((P - c) @ d) - 0.02, 0.004), f"upperarm_{s}")

    # ---------------------------------------------------------------- forearms and hands
    def knuckles(P, N, col):
        k = np.exp(-((P[:, 1] - 0.455) / 0.028) ** 2)[:, None] * 0.28
        return col * (1 - k) + rgb("#e0705a") * k
    arms = F.piece("arms", o["skin"], 1150, 0.0055, rough=0.7, paint=knuckles, facets=74, sym=True)
    for sx, s in SIDES:
        e, w = J[f"forearm_{s}"], J[f"hand_{s}"]
        fa, hd = f"forearm_{s}", f"hand_{s}"
        mid = e + (w - e) * 0.42 + V3(sx * 0.004, 0, 0)
        arms.add(cone(e, mid, 0.034, 0.045), fa, 0.02)
        arms.add(cone(mid, w, 0.045, 0.031), fa, 0.02)
        q = w + V3(sx * 0.012, -0.052, 0.012)
        arms.add(ell(q, (0.03, 0.046, 0.045), rot(-8, 0, sx * 12)), hd, 0.02)
        for i, (dz, L) in enumerate(((0.034, 0.045), (0.006, 0.052), (-0.022, 0.044))):
            p = q + V3(sx * 0.008, -0.03, dz)
            p2 = p + V3(-sx * 0.002, -L * 0.62, 0.004); p3 = p2 + V3(-sx * 0.02, -L * 0.4, 0.004)
            arms.add(tube([p, p2, p3], [0.0175, 0.0175, 0.0155]), hd, 0.007)
        arms.add(tube([q + V3(-sx * 0.004, 0.018, 0.034), q + V3(-sx * 0.016, 0.0, 0.058), q + V3(-sx * 0.024, -0.026, 0.066)], [0.018, 0.018, 0.0155]), hd, 0.012)

    # ---------------------------------------------------------------- vest: an open shell with a golden hem
    def opening(P):                        # > 0 inside the front gap
        w = 0.028 + 0.075 * sstep(0.7, 0.9, P[:, 1]) + 0.02 * sstep(0.68, 0.58, P[:, 1])
        return np.where(P[:, 2] > 0, np.abs(P[:, 0]) - w, 0.2)
    holes = [cone(J[f"upperarm_{s}"] + V3(-sx * 0.004, 0.012, 0), J[f"upperarm_{s}"] + V3(sx * 0.12, -0.06, 0), 0.062, 0.086) for sx, s in SIDES]
    hem = lambda P: P[:, 1] - 0.618 + 0.02 * sstep(0.0, 0.1, P[:, 2]) * (1 - sstep(0.02, 0.09, np.abs(P[:, 0])))
    neck = ell((0, 0.955, -0.005), (0.08, 0.066, 0.08))

    def edge(P):
        return np.minimum.reduce([opening(P), hem(P), neck(P)] + [h(P) for h in holes])

    def seam(P):                             # piping along the hem, a sewn line beside it
        e = edge(P)
        return 0.0022 * (1 - sstep(0.010, 0.0145, e)) - 0.0012 * np.exp(-((e - 0.0225) / 0.0016) ** 2)

    def trim(P, N, col):
        e = edge(P)
        col = col * (1 - 0.35 * np.exp(-((e - 0.0225) / 0.0016) ** 2))[:, None]
        t = (1 - sstep(0.0125, 0.0155, e))[:, None]
        return col * (1 - t) + rgb(o["trim"]) * t
    vest = F.piece("vest", o["vest"], 1150, 0.006, rough=0.75, paint=trim, uv=1.35, facets=66, sym=True, bump=seam, snap=0.012, density=3.2)
    vest.add(lambda P: torso(P) - 0.023)                          # a full body, the shirt fills the opening
    vest.keep(lambda P: -edge(P), 0.004)
    vest.bind("chest", ell((0, 0.82, 0), (0.16, 0.1, 0.11))).bind("spine", ell((0, 0.655, 0), (0.14, 0.06, 0.11)))
    but = F.piece("buttons", "#e8b445", 130, 0.004, rough=0.35, metal=0.5)
    for y in (0.735, 0.69, 0.645):
        z = front(torso, 0.05, y)
        but.add(ell((0.056, y, z + 0.029), (0.0105, 0.0105, 0.006)), "chest" if y > 0.7 else "spine")

    # ---------------------------------------------------------------- neckerchief
    def dots(P, N, col):
        a = np.arctan2(P[:, 0], P[:, 2]) * 11; b = P[:, 1] * 95
        t = sstep(0.66, 0.8, np.cos(a) * np.cos(b))[:, None]
        return col * (1 - t) + rgb("#f3e3c4") * t
    sc = F.piece("scarf", o["scarf"], 620, 0.006, paint=dots, uv=1.5, facets=56)
    sc.add(ring((0, 0.918, 0.0), 0.07, 0.024, (0, 1, -0.22), (1.05, 1.05), rh=0.028), "chest")
    sc.add(ring((0, 0.9, 0.004), 0.084, 0.02, (0, 1, -0.3), (1.08, 1.02), rh=0.022), "chest", 0.008)
    sc.add(ell((0.012, 0.878, 0.106), (0.026, 0.024, 0.02)), "chest", 0.008)
    sc.add(lock([(0.012, 0.875, 0.112), (-0.016, 0.83, 0.13), (-0.034, 0.775, 0.128)], 0.03, 0.013, (0, 0.2, 1), belly=0.6), "chest", 0.004)
    sc.add(lock([(0.012, 0.875, 0.112), (0.036, 0.838, 0.13), (0.056, 0.795, 0.124)], 0.027, 0.013, (0, 0.2, 1), belly=0.6), "chest", 0.004)

    # ---------------------------------------------------------------- trousers, belt
    def creases(P):                          # folds at knee, crotch and above the boots
        from .texbake import vnoise
        q = np.stack([P[:, 0] * 0.4, P[:, 1] * 1.5 + np.abs(P[:, 0]) * 0.8, P[:, 2] * 0.4], 1)
        y = P[:, 1]
        w = np.exp(-((y - 0.3) / 0.045) ** 2) + np.exp(-((y - 0.225) / 0.03) ** 2) + 0.8 * np.exp(-((y - 0.48) / 0.04) ** 2)
        side = np.exp(-((P[:, 2] + 0.002) / 0.0016) ** 2) * (np.abs(P[:, 0]) > 0.1)
        return 0.0085 * (vnoise(q, 24.0, 8) - 0.5) * (0.15 + 0.85 * np.clip(w, 0, 1)) - 0.0012 * side

    def pants(P, N, col):
        for sx, s in SIDES:                 # knee patch on his right knee
            if sx < 0:
                q = P - (J["shin_r"] + V3(0, 0.012, 0.06))
                inb = (np.abs(q[:, 0]) < 0.034) & (np.abs(q[:, 1]) < 0.034) & (P[:, 2] > 0.02)
                m = np.maximum(np.abs(q[:, 0]), np.abs(q[:, 1]))
                rim = inb & (m > 0.024) & (m < 0.0285) & (np.sin((q[:, 0] + q[:, 1]) * 330) > 0)
                col = np.where(inb[:, None], rgb("#b5834a"), col); col = np.where(rim[:, None], rgb("#f0dcae"), col)
        return col
    tr = F.piece("trousers", o["trousers"], 950, 0.007, paint=pants, uv=1.1, facets=32, sym=True)
    tr.add(ell((0, 0.55, 0.004), (0.142, 0.075, 0.116)), "hips")
    for sx, s in SIDES:
        a, b, c = J[f"thigh_{s}"], J[f"shin_{s}"], J[f"foot_{s}"]
        tr.add(cone(a + V3(0, 0.02, 0), b, 0.077, 0.058), f"thigh_{s}", 0.03)
        tr.add(ell(a + V3(0, -0.05, -0.028), (0.066, 0.08, 0.066)), f"thigh_{s}", 0.04)        # seat
        tr.add(cone(b, V3(b[0] * 0.4 + c[0] * 0.6, 0.215, 0), 0.058, 0.066), f"shin_{s}", 0.02)
        tr.add(ell((c[0] - 0.001, 0.222, -0.004), (0.073, 0.034, 0.073)), f"shin_{s}", 0.025)   # baggy over the boot
    tr.cut(box((0, 0.36, 0), (0.0045, 0.115, 0.2), 0.004), 0.02)
    belt = F.piece("belt", o["belt"], 420, 0.006, rough=0.55, facets=22)
    belt.add(lambda P: smax(torso(P) - 0.018, np.abs(P[:, 1] - 0.58) - 0.025, 0.004), "hips")
    pouch = F.piece("pouch", o["belt"], 300, 0.005, rough=0.55, facets=24)
    pouch.add(box((0.128, 0.548, 0.066), (0.032, 0.038, 0.024), 0.004, rot(0, 58, 0)), "hips", 0.0)
    pouch.add(box((0.134, 0.569, 0.071), (0.037, 0.019, 0.029), 0.004, rot(0, 58, 0)), "hips", 0.0)
    bz = front(torso, 0, 0.578) + 0.03
    bk = F.piece("buckle", "#e8b445", 190, 0.004, rough=0.32, metal=0.55)
    bk.add(box((0, 0.577, bz), (0.031, 0.027, 0.008), 0.005), "hips").cut(box((0, 0.577, bz + 0.006), (0.018, 0.0145, 0.016), 0.003))
    bk.add(box((0.004, 0.577, bz + 0.004), (0.021, 0.0035, 0.005), 0.0025), "hips")
    bk.add(ell((0.156, 0.553, 0.081), (0.008, 0.008, 0.008)), "hips")

    # ---------------------------------------------------------------- boots
    bt = F.piece("boots", o["boots"], 1000, 0.0065, rough=0.6, facets=34, sym=True)
    sl = F.piece("soles", o["sole"], 300, 0.007, rough=0.8, uv=0.6, facets=18, sym=True)
    for sx, s in SIDES:
        c = J[f"foot_{s}"]; x = c[0]; R = rot(0, sx * 9, 0); ft, sh = f"foot_{s}", f"shin_{s}"
        at = lambda dx, y, dz: V3(x, 0, 0) + R @ V3(sx * dx, y, dz)
        bt.add(cone((x, 0.2, -0.006), (x, 0.1, -0.012), 0.062, 0.053), sh, 0.02)
        bt.add(cone(at(0, 0.076, -0.018), at(0.003, 0.062, 0.075), 0.053, 0.05), ft, 0.03)
        bt.add(ell(at(0.004, 0.064, 0.094), (0.058, 0.05, 0.056), R), ft, 0.025)
        bt.add(ring((x, 0.196, -0.006), 0.062, 0.016, (0, 1, 0), rh=0.027), sh, 0.004)
        sl.add(lambda P, a=at(0, 0, -0.022), b=at(0.004, 0, 0.09): smax(cone(a, b, 0.058, 0.066)(P * (1, 0, 1)), np.abs(P[:, 1] - 0.0125) - 0.0135, 0.008), ft)
        bt.cut(lambda P: P[:, 1] - 0.022)
    return F.assemble()


QUAD_LEGS = ("fl", "fr", "bl", "br")


def horse(o=None):
    """A stout draught pony: deep chest, arched neck, heavy forelock and mane, feathered feet,
    a leather halter with brass rings."""
    o = dict(dict(coat="#a5602f", dark="#7a4221", mane="#f7e6bd", white="#f6efe0", hoof="#4a3a33", leather="#b23a30", nose="#d9a08a"), **(o or {}))
    lx = 0.15; zf, zb = 0.29, -0.31
    spec = [("body", None, (0, 0.64, 0)), ("neck", "body", (0, 0.8, 0.32)), ("head", "neck", (0, 1.13, 0.5)), ("tail", "body", (0, 0.83, -0.47))]
    top, low, foot = {}, {}, {}
    for l in QUAD_LEGS:
        sx = 1 if l[1] == "l" else -1; f = l[0] == "f"; z = zf if f else zb
        top[l] = V3(sx * lx, 0.56 if f else 0.58, z); low[l] = V3(sx * (lx + 0.004), 0.3, z + (0.012 if f else -0.052)); foot[l] = V3(sx * (lx + 0.008), 0, z + (0.0 if f else -0.02))
        spec.append((f"leg_{l}", "body", tuple(top[l])))
    for l in QUAD_LEGS:
        spec.append((f"leg_{l}_lo", f"leg_{l}", tuple(low[l])))
    F = Figure(spec, (-0.5, -0.02, -0.95), (0.5, 1.65, 1.1))
    F.scale = 1.1
    F.grow = {"head": 1.2, **{f"leg_{l}_lo": (1.22, 1, 1.22) for l in QUAD_LEGS}}; F.legs = (0.16, 0.5, 0.66)

    # head frame: hc = poll, the face points down and forward
    hc = V3(0, 1.2, 0.545); d = unit(V3(0, -0.62, 0.78)); up = unit(V3(0, 0.78, 0.62)); X = V3(1, 0, 0)
    at = lambda x, y, z: hc + X * x + up * y + d * z            # side, towards the forehead, towards the nose
    Rh = np.stack([X, up, d], 1)

    def coatpaint(P, N, col):
        q = (P - hc) @ Rh
        # darker points: lower legs, belly shade, dapples on the rump
        lo = sstep(0.42, 0.24, P[:, 1])[:, None]
        col = col * (1 - 0.55 * lo) + rgb(o["dark"]) * 0.55 * lo
        blz = (1 - sstep(0.8, 1.0, np.hypot(q[:, 0] / (0.03 + 0.028 * sstep(0.1, 0.3, q[:, 2])), np.maximum(0.03 - q[:, 2], 0) / 0.05))) * (q[:, 1] > -0.02) * (P[:, 2] > 0.5) * (P[:, 1] > 0.85)
        muz = sstep(0.27, 0.33, q[:, 2] + 0.12 * np.abs(q[:, 0])) * (P[:, 1] > 0.75) * (P[:, 2] > 0.6)
        t = np.maximum(blz, muz)[:, None]
        col = col * (1 - t) + rgb(o["white"]) * t
        pk = np.exp(-(((np.abs(q[:, 0]) - 0.045) / 0.035) ** 2 + ((q[:, 2] - 0.375) / 0.035) ** 2))[:, None] * 0.35 * (P[:, 2:3] > 0.6)
        col = col * (1 - pk) + rgb(o["nose"]) * pk
        nl = 1 - sstep(0.85, 1.1, np.abs(np.abs(q[:, 0]) - 0.052) / 0.015 + np.abs(q[:, 1] - 0.036 - 0.3 * (np.abs(q[:, 0]) - 0.052)) / 0.026 + 3 * (q[:, 2] < 0.33))
        ml = (1 - sstep(0.0015, 0.0045, np.abs(q[:, 1] + 0.044 - 0.25 * np.maximum(0.33 - q[:, 2], 0)))) * sstep(0.27, 0.3, q[:, 2]) * (P[:, 2] > 0.6)
        t = np.clip(nl * 0.9 + ml * 0.75, 0, 1)[:, None]
        return col * (1 - t) + rgb("#5a342c") * t
    b = F.piece("coat", o["coat"], 2800, 0.0095, rough=0.75, paint=coatpaint, facets=88, sym=True, soft=0.12)
    ears = {}
    b.add(ell((0, 0.665, -0.01), (0.235, 0.225, 0.40)), "body")
    b.add(ell((0, 0.685, 0.24), (0.225, 0.235, 0.215)), "body", 0.08)
    b.add(ell((0, 0.715, -0.27), (0.238, 0.215, 0.225)), "body", 0.08)
    for sx in (-1, 1):
        b.add(ell((sx * 0.1, 0.67, 0.385), (0.095, 0.115, 0.085)), "body", 0.05)                # breast
        b.add(ell((sx * 0.105, 0.75, -0.33), (0.115, 0.13, 0.13)), "body", 0.06)                # croup
    b.add(tube([(0, 0.74, 0.27), (0, 0.93, 0.4), (0, 1.1, 0.475), at(0, -0.02, -0.0)], [0.2, 0.155, 0.122, 0.112]), "neck", 0.09)
    b.add(ell(at(0, -0.005, 0.045), (0.108, 0.108, 0.125), Rh), "head", 0.04)                     # skull
    for sx in (-1, 1):
        b.add(ell(at(sx * 0.055, -0.045, 0.07), (0.05, 0.085, 0.092), Rh), "head", 0.03)         # jowl
        b.add(ell(at(sx * 0.07, 0.045, 0.1), (0.034, 0.028, 0.05), Rh), "head", 0.03)           # brow bone
    b.add(cone(at(0, 0.0, 0.09), at(0, -0.006, 0.31), 0.094, 0.079), "head", 0.05)
    b.add(ell(at(0, -0.002, 0.335), (0.094, 0.08, 0.077), Rh), "head", 0.035)                    # muzzle
    b.add(ell(at(0, -0.06, 0.325), (0.06, 0.04, 0.058), Rh), "head", 0.02)                       # chin
    for sx in (-1, 1):
        b.add(ell(at(sx * 0.052, 0.035, 0.372), (0.032, 0.03, 0.028), Rh), "head", 0.02)
        b.cut(ell(at(sx * 0.06, 0.04, 0.4), (0.0155, 0.02, 0.022), Rh @ rot(0, 0, sx * -25)), 0.01)   # nostril
        e0 = at(sx * 0.064, 0.075, -0.02)
        b.add(lock([e0, e0 + V3(sx * 0.03, 0.075, 0.0), e0 + V3(sx * 0.03, 0.17, 0.012)], 0.043, 0.032, V3(sx * -0.4, 0.1, -1), belly=0.45, ridge=2), "head", 0.015)
        b.cut(lock([e0 + V3(sx * 0.012, 0.03, 0.032), e0 + V3(sx * 0.034, 0.08, 0.034), e0 + V3(sx * 0.032, 0.145, 0.032)], 0.024, 0.02, V3(sx * -0.4, 0.1, -1), belly=0.45, ridge=2), 0.008)
        ie = ears.setdefault("p", None) or F.piece("inner_ear", o["dark"], 60, 0.005, facets=8)
        ears["p"] = ie
        ie.add(lock([e0 + V3(sx * 0.01, 0.045, 0.024), e0 + V3(sx * 0.031, 0.09, 0.03), e0 + V3(sx * 0.03, 0.148, 0.02)], 0.026, 0.012, V3(sx * 0.35, 0.1, 1), belly=0.45), "head")
    # mouth line
    b.cut(tube([at(-0.085, -0.045, 0.285), at(-0.066, -0.043, 0.37), at(0, -0.04, 0.42), at(0.066, -0.043, 0.37), at(0.085, -0.045, 0.285)], [0.004, 0.006, 0.006, 0.006, 0.004]), 0.008)
    for l in QUAD_LEGS:
        t, k, g = top[l], low[l], foot[l]; f = l[0] == "f"; hi, lo_ = f"leg_{l}", f"leg_{l}_lo"; sx = np.sign(t[0])
        if f:
            b.add(cone(t + V3(-sx * 0.012, 0.04, 0.0), k + V3(0, 0.03, 0), 0.108, 0.064), hi, 0.06)
        else:
            b.add(ell(t + V3(-sx * 0.004, 0.035, -0.005), (0.105, 0.155, 0.145)), hi, 0.06)      # thigh
            b.add(cone(t + V3(0, -0.06, 0.0), k + V3(0, 0.02, 0), 0.092, 0.06), hi, 0.05)
        b.add(ell(k, (0.055, 0.055, 0.06)), hi, 0.03)
        b.add(cone(k, g + V3(0, 0.13, 0), 0.055, 0.052), lo_, 0.03)
        b.add(ell(g + V3(0, 0.12, 0.004), (0.062, 0.05, 0.066)), lo_, 0.03)
    b.cut(ell((0, 0.36, 0.0), (0.045, 0.08, 0.5)), 0.03)

    for sx in (-1, 1):
        c = at(sx * 0.094, 0.034, 0.112); n = unit(V3(sx * 0.93, 0.18, 0.32))
        for _ in range(40):                 # push out to the surface along the view direction
            c = c + n * max(-float(b.f(c[None])[0]), 0) * 0.9
        Re = np.stack([unit(np.cross((0, 1, 0), n)), unit(np.cross(n, unit(np.cross((0, 1, 0), n)))), n], 1)
        def iris(P, N, col, c=c):
            t = sstep(c[1], c[1] - 0.032, P[:, 1])[:, None]; return col * (1 - t) + rgb("#7a4526") * t
        e = F.piece("eye", "#1a1210", 200, 0.005, rough=0.15, paint=iris, ao=False)
        e.add(ell(c, (0.03, 0.035, 0.014), Re), "head")
        g = F.piece("glint", "#ffffff", 60, 0.0025, rough=0.2, ao=False)
        g.add(ell(c + n * 0.0115 + Re @ V3(0.008, 0.013, 0), (0.0085, 0.0095, 0.005), Re), "head")
        lid = F.piece("lid", o["dark"], 100, 0.005, ao=False)
        lid.add(lock([c + Re @ V3(-0.036, 0.012, 0.003), c + Re @ V3(0.0, 0.037, 0.008), c + Re @ V3(0.037, 0.016, 0.002)], 0.009, 0.01, n, belly=0.5, ridge=2), "head")

    if o.get("saddle"):                    # blanket, saddle, girth and stirrups
        body0 = b.f
        bk = F.piece("blanket", "#c5483c", 700, 0.009, facets=40, sym=True, paint=lambda P, N, c: np.where(((np.abs(np.abs(P[:, 2] + 0.03) - 0.165) < 0.012) | (np.abs(P[:, 1] - 0.655) < 0.012))[:, None], rgb("#f2c53d"), c))
        bk.add(lambda P: body0(P) - 0.018, "body"); bk.keep(lambda P: np.maximum.reduce([np.abs(P[:, 2] + 0.03) - 0.195, 0.625 - P[:, 1]]), 0.005)
        sd = F.piece("saddle", "#7a4526", 900, 0.008, facets=44, sym=True, rough=0.55)
        sd.add(lambda P: smax(body0(P) - 0.045, np.maximum(np.abs(P[:, 2] + 0.03) - 0.125, 0.7 - P[:, 1]), 0.02), "body")
        sd.add(ell((0, 0.945, 0.075), (0.05, 0.055, 0.03)), "body", 0.03).add(ell((0, 0.94, -0.15), (0.12, 0.05, 0.035)), "body", 0.03)
        gi = F.piece("girth", "#54341f", 500, 0.008, facets=30, sym=True)
        gi.add(lambda P: smax(body0(P) - 0.022, np.abs(P[:, 2] - 0.02) - 0.022, 0.004), "body"); gi.keep(lambda P: P[:, 1] - 0.72, 0.004)
        st = F.piece("stirrups", "#eab84a", 260, 0.005, rough=0.3, metal=0.55, facets=20, sym=True)
        for sx in (-1, 1):
            gi.add(tube([(sx * 0.255, 0.72, 0.0), (sx * 0.29, 0.62, 0.0), (sx * 0.3, 0.52, 0.0)], [0.012] * 3), "body")
            st.add(ring((sx * 0.3, 0.475, 0.0), 0.042, 0.0095, (1, 0, 0)), "body")
    # hooves and feathering
    hv = F.piece("hooves", o["hoof"], 420, 0.008, rough=0.5, facets=44)
    ft = F.piece("feather", o["white"], 1500, 0.0075, facets=60, paint=lambda P, N, c: c * (0.9 + 0.1 * sstep(0.03, 0.2, P[:, 1]))[:, None])
    for l in QUAD_LEGS:
        g = foot[l]; lo_ = f"leg_{l}_lo"
        hv.add(lambda P, a=g + V3(0, 0.0, 0.016), b2=g + V3(0, 0.12, -0.006): smax(cone(a, b2, 0.088, 0.055)(P), np.abs(P[:, 1] - 0.042) - 0.042, 0.012), lo_)
        ft.add(cone(g + V3(0, 0.205, 0), g + V3(0, 0.115, 0.0), 0.057, 0.069), lo_)
        for i in range(9):
            a = i / 9 * 2 * math.pi + 0.2; n = V3(math.sin(a), 0, math.cos(a)); L = 0.02 * (i % 2) + (0.02 if n[2] < 0 else 0)
            p0 = g + V3(0, 0.175, 0) + n * 0.045
            ft.add(lock([p0, p0 + n * 0.035 + V3(0, -0.055, 0), p0 + n * 0.052 + V3(0, -0.125 - L * 0.7, 0)], 0.037, 0.022, n, belly=0.45), lo_, 0.006)

    # mane falling to his left, forelock, tail: few, heavy locks
    def manepaint(P, N, col):
        t = (0.5 + 0.5 * N[:, 1])[:, None]
        return col * (0.86 + 0.14 * t) * (1 - 0.1 * (1 - t) * np.array((0, 0.4, 1)))
    mn = F.piece("mane", o["mane"], 2100, 0.009, rough=0.7, paint=manepaint, facets=60)
    crest = spline_pts = [(0, 0.95, 0.19), (0, 1.12, 0.295), (0, 1.27, 0.40), (0, 1.335, 0.51)]
    mn.add(tube(crest, [0.03, 0.05, 0.052, 0.04]), ["neck"])
    from .clay import spline
    cr = spline(crest, 7)
    rs = np.random.default_rng(5)
    for i, c in enumerate(cr):
        L = 0.30 + 0.035 * (i % 2) - 0.035 * abs(i - 3) * 0.6
        lean = V3(0, 0, -0.05 + 0.02 * rs.uniform(-1, 1))
        mn.add(lock([c + V3(-0.015, 0.02, 0), c + V3(0.085, 0.012, 0.005), c + V3(0.158 + 0.012 * (i < 3), -0.11, 0.0) + lean * 0.5, c + V3(0.155 + 0.02 * (i < 3), -L, 0.02) + lean], 0.063, 0.04, [(0, 1, 0), (0.6, 0.8, 0), (1, 0.2, 0), (1, 0, 0.1)], belly=0.55), "neck" if i < 6 else "head", 0.006)
        if i % 2 == 0:
            mn.add(lock([c + V3(0.01, 0.02, 0), c + V3(-0.075, 0.0, 0), c + V3(-0.125, -0.13, -0.01)], 0.055, 0.032, [(0, 1, 0), (-0.7, 0.7, 0), (-1, 0.1, 0)], belly=0.45), "neck" if i < 6 else "head", 0.006)
    for x0, x1, L in ((-0.02, -0.062, 0.15), (0.025, 0.058, 0.165), (0.0, 0.004, 0.2)):
        mn.add(lock([at(x0, 0.13, -0.06), at((x0 + x1) / 2, 0.165, 0.0), at(x1, 0.135, 0.08), at(x1 * 1.15, 0.098, L)], 0.042, 0.032, [up, up, up, up], belly=0.45), "head", 0.006)
    tb = V3(0, 0.85, -0.455)
    mn.add(ell(tb + V3(0, -0.005, 0.0), (0.05, 0.045, 0.06)), "tail", 0.01)
    for x, z, L, w in ((0, -0.03, 0.62, 0.1), (0.06, 0.01, 0.5, 0.08), (-0.06, 0.01, 0.54, 0.08), (0.04, -0.075, 0.4, 0.075), (-0.035, -0.08, 0.46, 0.075)):
        mn.add(lock([tb + V3(0, 0, 0.02), tb + V3(x * 0.7, 0.0, -0.09 + z * 0.4), tb + V3(x * 1.4, -L * 0.5, -0.145 + z), tb + V3(x * 1.1, -L, -0.09 + z * 1.2)], w, w * 0.62, [(0, 1, 0), (x * 5, 0.8, -0.8), (x * 9, 0, -1), (x * 9, 0, -1)], belly=0.6), "tail", 0.006)

    # halter: straps that hug the head because they are cut from its own field
    ht = F.piece("halter", o["leather"], 700, 0.007, rough=0.55, facets=110)
    hd = lambda P: (P - hc) @ Rh
    bald = Piece("bald", o["coat"]); bald.ops = [x for x in b.ops if not hasattr(x[1], "uv")]     # straps ignore the ears
    body = bald.f
    strap = lambda P: np.abs(body(P) - 0.006) - 0.0115
    def halter(P):
        q = hd(P); t = np.clip((q[:, 2] + 0.03) / 0.25, 0, 1)
        nose = np.abs(q[:, 2] - 0.222) - 0.0155
        cheek = smax(np.abs(q[:, 1] - (-0.005 + 0.012 * t)) - 0.0135, np.abs(q[:, 2] - 0.095) - 0.13, 0.004)
        poll = smax(np.abs(q[:, 2] + 0.032 + 0.1 * np.minimum(q[:, 1], 0)) - 0.0145, -(q[:, 1] + 0.16), 0.004)
        out = np.maximum.reduce([np.minimum.reduce([nose, cheek, poll]), 0.46 - P[:, 2], -0.15 - q[:, 1]])     # only on the head, not on the throat below
        m = out < 0.05
        if m.any():
            out[m] = smax(strap(P[m]), out[m], 0.006)
        return out
    ht.add(halter, "head")
    br = F.piece("rings", "#eab84a", 260, 0.005, rough=0.3, metal=0.55)
    for sx in (-1, 1):
        c = at(sx * 0.1, 0.006, 0.222)
        c = c - unit(V3(sx, 0, 0)) * float(body(c[None])[0]) + V3(sx * 0.023, 0, 0)
        br.add(ring(c, 0.021, 0.0062, (1, 0, 0)), "head")
    return F.assemble()
