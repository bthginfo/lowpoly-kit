"""Construction kit for animals and small monsters in the carved style (see clay.py, chisel.py).

quadruped(o) reads the proportions of recipes/characters.py (L length, leg, bh/bw body height/width,
neck, hr head radius, ml muzzle length, ...) in metres, models the animal at a common working size
with toy proportions (big head and feet, short legs) and scales it back."""
from __future__ import annotations
import math
import numpy as np

from . import geo, heroes
from .clay import Curve, Figure, V3, ell, cone, tube, box, ring, lock, poly, rot, rgb, spline, sstep, smax, smin, unit
from .palette import C
from .people import hexa, mix, cyl, brick, drum, plate, gem

LEGS = ("fl", "fr", "bl", "br")
TAU = 2 * math.pi


def push(f, c, n, d=0.0):
    """Surface point of field f along direction n through c."""
    c = V3(c); n = unit(V3(n))
    for _ in range(60):
        c = c - n * float(f(c[None])[0]) * 0.8
    return c + n * d


def eyes(F, f, spots, r, iris="#7a4526", lid=None, bone="head", flat=1.17, squint=0.0, glow=None):
    """spots: [(point, outward direction)]."""
    for c0, n in spots:
        n = unit(V3(n)); c = push(f, c0, n)
        Re = np.stack([unit(np.cross((0, 1, 0), n)), unit(np.cross(n, unit(np.cross((0, 1, 0), n)))), n], 1)

        def paint(P, N, col, c=c):
            t = sstep(c[1], c[1] - r * 1.1, P[:, 1])[:, None]
            return col * (1 - t) + rgb(iris) * t
        e = F.piece("eye", "#1a1210" if not glow else glow, 150, 0.0045, rough=0.15, paint=None if glow else paint, ao=False, uv=1.7)
        e.add(ell(c, (r, r * flat, r * 0.5), Re), bone)
        g = F.piece("glint", "#ffffff", 40, 0.0025, rough=0.2, ao=False)
        s = 1 if (Re @ V3(1, 0, 0))[2] < 0.3 else -1
        g.add(ell(c + n * r * 0.4 + Re @ V3(s * r * 0.28, r * 0.42, 0), (r * 0.3, r * 0.33, r * 0.17), Re), bone)
        if lid:
            l = F.piece("lid", lid, 80, 0.004, ao=False, facets=7)
            sx = np.sign(n[0]) or 1
            l.add(lock([c + Re @ V3(-r * 1.25, r * (0.5 + squint * sx), r * 0.1), c + Re @ V3(0.0, r * 1.3, r * 0.26), c + Re @ V3(r * 1.25, r * (0.5 - squint * sx), r * 0.1)], r * 0.32, r * 0.34, n, belly=0.5, ridge=2), bone)


def fur(F, name, col, f, axis, rows, rng, bones, w=0.075, h=0.04, L=0.16, down=1.0, back=0.35, tones=0.1, mask=None, lift=0.03):
    """Overlapping heavy tufts on a body field. axis(t) -> centre line; rows: [(t, first angle, last angle, count)],
    angle 0 = straight up, +-180 = belly."""
    p = F.piece(name, col, 100, 0.01, rough=0.85, facets=3, soft=0.05)
    k = 0
    for t, a0, a1, n in rows:
        c = V3(axis(t))
        for i in range(n):
            a = math.radians(a0 + (a1 - a0) * (i + 0.5 * (k % 2)) / max(n - 1, 1)); d = V3(math.sin(a), math.cos(a), 0)
            q = c + d * 0.02
            for _ in range(50):
                q = q - d * float(f(q[None])[0]) * 0.8
            if mask is not None and not mask(q):
                continue
            g = unit(V3(0, -down, -back) + d * 0.0); g = unit(g - d * (g @ d) * 0.92)
            s = 1 + rng.uniform(-0.14, 0.14); l = L * s
            pts = [q - g * l * 0.35 - d * h * 0.3, q + g * l * 0.3 + d * (lift * 0.7), q + g * l * 0.95 + d * lift * 0.35]
            p.add(lock(pts, w * s, h, d, belly=0.45), bones(q), col=mix(col, "#ffffff" if k * 7 % 3 else "#000000", tones * ((i * 5 + k * 3) % 4) / 4))
        k += 1
    return p


# ===================================================================== quadrupeds
def quadruped(o, rng=None):
    rng = np.random.default_rng(int(o["L"] * 1000) + int(o["leg"] * 777))
    if o.get("hero") == "yak":
        return yak(o, rng)
    k = 0.92 / (o["L"] + 0.25 * o["hr"])                     # metres -> working units
    L = o["L"] * k; big = o["L"] > 1.8; tiny = o["L"] < 0.5
    bh = max(o["bh"] * k, 0.27 if not tiny else 0.36); bw = max(o["bw"] * k, 0.23) * 1.08
    leg = float(np.clip(o["leg"] * k * 0.78, 0.13, 0.46)); lr = float(np.clip(o.get("leg_r", 0.03) * k * 1.18, 0.05, 0.1))
    hr = float(np.clip(o["hr"] * k * 1.42, 0.135, 0.2)); ml = float(np.clip(o["ml"] * k * 0.95, 0.045, 0.2)); neck = o["neck"] * k * 0.8
    mr = float(np.clip(o.get("muzzle_r", 0.55 * o["hr"]) * k * 1.3, 0.05, 0.135)) * (0.7 + 0.3 * o.get("snout", 0.8))
    col, col2 = hexa(o["color"]), hexa(o.get("color2", o["color"])); dark = mix(col, "#2b1a12", 0.45); pt = math.radians(o.get("pitch", 10) * 0.8)
    cy = leg + bh / 2; na = math.radians(o.get("neck_a", 40))
    nk = V3(0, cy + bh * 0.22, L * 0.36); hd = nk + V3(0, math.sin(na), math.cos(na)) * (neck + 0.05)
    d, up, X = V3(0, -math.sin(pt), math.cos(pt)), V3(0, math.cos(pt), math.sin(pt)), V3(1, 0, 0)
    hc = hd + V3(0, hr * 0.35, hr * 0.45); Rh = np.stack([X, up, d], 1)
    at = lambda x, y, z: hc + X * x + up * y + d * z
    lx, lz = bw * 0.29, L * 0.33
    top, low, foot = {}, {}, {}
    spec = [("body", None, (0, cy, 0)), ("neck", "body", tuple(nk)), ("head", "neck", tuple(hd)), ("tail", "body", (0, cy + bh * 0.28, -L * 0.45))]
    for l in LEGS:
        sx = 1 if l[1] == "l" else -1; f = l[0] == "f"; z = lz if f else -lz
        top[l] = V3(sx * lx, leg + bh * 0.16, z); low[l] = V3(sx * lx * 1.03, leg * 0.52, z + (0.01 if f else -lr * 0.7)); foot[l] = V3(sx * lx * 1.05, 0, z + (0.008 if f else -lr * 0.15))
        spec.append((f"leg_{l}", "body", tuple(top[l])))
    for l in LEGS:
        spec.append((f"leg_{l}_lo", f"leg_{l}", tuple(low[l])))
    F = Figure(spec, (-0.75, -0.03, -1.15), (0.75, 1.9, 1.25)); F.scale = (1 / k) * (1.22 if tiny else 1.0)
    F.gear = G = F.piece("gear", "#ffffff", 100, 0.006, rough=0.75, facets=3, uv=0.85, soft=0.0); F.pieces.pop()
    wool = o.get("wool"); shag = o.get("shag") and not wool
    head_col = hexa(o["head_color"]) if "head_color" in o else None
    tb = V3(0, cy + bh * 0.28, -L * 0.45)

    ph = rng.uniform(0, 6.28, 6)

    def paint(P, N, c):
        q = (P - hc) @ Rh; on_head = (np.linalg.norm(P - hc, axis=1) < hr * 1.25) | (q[:, 2] > 0)
        if o.get("belly", True) and col2 != col:                            # pale underside and chest
            onleg = np.max([sstep(lr * 2.3, lr * 1.5, np.hypot(P[:, 0] - g[0], (P[:, 2] - top[l][2]) * 0.8)) for l, g in foot.items()], axis=0) * sstep(cy, leg * 1.05, P[:, 1])
            t = (sstep(cy - bh * 0.12, cy - bh * 0.3, P[:, 1]) * (1 - onleg) * (P[:, 1] > leg * 0.8) * ~on_head)[:, None]
            t = np.maximum(t, (sstep(L * 0.42, L * 0.5, P[:, 2]) * (P[:, 1] < nk[1] + 0.02) * (P[:, 1] > leg) * ~on_head)[:, None])
            c = c * (1 - t) + rgb(col2) * t
        if o.get("spots"):
            s = np.sin(P[:, 0] * 7.5 + ph[0]) * np.sin(P[:, 1] * 8.5 + ph[1]) + np.sin(P[:, 2] * 7 + ph[2]) * np.cos(P[:, 1] * 6 + ph[3])
            t = (sstep(0.32, 0.4, s) * (P[:, 1] > leg * 0.75))[:, None]; c = c * (1 - t) + rgb(hexa(o["spots"])) * t
        if "sock" in o:
            t = sstep(leg * 0.6, leg * 0.54, P[:, 1])[:, None]; c = c * (1 - t) + rgb(hexa(o["sock"])) * t
        elif not o.get("hoof"):
            t = 0.5 * sstep(leg * 0.7, leg * 0.2, P[:, 1])[:, None]; c = c * (1 - t) + rgb(mix(col, col2, 0.8)) * t
        if head_col:
            t = ((q[:, 2] > -hr * 0.9) & (np.linalg.norm(P - hc, axis=1) < hr * 2 + ml))[:, None]; c = np.where(t, rgb(head_col), c)
        if "mask" in o:                                                    # muzzle, cheeks and brow marks
            ms = sstep(hr * 0.42, hr * 0.62, q[:, 2] - 0.55 * np.maximum(q[:, 1] - 0.01, 0) + 0.25 * np.abs(q[:, 0])) * (q[:, 1] < hr * 0.32) * on_head
            c = c * (1 - ms[:, None]) + rgb(hexa(o["mask"])) * ms[:, None]
        ck = np.exp(-(((np.abs(q[:, 0]) - hr * 0.62) / (hr * 0.25)) ** 2 + ((q[:, 1] + hr * 0.12) / (hr * 0.2)) ** 2)) * (q[:, 2] > hr * 0.35) * on_head * 0.3
        c = c * (1 - ck[:, None]) + (c * (1.0, 0.7, 0.62) * 0.4 + rgb("#e0705a") * 0.6) * ck[:, None]
        # mouth line under the nose
        zt = hr * (0.75 if o["ml"] / o["hr"] > 0.55 else 0.59) + ml; my = -mr * 0.42
        ln = (1 - sstep(0.002, 0.0055, np.abs(q[:, 1] - my - 0.9 * np.maximum(np.abs(q[:, 0]) - mr * 0.3, 0) ** 1.3))) * (q[:, 2] > zt - mr * 1.05) * (np.abs(q[:, 0]) < mr * 0.95) * on_head
        if not o.get("trunk"):
            ln = np.maximum(ln, (1 - sstep(0.002, 0.005, np.abs(q[:, 0]))) * (q[:, 1] < mr * 0.05) * (q[:, 1] > my) * (q[:, 2] > zt - mr * 0.3) * on_head)
            c = c * (1 - 0.72 * ln[:, None]) + rgb("#4a2a22") * 0.72 * ln[:, None]
        if not o.get("hoof"):                                              # toes
            for l in LEGS:
                p = P - foot[l]; tz = (p[:, 2] > lr * 0.72) & (P[:, 1] < lr * 0.62) & (np.abs(p[:, 0]) < lr * 1.1)
                g = np.minimum(np.abs(p[:, 0] - lr * 0.3), np.abs(p[:, 0] + lr * 0.3))
                s = ((1 - sstep(0.002, 0.005, g)) * tz * 0.6)[:, None]; c = c * (1 - s) + rgb(dark) * s
        return c
    b = F.piece("coat", col, 2800, 0.0095, rough=0.8, paint=paint, facets=84 if not shag else 64, sym=True, soft=0.12)
    # ---- trunk of the body: chest, barrel, rump
    b.add(ell((0, cy, 0), (bw * 0.5, bh * 0.49, L * 0.42)), "body")
    b.add(ell((0, cy + bh * 0.03, L * 0.27), (bw * 0.485, bh * 0.52, L * 0.2)), "body", 0.07)
    b.add(ell((0, cy + bh * 0.04, -L * 0.29), (bw * 0.5, bh * 0.49, L * 0.2)), "body", 0.07)
    if o.get("hump"):
        b.add(ell((0, cy + bh * 0.5, -0.02), (bw * 0.3, bh * 0.42, L * 0.17)), "body", 0.08)
    if o.get("horns") == "tusk" and not o.get("trunk"):
        b.add(ell((0, cy + bh * 0.3, L * 0.16), (bw * 0.33, bh * 0.36, L * 0.22)), "body", 0.08)     # boar hump
    nr = max(hr * 0.72, bh * 0.27)
    b.add(tube([(0, cy + bh * 0.05, L * 0.27), nk, (nk + hd) / 2, hd + V3(0, 0.01, 0)], [bh * 0.4, max(nr * 1.15, bh * 0.33), nr, hr * 0.72]), "neck", 0.08)
    # ---- head
    b.add(ell(hc, (hr, hr * 0.96, hr * 0.98), Rh), "head", 0.05)
    for sx in (-1, 1):
        b.add(ell(at(sx * hr * 0.48, -hr * 0.3, hr * 0.3), (hr * 0.5, hr * 0.46, hr * 0.55), Rh), "head", 0.04)
        b.add(ell(at(sx * hr * 0.45, hr * 0.42, hr * 0.55), (hr * 0.3, hr * 0.2, hr * 0.3), Rh), "head", 0.04)
    if not o.get("trunk"):
        tip = at(0, -hr * 0.14, hr * (0.72 if o["ml"] / o["hr"] > 0.55 else 0.56) + ml)
        b.add(cone(at(0, -hr * 0.12, hr * 0.45), tip, mr * 1.2, mr), "head", 0.05)
        b.add(ell(tip - up * mr * 0.4 - d * mr * 0.2, (mr * 0.75, mr * 0.45, mr * 0.75), Rh), "head", 0.02)
    # ---- legs
    for l in LEGS:
        t, kn, g = top[l], low[l], foot[l]; f = l[0] == "f"; hi, lo_ = f"leg_{l}", f"leg_{l}_lo"; sx = np.sign(t[0]); hq = min(o.get("haunch", 1.25), 1.8)
        if f:
            b.add(cone(t + V3(-sx * 0.008, 0.02, 0), kn, lr * 1.5, lr * 0.98), hi, 0.05)
        else:
            b.add(ell(t + V3(0, 0.0, 0.0), (lr * 1.45, max(leg * 0.36, lr * 1.6) * (0.85 + 0.15 * hq), lr * 1.45 * (0.7 + 0.3 * hq))), hi, 0.05)
            b.add(cone(t + V3(0, -0.02, 0), kn, lr * 1.3, lr * 0.95), hi, 0.04)
        b.add(cone(kn, g + V3(0, lr * 0.7, 0), lr * 0.96, lr * 0.92), lo_, 0.03)
        if not o.get("hoof"):
            b.add(ell(g + V3(0, lr * 0.5, lr * 0.5), (lr * 1.15, lr * 0.62, lr * 1.3)), lo_, 0.03)
    if o.get("hoof"):
        hv = F.piece("hooves", hexa(o["hoof"]) if not o.get("trunk") else mix(col, "#e9dfd0", 0.45), 420, 0.008, rough=0.5, facets=22, sym=True)
        for l in LEGS:
            g = foot[l]; h = min(leg * 0.42, lr * 1.25)
            hv.add(lambda P, a=g, b2=g + V3(0, h * 1.6, -0.004): smax(cone(a, b2, lr * 1.42, lr * 0.85)(P), np.abs(P[:, 1] - h * 0.48) - h * 0.52, 0.008), f"leg_{l}_lo")
            if not o.get("trunk") and "horse" not in str(o.get("name", "")) and o["L"] > 0 and not o.get("hump"):
                hv.cut(box(g + V3(0, h * 0.4, lr * 1.35), (0.006, h * 0.9, lr * 0.9), 0.002), 0.004)         # cloven
    else:
        b.cut(lambda P: P[:, 1] - 0.006, 0.004)
    bald = lambda P, ops=list(b.ops): _field(ops, P)
    # ---- nose
    nc = hexa(o.get("nose", C.TRIM_DARK)) if o.get("nose") != C.TRIM_DARK else "#3a2a26"
    if o.get("trunk"):
        _trunk(F, b, o, at, hr, col)
    elif o.get("horns") == "tusk" or o.get("nose") == C.SKIN_MID and o["ml"] < 0.14 and o["bw"] >= 0.4:         # a pig's disc
        nd = F.piece("snout", nc, 200, 0.005, facets=15, sym=True, paint=lambda P, N, c: np.where(((np.abs(np.abs((P - hc) @ X) - mr * 0.36) / (mr * 0.17)) ** 2 + (((P - hc) @ up + hr * 0.1) / (mr * 0.3)) ** 2 < 1)[:, None], c * 0.42, c))
        nd.add(cone(tip + d * mr * 0.35, tip + d * mr * 0.92, mr * 0.88, mr * 0.84), "head"); nd.cut(lambda P: (P - tip) @ d - mr * 1.12, 0.006)
    elif o.get("horns") == "cow":                                        # broad wet nose of cattle
        nd = F.piece("snout", nc, 300, 0.006, facets=22, sym=True, soft=0.1, paint=lambda P, N, c: np.where(((np.abs(np.abs((P - hc) @ X) - mr * 0.5) / (mr * 0.2)) ** 2 + (((P - hc) @ up + hr * 0.02) / (mr * 0.24)) ** 2 < 1)[:, None], c * 0.4, c))
        nd.add(ell(tip + d * mr * 0.18 + up * mr * 0.06, (mr * 1.1, mr * 0.86, mr * 0.95), Rh), "head")
    else:
        w = mr * (0.46 if not o.get("hoof") else 0.42) * (0.75 if tiny else 1)
        nd = F.piece("nose", nc, 120, 0.0045, facets=10, sym=True, rough=0.35, uv=1.3)
        p = push(bald, tip + up * mr * 0.35, d + up * 0.35)
        nd.add(ell(p, (w, w * 0.72, w * 0.62), Rh), "head").add(ell(p - up * w * 0.4, (w * 0.5, w * 0.5, w * 0.45), Rh), "head", 0.01)
    # ---- eyes
    ez = 0.62 if o["ml"] / o["hr"] > 0.9 else 0.7
    sidey = 0.95 if o.get("hoof") or o.get("ears") == "long" else 0.55
    er = hr * (0.2 if not big else 0.13) * (1.12 if tiny else 1)
    fierce = "enemy" in o.get("tags", ()) or o.get("horns") == "tusk" and not big
    eyes(F, bald, [(at(sx * hr * 0.5, hr * 0.2, hr * ez), X * sx * sidey + d * 0.8 + up * 0.12) for sx in (-1, 1)], er, lid=mix(head_col or col, "#2b1a12", 0.4), squint=-0.55 if fierce else 0.1)
    _ears(F, b, o, at, X, up, d, hr, col, col2, head_col)
    _horns(F, o, at, X, up, d, hr, mr, ml, bald)
    # ---- tail
    _tail(F, b, o, tb, L, col, k, rng)
    if o.get("udder"):
        u = F.piece("udder", "#eeb3a0", 200, 0.007, facets=16, sym=True); u.add(ell((0, leg + 0.012, -L * 0.17), (bw * 0.24, 0.05, L * 0.1)), "body")
        for sx in (-1, 1):
            for dz in (-0.035, 0.035):
                u.add(ell((sx * bw * 0.11, leg - 0.036, -L * 0.17 + dz), (0.014, 0.024, 0.014)), "body", 0.008)
        G.add(ring(nk + V3(0, -0.02, 0.02), nr * 1.2, 0.016, unit(V3(0, math.sin(na), math.cos(na))), rh=0.022), "neck", col=hexa(C.RED)) if False else None
        c = push(bald, nk + V3(0, -0.12, 0.1), (0, -0.55, 1), 0.02)
        G.add(drum(c - V3(0, 0.075, 0), 0.046, 0.026, 0.06, 7), "neck", col="#e8b445", rough=0.32, metal=0.6); G.add(gem(c - V3(0, 0.082, 0), (0.016, 0.016, 0.016)), "neck", col="#7a5320")
        cl = F.piece("collar", hexa(C.RED), 300, 0.007, facets=24, sym=True); ax = unit(V3(0, math.sin(na) + 0.5, math.cos(na)))
        cl.add(lambda P: smax(bald(P) - 0.014, np.abs((P - c) @ ax) - 0.02, 0.004), "neck"); cl.keep(lambda P: hc[2] * 0 + (P - hd) @ ax - 0.01, 0.004)
    if o.get("beard"):
        be = F.piece("beard", mix(col2, "#ffffff", 0.2), 100, 0.006, facets=4)
        for x in (-0.018, 0.018, 0):
            be.add(lock([at(x, -hr * 0.45, hr * 0.62 + ml * 0.6), at(x * 1.4, -hr * 1.0, hr * 0.7 + ml * 0.6), at(x, -hr * 1.45 - abs(x) * -3, hr * 0.55 + ml * 0.6)], 0.028, 0.024, d, belly=0.35), "head")
    # ---- coats
    axis = lambda t: (0, cy + bh * 0.05, t * L)
    if wool:                                                                # a cloud of chunky curls
        wc = hexa(wool); wl = F.piece("wool", wc, 100, 0.011, rough=0.95, facets=3, soft=0.0)

        def curl(c, r, bone, i):
            m = geo.icosphere(1.0, 0); R_ = rot(i * 47.0, i * 83.0, i * 29.0); m.v = m.v @ R_.T * V3(r, r * 0.92, r) * 1.12 + V3(c)
            wl.add(poly(m), bone, col=mix(wc, "#c9b89c", 0.13 * ((i * 3) % 4) / 3))
        n = 0
        for a in range(58):                                                 # evenly spread over the barrel
            y = 1 - 2 * (a + 0.5) / 58; r_ = math.sqrt(1 - y * y); t = a * math.pi * (3 - math.sqrt(5))
            q = V3(r_ * math.cos(t), y, r_ * math.sin(t))
            if q[1] < -0.8:
                continue
            q = np.sign(q) * np.abs(q) ** 0.85
            curl(V3(0, cy + 0.015, -0.015) + q * V3(bw * 0.5, bh * 0.49, L * 0.45), 0.098 + 0.014 * (a % 3), "body", n); n += 1
        for a in range(8):
            t = TAU * a / 7; rr = 0.0 if a == 7 else hr * 0.55
            curl(at(math.cos(t) * rr, hr * (0.92 if a < 7 else 1.12), math.sin(t) * rr * 0.9 - hr * 0.1), hr * 0.42, "head", n); n += 1
        for a in range(7):
            t = math.pi * (a / 6) * 1.5 - 0.75 * math.pi; q = (nk + hd) / 2 - V3(0, 0.03, 0.05)
            curl(q + X * math.sin(t) * bw * 0.36 + V3(0, 1, -0.3) * math.cos(t) * bh * 0.34, 0.088, "neck", n); n += 1
    if shag:
        bn = lambda q: "body" if q[2] < nk[2] else "neck"
        rows = [(0.42, -150, 150, 9), (0.28, -152, 152, 10), (0.12, -150, 150, 10), (-0.04, -150, 150, 10), (-0.2, -150, 150, 10), (-0.35, -140, 140, 9), (-0.47, -110, 110, 6)]
        fur(F, "fur", col, bald, axis, rows, rng, bn, w=bw * 0.2, h=0.03, L=bh * 0.42, back=0.9, lift=0.024, tones=0.12)
        ch = F.piece("ruff", col, 100, 0.01, facets=3, soft=0.05)
        for i in range(9):
            a = math.radians(-120 + 30 * i); n = X * math.sin(a) + up * math.cos(a); p = at(0, 0, -hr * 0.1) + n * hr * 0.86
            ch.add(lock([p, p + n * 0.035 - d * 0.07, p + n * 0.02 - d * 0.17 - V3(0, 0.03, 0)], hr * 0.36, 0.034, n, belly=0.45), "head", col=mix(col, "#ffffff", 0.035 * (i % 3)))
    if "mane" in o and o.get("horns") == "tusk":                             # a bristly comb
        mn = F.piece("mane", hexa(o["mane"]), 100, 0.008, facets=3)
        for i in range(10):
            t = i / 9; z = L * (0.44 - 0.72 * t); p = push(bald, (0, cy + bh * 0.4, z), (0, 1, 0), -0.015)
            mn.add(lock([p, p + V3(0, 0.055, -0.03), p + V3(0, 0.085 - 0.03 * t, -0.1)], 0.034, 0.03, (0, 1, 0.3), belly=0.3), "body" if z < L * 0.33 else "neck", col=mix(hexa(o["mane"]), "#8a6a4a", 0.12 * (i % 3)))
    if G.ops:
        F.pieces.append(G)
    F.field = bald
    return F.assemble()


def _field(ops, P):
    d = None
    for op, g, k in ops:
        e = g(P)
        d = e if d is None else smin(d, e, k) if op == "add" else smax(d, -e, k) if op == "cut" else smax(d, e, k)
    return d


def _ears(F, b, o, at, X, up, d, hr, col, col2, head_col):
    kind = o.get("ears", "point"); s = o.get("ear_size", 1.0); c = hexa(o["ear_color"]) if "ear_color" in o else head_col or col
    e = F.piece("ears", c, 300, 0.006, facets=6, soft=0.05); inn = F.piece("inner_ears", mix(c, "#f0a99a", 0.55), 60, 0.005, facets=4, ao=False)
    fr = lambda x, y, z: at(x * hr, y * hr, z * hr)
    for sx in (-1, 1):
        if kind == "point":
            p = [fr(sx * 0.46, 0.72, -0.05), fr(sx * (0.62 + 0.08 * s), 0.82 + 0.45 * s, -0.08), fr(sx * (0.62 + 0.1 * s), 0.82 + 0.95 * s, -0.16)]
            e.add(lock(p, hr * 0.42 * s ** 0.5, hr * 0.2, d + X * sx * 0.45, belly=0.22), "head")
            q = [v + (d + X * sx * 0.45) * hr * 0.15 for v in p]; q[2] = q[1] * 0.45 + q[2] * 0.55
            inn.add(lock(q, hr * 0.24 * s ** 0.5, hr * 0.12, d + X * sx * 0.45, belly=0.3), "head")
        elif kind == "floppy":
            p = [fr(sx * 0.55, 0.78, -0.02), fr(sx * 1.02, 0.75, 0.0), fr(sx * 1.22, 0.1, 0.12), fr(sx * 1.16, -0.42 * s, 0.2)]
            e.add(lock(p, hr * 0.4 * s ** 0.5, hr * 0.17, [up, X * sx * 0.6 + up, X * sx, X * sx], belly=0.62), "head")
        elif kind == "side":
            p = [fr(sx * 0.72, 0.42, -0.12), fr(sx * 1.25, 0.5, -0.12), fr(sx * (1.25 + 0.5 * s), 0.2, -0.05)]
            e.add(lock(p, hr * 0.31, hr * 0.17, up * 0.6 - d * 0.6, belly=0.5), "head")
            inn.add(lock([p[0] + d * hr * 0.12 - up * hr * 0.06, p[1] + d * hr * 0.13 - up * hr * 0.05, p[1] * 0.5 + p[2] * 0.5 + d * hr * 0.1], hr * 0.19, hr * 0.1, d - up * 0.3, belly=0.5), "head")
        elif kind == "round":
            q = fr(sx * 0.66, 0.78, -0.08); n = unit(d + X * sx * 0.3); u = unit(np.cross(up, n)); v = np.cross(n, u); m = lambda r, a: q + u * math.cos(a) * r + v * math.sin(a) * r
            e.add(plate([m(hr * 0.36, TAU * i / 8 + 0.2) - n * hr * 0.12 for i in range(8)], n, hr * 0.2), "head")
            inn.add(plate([m(hr * 0.21, TAU * i / 7) + n * hr * 0.07 for i in range(7)], n, hr * 0.05), "head")
        elif kind == "long":
            p = [fr(sx * 0.32, 0.8, -0.1), fr(sx * 0.5, 1.7, -0.2), fr(sx * 0.72, 2.75, -0.5)]
            e.add(lock(p, hr * 0.34, hr * 0.2, d + X * sx * 0.3, belly=0.5), "head")
            q = [v + unit(d + X * sx * 0.3) * hr * 0.15 for v in p]; q[2] = q[1] * 0.35 + q[2] * 0.65
            inn.add(lock(q, hr * 0.19, hr * 0.12, d + X * sx * 0.3, belly=0.5), "head")
        elif kind == "big":                                                  # an elephant's sail
            q = [(0.7, 0.62), (1.35, 1.0), (2.05, 0.78), (2.2, 0.1), (1.85, -0.72), (1.3, -1.05), (0.82, -0.5)]
            pts = [fr(sx * x, y, -0.35 - 0.12 * x) for x, y in q]; n = unit(d + X * sx * 0.12)
            for i in range(1, len(pts) - 1):
                e.add(plate([pts[0], pts[i], pts[i + 1]], n, hr * 0.13), "head", col=mix(c, "#ffffff", 0.03 * (i % 3)))
                t = [pts[0] * 0.75 + pts[i] * 0.25, pts[0] * 0.2 + pts[i] * 0.8, pts[0] * 0.2 + pts[i + 1] * 0.8]
                inn.add(plate([v + n * hr * 0.12 for v in t], n, hr * 0.04), "head")
    if not inn.ops:
        F.pieces.remove(inn)


def _horns(F, o, at, X, up, d, hr, mr, ml, f):
    kind = o.get("horns"); fr = lambda x, y, z: at(x * hr, y * hr, z * hr)
    if kind == "cow" or kind == "goat" or o.get("antlers"):
        c = "#eadcc0" if kind == "cow" else "#8d7458" if kind == "goat" else "#9a7348"
        h = F.piece("horns", c, 200, 0.005, facets=8, rough=0.55, soft=0.05)
        for sx in (-1, 1):
            if kind == "cow":
                p = [fr(sx * 0.42, 0.85, -0.05), fr(sx * 0.95, 1.05, 0.0), fr(sx * 1.1, 1.62, 0.12)]
                h.add(lock(p, hr * 0.2, hr * 0.19, d, belly=0.15), "head"); q = [p[0] * 0.05 + p[1] * 0.95, p[1] * 0.45 + p[2] * 0.55, p[2] * 1.02 - fr(0, 0, 0) * 0.02]
            elif kind == "goat":
                p = [fr(sx * 0.3, 0.85, 0.12), fr(sx * 0.5, 1.75, -0.25), fr(sx * 0.72, 1.85, -1.2), fr(sx * 0.95, 1.3, -1.75)]
                h.add(lock(p, hr * 0.2, hr * 0.24, up * 0.5 - d * 0.0 + X * sx * 0.2, belly=0.12), "head")
            else:
                main = [fr(sx * 0.3, 0.88, -0.05), fr(sx * 0.95, 1.8, -0.45), fr(sx * 1.35, 2.7, -0.35), fr(sx * 1.05, 3.45, 0.1)]
                h.add(lock(main, hr * 0.155, hr * 0.15, d, belly=0.15), "head"); q = spline(main, 13)
                for j, v in ((3, (0.0, 0.55, 0.85)), (6, (sx * 0.7, 0.75, -0.25)), (8, (-sx * 0.3, 0.85, 0.45))):
                    v = X * v[0] + up * v[1] + d * v[2]
                    h.add(lock([q[j], q[j] + v * hr * 0.45, q[j] + v * hr * 0.75 + up * hr * 0.3], hr * 0.105, hr * 0.1, unit(np.cross(v, X) + 0.1), belly=0.15), "head")
    if kind == "tusk":
        t = F.piece("tusks", "#f6ecd6", 100, 0.005, facets=5, rough=0.45, soft=0.05)
        for sx in (-1, 1):
            if o.get("trunk"):
                p = [fr(sx * 0.42, -0.5, 0.75), fr(sx * 0.56, -0.95, 1.3), fr(sx * 0.6, -0.72, 1.95)]; w = 0.15
            else:
                p = [at(sx * mr * 0.72, -hr * 0.42, hr * 0.62 + ml * 0.7), at(sx * mr * 1.3, -hr * 0.34, hr * 0.72 + ml * 0.75), at(sx * mr * 1.35, hr * 0.14, hr * 0.7 + ml * 0.7)]; w = 0.12
            t.add(lock(p, hr * w, hr * w, X * sx, belly=0.15), "head")


def _tail(F, b, o, tb, L, col, k, rng):
    kind = o.get("tail", "stub"); tl = max(o.get("tail_len", 0.2) * k, 0.12); tc = hexa(o["tail_color"]) if "tail_color" in o else col
    tip = hexa(o["tail_tip"]) if "tail_tip" in o else None
    if kind == "stub":
        t = F.piece("tail", tip or tc, 200, 0.006, facets=5, soft=0.05); r = 0.05 if o["ears"] != "long" else 0.075
        for a in range(3):
            n = V3((a - 1) * 0.6, 0.55 - 0.3 * abs(a - 1), -1); n = unit(n)
            t.add(lock([tb - V3(0, 0, -0.02), tb + n * r * 0.9, tb + n * r * 1.7 - V3(0, r * 0.5, 0)], r * 0.85, r * 0.75, V3(0, 1, -0.4), belly=0.45), "tail")
        return
    if kind in ("up", "bushy"):
        up_ = kind == "up" and o.get("tail_len", 1) < 0.35
        w = tl * (0.085 if kind == "up" else 0.3); w = max(w, 0.032)
        if kind == "up":
            p = [tb + V3(0, -0.02, 0.03), tb + V3(0, tl * 0.25, -tl * 0.35), tb + V3(0, tl * 0.75, -tl * 0.42), tb + V3(0, tl * 1.05, -tl * (0.12 if up_ else 0.3))]
            t = F.piece("tail", tc, 300, 0.006, facets=16, paint=(lambda P, N, c: c * (1 - 0.18 * (np.sin(P[:, 1] * 55) > 0.5))[:, None]) if not up_ and o.get("ear_size") == 1.0 else None)
            t.add(tube(p, [w * 1.15, w, w * 0.95, w * 0.62]), "tail")
        else:
            p = [tb + V3(0, -0.01, 0.03), tb + V3(0, 0.03, -tl * 0.4), tb + V3(0, -tl * 0.12, -tl * 0.85), tb + V3(0, -tl * 0.3 + 0.02, -tl * 1.25)]
            t = F.piece("tail", tc, 300, 0.007, facets=4, soft=0.05)
            t.add(lock(p, w, w * 0.9, (0, 1, 0), belly=0.55), "tail", col=tc); q = spline(p, 9)
            for j in (2, 3, 4, 5):
                for sx in (-1, 1):
                    e = V3(sx, -0.25, -0.9); c = tip if tip and j > 3 else mix(tc, "#000000", 0.07 * (j % 2))
                    t.add(lock([q[j], q[j] + e * w * 0.7, q[j + 2] + V3(sx * w * 0.55, -w * 0.2, -w * 0.35)], w * 0.55, w * 0.42, (sx, 0.5, 0), belly=0.5), "tail", col=c)
            if tip:
                t.add(lock([q[5], q[7], q[8] + (q[8] - q[7]) * 0.6], w * 0.72, w * 0.68, (0, 1, 0), belly=0.35), "tail", col=tip)
        return
    if kind == "curl":
        t = F.piece("tail", tc, 200, 0.005, facets=18)
        p = [tb + V3(0.035 * math.sin(a) * (a / 9 + 0.3), 0.01 + 0.032 * math.cos(a) * (a / 9 + 0.3), -0.012 * a - 0.004) for a in np.linspace(0, 9, 8)]
        t.add(tube(p, np.linspace(0.021, 0.011, 8)), "tail"); return
    # thin / hair: a cord with a tuft
    t = F.piece("tail", col, 200, 0.005, facets=12)
    p = [tb + V3(0, 0, 0.03), tb + V3(0, -0.01, -0.05), tb + V3(0, -tl * 0.45, -0.085), tb + V3(0, -tl * 0.78, -0.07)]
    t.add(tube(p, [0.026, 0.02, 0.016, 0.014]), "tail")
    h = F.piece("tuft", hexa(o.get("tail_color", C.TRIM_DARK)), 100, 0.006, facets=3, soft=0.05); q = p[3]; m = 1.0 if kind == "hair" else 0.6
    for a in range(3):
        n = V3(math.sin(a * 2.1), 0, math.cos(a * 2.1))
        h.add(lock([q + V3(0, 0.03, 0), q + n * 0.018 * m - V3(0, tl * 0.14, 0), q + n * 0.008 - V3(0, tl * 0.36 * m, 0)], 0.036 * m, 0.03 * m, n, belly=0.45), "tail")


def _trunk(F, b, o, at, hr, col):
    p = [at(0, -hr * 0.2, hr * 0.55), at(0, -hr * 0.45, hr * 1.45), at(0, -hr * 1.6, hr * 1.75), at(0, -hr * 2.5, hr * 1.6), at(0, -hr * 2.85, hr * 2.05)]
    rs = [hr * 0.62, hr * 0.46, hr * 0.32, hr * 0.24, hr * 0.2]
    t = F.piece("trunk", col, 900, 0.008, facets=48, sym=True, soft=0.1, paint=lambda P, N, c: c * (1 - 0.2 * sstep(0.4, 0.95, np.sin(P[:, 1] * 95 + P[:, 2] * 25)) * (P[:, 1] < at(0, -hr * 0.5, 0)[1]))[:, None])
    t.add(tube(p, rs), "head")
    n = F.piece("trunk_tip", mix(col, "#f0a99a", 0.4), 60, 0.005, facets=6)
    e = unit(p[4] - p[3]); n.add(ell(p[4] + e * hr * 0.12, (hr * 0.16, hr * 0.16, hr * 0.1)), "head")


# ===================================================================== yak
def yak(o, rng):
    """The mascot: a mountain of white fur tufts, navy horns with bells, short navy hooves."""
    fur_c, navy, teal, gold = "#eceef2", "#33468f", "#3fb4c6", "#e3a32c"
    leg, bh, bw, L = 0.2, 0.52, 0.52, 0.86; cy = leg + bh / 2
    nk = V3(0, cy + 0.05, 0.34); hd = V3(0, cy + 0.03, 0.46); hc = V3(0, cy + 0.03, 0.53)
    top, low, foot = {}, {}, {}
    spec = [("body", None, (0, cy, 0)), ("neck", "body", tuple(nk)), ("head", "neck", tuple(hd)), ("tail", "body", (0, cy + 0.12, -0.42))]
    for l in LEGS:
        sx = 1 if l[1] == "l" else -1; z = 0.27 if l[0] == "f" else -0.27
        top[l], low[l], foot[l] = V3(sx * 0.15, 0.3, z), V3(sx * 0.155, 0.13, z), V3(sx * 0.16, 0, z); spec.append((f"leg_{l}", "body", tuple(top[l])))
    for l in LEGS:
        spec.append((f"leg_{l}_lo", f"leg_{l}", tuple(low[l])))
    F = Figure(spec, (-0.75, -0.03, -1.0), (0.75, 1.5, 1.2)); F.scale = 1.55
    G = F.piece("gear", "#ffffff", 100, 0.006, rough=0.75, facets=3, uv=0.9, soft=0.0); F.pieces.pop()
    b = F.piece("body", mix(fur_c, "#9aa6c4", 0.35), 1600, 0.012, facets=44, sym=True, soft=0.1, rough=0.9)
    b.add(ell((0, cy, -0.02), (bw * 0.5, bh * 0.5, L * 0.5)), "body").add(ell((0, cy + 0.12, 0.16), (bw * 0.45, bh * 0.5, 0.27)), "body", 0.08)
    b.add(ell(hc, (0.17, 0.18, 0.15)), "head", 0.05)
    for l in LEGS:
        b.add(cone(top[l], low[l] - V3(0, 0.03, 0), 0.115, 0.1), f"leg_{l}", 0.05)
    f = b.f
    hv = F.piece("hooves", navy, 420, 0.008, rough=0.5, facets=26, sym=True)
    for l in LEGS:
        g = foot[l]
        hv.add(lambda P, a=g, b2=g + V3(0, 0.2, -0.01): smax(cone(a, b2, 0.12, 0.075)(P), np.abs(P[:, 1] - 0.05) - 0.055, 0.008), f"leg_{l}_lo")
        hv.cut(box(g + V3(0, 0.05, 0.11), (0.008, 0.09, 0.07), 0.002), 0.004)
        p = F.piece("legfur", fur_c, 100, 0.01, facets=3, soft=0.05, rough=0.9)
        for i in range(8):
            a = TAU * i / 8 + 0.2; n = V3(math.sin(a), 0, math.cos(a)); q = V3(g[0], 0.21, g[2]) + n * 0.09
            p.add(lock([q + V3(0, 0.03, 0), q + n * 0.03 - V3(0, 0.05, 0), q + n * 0.035 - V3(0, 0.135 + 0.02 * (i % 2), 0)], 0.055, 0.034, n, belly=0.45), f"leg_{l}_lo", col=mix(fur_c, "#8fa0c8", 0.1 * (i % 3)))
    axis = lambda t: (0, cy + 0.02, t)
    rows = [(0.34, -165, 165, 9), (0.24, -160, 160, 11), (0.12, -160, 160, 12), (0.0, -160, 160, 12), (-0.12, -160, 160, 12), (-0.24, -155, 155, 11), (-0.36, -140, 140, 9)]
    fur(F, "coat", fur_c, f, axis, rows, rng, lambda q: "body", w=0.095, h=0.05, L=0.24, back=0.35, lift=0.045, tones=0.0)
    c_ = F.pieces[-1]                                                       # deeper rows a little bluer
    c_.tint = [(g, mix(fur_c, "#8fa0c8", 0.24 * ((i * 7) % 5) / 5), r, m) for i, (g, _, r, m) in enumerate(c_.tint)]
    tail = F.piece("tail", fur_c, 100, 0.01, facets=3, soft=0.05, rough=0.9); tb = V3(0, cy + 0.12, -0.42)
    for a in range(5):
        x = (a - 2) * 0.03; tail.add(lock([tb + V3(x, 0.02, 0.03), tb + V3(x * 1.6, -0.02, -0.07), tb + V3(x * 1.5, -0.2, -0.1), tb + V3(x, -0.36 + 0.03 * abs(a - 2), -0.07)], 0.045, 0.036, (x * 5, 0.4, -1), belly=0.5), "tail", col=mix(fur_c, "#8fa0c8", 0.12 * (a % 2)))
    # face: heavy brow tufts, cheeks, beard
    h = F.piece("face", fur_c, 100, 0.01, facets=3, soft=0.05, rough=0.9)
    tuft = lambda pts, w, hh, u, i=0: h.add(lock(pts, w, hh, u, belly=0.42), "head", col=mix(fur_c, "#8fa0c8", 0.1 * (i % 3)))
    y, z = hc[1], hc[2]
    tuft([(0, y + 0.2, z - 0.06), (0, y + 0.17, z + 0.1), (0, y + 0.075, z + 0.195)], 0.1, 0.06, (0, 0.5, 1))
    for sx in (-1, 1):
        tuft([(sx * 0.03, y + 0.22, z - 0.05), (sx * 0.09, y + 0.19, z + 0.08), (sx * 0.115, y + 0.085, z + 0.15)], 0.085, 0.05, (sx * 0.5, 0.5, 0.8), 1)
        tuft([(sx * 0.02, y + 0.23, z - 0.12), (sx * 0.05, y + 0.33, z - 0.08), (sx * 0.11, y + 0.4, z - 0.14)], 0.085, 0.06, (sx * 0.3, 0.3, 1), 2)
        for i, (x0, x1, y1, z1, w) in enumerate(((0.12, 0.17, -0.1, 0.06, 0.07), (0.1, 0.145, -0.2, 0.09, 0.065), (0.13, 0.2, -0.16, -0.02, 0.075))):
            tuft([(sx * x0, y + 0.05 - 0.05 * i, z + 0.06 - 0.03 * i), (sx * x1, y - 0.05, z + z1 * 1.2), (sx * x1 * 0.9, y + y1 - 0.06, z + z1)], w, 0.04, (sx, 0.1, 0.8), i)
    tuft([(0, y + 0.24, z - 0.12), (0, y + 0.36, z - 0.06), (0.03, y + 0.46, z - 0.12)], 0.09, 0.065, (0, 0.3, 1))
    for x, l in ((0, 0.26), (-0.055, 0.2), (0.055, 0.2)):
        tuft([(x, y - 0.1, z + 0.12), (x * 1.2, y - 0.18, z + 0.15), (x, y - 0.1 - l, z + 0.11)], 0.055, 0.045, (0, 0, 1), int(abs(x) * 100))
    # muzzle
    m = F.piece("muzzle", navy, 500, 0.007, facets=26, sym=True, rough=0.6, soft=0.08, uv=1.3,
                paint=lambda P, N, c: np.where(((np.abs(np.abs(P[:, 0]) - 0.05) / 0.021) + np.abs(P[:, 1] - (y + 0.005)) / 0.019 < 1.25)[:, None], c * 0.38, c))
    m.add(box((0, y - 0.02, z + 0.17), (0.105, 0.07, 0.07), 0.028), "head")
    for sx in (-1, 1):                                                      # narrow dark eyes under the brow
        e = push(f, (sx * 0.09, y + 0.075, z + 0.1), (sx * 0.4, 0, 1), 0.012)
        G.add(plate([e + V3(sx * 0.034, 0.022, -0.014), e + V3(-sx * 0.026, 0.002, 0.006), e + V3(-sx * 0.012, -0.016, 0.006), e + V3(sx * 0.03, -0.004, -0.012)], (sx * 0.4, 0, 1), 0.01), "head", col="#1c2550", rough=0.2)
        G.add(gem(e + V3(sx * 0.008, 0.004, 0.012), (0.005, 0.005, 0.004)), "head", col="#ffffff", rough=0.2)
        # horns, strap, ring and bell
        p = [V3(sx * 0.11, y + 0.13, z - 0.02), V3(sx * 0.3, y + 0.11, z + 0.01), V3(sx * 0.46, y + 0.2, z + 0.02), V3(sx * 0.47, y + 0.36, z + 0.02), V3(sx * 0.36, y + 0.47, z + 0.02)]
        ho = lock(p, 0.062, 0.07, (0, 0, 1), belly=0.25); bl = ho.blade; ho.blade = lambda bl=bl: bl((0.0, 0.22, 0.42, 0.6, 0.78))
        F.horn = F.piece("horn", navy, 100, 0.008, facets=3, rough=0.5, soft=0.05); F.horn.add(ho, "head")
        q = V3(sx * 0.315, y + 0.112, z + 0.012)
        G.add(drum(q - V3(sx * 0.028, 0, 0), 0.077, 0.077, 0.056, 8, 1.05, rot(0, 0, -90 * sx)), "head", col=teal)
        for a in range(8):
            r0, r1 = TAU * a / 8, TAU * (a + 1) / 8; c = q - V3(0, 0.125, 0); u = lambda t: c + V3(math.sin(t) * 0.037, math.cos(t) * 0.037, 0)
            G.add(cyl(u(r0), u(r1), 0.0125, n=5), "head", col=mix(teal, "#ffffff", 0.12))
        c = q - V3(0, 0.33, 0)
        for (y0, r0), (y1, r1) in zip(((0, 0.1), (0.028, 0.094), (0.115, 0.066)), ((0.028, 0.094), (0.115, 0.066), (0.165, 0.045))):
            G.add(drum(c + V3(0, y0, 0), r0, r1, y1 - y0, 9), "head", col=mix(gold, "#ffffff", 0.1 if y0 == 0 else 0), rough=0.35, metal=0.45)
        G.add(gem(c - V3(0, 0.008, 0), (0.034, 0.036, 0.034)), "head", col=teal)
    F.pieces.append(G)
    return F.assemble()


# ===================================================================== birds and fish
def bird(o, rng=None):
    s = o.get("size", 1.0); U = 2.35                                         # model at 2.35x, scale back
    col, col2 = hexa(o["color"]), hexa(o.get("color2", C.FLOWER_WHITE)); wc, tc = hexa(o.get("wing_color", o["color"])), hexa(o.get("tail_color", o["color"]))
    fly = bool(o.get("span")); v = lambda x, y, z: V3(x, y, z) * U
    spec = [("body", None, tuple(v(0, 0.21, 0))), ("head", "body", tuple(v(0, 0.33, 0.09))), ("leg_l", "body", tuple(v(0.047, 0.13, 0.005))), ("leg_r", "body", tuple(v(-0.047, 0.13, 0.005))),
            ("wing_l", "body", tuple(v(0.085, 0.27, 0.03))), ("wing_r", "body", tuple(v(-0.085, 0.27, 0.03))), ("tail", "body", tuple(v(0, 0.25, -0.12)))]
    F = Figure(spec, (-1.1, -0.03, -0.9), (1.1, 1.4, 0.8)); F.scale = s * 1.12 / U
    F.grow = {"head": 1.12}; F.legs = (0.02 * U, 0.12 * U, 0.55 if o.get("bill") else 0.72 if fly else 0.85)
    G = F.piece("gear", "#ffffff", 100, 0.006, facets=3, uv=0.9, soft=0.0); F.pieces.pop()
    hc = v(0, 0.375, 0.105)

    def paint(P, N, c):
        t = (sstep(0.2, 0.55, P[:, 2] / (0.12 * U)) * sstep(0.31 * U, 0.27 * U, P[:, 1]))[:, None]
        t = np.maximum(t, (sstep(0.2 * U, 0.165 * U, P[:, 1]))[:, None])
        c = c * (1 - t) + rgb(col2) * t
        ck = np.exp(-(((np.abs(P[:, 0]) - 0.043 * U) / 0.03) ** 2 + ((P[:, 1] - hc[1] + 0.03) / 0.026) ** 2)) * (P[:, 2] > hc[2]) * (0.35 if sum(rgb(col)) > 1.0 else 0)
        return c * (1 - ck[:, None]) + rgb("#e0705a") * ck[:, None]
    b = F.piece("plumage", col, 1500, 0.009, rough=0.8, paint=paint, facets=62, sym=True, soft=0.1)
    b.add(ell(v(0, 0.225, 0.0), v(0.098, 0.098, 0.135), rot(-14, 0, 0)), "body").add(ell(v(0, 0.215, 0.05), v(0.092, 0.09, 0.085)), "body", 0.05)
    b.add(tube([v(0, 0.25, 0.055), v(0, 0.31, 0.085), hc], [0.064 * U, 0.05 * U, 0.045 * U]), "head", 0.06)
    b.add(ell(hc, v(0.058, 0.057, 0.06)), "head", 0.03)
    f = b.f
    bc = hexa(o.get("beak", C.FIRE)); m = v(0, 0.37, 0.155)
    if o.get("bill"):
        G.add(plate([m + v(x, 0.002, z) for x, z in ((-0.022, 0), (0.022, 0), (0.032, 0.05), (0.02, 0.066), (-0.02, 0.066), (-0.032, 0.05))], (0, 1, 0.1), 0.013 * U), "head", col=bc)
        G.add(plate([m + v(x, -0.012, z) for x, z in ((-0.02, 0), (0.02, 0), (0.026, 0.045), (-0.026, 0.045))], (0, 1, 0.1), 0.011 * U), "head", col=mix(bc, "#000000", 0.18))
    else:
        hook = o.get("tail_color") == C.ACCENT
        G.add(lock([m + v(0, 0.006, -0.012), m + v(0, 0.006, 0.026), m + v(0, -0.028 if hook else -0.008, 0.062 if not hook else 0.045)], 0.022 * U, 0.02 * U, (0, 1, 0.2), belly=0.12), "head", col=bc)
        G.add(lock([m + v(0, -0.014, -0.012), m + v(0, -0.018, 0.012), m + v(0, -0.02, 0.032)], 0.015 * U, 0.012 * U, (0, -1, 0), belly=0.12), "head", col=mix(bc, "#000000", 0.2))
    eyes(F, f, [(hc + v(sx * 0.03, 0.012, 0.03), (sx, 0.1, 0.62)) for sx in (-1, 1)], 0.0135 * U, bone="head", iris="#8a4a22" if col != hexa(C.TRIM_DARK) else "#e0a83a")
    if o.get("comb"):
        for i, (z, h) in enumerate(((0.028, 0.036), (0.004, 0.05), (-0.022, 0.042))):
            p = hc + v(0, 0.045, z); G.add(lock([p, p + v(0, h * 0.7, -0.004), p + v(0, h, -0.016)], 0.014 * U, 0.019 * U, (0, 0, 1), belly=0.4), "head", col="#d8433c")
        for sx in (-1, 1):
            p = m + v(sx * 0.012, -0.02, -0.004); G.add(lock([p, p + v(sx * 0.003, -0.018, 0.004), p + v(0, -0.042, 0.002)], 0.012 * U, 0.01 * U, (0, 0, 1), belly=0.6), "head", col="#d8433c")
    # tail feathers
    t0 = v(0, 0.255, -0.105); n = 5
    for i in range(n):
        a = (i - (n - 1) / 2) * (0.24 if not fly else 0.16); rooster = o.get("tail_color") == C.TRIM_DARK
        up_ = 0.0 if fly else 0.13 if rooster else 0.085; ln = 0.15 if not rooster else 0.2
        d = V3(math.sin(a), 0, -math.cos(a))
        pts = [t0 - d * 0.02 * U, t0 + d * ln * 0.55 * U + V3(0, up_ * (0.75 if not rooster else 1.0) * U, 0), t0 + d * ln * U + V3(0, up_ * (1.0 if not rooster else 0.45) * U - abs(a) * 0.02, 0)]
        G.add(lock(pts, (0.026 if not fly else 0.022) * U, 0.011 * U, (0, 1, 0.3), belly=0.62), "tail", col=mix(tc, "#ffffff" if i % 2 else "#000000", 0.07))
    # wings: three layers of feathers
    span = o.get("span", 0.0)
    for sx, sd in ((1, "l"), (-1, "r")):
        w0 = v(sx * 0.082, 0.265, 0.04); W = f"wing_{sd}"
        if fly:
            for i in range(5):
                r = i / 4; e = v(sx * span * (0.42 + 0.62 * r), 0.006, -0.105 + 0.06 * r)
                a = w0 + v(sx * span * 0.45 * r, 0.0, -0.004)
                G.add(lock([a, (a + w0 + e) / 2 + v(0, 0.008, 0.008), w0 + e], 0.034 * U, 0.011 * U, (0, 1, 0), belly=0.6), W, col=mix(wc, "#1c1a1c", 0.55 if i == 4 else 0.06 * i))
            G.add(lock([w0 + v(-sx * 0.015, 0, 0.0), w0 + v(sx * span * 0.4, 0.012, 0.02), w0 + v(sx * span * 0.86, 0.004, -0.005)], 0.036 * U, 0.016 * U, (0, 1, 0), belly=0.35), W, col=mix(wc, "#ffffff", 0.06))
        else:
            for i in range(4):
                p = w0 + v(0, -0.012 - 0.026 * i, 0.0); q = [p, p + v(sx * 0.026, -0.008, -0.055), p + v(sx * 0.012, 0.012 * (1.5 - i) * 0.6, -0.15 + 0.014 * i)]
                G.add(lock(q, 0.025 * U, 0.015 * U, (sx, 0.25, 0), belly=0.5), W, col=mix(wc, "#000000", 0.07 * i))
            p = w0 + v(0, 0.0, 0.03); G.add(lock([p + v(-sx * 0.01, 0.012, 0.0), p + v(sx * 0.022, -0.03, -0.03), p + v(sx * 0.012, -0.065, -0.075)], 0.04 * U, 0.016 * U, (sx, 0.3, 0), belly=0.4), W, col=mix(wc, "#ffffff", 0.08))
        # legs
        lc = hexa(o.get("legs", C.FIRE)); l = v(sx * 0.047, 0.13, 0.005); L_ = f"leg_{sd}"; g = V3(l[0], 0.018 * U * 0.6, l[2])
        G.add(lock([l + v(0, 0.02, 0), l + v(0, -0.02, 0), l + v(0, -0.062, 0.002)], 0.03 * U, 0.03 * U, (sx, 0, 0.3), belly=0.3, tip=0.5), L_, col=mix(col, "#ffffff", 0.05))
        G.add(cyl(l - v(0, 0.03, 0), g, 0.0088 * U, 0.0075 * U, n=5), L_, col=lc)
        web = o.get("bill") or col == hexa(C.FLOWER_WHITE) and fly
        if web:
            G.add(plate([g + v(0, -0.008, -0.012), g + v(-0.034, -0.008, 0.045), g + v(0, -0.008, 0.056), g + v(0.034, -0.008, 0.045)], (0, 1, 0), 0.008 * U), L_, col=lc)
        else:
            for a in (-0.55, 0.0, 0.55, math.pi):
                d = V3(math.sin(a), 0, math.cos(a)); G.add(lock([g, g + d * 0.026 * U, g + d * (0.052 if a < 3 else 0.028) * U - V3(0, 0.012, 0)], 0.0088 * U, 0.0085 * U, (0, 1, 0), belly=0.2), L_, col=lc)
    F.pieces.append(G)
    return F.assemble()


def fish(o, rng=None):
    s = o.get("size", 1.0); U = 3.2; col, fin = hexa(o["color"]), hexa(o.get("fin", C.ACCENT)); koi = o["color"] == C.FIRE; v = lambda x, y, z: V3(x, y, z) * U
    F = Figure([("body", None, tuple(v(0, 0, 0.05))), ("tail", "body", tuple(v(0, 0, -0.07)))], (-0.5, -0.5, -1.0), (0.5, 0.5, 0.7)); F.scale = s * 1.12 / U
    F.floor = False

    def paint(P, N, c):
        t = sstep(-0.004 * U, -0.022 * U, P[:, 1])[:, None]; c = c * (1 - t) + rgb("#f6ead6") * t
        z = P[:, 2] / U
        if koi:
            m = np.sin(P[:, 2] * 9 + 1) * np.cos(P[:, 0] * 12) + np.sin(P[:, 1] * 9 + P[:, 2] * 5) > 0.45; c = np.where((m & (z < 0.1))[:, None], rgb("#f8efe0"), c)
        else:
            m = (np.abs(((z + 0.01) * 15) % 1 - 0.5) < 0.17) & (z < 0.075) & (z > -0.13); c = np.where(m[:, None], c * 0.35 + rgb(fin) * 0.65, c)
        g = np.exp(-((np.hypot(P[:, 1] / U, z - 0.045) - 0.045) / 0.0035) ** 2) * (z > 0.045); return c * (1 - 0.4 * g[:, None])
    b = F.piece("scales", col, 1200, 0.009, rough=0.4, paint=paint, facets=46, sym=True, soft=0.1)
    b.add(ell(v(0, 0, 0.035), v(0.04, 0.062, 0.12)), "body").add(cone(v(0, 0, -0.02), v(0, 0.002, -0.16), 0.036 * U, 0.013 * U, flat=((1, 0, 0), 0.7)), "tail", 0.05)
    b.add(ell(v(0, -0.008, 0.135), v(0.021, 0.021, 0.024)), "body", 0.03)
    eyes(F, b.f, [(v(sx * 0.02, 0.014, 0.095), (sx, 0.12, 0.35)) for sx in (-1, 1)], 0.0135 * U, bone="body", iris="#c98a2c", flat=1.0)
    G = F.piece("fins", fin, 100, 0.006, facets=3, uv=0.9, soft=0.0, rough=0.5)
    X = V3(1, 0, 0); th = 0.0075 * U
    pl = lambda pts, bone, c=fin: G.add(plate([v(0, y, z) - X * th / 2 for y, z in pts], X, th), bone, col=c)
    for m_ in (1, -1):                                                      # tail: two lobes of two planes each
        pl([(0.013 * m_, -0.13), (0.0, -0.15), (0.03 * m_, -0.205), (0.052 * m_, -0.19)], "tail"); pl([(0.03 * m_, -0.205), (0.052 * m_, -0.19), (0.088 * m_, -0.262)], "tail", mix(fin, "#ffffff", 0.18))
        pl([(0.0, -0.15), (0.03 * m_, -0.205), (0.006 * m_, -0.2)], "tail", mix(fin, "#000000", 0.08))
    pl([(0.05, 0.085), (0.098, 0.035), (0.052, 0.02)], "body"); pl([(0.052, 0.045), (0.094, 0.01), (0.078, -0.035), (0.04, -0.03)], "body", mix(fin, "#ffffff", 0.14))
    pl([(-0.045, -0.01), (-0.082, -0.05), (-0.036, -0.062)], "body")
    for sx in (-1, 1):
        p = v(sx * 0.033, -0.018, 0.06); G.add(lock([p, p + v(sx * 0.03, -0.014, -0.02), p + v(sx * 0.04, -0.03, -0.055)], 0.016 * U, 0.006 * U, (sx * 0.4, 1, 0), belly=0.5), "body")
    if koi:
        for sx in (-1, 1):
            p = v(sx * 0.012, -0.02, 0.15); G.add(lock([p, p + v(sx * 0.012, -0.012, 0.008), p + v(sx * 0.02, -0.028, 0.004)], 0.003 * U, 0.003 * U, (sx, 0, 0), belly=0.2), "body", col="#f6ead6")
    return F.assemble()


# ===================================================================== dungeon creatures
def bat(o, rng=None):
    U = 2.6; col, wing = "#4b3f57", "#7a5470"; O = V3(0, 1.6, 0); v = lambda x, y, z: (V3(x, y, z) - O) * U + V3(0, 0.6, 0)
    F = Figure([("body", None, tuple(v(0, 1.6, 0))), ("wing_l", "body", tuple(v(0.05, 1.63, 0))), ("wing_r", "body", tuple(v(-0.05, 1.63, 0)))], (-1.2, -0.3, -0.6), (1.2, 1.5, 0.6)); F.scale = 1.25 / U; F.floor = False
    F.lift = 1.6 - 0.6 * F.scale
    b = F.piece("fur", col, 1000, 0.009, facets=50, sym=True, soft=0.1, paint=lambda P, N, c: c * (1 - 0) + (rgb("#8c7894") - c) * (np.exp(-((P[:, 0] / 0.09) ** 2 + ((P[:, 1] - v(0, 1.585, 0)[1]) / 0.13) ** 2)) * (P[:, 2] > 0.02) * 0.7)[:, None])
    b.add(ell(v(0, 1.585, 0), V3(0.05, 0.062, 0.05) * U), "body").add(ell(v(0, 1.69, 0.012), V3(0.058, 0.054, 0.052) * U), "body", 0.04)
    b.add(ell(v(0, 1.678, 0.06), V3(0.024, 0.018, 0.018) * U), "body", 0.03)
    eyes(F, b.f, [(v(sx * 0.024, 1.702, 0.05), (sx * 0.35, 0.1, 1)) for sx in (-1, 1)], 0.0125 * U, bone="body", iris="#ffb02e", lid="#2c2436", squint=-0.5)
    G = F.piece("gear", "#ffffff", 100, 0.006, facets=3, uv=0.9, soft=0.0)
    G.add(gem(v(0, 1.686, 0.079), V3(0.011, 0.008, 0.007) * U), "body", col="#c77a86")
    for sx, sd in ((1, "l"), (-1, "r")):
        G.add(lock([v(sx * 0.03, 1.725, 0.0), v(sx * 0.052, 1.775, -0.004), v(sx * 0.062, 1.83, -0.012)], 0.027 * U, 0.013 * U, (sx * 0.3, 0, 1), belly=0.25), "body", col=col)
        G.add(lock([v(sx * 0.031, 1.728, 0.012), v(sx * 0.05, 1.768, 0.008), v(sx * 0.058, 1.805, 0.0)], 0.015 * U, 0.007 * U, (sx * 0.3, 0, 1), belly=0.25), "body", col="#c77a86")
        G.add(lock([v(sx * 0.01, 1.668, 0.07), v(sx * 0.01, 1.66, 0.073), v(sx * 0.009, 1.645, 0.07)], 0.0045 * U, 0.0045 * U, (0, 0, 1), belly=0.1), "body", col="#fbf4e2")
        G.add(lock([v(sx * 0.022, 1.535, 0.0), v(sx * 0.026, 1.51, 0.01), v(sx * 0.024, 1.485, 0.018)], 0.013 * U, 0.012 * U, (0, 0, 1), belly=0.3), "body", col="#2c2436")
        W = f"wing_{sd}"; sh = v(sx * 0.045, 1.63, 0); el = v(sx * 0.17, 1.72, -0.01); tips = [v(sx * 0.42, 1.68, -0.03), v(sx * 0.36, 1.55, -0.03), v(sx * 0.24, 1.49, -0.03), v(sx * 0.11, 1.52, -0.02)]
        G.add(cyl(sh, el, 0.011 * U, 0.009 * U, n=5), W, col=col); G.add(cyl(el, tips[0], 0.009 * U, 0.003 * U, n=5), W, col=col)
        for t in tips[1:]:
            G.add(cyl(el, t, 0.006 * U, 0.003 * U, n=4), W, col=col)
        G.add(lock([el, el + v(sx * 0.006, 1.625, 0) - v(0, 1.6, 0), el + v(sx * 0.0, 1.64, 0.01) - v(0, 1.6, 0)], 0.007 * U, 0.007 * U, (0, 0, 1), belly=0.1), W, col="#e8dcc6")
        for i, (a, c) in enumerate(zip(tips[:-1], tips[1:])):
            m_ = (a + c) / 2 * 0.86 + el * 0.14; G.add(plate([el, a, m_], (0, 0, 1), 0.007 * U), W, col=mix(wing, "#000000", 0.08 * i)); G.add(plate([el, m_, c], (0, 0, 1), 0.007 * U), W, col=mix(wing, "#ffffff", 0.05 * i))
        G.add(plate([el, tips[3], sh - V3(0, 0.12, 0), sh], (0, 0, 1), 0.007 * U), W, col=mix(wing, "#000000", 0.14))
    r = F.assemble()
    for j in r["rig"]["joints"]:
        j["head"] = (j["head"][0], j["head"][1] + F.lift, j["head"][2])
    for m, _ in r["parts"]:
        m.v = m.v + V3(0, F.lift, 0)
    return r


def spider(o, rng=None):
    s = o.get("size", 1.0); U = 1.55; col, mark = "#4c3b46", "#d8433c"; v = lambda x, y, z: V3(x, y, z) * U
    spec = [("body", None, tuple(v(0, 0.25, 0)))] + [(f"leg_{k}", "body", tuple(v((1 if k < 4 else -1) * 0.075, 0.26, 0.12 - (k % 4) * 0.075))) for k in range(8)]
    F = Figure(spec, (-1.2, -0.03, -1.1), (1.2, 1.1, 0.9)); F.scale = s / U

    def paint(P, N, c):
        q = P / U; d_ = np.abs(q[:, 0]) / 0.05 + np.abs(q[:, 2] + 0.16) / 0.055; e = np.abs(q[:, 0]) / 0.036 + np.abs(q[:, 2] + 0.265) / 0.04
        m = ((d_ < 1) | (e < 1)) & (N[:, 1] > 0.1); c = np.where(m[:, None], rgb(mark), c)
        st = (np.abs(((q[:, 2]) * 16) % 1 - 0.5) < 0.1) & (q[:, 2] < -0.08) & ~m; return np.where(st[:, None], c * 0.72, c)
    b = F.piece("body", col, 1500, 0.01, facets=60, sym=True, soft=0.1, rough=0.6, paint=paint)
    b.add(ell(v(0, 0.31, -0.19), v(0.155, 0.135, 0.18), rot(12, 0, 0)), "body").add(ell(v(0, 0.265, 0.06), v(0.105, 0.075, 0.115)), "body", 0.03)
    f = b.f
    spots = [((sx * 0.026, 0.305, 0.14), (sx * 0.25, 0.35, 1), 0.021) for sx in (-1, 1)] + [((sx * 0.066, 0.3, 0.115), (sx * 0.7, 0.35, 0.8), 0.0135) for sx in (-1, 1)]
    for p, n, r in spots:
        eyes(F, f, [(v(*p), n)], r * U, bone="body", glow="#ff9a2e" if r < 0.02 else None, iris="#ff9a2e", flat=1.0)
    G = F.piece("gear", "#ffffff", 100, 0.006, facets=3, uv=0.9, soft=0.0, rough=0.6)
    for sx in (-1, 1):
        G.add(lock([v(sx * 0.03, 0.245, 0.16), v(sx * 0.036, 0.205, 0.19), v(sx * 0.02, 0.16, 0.175)], 0.02 * U, 0.02 * U, (0, 0, 1), belly=0.25), "body", col="#2a2028")
        G.add(lock([v(sx * 0.022, 0.175, 0.182), v(sx * 0.018, 0.155, 0.178), v(sx * 0.012, 0.13, 0.168)], 0.0075 * U, 0.0075 * U, (0, 0, 1), belly=0.1), "body", col="#f6ecd6")
    for i in range(10):                                                     # bristles on the back
        a = -1.1 + 2.2 * (i % 5) / 4; z = -0.12 - 0.11 * (i // 5); p = push(f, v(math.sin(a) * 0.1, 0.33 + 0.05 * math.cos(a), z), (math.sin(a), math.cos(a), 0), -0.01); n = V3(math.sin(a), math.cos(a), -0.5)
        G.add(lock([p, p + n * 0.05, p + n * 0.08 + V3(0, 0, -0.03)], 0.02, 0.018, (0, 0, 1), belly=0.15), "body", col=mix(col, "#ffffff", 0.14))
    for k in range(8):
        sx = 1 if k < 4 else -1; h = V3(spec[k + 1][2]); sp = 0.62 - (k % 4) * 0.42
        kn = h + v(sx * 0.17, 0.16, sp * 0.16); an = h * V3(1, 0, 1) + v(sx * 0.27, 0.1, sp * 0.26); ft = h * V3(1, 0, 1) + v(sx * 0.33, 0.0, sp * 0.34); L = f"leg_{k}"
        up = V3(sx * 0.4, 1, 0)
        G.add(cyl(h, kn, 0.019 * U, 0.027 * U, n=6), L, col=col); G.add(gem(kn, V3(0.032, 0.032, 0.032) * U), L, col=mix(col, mark, 0.75))
        G.add(cyl(kn, an, 0.026 * U, 0.016 * U, n=6), L, col=mix(col, "#ffffff", 0.05)); G.add(cyl(an, ft, 0.0165 * U, 0.004 * U, n=5), L, col="#2a2028")
    return F.assemble()


def slime(o, rng=None):
    c = {C.LEAF: "#6cc04a", C.ACCENT: "#3fa9d8", C.LAVA: "#ff7a2e"}.get(o.get("color"), hexa(o.get("color", C.ACCENT)))
    F = Figure([("body", None, (0, 0, 0))], (-0.8, -0.03, -0.8), (0.8, 1.1, 0.8)); F.scale = 0.95

    def paint(P, N, col):
        t = sstep(0.42, 0.06, P[:, 1])[:, None]; col = col * (1 - 0.3 * t * np.array((1, 0.8, 0.6)))
        h = np.exp(-(((P[:, 0] + 0.17) / 0.07) ** 2 + ((P[:, 1] - 0.5) / 0.045) ** 2)) * (P[:, 2] > 0); col = col + (1 - col) * 0.6 * h[:, None]
        xx = np.clip(P[:, 0], -0.075, 0.075); m = (1 - sstep(0.004, 0.012, np.hypot(P[:, 0] - xx, P[:, 1] - 0.235 - 4.5 * xx * xx) - 0.008)) * (P[:, 2] > 0.2)
        col = col * (1 - m[:, None]) + rgb(mix(c, "#1c1220", 0.75)) * m[:, None]
        ck = np.exp(-(((np.abs(P[:, 0]) - 0.21) / 0.045) ** 2 + ((P[:, 1] - 0.27) / 0.03) ** 2)) * (P[:, 2] > 0.1) * 0.55
        return col * (1 - ck[:, None]) + rgb("#ff8f86") * ck[:, None]
    b = F.piece("jelly", c, 1600, 0.013, facets=66, sym=False, rough=0.18, soft=0.3, paint=paint)
    b.add(ell((0, 0.24, 0), (0.42, 0.36, 0.4)), "body").add(ell((0, 0.08, 0), (0.48, 0.13, 0.47)), "body", 0.1)
    for i in range(7):
        a = TAU * i / 7 + 0.4; b.add(ell((math.cos(a) * 0.42, 0.05, math.sin(a) * 0.42), (0.1 + 0.03 * (i % 3), 0.07, 0.1)), "body", 0.06)
    b.add(lock([(0.02, 0.5, 0), (0.05, 0.68, -0.02), (-0.06, 0.8, -0.05)], 0.12, 0.12, (0, 0, 1), belly=0.15), "body", 0.09); b.shards = False
    b.cut(lambda P: P[:, 1] - 0.004)
    eyes(F, b.f, [((sx * 0.13, 0.36, 0.3), (sx * 0.3, 0.12, 1)) for sx in (-1, 1)], 0.062, bone="body", iris=mix(c, "#1c1220", 0.45), flat=1.2)
    if o.get("color") == C.LAVA:
        k = F.piece("crust", "#4a3a3c", 300, 0.012, facets=24, rough=0.9)
        for i in range(5):
            a = TAU * i / 5 + 0.2; q = push(b.f, (math.cos(a) * 0.36, 0.17 + 0.07 * (i % 2), math.sin(a) * 0.34), (math.cos(a), 0.2, math.sin(a)))
            if q[2] < 0.24:
                k.add(ell(q, (0.09, 0.075, 0.09)), "body")
    else:
        G = F.piece("bubbles", mix(c, "#ffffff", 0.5), 100, 0.01, facets=3, rough=0.15)
        for p, r in (((0.27, 0.5, 0.12), 0.034), ((-0.3, 0.42, -0.1), 0.028), ((0.12, 0.62, 0.1), 0.022)):
            G.add(gem(push(b.f, p, V3(p) - V3(0, 0.2, 0)), (r, r, r)), "body")
    return F.assemble()


def horse(o, rng=None):
    """The draught pony of heroes.py in the colours asked for, with an optional saddle."""
    c = hexa(o["color"]); white = o["color"] == C.FLOWER_WHITE
    r = heroes.horse(dict(coat="#a5602f" if not white else "#e9e2d6", dark="#7a4221" if not white else "#b9b0a6", mane="#f7e6bd" if not white else "#c9ccd2", leather="#b23a30" if not white else "#7a4a2c", saddle=o.get("saddle") is not None))
    return r
