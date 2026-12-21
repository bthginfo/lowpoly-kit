"""Construction kit for people and humanoid monsters in the carved style (see clay.py, chisel.py).

human(o) takes the same outfit description as ever: skin, hair, hair_style, beard, shirt, pants,
boots/shoes, bulk, belly, female, scale and wear = [(piece, colour, ...), ...]. Colours are palette
slots. Bodies and cloth are modelled as clay and cut into planes; hats, tools and weapons are crisp
solids. Looks that differ only in colour share all geometry (see design())."""
from __future__ import annotations
import math
import numpy as np

from .clay import Figure, V3, ell, cone, tube, box, ring, lock, poly, rot, rgb, sstep, smax, smin, unit
from .palette import C, NAMES, colors
from . import geo
from .heroes import SIDES, front

TAU = 2 * math.pi
CLIP_SCALE = 0.62            # hip travel of the clips (made for a 1.78 m skeleton) on this one
SIZE = 1.32                  # modelling units -> metres (an adult stands about 1.65 m tall)
_HEX = {}


def hexa(slot):
    if not _HEX:
        _HEX.update({getattr(C, n.upper()): h for n, h in colors("summer").items()})
        _HEX.update({C.SKIN_LIGHT: "#f0bd96", C.SKIN_MID: "#dfa275", C.SKIN_TAN: "#b97f52", C.SKIN_DARK: "#84543a", C.HAIR_BROWN: "#7a4a2c",
                     C.HAIR_BLACK: "#3a302f", C.HAIR_BLOND: "#e3b95e", C.HAIR_RED: "#b8552b", C.HAIR_GREY: "#c9c5bf", C.TRIM_DARK: "#54402f",
                     C.METAL: "#6f7a88", C.STONE_LIGHT: "#c3c9d1", C.FLOWER_WHITE: "#f1ead9", C.FLOWER_YELLOW: "#edb93c", C.ACCENT: "#3a8fa6",
                     C.ACCENT_DARK: "#2c6484", C.SOIL: "#86603f", C.SKIN_GREEN: "#86a84c"})
    return slot if isinstance(slot, str) else _HEX[slot]


def mix(a, b, t):
    q = rgb(hexa(a)) * (1 - t) + rgb(hexa(b)) * t
    return "#%02x%02x%02x" % tuple(int(round(x * 255)) for x in q)


HATS = {"straw_hat", "kasa", "helmet", "crest_helmet", "turban", "headscarf", "hood", "crown", "wizard_hat", "cap", "helmet_work", "scholar_hat"}
CLOSED = {"hood", "headscarf", "turban", "helmet", "crest_helmet"}         # nothing of the hair on top is visible


# ------------------------------------------------------------------ crisp solids
def cyl(a, b, ra, rb=None, n=7, flat=None):
    """n-sided bar from a to b."""
    a, b = V3(a), V3(b); L = np.linalg.norm(b - a); d = (b - a) / L
    m = geo.cylinder(ra, ra if rb is None else max(rb, 1e-4), L, n)
    u = unit(np.cross(d, (0.13, 0.2, 0.97) if abs(d[2]) < 0.9 else (0, 1, 0))); v = np.cross(d, u)
    if flat is not None:
        v = unit(V3(flat[0]) - d * (V3(flat[0]) @ d)); u = np.cross(v, d); m.v = m.v * (1, 1, flat[1])
    m.v = a + m.v[:, :1] * u + m.v[:, 1:2] * d + m.v[:, 2:] * v
    return poly(m)


def brick(c, h, R=None, taper=1.0):
    m = geo.box(2, 2, 2).move(0, -1, 0); s = np.where(m.v[:, 1:2] > 0, taper, 1.0)
    v = m.v * np.array(h, float); v[:, [0, 2]] *= s
    m.v = (v if R is None else v @ np.asarray(R).T) + V3(c)
    return poly(m)


def drum(c, r0, r1, h, n=10, sz=1.0, R=None):
    """Frustum standing on c."""
    m = geo.cylinder(r0, max(r1, 1e-4), h, n, phase=math.pi / n); v = m.v * (1, 1, sz)
    m.v = (v if R is None else v @ np.asarray(R).T) + V3(c)
    return poly(m)


def plate(pts, n, t):
    """Flat convex plate from a polygon (points on a plane) with thickness t along n."""
    from scipy.spatial import ConvexHull
    p = np.array(pts, float); q = np.vstack([p, p + V3(n) * t]); h = ConvexHull(q)
    m = geo.Mesh(q, h.simplices); f = m.f; nn = m.face_normals()
    bad = (nn * (q[f].mean(1) - q.mean(0))).sum(1) < 0; f[bad] = f[bad][:, ::-1]
    return poly(geo.Mesh(q, f))


def gem(c, r):
    """Small faceted ball."""
    m = geo.icosphere(1.0, 1 if max(r) > 0.021 else 0); m.v = m.v * V3(r) * (1.0 if max(r) > 0.021 else 1.12) + V3(c)
    return poly(m)


# ------------------------------------------------------------------ body frame
def frame(o):
    b = o.get("bulk", 1.0) * (1.04 if o.get("belly") else 1.0); fem = o.get("female")
    ax = (1 + 0.62 * (b - 1)) * (0.9 if fem else 1.0); lx = 1 + 0.4 * (b - 1)
    J = [("hips", None, (0, 0.53, 0)), ("spine", "hips", (0, 0.61, 0)), ("chest", "spine", (0, 0.72, 0)), ("head", "chest", (0, 0.945, 0))]
    for sx, s in SIDES:
        J += [(f"upperarm_{s}", "chest", (sx * 0.158 * ax, 0.855, 0)), (f"forearm_{s}", f"upperarm_{s}", (sx * (0.158 * ax + 0.077), 0.685, -0.012)),
              (f"hand_{s}", f"forearm_{s}", (sx * (0.158 * ax + 0.127), 0.53, 0.02))]
    for sx, s in SIDES:
        J += [(f"thigh_{s}", "hips", (sx * 0.078 * lx, 0.51, 0)), (f"shin_{s}", f"thigh_{s}", (sx * 0.09 * lx, 0.29, 0.01)), (f"foot_{s}", f"shin_{s}", (sx * 0.095 * lx, 0.085, -0.01))]
    return J


class Body(Figure):
    """Figure plus the shapes that clothes are cut to."""

    def __init__(self, o):
        spec = frame(o)
        super().__init__(spec, (-0.75, -0.03, -0.62), (0.75, 1.75, 0.62), {})
        self.J = {n: V3(h) for n, _, h in spec}; self.opt = o; self.keep = True
        self.wear = {w[0]: w for w in o.get("wear", [])}
        b = o.get("bulk", 1.0); self.b = b; self.fem = bool(o.get("female")); self.belly = 1.0 if o.get("belly") else 0.0
        self.lx = self.J["thigh_l"][0] / 0.078; self.ax = self.J["upperarm_l"][0]
        self.grow = {"head": 1.14, "hand_l": 1.26, "hand_r": 1.26, "foot_l": 1.18, "foot_r": 1.18}; self.legs = (0.16, 0.5, 0.76)
        if o.get("scale", 1.0) < 0.75 and "ears" not in o:                    # children: big head, short legs
            self.grow = dict(self.grow, head=1.42); self.legs = (0.12, 0.5, 0.62)
        self.scale = SIZE * o.get("scale", 1.0) * (1.06 if o.get("scale", 1.0) < 0.75 else 1.0)
        for k in ("skin", "hair", "beard"):
            self.o[k] = "#ffffff"

    def torso(self, P):
        w = 0.6 * (self.b - 1) + 1
        if self.fem:
            d = ell((0, 0.795, 0.0), (0.14 * w, 0.12, 0.104 * w))(P)
            d = smin(d, ell((0, 0.79, 0.045), (0.098 * w, 0.055, 0.064))(P), 0.05)
            d = smin(d, ell((0, 0.68, 0.004), (0.116 * w, 0.1, 0.1 * w))(P), 0.06)
            d = smin(d, ell((0, 0.585, 0.002), (0.142 * w, 0.075, 0.115 * w))(P), 0.05)
        else:
            d = ell((0, 0.8, 0.0), (0.158 * w, 0.125, 0.112 * w))(P)
            d = smin(d, ell((0, 0.665, 0.012), ((0.142 + 0.018 * self.belly) * w, 0.115, (0.118 + 0.01 * self.belly) * w))(P), 0.07)
            if self.belly:
                d = smin(d, ell((0, 0.665, 0.055), (0.135 * w, 0.105, 0.125 * w))(P), 0.06)
        for sx, s in SIDES:
            d = smin(d, ell((sx * (self.ax - 0.03), 0.85, -0.002), (0.062, 0.056, 0.062))(P), 0.05)
        return d

    def tz(self, y, x=0.0):
        return front(self.torso, x, y)

    def bind_torso(self, p, lo=True):
        p.bind("chest", ell((0, 0.82, 0), (0.16, 0.1, 0.11))).bind("spine", ell((0, 0.665, 0), (0.14, 0.06, 0.11)))
        if lo:
            p.bind("hips", ell((0, 0.56, 0), (0.14, 0.04, 0.11)))
        return p

    def drape(self, top, length, flare=1.0):
        """Radius profile of skirts, robes and aprons: (field, y of the hem)."""
        w = 0.6 * (self.b - 1) + 1; y1 = max(0.05, 0.6 - 0.62 * length)
        r0 = (0.133 + 0.012 * self.belly) * w; r1 = r0 + (0.03 + 0.085 * length) * flare; sz = 0.9

        def f(P):
            t = np.clip((top - P[:, 1]) / (top - y1), 0, 1.2)
            r = r0 + (r1 - r0) * t ** 0.8; a = np.arctan2(P[:, 0], P[:, 2])
            r = r * (1 + 0.045 * t * np.cos(a * 7 + 0.4))
            return (np.hypot(P[:, 0], (P[:, 2] - 0.004) / sz) - r) * 0.88
        return f, y1

    def bind_drape(self, p, y1):
        p.bind("hips", ell((0, 0.56, 0), (0.15, 0.06, 0.13)))
        for sx, s in SIDES:
            a, b, c = self.J[f"thigh_{s}"], self.J[f"shin_{s}"], self.J[f"foot_{s}"]
            p.bind(f"thigh_{s}", cone(a + V3(sx * 0.03, -0.04, 0), b, 0.09, 0.1))
            if y1 < 0.26:
                p.bind(f"shin_{s}", cone(b + V3(sx * 0.02, -0.03, 0), V3(c[0], 0.05, 0), 0.1, 0.12))
        return p


# ------------------------------------------------------------------ head
def head(F):
    o, fem = F.opt, F.fem
    jaw = o.get("jaw", 1.0); nose = o.get("nose", 1.0) * (0.78 if fem else 1.0); child = o.get("scale", 1.0) < 0.75 and "ears" not in o
    if child:
        nose *= 0.7
    beard = o.get("beard"); my = 1.014 if not beard else 1.022
    lip = mix(C.RED, "#6a2a24", 0.35 if fem else 0.9); blush = "#e0705a"; green = o.get("skin") == C.SKIN_GREEN or o.get("glow")

    def face(P, N, col):
        x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
        cheek = np.exp(-(((x - 0.088) / 0.03) ** 2 + ((y - 1.052) / 0.024) ** 2)) * (z > 0.05)
        tip = np.exp(-((P[:, 0] / 0.024) ** 2 + ((y - 1.066) / 0.022) ** 2)) * (z > 0.14)
        ear = np.exp(-(((x - 0.155) / 0.018) ** 2 + ((y - 1.075) / 0.035) ** 2))
        k = np.clip((0.55 * cheek + 0.5 * tip) * (0.25 if green else 1) + 0.4 * ear, 0, 1)[:, None]
        col = col * (1 - k) + (col * (1.0, 0.62, 0.52) * 0.45 + rgb(blush) * 0.55) * k
        socket = np.exp(-(((x - 0.056) / 0.036) ** 2 + ((y - 1.106) / 0.03) ** 2)) * (z > 0.08)
        col = col * (1 - 0.13 * socket[:, None])
        w = 0.04 if fem or child else 0.05
        xx = np.clip(P[:, 0], -w, w); cv = 6.5 if not o.get("glow") else -3.5
        m = my + cv * xx * xx
        d = np.hypot(P[:, 0] - xx, (y - m) / np.sqrt(1 + (2 * cv * xx) ** 2))
        th = (0.0034 if fem else 0.002) * (1 - (xx / w) ** 2)
        t = (1 - sstep(0.0, 0.0042, d - th))[:, None] * (z[:, None] > 0.05)
        col = col * (1 - t) + rgb(lip) * t
        if o.get("bandage"):
            col = wrap(P, col)
        return col
    hd = F.piece("head", "skin", 1100, 0.006, rough=0.7, paint=face, uv=1.7, facets=54, sym=True, soft=0.3)
    hd.add(ell((0, 1.125, -0.004), (0.145, 0.148, 0.146)), "head")
    hd.add(ell((0, 1.035, 0.03), ((0.104 if fem else 0.112) * (0.5 + 0.5 * jaw), 0.082, 0.104 * (0.8 + 0.2 * jaw))), "head", 0.06)
    hd.add(ell((0, 0.985 - 0.006 * (jaw - 1) * 4, 0.062), ((0.04 if fem else 0.05) * jaw, 0.03, 0.045 * (0.7 + 0.3 * jaw))), "head", 0.04)
    pointy = o.get("ears") == "pointy"
    for sx, _ in SIDES:
        hd.add(ell((sx * 0.078, 1.05, 0.085), (0.045, 0.036, 0.04)), "head", 0.04)
        hd.cut(ell((sx * 0.06, 1.104, 0.172), (0.04, 0.03, 0.03)), 0.035)
        if F.wear.keys() & {"helmet", "crest_helmet", "hood", "headscarf"} and not pointy:
            pass
        elif not pointy:
            hd.add(ell((sx * 0.152, 1.076, -0.004), (0.02, 0.042, 0.032), rot(0, sx * 22, sx * -10)), "head", 0.014)
            hd.cut(ell((sx * 0.17, 1.078, 0.008), (0.012, 0.024, 0.017), rot(0, sx * 22, sx * -10)), 0.012)
        else:
            e = V3(sx * 0.13, 1.085, 0.0)
            hd.add(lock([e, e + V3(sx * 0.09, 0.035, -0.02), e + V3(sx * 0.2, 0.085, -0.05)], 0.042, 0.02, (sx * -0.1, 0.2, 1), belly=0.3), "head", 0.01)
    hd.add(cone((0, 1.105, 0.135), (0, 1.072 - 0.012 * (nose - 1), 0.15 + 0.014 * nose), 0.013 * nose ** 0.5, 0.0235 * nose), "head", 0.024)
    for sx, _ in SIDES:
        hd.add(ell((sx * 0.018 * nose, 1.064, 0.153), (0.0135 * nose, 0.012 * nose, 0.015)), "head", 0.012)
    hd.add(cone((0, 0.88, -0.012), (0, 1.0, -0.006), 0.05 * (0.5 + 0.5 * F.b), 0.05), "chest", 0.03)
    hf = hd.f
    ey = 1.103
    glow = o.get("glow") or "glow_eyes" in F.wear
    for sx, s in SIDES:
        c = V3(sx * 0.057, ey, front(hf, sx * 0.057, ey))
        if glow:
            g = F.piece("eye", "#ffb02e", 60, 0.004, ao=False, facets=8, uv=1.6)
            g.add(ell(c - V3(0, 0, 0.003), (0.024, 0.016, 0.011), rot(0, sx * 16, sx * 16)), "head")
            p_ = F.piece("pupil", "#fff2b0", 30, 0.003, ao=False, facets=5)
            p_.add(ell(c + V3(-sx * 0.004, 0, 0.005), (0.009, 0.008, 0.006)), "head")
            continue
        big = 1.16 if child else 1.08 if fem else 1.0

        def iris(P, N, col, c=c):
            t = sstep(c[1] + 0.004, c[1] - 0.03, P[:, 1])[:, None]
            return col * (1 - t) + rgb("#7b4a2c") * t
        e = F.piece("eye", "#1d1512", 150, 0.004, rough=0.18, paint=iris, ao=False, uv=2.0)
        e.add(ell(c - V3(0, 0, 0.004), (0.0205 * big, 0.0295 * big, 0.012), rot(0, sx * 16, 0)), "head")
        g = F.piece("glint", "#ffffff", 50, 0.002, rough=0.2, ao=False)
        g.add(ell(c + V3(0.007, 0.0115, 0.0068), (0.0062 * big, 0.0072 * big, 0.004)), "head")
        if fem:                                                            # lashes
            ls = F.piece("lash", "#2a1b17", 40, 0.003, ao=False, facets=8)
            ls.add(lock([c + V3(-sx * 0.022, 0.018, 0.004), c + V3(sx * 0.004, 0.0335, 0.006), c + V3(sx * 0.034, 0.024, -0.008)], 0.0055, 0.006, (0, 0.3, 1), belly=0.6), "head")
    if not o.get("no_brows"):
        br = F.piece("brows", "beard" if beard else "hair", 150, 0.004, ao=False, facets=8)
        for sx, _ in SIDES:
            pts = [(0.03, 1.163), (0.06, 1.171), (0.093, 1.152)] if not glow else [(0.028, 1.133), (0.06, 1.155), (0.095, 1.158)]
            w = 0.006 if fem or child else 0.0095
            br.add(lock([V3(x * sx, y, front(hf, x * sx, y) + 0.004) for x, y in pts], w, w * 1.05, (sx * 0.2, 0, 1), belly=0.35, ridge=2), "head")
    if o.get("tusks"):
        tk = F.piece("tusks", "#f3e6c4", 60, 0.004, facets=8, rough=0.5)
        for sx, _ in SIDES:
            z = front(hf, sx * 0.034, 1.005)
            tk.add(lock([(sx * 0.036, 1.0, z - 0.006), (sx * 0.044, 1.03, z + 0.012), (sx * 0.04, 1.062, z + 0.008)], 0.013, 0.012, (0, 0, 1), belly=0.25), "head")
    F.face = hf
    return hd


def wrap(P, col):
    """Mummy bandages: slanted strips with dark joints."""
    a = (P[:, 1] * 27 + P[:, 0] * 5 + P[:, 2] * 3) % 1.0
    k = (1 - sstep(0.04, 0.12, a) * sstep(1.0, 0.92, a))[:, None]
    return col * (1 - 0.5 * k) * (1 - 0.08 * (((P[:, 1] * 27 + P[:, 0] * 5 + P[:, 2] * 3) // 1) % 2))[:, None]


# ------------------------------------------------------------------ hair and beards
SHORT = [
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
]


def _parted(side=0.02):
    """Hair parted near the middle, swept to both sides of the forehead."""
    out = []
    for s in (-1, 1):
        x0 = side
        out += [([(x0 + s * 0.01, 1.272, 0.085), (x0 + s * 0.055, 1.25, 0.148), (s * 0.108, 1.19, 0.132), (s * 0.134, 1.08, 0.092)], 0.034, 0.024, (s * 0.5, 0.5, 0.8)),
                ([(x0 + s * 0.01, 1.29, 0.04), (x0 + s * 0.07, 1.285, 0.09), (s * 0.132, 1.21, 0.082), (s * 0.15, 1.075, 0.05)], 0.044, 0.026, (s * 0.6, 0.7, 0.4)),
                ([(x0 + s * 0.01, 1.298, -0.02), (x0 + s * 0.08, 1.29, 0.0), (s * 0.148, 1.2, 0.0), (s * 0.152, 1.04, -0.02)], 0.054, 0.026, (s * 0.8, 0.6, 0)),
                ([(x0 + s * 0.01, 1.29, -0.07), (x0 + s * 0.07, 1.26, -0.115), (s * 0.115, 1.15, -0.132), (s * 0.1, 1.0, -0.12)], 0.058, 0.028, (s * 0.5, 0.4, -0.8))]
    out.append(([(0.0, 1.29, -0.09), (0.0, 1.24, -0.16), (0.0, 1.12, -0.182), (0.0, 1.0, -0.155)], 0.06, 0.036, (0, 0.2, -1)))
    return out


def hair(F):
    o = F.opt; style = o.get("hair_style", "short"); hat = next((w for w in F.wear if w in HATS), None)
    grey = o.get("hair") == C.HAIR_GREY
    if style == "none" or (style == "bald" and not grey):
        return
    closed = hat in CLOSED

    def strands(P, N, col):
        return col * (0.92 + 0.2 * sstep(1.05, 1.33, P[:, 1])[:, None])
    h = F.piece("hair", "hair", 1700, 0.007, rough=0.6, paint=strands, facets=34)
    cap = ell((0, 1.135, -0.016), (0.158, 0.16, 0.156))
    if style == "bald":                                  # a grey wreath
        h.add(ell((0, 1.09, -0.03), (0.163, 0.07, 0.146)), "head")
        h.cut(box((0, 1.1, 0.16), (0.2, 0.2, 0.15), 0.02), 0.01)
        for sx, _ in SIDES:
            h.cut(ell((sx * 0.165, 1.07, 0.004), (0.045, 0.052, 0.04)), 0.01)
        return
    h.add(cap, "head")
    if style == "short" and not hat:
        h.add(ell((-0.045, 1.235, 0.02), (0.125, 0.085, 0.115), rot(0, 0, 14)), "head", 0.03)
    h.cut(box((0, 1.05, 0.17), (0.126, 0.19, 0.13), 0.05, rot(-14, 0, 0)), 0.015)
    low = {"long": 0.8, "pony": 0.93, "bun": 0.93}.get(style, 0.93)
    h.cut(box((0, low, -0.02), (0.3, 0.11, 0.3), 0.02, rot(10, 0, 0)), 0.02)
    for sx, _ in SIDES:
        h.cut(ell((sx * 0.165, 1.07, 0.004), (0.045, 0.052, 0.04)), 0.015)
    locks = SHORT if style == "short" else _parted(0.02 if not o.get("glow") else 0.0) if style in ("long", "pony", "bun", "braid") else []
    if style == "topknot":
        locks = [(([(s * 0.11, 1.19, 0.095), (s * 0.075, 1.27, 0.07), (0, 1.31, -0.02)]), 0.05, 0.026, (s * 0.5, 0.6, 0.6)) for s in (-1, 1)] + \
                [([(0, 1.25, 0.125), (0, 1.3, 0.06), (0, 1.315, -0.03)], 0.05, 0.026, (0, 1, 0.5))]
    if hat:                                              # under a hat only what hangs below its brim
        locks = [l for l in locks if min(p[1] for p in l[0]) < 1.12]
        locks = [([p for p in map(V3, l[0]) if p[1] < 1.23][-3:], l[1], l[2] * 0.7, l[3]) for l in locks]
        locks = [l for l in locks if len(l[0]) >= 2]
        if closed:
            locks = []
    for pts, w, hh, up in locks:
        h.add(lock(pts, w * 1.22, hh * 1.15, up), "head", 0.008)
    if closed:
        return
    if style == "long":
        for x, z, y1, w in ((0.14, -0.045, 0.83, 0.055), (-0.14, -0.045, 0.83, 0.055), (0.095, -0.115, 0.77, 0.062), (-0.095, -0.115, 0.77, 0.062), (0.0, -0.14, 0.73, 0.072)):
            up = unit(V3(x, 0, z - 0.02))
            h.add(lock([(x * 1.05, 1.15, z), (x * 1.18, 1.0, z - 0.02), (x * 1.12, (1.0 + y1) / 2, z - 0.012), (x * 0.95, y1, z - 0.03)], w, 0.034, up, belly=0.5), "head", 0.006)
            h.bind("chest", ell((x, y1, z), (0.05, 0.05, 0.05)))
    elif style in ("pony", "braid"):
        h.add(ell((0, 1.2, -0.165), (0.04, 0.04, 0.035)), "head", 0.005)
        for x, L, w in ((0, 0.36, 0.06), (0.035, 0.28, 0.045), (-0.035, 0.3, 0.045)):
            h.add(lock([(x * 0.5, 1.2, -0.17), (x, 1.21, -0.23), (x * 1.3, 1.08, -0.26), (x, 1.2 - L, -0.21)], w, 0.04, [(0, 1, 0), (0, 0.6, -0.8), (0, 0, -1), (0, 0, -1)], belly=0.45), "head", 0.006)
        F.gear.add(drum((0, 1.185, -0.17), 0.03, 0.03, 0.026, 8, 1, rot(-70, 0, 0)), "head", col=hexa(C.RED))
    elif style == "bun":
        h.add(ell((0, 1.3, -0.1), (0.066, 0.058, 0.062)), "head", 0.004)
        for a in range(3):
            q = a * TAU / 3
            h.add(lock([(math.cos(q) * 0.055, 1.27, -0.1 + math.sin(q) * 0.055), (math.cos(q + 0.9) * 0.07, 1.31, -0.1 + math.sin(q + 0.9) * 0.07), (math.cos(q + 1.9) * 0.03, 1.36, -0.1 + math.sin(q + 1.9) * 0.03)],
                       0.034, 0.022, (math.cos(q + 0.9), 0.5, math.sin(q + 0.9))), "head", 0.004)
    elif style == "topknot":
        h.add(ell((0, 1.335, -0.045), (0.03, 0.04, 0.03)), "head", 0.004)
        h.add(lock([(0, 1.35, -0.045), (0, 1.41, -0.07), (0, 1.4, -0.13)], 0.03, 0.026, (0, 1, 0.2)), "head", 0.004)


def beard(F):
    o = F.opt; kind = o.get("beard")
    if not kind:
        return
    hf = F.face
    b = F.piece("beard", "beard", 700, 0.006, rough=0.65, facets=26, sym=True)
    b.add(lambda P: smax(hf(P) - 0.014, P[:, 1] - (1.0 + 1.9 * np.maximum(np.abs(P[:, 0]) - 0.03, 0) ** 1.15), 0.01), "head")
    b.keep(lambda P: -P[:, 2] + 0.005 - 0.0 * P[:, 0], 0.01)
    z = front(hf, 0, 0.99)
    L = 0.24 if kind == "long" else 0.095
    for x, l, w in ((0.0, 1.0, 0.05), (0.052, 0.78, 0.042), (-0.052, 0.78, 0.042)):
        b.add(lock([(x, 1.0, z - 0.012 - abs(x) * 0.5), (x * 1.1, 0.985 - L * l * 0.45, z + 0.02 - abs(x) * 0.6), (x * 0.7, 0.985 - L * l, z + 0.008 - abs(x) * 0.5)], w, 0.034, (x * 4, 0.1, 1), belly=0.35), "head", 0.006)
    m = F.piece("moustache", "beard", 120, 0.004, facets=10)
    zz = front(hf, 0.02, 1.036)
    for sx, _ in SIDES:
        m.add(lock([(sx * 0.003, 1.042, zz + 0.004), (sx * 0.036, 1.036, zz + 0.002), (sx * 0.078, 1.018, zz - 0.03)], 0.0165, 0.016, (sx * 0.2, 0.3, 1), belly=0.35), "head")


# ------------------------------------------------------------------ clothes
def shirt(F):
    o = F.opt; long_ = o.get("long_sleeve", True); col = hexa(o.get("shirt", C.CLOTH)); sl = hexa(o.get("sleeve", o.get("shirt", C.CLOTH)))
    mail = "mail" in F.wear; seg = "segmented" in F.wear
    if mail:
        col = sl = "#8d97a3"
    cover = F.cover

    def pt(P, N, c):
        if o.get("bandage"):
            return wrap(P, c)
        if mail:                                                           # rings
            k = np.cos(P[:, 1] * 190) * np.cos((P[:, 0] + P[:, 2] * 0.7) * 150)
            return c * (1 - 0.2 * sstep(0.0, 0.9, k))[:, None]
        return c
    s = F.piece("shirt", col, 1000, 0.007, facets=60, sym=True, paint=pt, rough=0.45 if mail else 0.85, metal=0.45 if mail else 0.0)
    s.add((lambda P: F.torso(P) + 0.02 * sstep(0.0, 0.016, cover(P))) if cover else F.torso)
    F.bind_torso(s)
    arm = F.piece("sleeves", sl, 900, 0.007, facets=46 if long_ else 28, sym=True, paint=pt, rough=s.rough, metal=s.metal) if sl != col else s
    trim = F.piece("cuffs", mix(sl, "#ffffff", 0.18) if not mail else "#6f7a88", 260, 0.006, facets=11, sym=True)
    r = 0.6 + 0.4 * F.b
    for sx, sd in SIDES:
        a, b, w = F.J[f"upperarm_{sd}"], F.J[f"forearm_{sd}"], F.J[f"hand_{sd}"]; d = unit(b - a); d2 = unit(w - b)
        k = 0.88 if F.fem else 1.0
        arm.add(cone(a + d * 0.01, b - d * 0.012, 0.058 * r * k, 0.056 * r * k), f"upperarm_{sd}", 0.035)
        band = lambda P, c, d, R, h: smax(np.linalg.norm((P - c) - ((P - c) @ d)[:, None] * d, axis=1) - R, np.abs((P - c) @ d) - h, 0.004)
        if long_:
            wide = o.get("wide_sleeve", 0.0)
            arm.add(cone(b, w - d2 * 0.018, 0.053 * r * k, (0.047 + 0.03 * wide) * r * k), f"forearm_{sd}", 0.03)
            trim.add(lambda P, c=w - d2 * 0.022, d=d2, R=(0.05 + 0.03 * wide) * r * k: band(P, c, d, R, 0.015), f"forearm_{sd}")
        else:
            arm.add(ell(b - d * 0.03 + V3(sx * 0.006, 0, -0.004), (0.064 * r * k, 0.04, 0.062 * r * k), rot(0, 0, sx * 24)), f"upperarm_{sd}", 0.02)
            trim.add(lambda P, c=b + d * 0.01, d=d, R=0.066 * r * k: band(P, c, d, R, 0.02), f"upperarm_{sd}")
    if seg:                                                                # banded armour
        def plates(P, N, c):
            y = (P[:, 1] * 21) % 1.0
            return c * (1 - 0.45 * np.exp(-((y - 0.5) / 0.08) ** 2))[:, None]
        pl = F.piece("plates", "#b9a77c" if o.get("shirt") == C.RED and "crest_helmet" in F.wear else "#8b3b33" if "katana" in F.wear else "#9aa4b0", 900, 0.007, facets=56, sym=True, rough=0.4, metal=0.5, paint=plates)
        pl.add(lambda P: F.torso(P) - 0.02 - 0.006 * np.cos(P[:, 1] * 21 * TAU))
        pl.keep(lambda P: np.maximum(0.6 - P[:, 1], P[:, 1] - 0.89), 0.006)
        F.bind_torso(pl)
        for sx, sd in SIDES:
            a = F.J[f"upperarm_{sd}"]
            for i in range(3):
                F.gear.add(plate([a + V3(sx * (0.005 + 0.024 * i), 0.055 - 0.035 * i, z) for z in (-0.065, 0.065)] + [a + V3(sx * (0.06 + 0.02 * i), 0.026 - 0.04 * i, z) for z in (-0.07, 0.07)], (sx * 0.4, 0.9, 0), 0.012),
                           f"upperarm_{sd}", col=hexa(C.RED) if "katana" in F.wear else "#9aa4b0", rough=0.4, metal=0.4)


def arms(F):
    o = F.opt; long_ = o.get("long_sleeve", True); gl = o.get("gloves")

    def pt(P, N, col):
        if o.get("bandage"):
            return wrap(P, col)
        k = np.exp(-((P[:, 1] - 0.455) / 0.028) ** 2)[:, None] * 0.28
        return col * (1 - k) + (col * (1.0, 0.7, 0.6)) * k
    a_ = F.piece("arms", "skin" if gl is None else hexa(gl), 1150, 0.0055, rough=0.7, paint=pt if gl is None else None, facets=74 if not long_ else 52, sym=True)
    r = 0.55 + 0.45 * F.b; r = r * (0.88 if F.fem else 1)
    for sx, s in SIDES:
        e, w = F.J[f"forearm_{s}"], F.J[f"hand_{s}"]; fa, hd = f"forearm_{s}", f"hand_{s}"
        mid = e + (w - e) * 0.42 + V3(sx * 0.004, 0, 0)
        if long_:
            a_.add(cone(mid, w, 0.03 * r, 0.031 * r), fa, 0.02)
        else:
            a_.add(cone(e, mid, 0.034 * r, 0.045 * r), fa, 0.02).add(cone(mid, w, 0.045 * r, 0.031 * r), fa, 0.02)
        k = 0.88 if F.fem else 1.0
        q = F.palm[s] = w + V3(sx * 0.012, -0.052, 0.012)
        a_.add(ell(q, (0.03 * k, 0.046 * k, 0.045 * k), rot(-8, 0, sx * 12)), hd, 0.02)
        for dz, L in ((0.034, 0.045), (0.006, 0.052), (-0.022, 0.044)):
            p = q + V3(sx * 0.008, -0.03, dz * k)
            p2 = p + V3(-sx * 0.002, -L * 0.62, 0.004); p3 = p2 + V3(-sx * 0.02, -L * 0.4, 0.004)
            a_.add(tube([p, p2, p3], [0.0175 * k, 0.0175 * k, 0.0155 * k]), hd, 0.007)
        a_.add(tube([q + V3(-sx * 0.004, 0.018, 0.034), q + V3(-sx * 0.016, 0.0, 0.058), q + V3(-sx * 0.024, -0.026, 0.066)], [0.018 * k, 0.018 * k, 0.0155 * k]), hd, 0.012)


def legs(F, skirt_y):
    """Trousers (long, knee, shorts) or bare legs, then boots, shoes, sandals or bare feet."""
    o = F.opt; kind = o.get("trousers", "long"); col = hexa(o.get("pants", C.TRIM)); hidden = skirt_y is not None and skirt_y < 0.16
    shoe = o.get("shoe_kind", "boot" if "boots" in o else "shoe"); r = 0.6 + 0.4 * F.b; r *= 0.92 if F.fem else 1
    if skirt_y is not None and "pants" not in o:
        kind = "bare"
    pt = (lambda P, N, c: wrap(P, c)) if o.get("bandage") else None
    cut_y = {"long": 0.2 if shoe == "boot" else 0.1, "knee": 0.26, "shorts": 0.36, "bare": 0.42}[kind]
    if not hidden:
        t = F.piece("trousers", "skin" if kind == "bare" and False else col, 950, 0.007, facets=32 if kind == "long" else 24, sym=True, uv=1.1, paint=pt)
        w = 0.6 * (F.b - 1) + 1
        t.add(ell((0, 0.55, 0.004), ((0.142 + 0.008 * F.belly) * w, 0.075, 0.116 * w)), "hips")
        for sx, s in SIDES:
            a, b, c = F.J[f"thigh_{s}"], F.J[f"shin_{s}"], F.J[f"foot_{s}"]
            m = lambda y, a=a, b=b, c=c: a + (b - a) * ((a[1] - y) / (a[1] - b[1])) if y >= b[1] else b + (c - b) * ((b[1] - y) / (b[1] - c[1]))
            t.add(ell(a + V3(0, -0.05, -0.028), (0.066 * r, 0.08, 0.066 * r)), f"thigh_{s}", 0.04)
            e = m(max(cut_y, b[1]))
            t.add(cone(a + V3(0, 0.02, 0), e, 0.077 * r, (0.058 if kind == "long" else 0.068) * r), f"thigh_{s}", 0.03)
            if cut_y < b[1]:
                e2 = m(cut_y + 0.015)
                t.add(cone(b, e2, 0.058 * r, (0.066 if shoe == "boot" else 0.06) * r), f"shin_{s}", 0.02)
                if shoe == "boot" and kind == "long":
                    t.add(ell(e2 + V3(0, 0.006, -0.004), (0.073 * r, 0.034, 0.073 * r)), f"shin_{s}", 0.025)
        t.cut(box((0, 0.36, 0), (0.0045, 0.115, 0.2), 0.004), 0.02)
        if kind != "long":
            t.cut(lambda P: P[:, 1] - cut_y, 0.006)
    need_skin = kind != "long" or shoe in ("sandal", "bare")
    if need_skin:
        sk = F.piece("calves", "skin", 900, 0.007, facets=60 if shoe in ("sandal", "bare") else 26, sym=True, rough=0.7, paint=pt)
        for sx, s in SIDES:
            a, b, c = F.J[f"thigh_{s}"], F.J[f"shin_{s}"], F.J[f"foot_{s}"]
            if not hidden:
                sk.add(cone(a, b, 0.058 * r, 0.046 * r), f"thigh_{s}", 0.02).add(ell(b + V3(0, 0.004, 0.006), (0.046 * r, 0.04, 0.046 * r)), f"shin_{s}", 0.02)
            sk.add(cone(b + V3(0, -0.05, -0.012), V3(c[0], 0.1, -0.01), 0.05 * r, 0.036 * r), f"shin_{s}", 0.03)
            if shoe in ("sandal", "bare"):
                R = rot(0, sx * 9, 0); at = lambda dx, y, dz: V3(c[0], 0, 0) + R @ V3(sx * dx, y, dz)
                sk.add(cone(at(0, 0.055, -0.018), at(0.003, 0.04, 0.075), 0.036, 0.034), f"foot_{s}", 0.03)
                for i, (dx, rr) in enumerate(((-0.026, 0.0215), (-0.002, 0.0185), (0.02, 0.0175), (0.039, 0.016))):
                    sk.add(ell(at(dx, 0.03, 0.112 - 0.006 * i), (rr, 0.017, 0.023)), f"foot_{s}", 0.007)
                if shoe == "bare":
                    continue
        sk.cut(lambda P: P[:, 1] - 0.012)
    if shoe == "bare":
        return
    bc = hexa(o.get("boots", o.get("shoes", C.TRIM_DARK)))
    sole = mix(bc, "#1d130e", 0.55)
    sl = F.piece("soles", sole if shoe != "sandal" else bc, 300, 0.007, rough=0.8, uv=0.6, facets=18, sym=True)
    bt = F.piece("boots", bc, 1000, 0.0065, rough=0.6 if not o.get("boots") in (C.METAL, C.STONE_LIGHT) else 0.4, metal=0.45 if o.get("boots") in (C.METAL, C.STONE_LIGHT) else 0, facets=34, sym=True)
    w = 0.86 if F.fem else 1.0
    for sx, s in SIDES:
        c = F.J[f"foot_{s}"]; x = c[0]; R = rot(0, sx * 9, 0); ft, sh = f"foot_{s}", f"shin_{s}"
        at = lambda dx, y, dz: V3(x, 0, 0) + R @ V3(sx * dx, y, dz)
        sl.add(lambda P, a=at(0, 0, -0.022), b=at(0.004, 0, 0.09): smax(cone(a, b, 0.058 * w, 0.066 * w)(P * (1, 0, 1)), np.abs(P[:, 1] - 0.0125) - 0.0135, 0.008), ft)
        if shoe == "sandal":
            bt.add(tube([at(-0.045, 0.02, 0.05), at(0.0, 0.074, 0.058), at(0.048, 0.02, 0.05)], [0.011] * 3), ft)
            bt.add(ring(at(0, 0.09, -0.012), 0.043 * r, 0.009, (0, 1, 0.1), rh=0.013), ft)
            bt.add(tube([at(0, 0.088, 0.03), at(0, 0.075, 0.055)], [0.01, 0.01]), ft)
            continue
        if shoe == "boot":
            bt.add(cone((x, 0.2, -0.006), (x, 0.1, -0.012), 0.062 * r, 0.053 * w), sh, 0.02)
        else:
            bt.add(cone((x, 0.115, -0.012), (x, 0.08, -0.014), 0.044 * w, 0.05 * w), ft, 0.02)
        bt.add(cone(at(0, 0.076, -0.018), at(0.003, 0.062, 0.075), 0.053 * w, 0.05 * w), ft, 0.03)
        bt.add(ell(at(0.004, 0.064, 0.094), (0.058 * w, 0.05, 0.056), R), ft, 0.025)
        if shoe == "boot":
            bt.add(ring((x, 0.196, -0.006), 0.062 * r, 0.016, (0, 1, 0), rh=0.027), sh, 0.004)
    if shoe != "sandal":
        bt.cut(lambda P: P[:, 1] - 0.022)


def hem_paint(edge, trim, w=0.0125):
    def f(P, N, col):
        e = edge(P)
        col = col * (1 - 0.35 * np.exp(-((e - w - 0.01) / 0.0016) ** 2))[:, None]
        t = (1 - sstep(w, w + 0.003, e))[:, None]
        return col * (1 - t) + rgb(trim) * t
    return f


def clothes(F):
    """Everything over shirt and trousers. Returns the hem height of a skirt (or None)."""
    o, W = F.opt, F.wear; J = F.J; G = F.gear
    skirt_y = None
    # ---- vest and jacket: a second body with an opening
    for k in ("vest", "jacket", "hivis"):
        if k not in W:
            continue
        col = hexa(W[k][1]) if len(W[k]) > 1 else "#f07a26"; jacket = k == "jacket"
        holes = [cone(J[f"upperarm_{s}"] + V3(-sx * 0.004, 0.012, 0), J[f"upperarm_{s}"] + V3(sx * 0.12, -0.06, 0), 0.062, 0.086) for sx, s in SIDES]
        neck = ell((0, 0.955, -0.005), (0.08, 0.066, 0.08)); y0 = 0.618 if not jacket else 0.575

        def opening(P, wide=1.35 if F.belly else 1.0):
            w = 0.028 * wide + 0.075 * sstep(0.7, 0.9, P[:, 1]) + 0.02 * sstep(0.68, 0.58, P[:, 1])
            return np.where(P[:, 2] > 0, np.abs(P[:, 0]) - w, 0.2)

        def edge(P, holes=holes, neck=neck, y0=y0):
            return np.minimum.reduce([opening(P), P[:, 1] - y0, neck(P)] + ([h(P) for h in holes]))
        F.cover = edge
        fur = W[k][1] == C.HAIR_GREY if len(W[k]) > 1 else False
        trim = {"vest": mix(col, "#f0c25a", 0.72) if not fur else mix(col, "#ffffff", 0.35), "jacket": mix(col, "#ffffff", 0.12), "hivis": "#ffe45c"}[k]
        paint = hem_paint(edge, trim, 0.009 if jacket else 0.01)
        if k == "hivis":
            base = paint

            def paint(P, N, c, base=base):
                c = base(P, N, c); y = P[:, 1]
                s = (np.abs(y - 0.68) < 0.014) | ((np.abs(np.abs(P[:, 0]) - 0.095) < 0.013) & (y > 0.68))
                return np.where(s[:, None], rgb("#fff3a0"), c)
        v = F.piece(k, col, 1150, 0.006, rough=0.75, paint=paint, uv=1.3, facets=int(66 * (0.5 + 0.5 * F.b) + (16 if k == "hivis" else 0)), sym=True, snap=0.009, density=3.4)
        v.add(lambda P: F.torso(P) - (0.023 if not fur else 0.034)); v.keep(lambda P: -edge(P), 0.004)
        F.bind_torso(v, jacket)
        for y in (0.735, 0.69, 0.645):
            G.add(gem((0.056 * (1.3 if F.belly else 1), y, F.tz(y, 0.05) + 0.029), (0.0105, 0.0105, 0.006)), "chest" if y > 0.7 else "spine", col="#e8b445", rough=0.35, metal=0.5)
        if jacket:                                       # sleeves of the jacket: recolour the shirt's
            o["_sleeve"] = col
            for sx, _ in SIDES:                          # lapels
                z = F.tz(0.85, sx * 0.06)
                G.add(plate([(sx * 0.034, 0.77, F.tz(0.77, sx * 0.034) + 0.024), (sx * 0.1, 0.87, F.tz(0.87, sx * 0.1) + 0.03), (sx * 0.062, 0.92, z + 0.012), (sx * 0.045, 0.9, z + 0.02)], (sx * 0.1, 0, 1), 0.012), "chest", col=mix(col, "#ffffff", 0.08))
    # ---- skirts and robes
    if "skirt" in W:
        w_ = W["skirt"]; L = w_[2] if len(w_) > 2 else 0.75; col = hexa(w_[1])
        f, y1 = F.drape(0.6, L, 1.0 if not F.fem else 1.18); skirt_y = y1
        trim = mix(col, "#ffffff", 0.22) if sum(rgb(col)) < 1.9 else mix(col, "#a07a4a", 0.35)
        reed = w_[1] == C.REED

        def paint(P, N, c):
            t = (1 - sstep(0.026, 0.03, P[:, 1] - y1))[:, None]
            c = c * (1 - 0.13 * (0.5 - 0.5 * np.cos(np.arctan2(P[:, 0], P[:, 2]) * 7 + 0.4)))[:, None]
            if reed:
                return c * (1 - 0.3 * (np.cos(np.arctan2(P[:, 0], P[:, 2]) * 30) > 0.5))[:, None]
            return c * (1 - t) + rgb(trim) * t
        s = F.piece("skirt", col, 900, 0.008, facets=52, paint=paint, density=3.0)
        s.add(f); s.keep(lambda P: np.maximum(P[:, 1] - 0.63, y1 - P[:, 1]), 0.006)
        F.bind_drape(s, y1); F.skirt = f
        if o.get("sleeve", o.get("shirt")) == o.get("shirt") and L > 0.8:
            o.setdefault("wide_sleeve", 0.9)
    # ---- apron, tabard: panels in front (and back)
    for k in ("apron", "tabard"):
        if k not in W:
            continue
        col = hexa(W[k][1]); leather = W[k][1] == C.TRIM; y1 = 0.27 if k == "apron" else 0.33
        f = F.skirt if F.skirt is not None else F.drape(0.6, 0.6, 0.9)[0]
        if F.skirt is not None and skirt_y is not None:
            y1 = max(y1, skirt_y + 0.06)
        body = lambda P: smin(F.torso(P), np.where(P[:, 1] < 0.62, f(P), 0.3), 0.02)
        top = 0.83 if k == "apron" else 0.93

        def shape(P, k=k, y1=y1, top=top):
            x, y = np.abs(P[:, 0]), P[:, 1]
            hw = np.where(y < 0.6, 0.115, 0.078) if k == "apron" else 0.092 + 0.0 * y
            e = np.minimum.reduce([hw - x, y - y1, top - y])
            return e
        trim = mix(col, "#ffffff", 0.25) if k == "apron" else hexa(C.FLOWER_YELLOW)

        def paint(P, N, c, shape=shape, trim=trim, k=k, col=col):
            e = shape(P); t = (1 - sstep(0.008, 0.011, e))[:, None]
            c = c * (1 - t) + rgb(trim) * t
            if k == "tabard":                            # a simple cross
                q = (np.abs(P[:, 0]) < 0.0125) & (np.abs(P[:, 1] - 0.77) < 0.055) | (np.abs(P[:, 1] - 0.785) < 0.0125) & (np.abs(P[:, 0]) < 0.04)
                c = np.where((q & (P[:, 2] > 0))[:, None], rgb(hexa(C.FLOWER_WHITE)), c)
            elif leather:
                c = c * (1 - 0.3 * np.exp(-((e - 0.017) / 0.0016) ** 2))[:, None]
            return c
        a = F.piece(k, col, 700, 0.007, facets=40 if k == "tabard" else 30, sym=True, paint=paint, uv=1.2, density=3.0)
        th = 0.022 if k == "apron" else 0.026
        a.add(lambda P, th=th: body(P) - th); a.keep(lambda P: -shape(P), 0.004)
        if k == "apron":
            a.keep(lambda P: 0.03 - P[:, 2], 0.004)
        F.bind_torso(a); F.bind_drape(a, y1)
        if k == "apron":
            for sx, _ in SIDES:
                G.add(cyl((sx * 0.066, 0.82, F.tz(0.82, sx * 0.066) + 0.012), (sx * 0.075, 0.925, 0.03), 0.0105, n=5), "chest", col=trim)
    # ---- sash, obi, belt
    if not (o.get("belt", 0) is None):
        wide = "obi" in W; k = "obi" if wide else "sash" if "sash" in W else None
        col = hexa(W[k][1]) if k else hexa(o.get("belt", C.TRIM_DARK)); y = 0.62 if wide else 0.585; h = 0.046 if wide else 0.03 if k else 0.022
        base = F.torso if F.skirt is None else (lambda P: np.minimum(F.torso(P), F.skirt(P)))
        out = 0.03 if any(x in W for x in ("vest", "jacket", "tabard", "apron", "segmented")) and k else 0.02
        if F.cover is not None and not k:
            y = 0.578
        b = F.piece("belt", col, 420, 0.006, rough=0.6, facets=24, sym=True)
        b.add(lambda P: smax(base(P) - out, np.abs(P[:, 1] - y) - h, 0.004), "hips")
        z = front(b.f, 0, y)
        if k and not wide:                               # knot with two tails at his left hip
            x = 0.07; zz = front(b.f, x, y)
            G.add(gem((x, y, zz + 0.004), (0.026, 0.024, 0.02)), "hips", col=col)
            for dx, L in ((0.014, 0.17), (-0.014, 0.13)):
                G.add(lock([(x, y, zz + 0.008), (x + dx, y - L * 0.5, zz + 0.03), (x + dx * 1.7, y - L, zz + 0.03)], 0.024, 0.012, (0, 0, 1), belly=0.7), "hips", col=mix(col, "#000000", 0.08))
        elif wide:
            G.add(brick((0, y, z + 0.002), (0.12, 0.009, 0.006)), "hips", col=mix(col, "#ffffff", 0.35))
            G.add(brick((0, y + 0.005, -0.15), (0.075, 0.05, 0.03)), "spine", col=mix(col, "#ffffff", 0.1))
        elif "apron" not in W:
            for a_, b_ in (((-0.026, -0.021), (0.026, -0.021)), ((-0.026, 0.021), (0.026, 0.021)), ((-0.026, -0.021), (-0.026, 0.021)), ((0.026, -0.021), (0.026, 0.021)), ((0.0, 0.0), (0.024, 0.0))):
                G.add(cyl((a_[0], y + a_[1], z + 0.006), (b_[0], y + b_[1], z + 0.006), 0.0055, n=5), "hips", col="#e8b445", rough=0.32, metal=0.55)
    # ---- cape and backpack
    if "cape" in W:
        col = hexa(W["cape"][1]); royal = "crown" in W
        R = lambda y: 0.155 * (0.6 + 0.4 * F.b) + 0.13 * np.clip(0.93 - y, 0, 1) ** 0.8

        def cape(P):
            y = P[:, 1]; a = np.arctan2(P[:, 0], -P[:, 2])
            r = R(y) * (1 + 0.05 * np.clip((0.9 - y) * 1.6, 0, 1) * np.cos(a * 9))
            return smax((np.hypot(P[:, 0] / 1.08, P[:, 2] * 1.05) - r) * 0.85, P[:, 2] + 0.035 + 0.05 * np.clip(0.9 - y, 0, 1), 0.012)
        y1 = 0.13

        def paint(P, N, c):
            t = (1 - sstep(0.03, 0.034, P[:, 1] - y1))[:, None]
            tr = rgb(hexa(C.FLOWER_WHITE) if royal else mix(col, "#ffffff", 0.18))
            c = c * (1 - 0.16 * (0.5 - 0.5 * np.cos(np.arctan2(P[:, 0], -P[:, 2]) * 9)))[:, None]
            return c * (1 - t) + tr * t
        cp = F.piece("cape", col, 900, 0.009, facets=44, paint=paint, density=3.0)
        cp.add(cape); cp.keep(lambda P: np.maximum(P[:, 1] - 0.925, y1 - P[:, 1]), 0.006)
        cp.bind("chest", ell((0, 0.85, -0.1), (0.2, 0.09, 0.09))).bind("spine", ell((0, 0.68, -0.12), (0.2, 0.06, 0.09))).bind("hips", ell((0, 0.35, -0.16), (0.24, 0.25, 0.1)))
        co = F.piece("collar", "#f3ecdc" if royal else mix(col, "#ffffff", 0.18), 300, 0.006, facets=22)
        co.add(ring((0, 0.918, -0.004), 0.096 * (0.7 + 0.3 * F.b), 0.024, (0, 1, -0.2), (1.15, 1.0), rh=0.028 if not royal else 0.04), "chest")
        G.add(gem((0, 0.885, F.tz(0.87) + 0.035), (0.016, 0.016, 0.01)), "chest", col="#e8b445", rough=0.32, metal=0.55)
    if "backpack" in W:
        col = hexa(W["backpack"][1])
        bp = F.piece("backpack", col, 500, 0.006, facets=34, sym=True, rough=0.7)
        bp.add(box((0, 0.745, -0.18), (0.105, 0.115, 0.062), 0.03), "chest").add(box((0, 0.7, -0.24), (0.07, 0.05, 0.03), 0.014), "chest")
        fl = F.piece("flap", mix(col, "#000000", 0.18), 300, 0.006, facets=20, sym=True, rough=0.7)
        fl.add(box((0, 0.845, -0.185), (0.112, 0.034, 0.07), 0.02), "chest")
        roll = F.piece("roll", mix(col, "#f3e6c4", 0.6), 300, 0.006, facets=20)
        roll.add(cone((-0.1, 0.905, -0.18), (0.1, 0.905, -0.18), 0.036, 0.036), "chest")
        for sx, _ in SIDES:
            G.add(brick((sx * 0.05, 0.8, -0.258), (0.012, 0.045, 0.006)), "chest", col=mix(col, "#000000", 0.35))
            q = [(sx * 0.082, 0.925, -0.09), (sx * 0.086, 0.915, 0.05), (sx * 0.092, 0.84, F.tz(0.84, sx * 0.092) + 0.012), (sx * 0.112, 0.72, F.tz(0.72, sx * 0.112) + 0.01), (sx * 0.14, 0.66, -0.02)]
            for a, b in zip(q[:-1], q[1:]):
                G.add(cyl(a, b, 0.013, n=5), "chest", col=mix(col, "#000000", 0.25))
    if ("obi" in W and "segmented" not in W) or "scholar_hat" in W or (o.get("hair_style") == "bald" and "staff" in W and "sash" in W and "skirt" in W):
        c0 = hexa(o.get("shirt", C.CLOTH)); collar(F, c0, mix(c0, "#ffffff", 0.62))
    if "skirt" in W and "scroll" in W and "scholar_hat" not in W:         # toga: a thrown-over cloth
        c0 = hexa(W["skirt"][1])
        tg = F.piece("toga", mix(c0, "#d9c7a0", 0.14), 600, 0.007, facets=34, density=3.0,
                     paint=lambda P, N, c: np.where((np.abs(((P[:, 0] - 0.09) * 0.72 + (0.88 - P[:, 1]) * 0.7)) > 0.062)[:, None], rgb(hexa(W["sash"][1] if "sash" in W else C.RED)), c))
        tg.add(lambda P: smax(np.minimum(F.torso(P), F.skirt(P)) - 0.024, np.abs((P[:, 0] - 0.09) * 0.72 + (0.88 - P[:, 1]) * 0.7 * np.where(P[:, 2] > 0, 1, 1)) - 0.075, 0.006))
        F.bind_torso(tg)
    return skirt_y


def collar(F, col, trim):
    """Crossed collar of robes and kimonos: two folded bands that meet above the belt."""
    G = F.gear
    for sx, c, up in ((-1, trim, 0.0), (1, trim, 0.007)):              # his left side lies on top
        q = [V3(sx * 0.07, 0.925, 0.012), V3(sx * 0.062, 0.89, 0.0), V3(sx * 0.028, 0.8, 0.0), V3(-sx * 0.035, 0.68, 0.0)]
        for p in q[1:]:
            p[2] = F.tz(p[1], p[0]) + 0.007 + up
        for a, b in zip(q[:-1], q[1:]):
            d = unit(b - a); s = unit(np.cross(d, V3(0, 0, 1))) * 0.02
            G.add(plate([a - s, a + s, b + s * 0.95 + d * 0.004, b - s * 0.95 + d * 0.004], (0, 0, 1), 0.012), "chest", col=c)


def o_hair(F):
    return F.opt.get("hair_style", "short") not in ("bald", "none")


# ------------------------------------------------------------------ on the head
def hats(F):
    W = F.wear; G = F.gear; T = rot(-6, 0, 0)
    lath = lambda prof, col, n=11, y=0.0, z=-0.012, sz=1.05, **k: [G.add(drum(V3(0, y + a[1], z), a[0], b[0], b[1] - a[1], n, sz), "head", col=col, **k) for a, b in zip(prof[:-1], prof[1:]) if b[1] > a[1] + 1e-6]
    straw, rim = "#e2b565", "#c99647"
    if "straw_hat" in W:
        lath([(0.27, 1.2), (0.265, 1.216)], rim); lath([(0.2, 1.216), (0.17, 1.235)], straw); lath([(0.168, 1.225), (0.162, 1.262)], hexa(W["straw_hat"][1])); lath([(0.16, 1.262), (0.148, 1.33), (0.1, 1.365)], straw)
    if "kasa" in W:
        lath([(0.31, 1.185), (0.305, 1.2)], rim, 12); lath([(0.3, 1.2), (0.17, 1.29), (0.02, 1.375)], straw, 12)
    for k in ("helmet", "crest_helmet", "helmet_work"):
        if k not in W:
            continue
        work = k == "helmet_work"; col = "#f2b52e" if work else hexa(C.TRIM_DARK) if F.opt.get("glow") and F.opt.get("shirt") == C.TRIM_DARK else "#c9a24a" if k == "crest_helmet" else "#aeb7c2"
        r, m = (0.6, 0.0) if work else (0.38, 0.55)
        lift = 0.02 if work else 0.0
        h = F.piece("helmet", col, 700, 0.007, facets=30, sym=True, rough=r, metal=m)
        h.add(ell((0, 1.14 + lift, -0.012), (0.188, 0.185, 0.18)), "head")
        y0 = 1.175 if work else 1.1
        if work:
            h.cut(lambda P: P[:, 1] - y0, 0.006)
        else:                                            # face opening with cheek guards
            h.cut(box((0, 1.0, 0.16), (0.105, 0.165, 0.16), 0.03), 0.008); h.cut(lambda P: P[:, 1] - (1.0 + 0.02 * (P[:, 2] < 0)), 0.006)
        band = mix(col, "#2a2f38", 0.35)
        if work:
            G.add(drum((0, y0 - 0.008, 0.012), 0.205, 0.198, 0.016, 12, 1.12), "head", col=mix(col, "#ffffff", 0.15))
            G.add(cyl((0, 1.35, 0.06), (0, 1.35, -0.1), 0.02, n=6), "head", col=mix(col, "#ffffff", 0.2))
        else:
            G.add(brick((0, 1.12, front(h.f, 0, 1.2) + 0.0), (0.014, 0.075, 0.012)), "head", col=band, rough=r, metal=m)
            for a in range(5):
                q = (a - 2) * 0.55
                G.add(gem((math.sin(q) * 0.172, 1.185, math.cos(q) * 0.172 - 0.012), (0.011, 0.011, 0.011)), "head", col=mix(col, "#ffffff", 0.3), rough=r, metal=m)
        if k == "crest_helmet":
            c_ = hexa(W[k][1])
            for i in range(9):
                a = -0.95 + i * 0.32; d = V3(0, math.cos(a), -math.sin(a)); p = V3(0, 1.14, -0.012) + d * 0.18
                G.add(lock([p - d * 0.02, p + d * 0.05, p + d * 0.105 + V3(0, 0, -0.03)], 0.034, 0.03, (1, 0, 0), belly=0.6), "head", col=c_ if i % 2 else mix(c_, "#000000", 0.12))
        elif k == "helmet" and F.opt.get("beard") == "long":                                  # viking horns
            for sx, _ in SIDES:
                G.add(lock([(sx * 0.15, 1.2, 0), (sx * 0.25, 1.24, 0.01), (sx * 0.28, 1.38, 0.02)], 0.036, 0.034, (0, 0.3, 1), belly=0.12, tip=0.1), "head", col="#f0e2c0")
    if "turban" in W:
        col = hexa(W["turban"][1])
        t = F.piece("turban", col, 700, 0.007, facets=54)
        t.add(ell((0, 1.245, -0.012), (0.155, 0.1, 0.155)), "head").add(ell((0, 1.31, -0.016), (0.115, 0.075, 0.115)), "head", 0.02)
        for i in range(4):
            t.add(ring((0, 1.2 + 0.032 * i, -0.01), 0.155 - 0.02 * i, 0.034, (math.sin(i * 1.7) * 0.22, 1, 0.12 * (-1) ** i), rh=0.03), "head", 0.004)
        z = front(t.f, 0, 1.235)
        G.add(gem((0, 1.235, z + 0.003), (0.02, 0.024, 0.012)), "head", col="#2bb3a3", rough=0.25)
        G.add(lock([(0, 1.25, z), (0, 1.33, z + 0.012), (0.01, 1.4, z - 0.02)], 0.024, 0.01, (0, 0, 1), belly=0.6), "head", col="#f2c53d")
    for k in ("hood", "headscarf"):
        if k not in W:
            continue
        col = hexa(W[k][1]); hood = k == "hood"
        h = F.piece(k, col, 1000, 0.007, facets=44, sym=True, paint=lambda P, N, c: c)
        h.add(ell((0, 1.135, -0.02), (0.178, 0.182, 0.176)), "head")
        h.add(ell((0, 1.02, -0.02), (0.155, 0.1, 0.14)), "head", 0.05)
        if hood:
            h.add(lock([(0, 1.26, -0.06), (0, 1.29, -0.16), (0, 1.22, -0.25)], 0.09, 0.075, (0, 1, 0), belly=0.2), "head", 0.05)
        h.shards = False
        h.add(cone((0, 0.94, -0.01), (0, 0.885, -0.005), 0.11, 0.165 if hood else 0.135, flat=((0, 0, 1), 0.82)), "chest", 0.04)
        h.cut(ell((0, 1.09, 0.17), (0.118, 0.135, 0.17)), 0.012)
        h.cut(lambda P: P[:, 1] - 0.83, 0.01)
        if not hood:
            G.add(gem((0, 0.93, 0.115), (0.026, 0.022, 0.02)), "chest", col=mix(col, "#000000", 0.12))
    if "veil" in W:
        col = hexa(W["veil"][1])
        v = F.piece("veil", col, 400, 0.006, facets=22, sym=True)
        v.add(lambda P: F.face(P) - 0.014, "head"); v.keep(lambda P: np.maximum(np.maximum(P[:, 1] - 1.066, 0.95 - P[:, 1]), 0.0 - P[:, 2]), 0.006)
    if "crown" in W:
        lath([(0.158, 1.215), (0.162, 1.262)], "#efb938", 10, rough=0.28, metal=0.7)
        for i in range(8):
            a = TAU * i / 8; d = V3(math.sin(a), 0, math.cos(a) * 1.05); t = V3(math.cos(a), 0, -math.sin(a)); p = d * 0.156 + V3(0, 1.26, -0.012)
            G.add(plate([p - t * 0.034, p + t * 0.034, p + V3(0, 0.062, 0) + d * 0.012], d, 0.012), "head", col="#efb938", rough=0.28, metal=0.7)
            G.add(gem(p + V3(0, 0.066, 0) + d * 0.02, (0.012, 0.012, 0.012)), "head", col="#d8433c" if i % 2 else "#3a8fa6", rough=0.25)
        G.add(gem((0, 1.24, 0.163), (0.017, 0.017, 0.01)), "head", col="#d8433c", rough=0.2)
    if "wizard_hat" in W:
        col = hexa(W["wizard_hat"][1])
        lath([(0.275, 1.2), (0.268, 1.216)], mix(col, "#000000", 0.12), 12); lath([(0.17, 1.214), (0.163, 1.256)], hexa(C.FLOWER_YELLOW), 12)
        w = F.piece("wizard", col, 600, 0.007, facets=30, paint=lambda P, N, c: np.where(((np.sin(P[:, 0] * 60) * np.sin(P[:, 1] * 52 + 1) * np.sin(P[:, 2] * 60 + 0.8)) > 0.62)[:, None], rgb("#f2c53d"), c))
        w.add(tube([(0, 1.24, -0.012), (0, 1.37, -0.02), (0.01, 1.49, -0.06), (0.03, 1.55, -0.15)], [0.155, 0.1, 0.055, 0.02]), "head"); w.cut(lambda P: P[:, 1] - 1.245)
        w.shards = False
    if "cap" in W:
        col = hexa(W["cap"][1]); police = W["cap"][1] == C.TRIM_DARK
        c_ = F.piece("cap", col, 500, 0.007, facets=26, sym=True)
        c_.add(ell((0, 1.205, -0.014), (0.172, 0.125 if not police else 0.1, 0.172)), "head"); c_.cut(lambda P: P[:, 1] - 1.19, 0.006)
        G.add(drum((0, 1.176, -0.012), 0.168, 0.17, 0.03, 12, 1.03), "head", col=mix(col, "#000000", 0.25))
        G.add(plate([(-0.12, 1.19, 0.1), (0.12, 1.19, 0.1), (0.085, 1.172, 0.225), (-0.085, 1.172, 0.225)], (0, 1, 0.1), 0.014), "head", col=mix(col, "#000000", 0.35))
        if police:
            G.add(plate([(0, 1.265, 0.15), (0.026, 1.245, 0.155), (0.018, 1.212, 0.162), (-0.018, 1.212, 0.162), (-0.026, 1.245, 0.155)], (0, 0.2, 1), 0.012), "head", col="#efb938", rough=0.3, metal=0.6)
        else:
            G.add(lock([(0.15, 1.2, 0.03), (0.2, 1.29, -0.02), (0.18, 1.4, -0.12)], 0.026, 0.01, (1, 0, 0.3), belly=0.55), "head", col="#f3ecdc")
    if "scholar_hat" in W:
        lath([(0.162, 1.2), (0.15, 1.33)], "#3b3330", 8); G.add(brick((0, 1.345, -0.012), (0.15, 0.013, 0.13)), "head", col="#2f2826")
        for sx, _ in SIDES:
            G.add(brick((sx * 0.25, 1.3, -0.07), (0.1, 0.017, 0.009), rot(0, 0, sx * -6)), "head", col="#2f2826")
    if "headband" in W:
        col = hexa(W["headband"][1])
        b = F.piece("headband", col, 300, 0.006, facets=22, sym=True)
        b.add(ring((0, 1.205, -0.012), 0.152 if o_hair(F) else 0.126, 0.018, (0, 1, 0.12), (1, 1.02), rh=0.019), "head")
        if W["headband"][1] in (C.FLOWER_WHITE,):
            pass
        elif "skirt" in W:                               # a blossom over his left temple
            for i in range(5):
                a = TAU * i / 5
                G.add(gem((0.125 + math.cos(a) * 0.0, 1.215 + math.sin(a) * 0.024, 0.095 + math.cos(a) * 0.024), (0.013, 0.017, 0.017)), "head", col="#e2574c")
            G.add(gem((0.138, 1.215, 0.1), (0.01, 0.01, 0.01)), "head", col="#ffd45c")


# ------------------------------------------------------------------ in the hands
def gear(F):
    W = F.wear; G = F.gear; wood, dark, steel, gold = "#a3703f", "#6b452b", "#c5ced8", "#e3ac38"
    R, L = F.palm["r"], F.palm["l"]
    gr = R + V3(0.012, -0.05, 0.012); gl = L + V3(-0.012, -0.05, 0.012)           # where the fists close
    M = dict(rough=0.32, metal=0.6)
    add = lambda f, bone="hand_r", col=wood, **k: G.add(f, bone, col=col, **k)

    def pole(x, y0, y1, r=0.0135, bone="hand_r", col=wood, z=None):
        add(cyl((x, y0, gr[2] if z is None else z), (x, y1, gr[2] if z is None else z), r, n=6), bone, col)
    ybot = 0.53 + (0.02 - 0.53) / 1.26 * 1.0                                       # the ground after the hands have been scaled

    def blade(name, length, w, col=steel, curve=0.0, tip=0.12, guard=0.05, gcol=gold):
        d = unit(V3(0, 0.34, 1)); u = V3(0, 1, -0.34); u = unit(u)
        add(cyl(gr - d * 0.05, gr + d * 0.05, 0.0135, n=6), col=dark)
        add(gem(gr - d * 0.062, (0.018, 0.018, 0.018)), col=gcol, **M)
        add(brick(gr + d * 0.058, (0.014, guard, 0.011), np.stack([V3(1, 0, 0), u, np.cross(V3(1, 0, 0), u)], 1)), col=gcol, **M)
        p = [gr + d * 0.06, gr + d * (0.06 + length * 0.5) + u * curve, gr + d * (0.06 + length)]
        g = lock(p, w, 0.011, (1, 0, 0), belly=0.72, tip=tip); base = g.blade
        g.blade = lambda: base((0.0, 0.8))
        add(g, col=col, **M)
    if "sword" in W:
        blade("sword", 0.42, 0.03)
    if "gladius" in W:
        blade("gladius", 0.28, 0.034, guard=0.036)
    if "dagger" in W:
        blade("dagger", 0.17, 0.021, guard=0.03)
    if "katana" in W:
        blade("katana", 0.42, 0.019, curve=-0.02, guard=0.026, gcol="#3a2c26")
        add(cyl((0.135, 0.6, 0.06), (0.17, 0.47, -0.26), 0.016, 0.012, n=6), "hips", "#3a2622")
    if "club" in W:
        d = unit(V3(0, 0.45, 1)); add(cyl(gr - d * 0.07, gr + d * 0.16, 0.014, 0.02, n=6), col=dark); add(cyl(gr + d * 0.14, gr + d * 0.36, 0.028, 0.048, n=7), col=wood); add(cyl(gr + d * 0.36, gr + d * 0.39, 0.048, 0.03, n=7), col=mix(wood, "#ffffff", 0.15))
        for i in range(7):
            a = i * 2.4; o_ = V3(math.cos(a), math.sin(a) * 0.9, -math.sin(a) * 0.4); p = gr + d * (0.2 + 0.024 * i) + unit(o_) * 0.036
            add(cyl(p, p + unit(o_) * 0.03, 0.01, 0.001, n=4), col=steel, **M)
    if "spear" in W:
        pole(gr[0], ybot, 1.12, 0.012); add(lock([(gr[0], 1.1, gr[2]), (gr[0], 1.17, gr[2]), (gr[0], 1.29, gr[2])], 0.034, 0.013, (0, 0, 1), belly=0.3), col=steel, **M)
        add(cyl((gr[0], 1.06, gr[2]), (gr[0], 1.11, gr[2]), 0.018, n=6), col=hexa(C.RED))
    if "staff" in W:
        c = W["staff"][1]; col = hexa(c); top = 1.05
        pole(gr[0], ybot, top, 0.0155, col=dark if c != C.FLOWER_YELLOW else gold)
        if c == C.WOOD:                                                    # a crook
            for a, b in ((0, 1), (1, 2), (2, 3), (3, 4)):
                q = lambda t: V3(gr[0], top + 0.05 * math.sin(t * 0.85), gr[2] + 0.05 - 0.05 * math.cos(t * 0.85))
                add(cyl(q(a), q(b), 0.0145, n=6), col=dark)
        else:
            add(gem((gr[0], top + 0.05, gr[2]), (0.042, 0.046, 0.042)), col=mix(col, "#ffffff", 0.25), rough=0.2)
            for i in range(4):
                a = TAU * i / 4 + 0.4; e = V3(math.cos(a), 0, math.sin(a)); p = V3(gr[0], top - 0.03, gr[2])
                add(lock([p, p + e * 0.055 + V3(0, 0.05, 0), p + e * 0.03 + V3(0, 0.13, 0)], 0.013, 0.012, e, belly=0.3), col=gold if c != C.LAVA else "#3a2c26")
    if "pitchfork" in W:
        pole(gr[0], ybot, 0.98, 0.013); add(cyl((gr[0], 0.98, gr[2] - 0.075), (gr[0], 0.98, gr[2] + 0.075), 0.012, n=5), col="#77818e", **M)
        for dz in (-0.07, 0.0, 0.07):
            add(cyl((gr[0], 0.98, gr[2] + dz), (gr[0], 1.17, gr[2] + dz), 0.0105, 0.004, n=5), col="#8d97a3", **M)
    if "broom" in W:
        pole(gr[0], 0.3, 1.02, 0.013); add(cyl((gr[0], 0.29, gr[2]), (gr[0], 0.34, gr[2]), 0.034, 0.02, n=7), col=hexa(C.RED))
        for i in range(6):
            a = TAU * i / 6; e = V3(math.cos(a) * 1.3, 0, math.sin(a) * 0.7)
            add(cyl(V3(gr[0], 0.3, gr[2]) + e * 0.014, V3(gr[0], ybot + 0.01, gr[2]) + e * 0.05, 0.017, 0.026, n=5), col="#dcb067" if i % 2 else "#c99647")
    if "hammer" in W:
        d = unit(V3(0, 0.3, 1)); add(cyl(gr - d * 0.08, gr + d * 0.2, 0.0135, n=6), col=wood)
        add(brick(gr + d * 0.2, (0.028, 0.062, 0.03), np.stack([V3(1, 0, 0), unit(V3(0, 1, -0.3)), d], 1)), col="#7d8896", **M)
    if "torch" in W or "lantern" in W and F.opt.get("_l"):
        pass
    if "torch" in W:
        d = unit(V3(0, 1, 0.35)); add(cyl(gr - d * 0.08, gr + d * 0.2, 0.014, 0.022, n=6), col=dark); add(cyl(gr + d * 0.18, gr + d * 0.23, 0.032, 0.034, n=7), col="#4a4038")
        p = gr + d * 0.22
        for i, (r, h, c_) in enumerate(((0.034, 0.12, "#ff7a1a"), (0.026, 0.15, "#ffb02e"), (0.016, 0.1, "#ffe68a"))):
            add(lock([p, p + V3(0.01 * (i - 1), h * 0.55, 0.012), p + V3(-0.012 * (i - 1), h, 0)], r, r, (math.sin(i * 2), 0, math.cos(i * 2)), belly=0.35), col=c_, rough=0.9)
    if "lantern" in W:
        p = gr - V3(0, 0.03, 0); add(cyl(p, p - V3(0, 0.05, 0), 0.007, n=5), col="#4a4038")
        c = p - V3(0, 0.13, 0)
        add(drum(c, 0.036, 0.036, 0.066, 8), col="#ffd777", rough=0.3); add(drum(c - V3(0, 0.018, 0), 0.046, 0.044, 0.018, 8), col="#4a4038"); add(drum(c + V3(0, 0.066, 0), 0.05, 0.012, 0.03, 8), col="#4a4038")
        for i in range(4):
            a = TAU * i / 4 + 0.4; e = V3(math.cos(a), 0, math.sin(a)) * 0.04; add(cyl(c + e, c + e + V3(0, 0.066, 0), 0.0055, n=4), col="#4a4038")
    if "fishing_rod" in W:
        d = unit(V3(0, 0.75, 1)); add(cyl(gr - d * 0.12, gr + d * 0.62, 0.0125, 0.005, n=6), col="#b98348"); t = gr + d * 0.62
        add(cyl(t, t - V3(0, 0.42, -0.03), 0.0022, n=3), col="#f3ecdc"); add(gem(t - V3(0, 0.43, -0.03), (0.018, 0.024, 0.018)), col=hexa(C.RED)); add(drum(gr + d * 0.05 + V3(-0.03, 0, 0), 0.024, 0.024, 0.02, 8, 1, rot(0, 0, 90)), col="#6f7a88", **M)
    if "book" in W:
        c = gl + V3(0.01, 0.012, 0.045); Rm = rot(-20, 0, 0); col = hexa(W["book"][1])
        add(brick(c, (0.017, 0.066, 0.05), Rm), "hand_l", "#f3e6cf"); add(brick(c + V3(0.019, 0, 0), (0.005, 0.072, 0.056), Rm), "hand_l", col); add(brick(c - V3(0.019, 0, 0), (0.005, 0.072, 0.056), Rm), "hand_l", col)
        add(brick(c + V3(0.025, 0.0, 0), (0.002, 0.022, 0.018), Rm), "hand_l", gold)
    if "scroll" in W:
        add(cyl(gl - V3(0, 0.01, 0.07), gl + V3(0, 0.03, 0.12), 0.022, n=8), "hand_l", "#f0dfb8"); add(cyl(gl + V3(0, 0.0, 0.02), gl + V3(0, 0.008, 0.045), 0.0245, n=8), "hand_l", hexa(C.RED))
    if "phone" in W:
        add(brick(gl + V3(0.0, 0.02, 0.05), (0.007, 0.046, 0.026), rot(-35, 0, 0)), "hand_l", "#2b2f3a", rough=0.25); add(brick(gl + V3(-0.0075, 0.02, 0.05), (0.002, 0.039, 0.021), rot(-35, 0, 0)), "hand_l", "#8fd0e8", rough=0.2)
    if "fan" in W:
        col = hexa(W["fan"][1])
        for i in range(7):
            a = (i - 3) * 0.3; d = V3(0, math.cos(a), math.sin(a) + 0.35); d = unit(d); t = np.cross(V3(1, 0, 0), d)
            add(plate([gl, gl + d * 0.15 - t * 0.024, gl + d * 0.158, gl + d * 0.15 + t * 0.024], (1, 0, 0), 0.004 + 0.002 * (i % 2)), "hand_l", col if i % 2 else mix(col, "#ffffff", 0.3))
    if "basket" in W:
        p = gl - V3(0, 0.03, 0); b = "#c08a4a"
        c = p - V3(-0.01, 0.2, 0)
        add(drum(c, 0.058, 0.084, 0.085, 9, 0.85), "hand_l", b); add(drum(c + V3(0, 0.08, 0), 0.09, 0.09, 0.018, 9, 0.85), "hand_l", mix(b, "#5a3a20", 0.35)); add(drum(c + V3(0, 0.03, 0), 0.071, 0.075, 0.012, 9, 0.87), "hand_l", mix(b, "#5a3a20", 0.3))
        for i in range(6):
            q = lambda t: c + V3(math.cos(t) * 0.08, 0.09 + math.sin(t) * 0.1, 0)
            add(cyl(q(math.pi * i / 6), q(math.pi * (i + 1) / 6), 0.009, n=5), "hand_l", mix(b, "#5a3a20", 0.35))
        for i, cc in enumerate(("#d8433c", "#e8a13a", "#d8433c", "#8fb24a")):
            a = i * 1.57 + 0.5; add(gem(c + V3(math.cos(a) * 0.036, 0.104, math.sin(a) * 0.03), (0.029, 0.027, 0.029)), "hand_l", cc, rough=0.5)
    if "coin_purse" in W:
        s = 1 + 0.6 * (F.b - 1); c = V3(-0.135 * s, 0.53, 0.062)
        p = F.piece("purse", "#8d5a34", 200, 0.005, facets=18); p.add(ell(c, (0.038, 0.042, 0.034)), "hips").add(ell(c + V3(0, 0.043, 0), (0.022, 0.014, 0.02)), "hips", 0.006)
        add(drum(c + V3(0, 0.03, 0), 0.022, 0.02, 0.011, 7), "hips", gold)
    if "shield" in W or "scutum" in W:
        k = "scutum" if "scutum" in W else "shield"; col = hexa(W[k][1]); a, b = F.J["forearm_l"], F.J["hand_l"]; c = (a + b) / 2 + V3(0.075, -0.02, 0.02)
        rimc = "#aeb7c2" if W[k][1] != C.FLOWER_YELLOW else "#e3ac38"
        X = V3(1, 0, 0.12); X = unit(X); Y = V3(0, 1, 0); Z = np.cross(X, Y)
        P2 = lambda u, v, w=0.0: c + Z * u + Y * v + X * w
        if k == "scutum":
            for i in range(4):
                u0, u1 = -0.125 + i * 0.0625, -0.0625 + i * 0.0625; cv = lambda u: 0.035 - 2.4 * u * u
                add(plate([P2(u0, -0.2, cv(u0)), P2(u1, -0.2, cv(u1)), P2(u1, 0.2, cv(u1)), P2(u0, 0.2, cv(u0))], -X, 0.016), "forearm_l", col if i % 3 else mix(col, "#000000", 0.12))
            add(brick(P2(0, 0, 0.04), (0.008, 0.2, 0.012), np.stack([X, Y, Z], 1)), "forearm_l", gold, **M)
            for v in (-0.2, 0.2):
                add(brick(P2(0, v, 0.012), (0.012, 0.012, 0.13), np.stack([X, Y, Z], 1)), "forearm_l", gold, **M)
            add(gem(P2(0, 0, 0.042), (0.034, 0.04, 0.04)), "forearm_l", gold, **M)
        elif W[k][1] in (C.WOOD, C.TRIM_DARK, C.FLOWER_YELLOW):          # round
            m = lambda r, w0, w1, n=12: [P2(math.cos(TAU * i / n) * r, math.sin(TAU * i / n) * r, w0) for i in range(n)]
            add(plate(m(0.165, -0.012, 0), X, 0.02), "forearm_l", rimc, **M); add(plate(m(0.145, 0.0, 0), X, 0.016), "forearm_l", col)
            for i in range(4):
                a_ = TAU * i / 8; e = Z * math.cos(a_) + Y * math.sin(a_); add(cyl(P2(0, 0, 0.012) - e * 0.14, P2(0, 0, 0.012) + e * 0.14, 0.008, n=4), "forearm_l", mix(col, "#000000", 0.25))
            add(gem(P2(0, 0, 0.018), (0.034, 0.042, 0.042)), "forearm_l", rimc, **M)
        else:                                                              # heater
            out = [(-0.13, 0.15), (0, 0.175), (0.13, 0.15), (0.125, -0.02), (0.075, -0.14), (0, -0.21), (-0.075, -0.14), (-0.125, -0.02)]
            add(plate([P2(u, v, -0.01) for u, v in out], X, 0.02), "forearm_l", rimc, **M)
            add(plate([P2(u * 0.87, v * 0.87, 0.0) for u, v in out], X, 0.017), "forearm_l", col)
            add(brick(P2(0, 0.0, 0.016), (0.006, 0.145, 0.018), np.stack([X, Y, Z], 1)), "forearm_l", hexa(C.FLOWER_WHITE)); add(brick(P2(0, 0.045, 0.016), (0.0055, 0.018, 0.1), np.stack([X, Y, Z], 1)), "forearm_l", hexa(C.FLOWER_WHITE))


# ------------------------------------------------------------------ putting it together
def build(o):
    o = dict(o); F = Body(o)
    F.cover, F.skirt, F.palm = None, None, {}
    if "glow_eyes" in F.wear:
        o["glow"] = True
    F.gear = G = F.piece("gear", "#ffffff", 100, 0.006, rough=0.75, facets=3, uv=0.85, soft=0.0)
    F.pieces.pop()                                       # painted last
    head(F); hair(F); beard(F)
    sy = clothes(F)
    if "_sleeve" in o:
        o["sleeve"] = o["_sleeve"]
    shirt(F); arms(F); legs(F, sy)
    hats(F); gear(F)
    if o.get("hat_only"):
        pass
    if G.ops:
        F.pieces.append(G)
    return F


def bones(o):
    """A cheerful, dangerous skeleton on the same rig."""
    o = dict(o, glow=True); F = Body(o); F.cover = F.skirt = None; F.palm = {}
    bone = o.get("bone", "#ece0c4")
    F.gear = G = F.piece("gear", "#ffffff", 100, 0.006, rough=0.75, facets=3, uv=0.85, soft=0.0); F.pieces.pop()

    def old(P, N, c):
        from .texbake import vnoise
        return c * (1 - 0.13 * vnoise(P, 30.0, 4))[:, None]
    s = F.piece("skull", bone, 900, 0.006, rough=0.7, facets=52, sym=True, soft=0.2, paint=old, uv=1.4)
    s.add(ell((0, 1.135, -0.008), (0.142, 0.142, 0.146)), "head").add(ell((0, 1.05, 0.05), (0.092, 0.06, 0.085)), "head", 0.05)
    for sx, _ in SIDES:
        s.add(ell((sx * 0.088, 1.063, 0.075), (0.034, 0.024, 0.036)), "head", 0.02)
        s.cut(ell((sx * 0.057, 1.107, 0.15), (0.037, 0.04, 0.045), rot(0, 0, sx * -14)), 0.006)
    s.cut(lock([(0, 1.085, 0.13), (0, 1.066, 0.14), (0, 1.045, 0.14)], 0.02, 0.05, (0, 0, 1), belly=0.6), 0.004)
    F.face = s.f
    j = F.piece("jaw", bone, 500, 0.006, rough=0.7, facets=26, sym=True, paint=old)
    j.add(tube([(-0.093, 1.05, 0.005), (-0.078, 0.985, 0.06), (0, 0.965, 0.115), (0.078, 0.985, 0.06), (0.093, 1.05, 0.005)], [0.016, 0.022, 0.026, 0.022, 0.016]), "head")
    for i in range(6):
        x = (i - 2.5) * 0.021; z = 0.134 - abs(x) * 0.4
        G.add(brick((x, 1.009, z), (0.0085, 0.012, 0.008)), "head", col="#fbf4e2"); G.add(brick((x + 0.004, 0.989, z - 0.006), (0.0085, 0.01, 0.008)), "head", col="#f3e8cc")
    for sx, _ in SIDES:
        G.add(gem((sx * 0.055, 1.107, 0.112), (0.034, 0.036, 0.018)), "head", col="#1c1512")
        G.add(gem((sx * 0.055, 1.107, 0.131), (0.0135, 0.0135, 0.008)), "head", col="#ff8a2a", rough=0.9)
    b = F.piece("bones", bone, 2600, 0.006, rough=0.7, facets=150, sym=True, paint=old)
    for i in range(9):
        b.add(ell((0, 0.58 + i * 0.04, -0.03 + 0.012 * math.sin(i * 0.5)), (0.027, 0.017, 0.026)), "head" if i > 8 else "chest" if i > 3 else "spine" if i > 0 else "hips")
    b.add(cone((0, 0.6, -0.03), (0, 0.97, -0.02), 0.013, 0.013), "chest")
    for i, (y, w, d) in enumerate(((0.885, 0.1, 0.075), (0.835, 0.128, 0.098), (0.785, 0.134, 0.106), (0.735, 0.122, 0.098))):
        for sx, _ in SIDES:
            b.add(tube([(0, y + 0.014, -0.045), (sx * w * 0.8, y + 0.012, -d * 0.62), (sx * w, y - 0.008, 0.01), (sx * w * 0.62, y - 0.026, d * 0.85), (0, y - 0.024, d)], [0.012, 0.0135, 0.0135, 0.0125, 0.012]), "chest", 0.004)
    b.add(cone((0, 0.86, 0.082), (0, 0.72, 0.098), 0.019, 0.013), "chest", 0.01)
    for sx, _ in SIDES:
        b.add(ell((sx * 0.068, 0.555, -0.01), (0.062, 0.05, 0.034), rot(0, sx * 28, sx * 24)), "hips", 0.02)
        b.add(cone((0, 0.905, 0.055), (sx * 0.135, 0.9, -0.01), 0.012, 0.014), "chest", 0.006)
    b.add(ell((0, 0.53, 0.02), (0.04, 0.022, 0.026)), "hips", 0.02)
    for sx, sd in SIDES:
        for chain, r in (((f"upperarm_{sd}", f"forearm_{sd}", f"hand_{sd}"), 0.0165), ((f"thigh_{sd}", f"shin_{sd}", f"foot_{sd}"), 0.021)):
            for p, q in zip(chain[:-1], chain[1:]):
                x, y = F.J[p], F.J[q]; d = unit(y - x)
                b.add(cone(x + d * 0.012, y - d * 0.012, r, r * 0.92), p, 0.01)
                b.add(ell(x, (r * 1.75, r * 1.6, r * 1.75)), p, 0.014).add(ell(y - d * r * 1.3, (r * 1.6, r * 1.3, r * 1.6)), p, 0.014)
        w = F.J[f"hand_{sd}"]; q = F.palm[sd] = w + V3(sx * 0.012, -0.052, 0.012); h = f"hand_{sd}"
        b.add(ell(q + V3(0, 0.022, 0), (0.017, 0.032, 0.035)), h, 0.008)
        for dz, L in ((0.032, 0.045), (0.006, 0.052), (-0.02, 0.044)):
            p = q + V3(sx * 0.004, -0.016, dz); p2 = p + V3(-sx * 0.002, -L * 0.72, 0.004)
            b.add(tube([p, p2, p2 + V3(-sx * 0.022, -L * 0.42, 0.004)], [0.0115, 0.011, 0.009]), h, 0.003)
        b.add(tube([q + V3(-sx * 0.004, 0.018, 0.03), q + V3(-sx * 0.014, 0.0, 0.052), q + V3(-sx * 0.022, -0.026, 0.06)], [0.0115, 0.011, 0.009]), h, 0.004)
        c = F.J[f"foot_{sd}"]; R = rot(0, sx * 9, 0); at = lambda dx, y, dz: V3(c[0], 0, 0) + R @ V3(sx * dx, y, dz); f = f"foot_{sd}"
        b.add(ell(at(0, 0.036, -0.03), (0.027, 0.03, 0.032)), f, 0.01).add(ell(at(0, 0.055, 0.01), (0.03, 0.026, 0.04)), f, 0.02)
        for dx in (-0.028, 0.0, 0.028):
            b.add(tube([at(dx * 0.6, 0.045, 0.03), at(dx, 0.03, 0.075), at(dx * 1.25, 0.018, 0.12)], [0.0135, 0.0135, 0.012]), f, 0.006)
    b.cut(lambda P: P[:, 1] - 0.004)
    o.setdefault("belt", None); clothes(F); hats(F); gear(F)
    F.pieces.append(G)
    return F


_CACHE = {}


def skeleton(o, rng=None):
    F = bones(o); F.o.update(skin="#ece0c4", hair="#ece0c4", beard="#ece0c4"); F.keep = False
    return F.assemble()


def human(o, rng=None):
    """-> {"parts", "rig"}; the caller adds clips. Same outfit with other skin and hair reuses the figure."""
    key = repr(sorted((k, v) for k, v in o.items() if k not in ("skin", "hair", "beard_color"))) + str(o.get("hair") == C.HAIR_GREY) + str(o.get("skin") == C.SKIN_GREEN)
    if key not in _CACHE:
        _CACHE.clear()
        F = build(o); _CACHE[key] = (F, F.assemble())
    F, res = _CACHE[key]
    F.o.update(skin=hexa(o.get("skin", C.SKIN_LIGHT)), hair=hexa(o.get("hair", C.HAIR_BROWN)), beard=hexa(o.get("beard_color", o.get("hair", C.HAIR_BROWN))))
    return {"parts": list(res["parts"]), "rig": dict(res["rig"])}
