"""Rigged, animated low-poly figures.

Humanoids share one skeleton (16 joints, rigid skinning: every face follows exactly one joint)
and one set of procedural clips. Figures face +Z; their left side is +X. Rest pose: arms
slightly away from the body ("A-pose light"), all joint rotations identity.

Clip conventions: in place (engines move the root), looping except "die".
"""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh, merge, box, cylinder, icosphere, lathe
from .palette import C
from .building import _rod

# ----------------------------------------------------------------- skeleton
HUMAN = [  # name, parent, head
    ("hips", None, (0, 0.95, 0)), ("spine", "hips", (0, 1.08, 0)), ("chest", "spine", (0, 1.27, 0)),
    ("head", "chest", (0, 1.5, 0)),
    ("upperarm_l", "chest", (0.21, 1.44, 0)), ("forearm_l", "upperarm_l", (0.26, 1.18, 0)), ("hand_l", "forearm_l", (0.29, 0.95, 0)),
    ("upperarm_r", "chest", (-0.21, 1.44, 0)), ("forearm_r", "upperarm_r", (-0.26, 1.18, 0)), ("hand_r", "forearm_r", (-0.29, 0.95, 0)),
    ("thigh_l", "hips", (0.1, 0.92, 0)), ("shin_l", "thigh_l", (0.1, 0.5, 0)), ("foot_l", "shin_l", (0.1, 0.09, 0)),
    ("thigh_r", "hips", (-0.1, 0.92, 0)), ("shin_r", "thigh_r", (-0.1, 0.5, 0)), ("foot_r", "shin_r", (-0.1, 0.09, 0)),
]


def _joints(spec, scale=1.0):
    names = [n for n, _, _ in spec]
    return [{"name": n, "parent": names.index(p) if p else -1, "head": tuple(np.array(h) * scale)} for n, p, h in spec]


class Body:
    """Collects meshes per joint; build() merges them and records the joint of every face."""

    def __init__(self, spec, scale=1.0):
        self.spec, self.scale = spec, scale
        self.joints = _joints(spec, scale)
        self.index = {j["name"]: i for i, j in enumerate(self.joints)}
        self.parts = []

    def head(self, name):
        return np.array(self.joints[self.index[name]]["head"])

    def add(self, joint, *meshes):
        for m in meshes:
            if len(m.f):
                self.parts.append((joint, m))

    def build(self):
        meshes = [m.scale(self.scale, self.scale, self.scale) if self.scale != 1 else m for _, m in self.parts]
        fj = np.concatenate([np.full(len(m.f), self.index[j]) for (j, _), m in zip(self.parts, meshes)])
        return merge(*meshes), fj


def seg(p0, p1, r0, r1, color, n=6):
    """Tapered limb segment between two points."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    ax = p1 - p0; L = float(np.linalg.norm(ax))
    m = cylinder(r0, r1, L, n, color)
    a = ax / L; y = np.array([0, 1.0, 0])
    v = np.cross(y, a); s = np.linalg.norm(v); c = float(np.dot(y, a))
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1, -1, -1])
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * ((1 - c) / s ** 2)
    m.v = m.v @ R.T + p0
    return m


def spindle(p0, p1, prof, color, n=7):
    """Lathe prof [(radius, t 0..1)] laid along p0 -> p1."""
    p0, p1 = np.array(p0, float), np.array(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    m = lathe([(r, t * L) for r, t in prof], n, color)
    ref = seg(p0, p1, 1, 1, color, 3)                     # reuse seg's orientation
    a = (p1 - p0) / L; y = np.array([0, 1.0, 0])
    v = np.cross(y, a); s = np.linalg.norm(v); c = float(np.dot(y, a))
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1, -1, -1])
    else:
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + K + K @ K * ((1 - c) / s ** 2)
    m.v = m.v @ R.T + p0
    return m


def blob(r, color, at, sc=(1, 1, 1), sub=1):
    return icosphere(r, sub, color).scale(*sc).move(*at)


# ------------------------------------------------------------- quaternions
def q_axis(axis, deg):
    a = math.radians(deg) / 2
    x, y, z = axis
    return (x * math.sin(a), y * math.sin(a), z * math.sin(a), math.cos(a))


def q_mul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz)


def q(x=0.0, y=0.0, z=0.0):
    """Euler (degrees) applied X then Y then Z in the parent frame."""
    r = q_axis((1, 0, 0), x)
    r = q_mul(q_axis((0, 1, 0), y), r)
    return q_mul(q_axis((0, 0, 1), z), r)


def clip(duration, fn, joints, fps=12, paths=("rotation",)):
    """Sample fn(t) -> {joint: {"rotation": (x, y, z deg) | "translation": (dx, dy, dz) | "scale": s}}."""
    n = max(2, int(round(duration * fps)) + 1)
    tracks = {}
    for k in range(n):
        t = duration * k / (n - 1)
        pose = fn(t / duration)
        for j, d in pose.items():
            tr = tracks.setdefault(j, {})
            for p, v in d.items():
                if p == "rotation":
                    tr.setdefault(p, []).append((t, q(*v)))
                elif p == "scale":
                    tr.setdefault(p, []).append((t, tuple(v) if hasattr(v, "__len__") else (v, v, v)))
                else:
                    tr.setdefault(p, []).append((t, tuple(v)))
    return {"duration": duration, "tracks": tracks}


S = lambda u: math.sin(2 * math.pi * u)
Cc = lambda u: math.cos(2 * math.pi * u)


def human_clips(style=None):
    """Shared humanoid animation set. style tweaks: 'heavy' (slower, wider), 'creep' (hunched)."""
    hunch = 18 if style == "creep" else 0

    def base(u):
        return {"chest": {"rotation": (hunch, 0, 0)}, "head": {"rotation": (-hunch * 0.6, 0, 0)},
                "upperarm_l": {"rotation": (0, 0, 6)}, "upperarm_r": {"rotation": (0, 0, -6)}}

    def idle(u):
        p = base(u)
        p["chest"] = {"rotation": (hunch + 2 * S(u), 0, 0)}
        p["head"] = {"rotation": (-hunch * 0.6 - 2 * S(u), 6 * S(u * 0.5 + 0.1) if False else 4 * S(u), 0)}
        p["upperarm_l"] = {"rotation": (2 * S(u), 0, 6 + 1.5 * S(u))}
        p["upperarm_r"] = {"rotation": (-2 * S(u), 0, -6 - 1.5 * S(u))}
        p["forearm_l"] = {"rotation": (-8, 0, 0)}; p["forearm_r"] = {"rotation": (-8, 0, 0)}
        p["hips"] = {"translation": (0, 0.006 * S(u), 0)}
        return p

    def walk(u, amp=28, arm=24, bob=0.035, lean=4):
        p = base(u)
        sw = S(u)
        p["hips"] = {"translation": (0, bob * abs(Cc(u)) - bob * 0.5, 0), "rotation": (0, 6 * sw, 0)}
        p["chest"] = {"rotation": (hunch + lean, -9 * sw, 0)}
        p["thigh_l"] = {"rotation": (-amp * sw, 0, 0)}; p["thigh_r"] = {"rotation": (amp * sw, 0, 0)}
        p["shin_l"] = {"rotation": (amp * 1.2 * max(0, -Cc(u + 0.0)) * (1 if sw < 0.3 else 0.6), 0, 0)}
        p["shin_r"] = {"rotation": (amp * 1.2 * max(0, Cc(u)) * (1 if sw > -0.3 else 0.6), 0, 0)}
        p["foot_l"] = {"rotation": (-8 * sw, 0, 0)}; p["foot_r"] = {"rotation": (8 * sw, 0, 0)}
        p["upperarm_l"] = {"rotation": (arm * sw, 0, 6)}; p["upperarm_r"] = {"rotation": (-arm * sw, 0, -6)}
        p["forearm_l"] = {"rotation": (-12 - 10 * max(0, -sw), 0, 0)}; p["forearm_r"] = {"rotation": (-12 - 10 * max(0, sw), 0, 0)}
        return p

    def run(u):
        p = walk(u, amp=42, arm=45, bob=0.07, lean=12)
        p["forearm_l"] = {"rotation": (-70, 0, 0)}; p["forearm_r"] = {"rotation": (-70, 0, 0)}
        p["shin_l"] = {"rotation": (75 * max(0, -Cc(u)), 0, 0)}; p["shin_r"] = {"rotation": (75 * max(0, Cc(u)), 0, 0)}
        return p

    def work(u):                     # hammering / chopping with the right arm
        p = idle(u)
        k = u * 2 % 1
        swing = -120 + 95 * (1 - (1 - k) ** 3) if k < 0.4 else -25 - 95 * ((k - 0.4) / 0.6)
        p["upperarm_r"] = {"rotation": (swing, 0, -10)}
        p["forearm_r"] = {"rotation": (-40 + 25 * S(k), 0, 0)}
        p["upperarm_l"] = {"rotation": (-35, 0, 12)}; p["forearm_l"] = {"rotation": (-55, 0, 0)}
        p["chest"] = {"rotation": (hunch + 10 + 8 * S(k), 0, 0)}
        return p

    def wave(u):
        p = idle(u)
        p["upperarm_r"] = {"rotation": (0, 0, -150)}
        p["forearm_r"] = {"rotation": (0, 0, -15 + 25 * S(u * 2))}
        p["head"] = {"rotation": (-5, -10, 0)}
        return p

    def attack(u):                   # step in and strike
        p = idle(u)
        k = u
        wind = min(1, k / 0.35); hit = max(0, min(1, (k - 0.35) / 0.2))
        p["upperarm_r"] = {"rotation": (-150 * wind + 120 * hit, -30 * hit, -20)}
        p["forearm_r"] = {"rotation": (-60 * wind + 50 * hit, 0, 0)}
        p["chest"] = {"rotation": (hunch + 10 * hit, 25 * wind - 45 * hit, 0)}
        p["thigh_l"] = {"rotation": (-25 * hit, 0, 0)}; p["shin_l"] = {"rotation": (20 * hit, 0, 0)}
        p["thigh_r"] = {"rotation": (15 * hit, 0, 0)}
        p["upperarm_l"] = {"rotation": (-30, 0, 20)}; p["forearm_l"] = {"rotation": (-60, 0, 0)}
        return p

    def sit(u):
        p = idle(u)
        p["hips"] = {"translation": (0, -0.47, 0.0)}
        p["thigh_l"] = {"rotation": (-88, 0, 4)}; p["thigh_r"] = {"rotation": (-88, 0, -4)}
        p["shin_l"] = {"rotation": (88, 0, 0)}; p["shin_r"] = {"rotation": (88, 0, 0)}
        p["upperarm_l"] = {"rotation": (-30, 0, 4)}; p["upperarm_r"] = {"rotation": (-30, 0, -4)}
        p["forearm_l"] = {"rotation": (-40, 0, 0)}; p["forearm_r"] = {"rotation": (-40, 0, 0)}
        return p

    def die(u):
        k = min(1, u * 1.4)
        e = 1 - (1 - k) ** 2
        p = base(u)
        p["hips"] = {"translation": (0, -0.8 * e, -0.35 * e), "rotation": (-85 * e, 0, 0)}
        p["thigh_l"] = {"rotation": (12 * e, 0, 10 * e)}; p["thigh_r"] = {"rotation": (4 * e, 0, -6 * e)}
        p["shin_l"] = {"rotation": (25 * e, 0, 0)}
        p["upperarm_l"] = {"rotation": (-20 * e, 0, 60 * e)}; p["upperarm_r"] = {"rotation": (-40 * e, 0, -70 * e)}
        p["head"] = {"rotation": (-20 * e, 25 * e, 0)}
        return p

    # ------------------------------------------------------------ combat and more
    def ease(x):
        x = min(1.0, max(0.0, x)); return x * x * (3 - 2 * x)

    def seg_(u, a, b):
        return ease((u - a) / (b - a)) if b > a else float(u >= a)

    def crouch(p, k):
        """bend both legs by k (0..1), keeping the feet flat; returns the hip drop."""
        for side in ("l", "r"):
            p[f"thigh_{side}"] = {"rotation": (-38 * k, 0, 0)}
            p[f"shin_{side}"] = {"rotation": (70 * k, 0, 0)}
            p[f"foot_{side}"] = {"rotation": (-32 * k, 0, 0)}
        return -0.13 * k

    def guard(u, k=1.0):
        p = base(u)
        b = 0.012 * S(u * 2)
        dy = crouch(p, 0.45 * k)
        p["thigh_l"] = {"rotation": (-36 * k, 0, 4)}; p["thigh_r"] = {"rotation": (-6 * k, 0, -6)}
        p["hips"] = {"translation": (0, dy + b, 0), "rotation": (0, 14 * k, 0)}
        p["chest"] = {"rotation": (hunch + 8 * k, -10 * k, 0)}
        p["head"] = {"rotation": (-hunch * 0.6 - 4 * k, -8 * k, 0)}
        p["upperarm_r"] = {"rotation": (-48 * k, 0, -14)}; p["forearm_r"] = {"rotation": (-62 * k, 0, 0)}
        p["upperarm_l"] = {"rotation": (-42 * k, 0, 22)}; p["forearm_l"] = {"rotation": (-75 * k, 0, 0)}
        return p

    def combat_idle(u):
        return guard(u)

    def attack_thrust(u):
        p = guard(u)
        w = seg_(u, 0.0, 0.3) * (1 - seg_(u, 0.3, 0.45)); h = seg_(u, 0.3, 0.45) * (1 - seg_(u, 0.6, 1.0))
        p["upperarm_r"] = {"rotation": (-48 + 60 * w - 50 * h, 0, -14 + 8 * h)}
        p["forearm_r"] = {"rotation": (-62 - 40 * w + 60 * h, 0, 0)}
        p["chest"] = {"rotation": (hunch + 8 + 6 * h, -10 + 30 * w - 35 * h, 0)}
        p["thigh_l"] = {"rotation": (-36 - 22 * h, 0, 4)}; p["shin_l"] = {"rotation": (31 + 10 * h, 0, 0)}
        p["hips"]["translation"] = (0, p["hips"]["translation"][1] - 0.04 * h, 0.12 * h)
        return p

    def attack_heavy(u):
        p = guard(u, 0.6)
        up = seg_(u, 0.0, 0.4) * (1 - seg_(u, 0.45, 0.58)); down = seg_(u, 0.45, 0.58) * (1 - seg_(u, 0.75, 1.0))
        for side, sz in (("l", 10), ("r", -10)):
            p[f"upperarm_{side}"] = {"rotation": (-40 - 130 * up + 40 * down, 0, sz)}
            p[f"forearm_{side}"] = {"rotation": (-50 - 20 * up + 30 * down, 0, 0)}
        p["chest"] = {"rotation": (hunch - 12 * up + 32 * down, 0, 0)}
        p["spine"] = {"rotation": (-6 * up + 12 * down, 0, 0)}
        dy = crouch(p, 0.3 + 0.5 * down)
        p["hips"] = {"translation": (0, dy, 0.05 * down)}
        return p

    def block(u):
        p = guard(u, 0.8)
        sh = 1.5 * S(u * 4)
        p["upperarm_l"] = {"rotation": (-82, 0, 18 + sh)}; p["forearm_l"] = {"rotation": (-88, 0, 0)}
        p["upperarm_r"] = {"rotation": (-60, 0, -20)}; p["forearm_r"] = {"rotation": (-80, 0, 0)}
        p["chest"] = {"rotation": (hunch + 14, -6, 0)}; p["head"] = {"rotation": (-hunch * 0.6 + 6, 0, 0)}
        return p

    def hit(u):
        p = guard(u, 0.6)
        k = seg_(u, 0.0, 0.18) * (1 - seg_(u, 0.35, 1.0))
        p["chest"] = {"rotation": (hunch - 22 * k, 8 * k, 6 * k)}
        p["head"] = {"rotation": (-18 * k, -10 * k, 0)}
        p["upperarm_l"] = {"rotation": (-42 + 30 * k, 0, 22 + 30 * k)}; p["upperarm_r"] = {"rotation": (-48 + 30 * k, 0, -14 - 30 * k)}
        p["hips"] = {"translation": (0, -0.05 - 0.03 * k, -0.1 * k)}
        return p

    def dodge(u):
        p = guard(u, 0.7)
        k = S(u * 0.5)                                    # out and back
        dy = crouch(p, 0.4 + 0.4 * k)
        p["hips"] = {"translation": (-0.4 * k, dy, 0), "rotation": (0, 10, -10 * k)}
        p["thigh_r"] = {"rotation": (-30, 0, -22 * k)}; p["thigh_l"] = {"rotation": (-20, 0, 16 * k)}
        p["chest"] = {"rotation": (hunch + 10, 0, 18 * k)}
        return p

    def cast(u):
        p = idle(u)
        r = seg_(u, 0.0, 0.35); push = seg_(u, 0.45, 0.6) * (1 - seg_(u, 0.85, 1.0))
        for side, sz in (("l", 1), ("r", -1)):
            p[f"upperarm_{side}"] = {"rotation": (-40 - 100 * r * (1 - push) - 70 * push, 0, sz * (25 * r * (1 - push) + 5))}
            p[f"forearm_{side}"] = {"rotation": (-60 * r * (1 - push) - 5 * push, 0, 0)}
        p["chest"] = {"rotation": (hunch - 12 * r * (1 - push) + 12 * push, 0, 0)}
        p["head"] = {"rotation": (-10 * r * (1 - push), 0, 0)}
        p["hips"] = {"translation": (0, 0.03 * r * (1 - push), 0.06 * push)}
        return p

    def shoot(u):
        p = base(u)
        draw = seg_(u, 0.1, 0.55); rel = seg_(u, 0.7, 0.75) * (1 - seg_(u, 0.9, 1.0))
        p["hips"] = {"rotation": (0, 55, 0), "translation": (0, -0.03, 0)}
        p["thigh_l"] = {"rotation": (-14, 0, 10)}; p["thigh_r"] = {"rotation": (8, 0, -10)}
        p["head"] = {"rotation": (0, -55, 0)}
        p["upperarm_l"] = {"rotation": (-88, -55, 0)}; p["forearm_l"] = {"rotation": (-4, 0, 0)}
        p["upperarm_r"] = {"rotation": (-88, -55 + 10 * draw * (1 - rel), 0)}
        p["forearm_r"] = {"rotation": (-20 - 115 * draw * (1 - rel) - 20 * rel, 0, 0)}
        p["chest"] = {"rotation": (hunch, 0, -4 * rel)}
        return p

    def throw(u):
        p = idle(u)
        back = seg_(u, 0.0, 0.4) * (1 - seg_(u, 0.45, 0.55)); fwd = seg_(u, 0.45, 0.55) * (1 - seg_(u, 0.7, 1.0))
        p["upperarm_r"] = {"rotation": (50 * back - 150 * fwd - 10, 0, -15)}
        p["forearm_r"] = {"rotation": (-70 * back - 10 * fwd, 0, 0)}
        p["chest"] = {"rotation": (hunch - 8 * back + 14 * fwd, 30 * back - 25 * fwd, 0)}
        p["upperarm_l"] = {"rotation": (-60 * back + 20 * fwd, 0, 25)}
        p["thigh_l"] = {"rotation": (-20 * (back + fwd), 0, 0)}
        return p

    def kick(u):
        p = guard(u, 0.5)
        k = seg_(u, 0.15, 0.4) * (1 - seg_(u, 0.55, 0.85))
        p["thigh_r"] = {"rotation": (-85 * k, 0, 0)}; p["shin_r"] = {"rotation": (60 * (1 - k) * seg_(u, 0, 0.2) * (1 - seg_(u, 0.7, 1)), 0, 0)}
        p["chest"] = {"rotation": (hunch - 15 * k, 0, 0)}
        p["thigh_l"] = {"rotation": (-10, 0, 4)}; p["shin_l"] = {"rotation": (20, 0, 0)}
        p["upperarm_l"] = {"rotation": (-30, 0, 45 * k + 20)}; p["upperarm_r"] = {"rotation": (-20, 0, -40 * k - 14)}
        return p

    def die_forward(u):
        k = min(1, u * 1.4)
        e = 1 - (1 - k) ** 2
        p = base(u)
        p["hips"] = {"translation": (0, -0.8 * e, 0.35 * e), "rotation": (85 * e, 0, 0)}
        p["thigh_l"] = {"rotation": (-6 * e, 0, 6 * e)}; p["thigh_r"] = {"rotation": (-14 * e, 0, -6 * e)}
        p["shin_r"] = {"rotation": (30 * e, 0, 0)}
        p["upperarm_l"] = {"rotation": (-150 * e, 0, 20 * e)}; p["upperarm_r"] = {"rotation": (-120 * e, 0, -30 * e)}
        p["head"] = {"rotation": (-40 * e, 30 * e, 0)}
        return p

    def jump(u):
        p = base(u)
        c1 = seg_(u, 0.0, 0.22) * (1 - seg_(u, 0.22, 0.32)); air = seg_(u, 0.25, 0.4) * (1 - seg_(u, 0.62, 0.72))
        c2 = seg_(u, 0.66, 0.76) * (1 - seg_(u, 0.82, 1.0))
        k = max(c1, c2)
        dy = crouch(p, 0.8 * k)
        lift = 0.5 * math.sin(math.pi * min(1, max(0, (u - 0.28) / 0.42)))
        for side in ("l", "r"):
            p[f"thigh_{side}"]["rotation"] = (-38 * 0.8 * k - 40 * air, 0, 0)
            p[f"shin_{side}"]["rotation"] = (70 * 0.8 * k + 55 * air, 0, 0)
        p["hips"] = {"translation": (0, dy + lift, 0)}
        for side, sz in (("l", 1), ("r", -1)):
            p[f"upperarm_{side}"] = {"rotation": (40 * k - 150 * air, 0, sz * 10)}
        p["chest"] = {"rotation": (hunch + 20 * k - 5 * air, 0, 0)}
        return p

    def cheer(u):
        p = idle(u)
        b = abs(S(u * 2))
        for side, sz, ph in (("l", 1, 0), ("r", -1, 0.25)):
            p[f"upperarm_{side}"] = {"rotation": (0, 0, sz * (150 + 15 * S(u * 2 + ph)))}
            p[f"forearm_{side}"] = {"rotation": (0, 0, sz * 10 * S(u * 2 + ph))}
        p["hips"] = {"translation": (0, 0.06 * b, 0)}
        p["head"] = {"rotation": (-12, 0, 6 * S(u))}
        return p

    def talk(u):
        p = idle(u)
        p["upperarm_r"] = {"rotation": (-35 - 12 * S(u * 2), 0, -18)}; p["forearm_r"] = {"rotation": (-70 + 20 * S(u * 3), 0, 0)}
        p["upperarm_l"] = {"rotation": (-18 - 10 * S(u * 2 + 0.4), 0, 14)}; p["forearm_l"] = {"rotation": (-55 + 15 * S(u * 2 + 0.3), 0, 0)}
        p["head"] = {"rotation": (-hunch * 0.6 + 6 * S(u * 4), 8 * S(u), 3 * S(u * 2))}
        p["chest"] = {"rotation": (hunch, 6 * S(u), 0)}
        return p

    def interact(u):
        p = idle(u)
        k = seg_(u, 0.0, 0.35) * (1 - seg_(u, 0.6, 0.95))
        dy = crouch(p, 0.55 * k)
        p["hips"] = {"translation": (0, dy, -0.05 * k)}
        p["spine"] = {"rotation": (20 * k, 0, 0)}; p["chest"] = {"rotation": (hunch + 35 * k, 0, 0)}
        p["upperarm_r"] = {"rotation": (-55 * k, 0, -8)}; p["forearm_r"] = {"rotation": (-10 * k, 0, 0)}
        p["upperarm_l"] = {"rotation": (-35 * k, 0, 10)}
        return p

    def sneak(u):
        p = walk(u, amp=20, arm=8, bob=0.02, lean=22)
        for side in ("l", "r"):
            p[f"thigh_{side}"]["rotation"] = (p[f"thigh_{side}"]["rotation"][0] - 25, 0, 0)
            p[f"shin_{side}"]["rotation"] = (p[f"shin_{side}"]["rotation"][0] + 40, 0, 0)
        p["hips"]["translation"] = (0, p["hips"]["translation"][1] - 0.12, 0)
        p["upperarm_l"] = {"rotation": (-40, 0, 14)}; p["upperarm_r"] = {"rotation": (-45, 0, -14)}
        p["forearm_l"] = {"rotation": (-60, 0, 0)}; p["forearm_r"] = {"rotation": (-60, 0, 0)}
        p["head"] = {"rotation": (-hunch * 0.6 - 18, 15 * S(u * 0.5), 0)}
        return p

    def sleep(u):
        p = base(u)
        p["hips"] = {"translation": (0, -0.8, -0.4), "rotation": (-90, 0, 0)}
        p["chest"] = {"rotation": (3 * S(u), 0, 0)}
        p["head"] = {"rotation": (20, 25, 0)}
        p["upperarm_l"] = {"rotation": (0, 0, 12)}; p["upperarm_r"] = {"rotation": (-30, 0, -40)}; p["forearm_r"] = {"rotation": (-90, 0, 0)}
        p["thigh_l"] = {"rotation": (-4, 0, 8)}; p["thigh_r"] = {"rotation": (-25, 0, -4)}; p["shin_r"] = {"rotation": (40, 0, 0)}
        return p

    def dance(u):
        p = idle(u)
        p["hips"] = {"translation": (0.05 * S(u * 2), 0.04 * abs(S(u * 2)), 0), "rotation": (0, 18 * S(u), 8 * S(u * 2))}
        p["chest"] = {"rotation": (hunch, -14 * S(u), -10 * S(u * 2))}
        p["upperarm_l"] = {"rotation": (-40 + 50 * S(u * 2), 0, 60 + 40 * S(u * 2))}
        p["upperarm_r"] = {"rotation": (-40 - 50 * S(u * 2), 0, -60 + 40 * S(u * 2))}
        p["forearm_l"] = {"rotation": (-60, 0, 0)}; p["forearm_r"] = {"rotation": (-60, 0, 0)}
        p["thigh_l"] = {"rotation": (-25 * max(0, S(u * 2)), 0, 0)}; p["shin_l"] = {"rotation": (40 * max(0, S(u * 2)), 0, 0)}
        p["thigh_r"] = {"rotation": (-25 * max(0, -S(u * 2)), 0, 0)}; p["shin_r"] = {"rotation": (40 * max(0, -S(u * 2)), 0, 0)}
        p["head"] = {"rotation": (5 * S(u * 4), 10 * S(u), 0)}
        return p

    def drink(u):
        p = idle(u)
        k = seg_(u, 0.1, 0.35) * (1 - seg_(u, 0.65, 0.9))
        p["upperarm_r"] = {"rotation": (-40 * k, 0, -6 - 20 * k)}; p["forearm_r"] = {"rotation": (-8 - 125 * k, 0, 0)}
        p["head"] = {"rotation": (-hunch * 0.6 - 22 * k, 0, 0)}
        return p

    J = [n for n, _, _ in HUMAN]
    sp = 1.25 if style == "heavy" else 1.0
    return {"idle": clip(2.4, idle, J), "walk": clip(1.0 * sp, walk, J), "run": clip(0.66, run, J),
            "work": clip(1.6, work, J), "wave": clip(1.2, wave, J), "attack": clip(0.9, attack, J),
            "sit": clip(1.0, sit, J), "die": clip(1.2, die, J),
            "combat_idle": clip(1.2, combat_idle, J), "attack_thrust": clip(0.8 * sp, attack_thrust, J),
            "attack_heavy": clip(1.3 * sp, attack_heavy, J), "block": clip(1.0, block, J), "hit": clip(0.5, hit, J),
            "dodge": clip(0.6, dodge, J), "cast": clip(1.3, cast, J), "shoot": clip(1.4, shoot, J), "throw": clip(0.9, throw, J),
            "kick": clip(0.8, kick, J), "die_forward": clip(1.2, die_forward, J), "jump": clip(1.0, jump, J),
            "cheer": clip(1.0, cheer, J), "talk": clip(2.4, talk, J), "interact": clip(1.6, interact, J),
            "sneak": clip(1.2, sneak, J), "sleep": clip(3.0, sleep, J), "dance": clip(1.6, dance, J), "drink": clip(3.0, drink, J)}


ONCE = ["play", "die", "die_forward", "hit", "attack", "attack_thrust", "attack_heavy", "dodge", "cast", "shoot", "throw", "kick", "jump", "interact"]


# ------------------------------------------------------------ human builder
def human(o, rng):
    """o: outfit dict, see recipes/characters.py."""
    sk = o.get("skin", C.SKIN_MID)
    hair = o.get("hair", C.HAIR_BROWN)
    shirt, pants, shoes = o.get("shirt", C.CLOTH), o.get("pants", C.TRIM), o.get("shoes", C.TRIM_DARK)
    female = o.get("female", False)
    b = Body(HUMAN, o.get("scale", 1.0))
    sw = 0.92 if female else 1.0                      # shoulder width factor
    H = lambda n: b.head(n) / b.scale
    # --- legs and feet
    for s, side in ((1, "l"), (-1, "r")):
        th, sh, ft = H(f"thigh_{side}"), H(f"shin_{side}"), H(f"foot_{side}")
        b.add(f"thigh_{side}", seg(th, sh, 0.1, 0.075, pants, 7))
        b.add(f"shin_{side}", seg(sh, ft + (0, 0.02, 0), 0.074, 0.058, o.get("socks", pants), 7))
        boot = o.get("boots")
        if boot:
            b.add(f"shin_{side}", seg(sh - (0, 0.12, 0), ft + (0, 0.02, 0), 0.082, 0.068, boot, 7))
        b.add(f"foot_{side}", box(0.13, 0.09, 0.22, shoes).move(ft[0], 0.0, 0.04),
              box(0.12, 0.035, 0.06, shoes).move(ft[0], 0.0, 0.165))
    # --- pelvis, belly, chest
    hp, sp, ch, hd = H("hips"), H("spine"), H("chest"), H("head")
    b.add("hips", box(0.34, 0.22, 0.22, pants).move(0, hp[1] - 0.1, 0))
    b.add("spine", lathe([(0.16, 0), (0.17 * (1.18 if o.get("belly") else 1), 0.1), (0.165, 0.2), (0.0, 0.2)], 8, shirt)
          .scale(1, 1, 0.7).move(0, sp[1] - 0.12, 0))
    b.add("chest", lathe([(0.165, 0), (0.19 * sw, 0.12), (0.2 * sw, 0.2), (0.11, 0.26), (0.0, 0.26)], 8, shirt)
          .scale(1.08, 1, 0.72).move(0, ch[1] - 0.06, 0))
    if female:
        b.add("chest", blob(0.06, shirt, (0.06, ch[1] + 0.06, 0.08), (1, 0.9, 0.8)), blob(0.06, shirt, (-0.06, ch[1] + 0.06, 0.08), (1, 0.9, 0.8)))
    b.add("chest", seg(ch + (0, 0.18, 0), hd, 0.05, 0.05, sk, 6))     # neck
    belt = o.get("belt", C.TRIM_DARK)
    if belt is not None:
        b.add("hips", box(0.335, 0.05, 0.21, belt).move(0, hp[1] - 0.02, 0),
              box(0.06, 0.05, 0.02, C.FLOWER_YELLOW).move(0, hp[1] - 0.02, 0.105))
    # --- arms
    sleeve = o.get("sleeve", shirt)
    for s, side in ((1, "l"), (-1, "r")):
        ua, fa, hn = H(f"upperarm_{side}"), H(f"forearm_{side}"), H(f"hand_{side}")
        ua = ua * (sw, 1, 1)
        b.add(f"upperarm_{side}", blob(0.085, shirt, ua + (0, -0.01, 0)), seg(ua, fa, 0.07, 0.06, sleeve, 6))
        b.add(f"forearm_{side}", seg(fa, hn + (0, 0.03, 0), 0.06, 0.05, o.get("cuff", sleeve if o.get("long_sleeve", True) else sk), 6))
        b.add(f"hand_{side}", blob(0.056, o.get("gloves", sk), hn + (0, -0.025, 0), (0.9, 1.1, 0.8)),
              blob(0.022, o.get("gloves", sk), hn + (-0.035 * s * -1, -0.01, 0.03)))
    # --- head
    hc = hd + (0, 0.13, 0)
    head = icosphere(0.13, 1, sk).scale(0.95, 1.06, 1.0).move(*hc)
    b.add("head", head, box(0.04, 0.05, 0.04, sk).move(hc[0], hc[1] - 0.04, 0.12))          # nose
    for s in (-1, 1):
        b.add("head", box(0.028, 0.036, 0.01, C.HAIR_BLACK if o.get("eyes", True) else sk).move(s * 0.045, hc[1] + 0.0, 0.122),
              box(0.05, 0.012, 0.012, hair).move(s * 0.048, hc[1] + 0.045, 0.118),            # brows
              blob(0.028, sk, (s * 0.125, hc[1] - 0.01, 0.0), (0.5, 1, 0.8), 0))                # ears
    b.add("head", box(0.05, 0.01, 0.01, C.SKIN_DARK).move(0, hc[1] - 0.075, 0.118))           # mouth
    hs = o.get("hair_style", "short")
    if hs != "bald":
        b.add("head", icosphere(0.137, 1, hair).scale(0.98, 0.75, 1.02).move(hc[0], hc[1] + 0.05, -0.01))
        if hs in ("long", "pony", "bun"):
            b.add("head", box(0.26, 0.24, 0.08, hair).move(0, hc[1] - 0.2, -0.09))
        if hs == "long":
            b.add("chest", box(0.28, 0.24, 0.07, hair).move(0, ch[1] + 0.02, -0.12))
        if hs == "pony":
            b.add("head", seg(hc + (0, 0.02, -0.12), hc + (0, -0.25, -0.2), 0.04, 0.02, hair, 5))
        if hs == "bun":
            b.add("head", blob(0.06, hair, hc + (0, 0.13, -0.08)))
        if hs == "topknot":
            b.add("head", blob(0.035, hair, hc + (0, 0.16, -0.04), (1, 1.4, 1)))
        if hs == "short":
            b.add("head", box(0.22, 0.08, 0.06, hair).move(0, hc[1] + 0.06, 0.08))            # fringe
    if o.get("beard"):
        b.add("head", lathe([(0.0, 0), (0.08, 0.04), (0.11, 0.12), (0.0, 0.14)], 7, o.get("beard_color", hair))
              .scale(1, 1, 0.6).move(0, hc[1] - 0.17, 0.07))
    # --- outfit pieces
    for piece in o.get("wear", []):
        _wear(b, piece, o, H, rng)
    _big_head(b, hd, o.get("head_scale", 1.2))
    return b


def _big_head(b, hd, k):
    """Stylised proportions: everything on the head joint grows around the neck."""
    if k == 1:
        return
    for i, (j, m) in enumerate(b.parts):
        if j == "head":
            b.parts[i] = (j, m.move(*(-hd)).scale(k, k, k).move(*hd))


def _wear(b, piece, o, H, rng):
    kind = piece[0]; col = piece[1] if len(piece) > 1 else C.CLOTH
    hp, sp, ch, hd = H("hips"), H("spine"), H("chest"), H("head")
    hc = hd + (0, 0.13, 0)
    if kind == "skirt":                       # dress / robe / kilt: cone from hips down
        length = piece[2] if len(piece) > 2 else 0.6
        b.add("hips", lathe([(0.0, -length), (0.24 + length * 0.12, -length), (0.2, -0.15), (0.17, 0)], 10, col)
              .scale(1, 1, 0.8).move(0, hp[1] + 0.02, 0))
    elif kind == "apron":
        b.add("chest", box(0.26, 0.24, 0.02, col).move(0, ch[1] - 0.02, 0.125))
        b.add("hips", box(0.3, 0.5, 0.02, col).move(0, hp[1] - 0.45, 0.13))
    elif kind == "vest":
        for s in (-1, 1):
            b.add("chest", box(0.12, 0.3, 0.03, col).move(s * 0.085, ch[1] - 0.04, 0.12))
    elif kind == "tabard":
        b.add("chest", box(0.3, 0.3, 0.02, col).move(0, ch[1] - 0.03, 0.125), box(0.3, 0.3, 0.02, col).move(0, ch[1] - 0.03, -0.125))
        b.add("hips", box(0.28, 0.3, 0.02, col).move(0, hp[1] - 0.2, 0.12))
        b.add("chest", box(0.08, 0.1, 0.01, C.FLOWER_YELLOW).move(0, ch[1] + 0.05, 0.137))
    elif kind == "mail":                      # chainmail shirt + pauldrons
        b.add("chest", lathe([(0.16, 0), (0.185, 0.14), (0.19, 0.22), (0.0, 0.22)], 8, C.STONE_LIGHT).scale(1.05, 1, 0.72).move(0, ch[1] - 0.06, 0))
        for s, side in ((1, "l"), (-1, "r")):
            b.add(f"upperarm_{side}", blob(0.09, C.METAL, H(f"upperarm_{side}") + (0, 0.02, 0), (1.1, 0.7, 1.1)))
    elif kind == "cape":
        b.add("chest", lathe([(0.3, -1.0), (0.24, -0.4), (0.18, 0)], 9, col).scale(1, 1, 0.6).move(0, ch[1] + 0.2, -0.07))
        b.parts[-1] = (b.parts[-1][0], _half(b.parts[-1][1], back=True))
    elif kind == "sash":
        b.add("hips", box(0.34, 0.1, 0.22, col).move(0, hp[1] + 0.02, 0), box(0.08, 0.25, 0.02, col).move(0.1, hp[1] - 0.15, 0.115))
    elif kind == "obi":
        b.add("spine", box(0.33, 0.17, 0.23, col).move(0, sp[1] - 0.06, 0), box(0.16, 0.12, 0.08, col).move(0, sp[1] - 0.04, -0.14))
    elif kind == "segmented":                 # roman lorica
        for k in range(4):
            b.add("chest" if k < 2 else "spine", lathe([(0.17, 0), (0.18, 0.06), (0.0, 0.06)], 9, C.METAL if k % 2 else C.STONE_LIGHT)
                  .scale(1.05, 1, 0.72).move(0, ch[1] + 0.12 - k * 0.075 - (0.05 if k >= 2 else 0), 0))
        for s, side in ((1, "l"), (-1, "r")):
            b.add(f"upperarm_{side}", blob(0.085, C.METAL, H(f"upperarm_{side}") + (0, 0.02, 0), (1.1, 0.7, 1.1)))
    elif kind == "jacket":
        b.add("chest", lathe([(0.165, 0), (0.185, 0.12), (0.19, 0.22), (0.0, 0.22)], 8, col).scale(1.05, 1, 0.72).move(0, ch[1] - 0.06, 0))
        b.add("spine", lathe([(0.165, 0), (0.165, 0.22), (0.0, 0.22)], 8, col).scale(1, 1, 0.72).move(0, sp[1] - 0.14, 0))
        b.add("chest", box(0.03, 0.4, 0.01, C.TRIM_DARK).move(0, ch[1] - 0.06, 0.135))
    elif kind == "hivis":
        b.add("chest", box(0.34, 0.3, 0.25, C.FIRE).move(0, ch[1] - 0.04, 0), box(0.35, 0.03, 0.26, C.CREAM).move(0, ch[1] + 0.02, 0))
    elif kind == "backpack":
        b.add("chest", box(0.26, 0.32, 0.14, col).move(0, ch[1] - 0.04, -0.18), box(0.2, 0.08, 0.04, C.TRIM).move(0, ch[1] + 0.05, -0.26),
              cylinder(0.05, 0.05, 0.28, 6, C.REED).rot("z", 90).move(0, ch[1] + 0.2, -0.18))
    # ---- head wear
    elif kind == "straw_hat":
        b.add("head", lathe([(0.3, 0), (0.28, 0.02), (0.14, 0.04), (0.13, 0.13), (0.0, 0.15)], 12, C.WOOD_LIGHT).move(*(hc + (0, 0.07, 0))),
              cylinder(0.135, 0.135, 0.03, 12, col).move(*(hc + (0, 0.1, 0))))
    elif kind == "kasa":
        b.add("head", lathe([(0.32, 0), (0.0, 0.2)], 12, C.WOOD_LIGHT).move(*(hc + (0, 0.08, 0))))
    elif kind == "helmet":
        b.add("head", icosphere(0.15, 1, C.STONE_LIGHT).scale(1, 0.85, 1.05).move(*(hc + (0, 0.04, -0.01))),
              box(0.03, 0.12, 0.03, C.STONE_LIGHT).move(hc[0], hc[1] - 0.04, 0.14))
        b.parts[-2] = (b.parts[-2][0], _half(b.parts[-2][1], top=hc[1] - 0.02))
    elif kind == "crest_helmet":
        b.add("head", icosphere(0.15, 1, C.STONE_LIGHT).scale(1, 0.85, 1.05).move(*(hc + (0, 0.04, -0.01))))
        b.parts[-1] = (b.parts[-1][0], _half(b.parts[-1][1], top=hc[1] - 0.02))
        b.add("head", box(0.04, 0.12, 0.3, col).move(hc[0], hc[1] + 0.15, -0.02))
        for s in (-1, 1):
            b.add("head", box(0.02, 0.14, 0.08, C.METAL).move(s * 0.13, hc[1] - 0.06, 0.05))
    elif kind == "turban":
        b.add("head", icosphere(0.155, 1, col).scale(1.05, 0.7, 1.05).move(*(hc + (0, 0.08, -0.01))),
              blob(0.03, C.ACCENT, hc + (0, 0.1, 0.14)))
    elif kind == "headscarf":
        b.add("head", icosphere(0.15, 1, col).scale(1.02, 1.0, 1.05).move(*(hc + (0, 0.03, -0.02))))
        b.parts[-1] = (b.parts[-1][0], _cut_face(b.parts[-1][1], hc))
        b.add("chest", box(0.26, 0.2, 0.18, col).move(0, ch[1] + 0.12, -0.02))
    elif kind == "hood":
        b.add("head", icosphere(0.16, 1, col).scale(1.02, 1.05, 1.08).move(*(hc + (0, 0.02, -0.025))))
        b.parts[-1] = (b.parts[-1][0], _cut_face(b.parts[-1][1], hc))
        b.add("chest", lathe([(0.18, 0), (0.12, 0.12), (0.0, 0.14)], 8, col).move(0, ch[1] + 0.12, -0.02))
    elif kind == "crown":
        b.add("head", cylinder(0.12, 0.13, 0.06, 10, C.FLOWER_YELLOW).move(*(hc + (0, 0.1, 0))))
        for k in range(5):
            a = 2 * math.pi * k / 5
            b.add("head", lathe([(0.025, 0), (0.0, 0.06)], 4, C.FLOWER_YELLOW).move(hc[0] + math.cos(a) * 0.12, hc[1] + 0.16, math.sin(a) * 0.12))
        b.add("head", blob(0.02, C.RED, hc + (0, 0.13, 0.13), sub=0))
    elif kind == "wizard_hat":
        b.add("head", lathe([(0.3, 0), (0.28, 0.02), (0.14, 0.05), (0.08, 0.3), (0.0, 0.5)], 10, col).rot("x", -8).move(*(hc + (0, 0.07, 0))))
    elif kind == "cap":
        b.add("head", icosphere(0.14, 1, col).scale(1, 0.55, 1).move(*(hc + (0, 0.07, 0))), box(0.16, 0.02, 0.12, col).move(hc[0], hc[1] + 0.06, 0.14))
    elif kind == "helmet_work":
        b.add("head", icosphere(0.155, 1, C.FLOWER_YELLOW).scale(1, 0.75, 1.05).move(*(hc + (0, 0.07, 0))), box(0.26, 0.02, 0.32, C.FLOWER_YELLOW).move(hc[0], hc[1] + 0.03, 0.01))
    elif kind == "scholar_hat":
        b.add("head", cylinder(0.13, 0.12, 0.12, 8, C.TRIM_DARK).move(*(hc + (0, 0.08, 0))), box(0.4, 0.02, 0.06, C.TRIM_DARK).move(hc[0], hc[1] + 0.17, -0.02))
    elif kind == "headband":
        b.add("head", cylinder(0.138, 0.138, 0.035, 10, col).move(*(hc + (0, 0.04, 0))))
    elif kind == "veil":
        b.add("head", box(0.2, 0.12, 0.02, col).move(hc[0], hc[1] - 0.06, 0.13))
    # ---- held items
    elif kind in ("pitchfork", "spear", "staff", "fishing_rod", "torch", "broom"):
        hn = H("hand_r")
        L = {"pitchfork": 1.6, "spear": 1.9, "staff": 1.7, "fishing_rod": 2.0, "torch": 0.6, "broom": 1.4}[kind]
        top = hn + (0, L * 0.6, 0.02)
        bot = hn - (0, L * 0.4, -0.02)
        if kind == "fishing_rod":
            top = hn + (0, 0.9, 1.4); bot = hn - (0, 0.1, 0.1)
        b.add("hand_r", seg(bot, top, 0.018, 0.014, C.WOOD, 5))
        if kind == "pitchfork":
            for dx in (-0.05, 0, 0.05):
                b.add("hand_r", seg(top + (dx, 0, 0), top + (dx, 0.18, 0), 0.008, 0.004, C.METAL, 4))
            b.add("hand_r", box(0.12, 0.02, 0.02, C.METAL).move(*top))
        elif kind == "spear":
            b.add("hand_r", lathe([(0.03, 0), (0.0, 0.22)], 4, C.STONE_LIGHT).move(*top))
        elif kind == "staff":
            b.add("hand_r", blob(0.06, col if col != C.CLOTH else C.LAMP, top + (0, 0.04, 0)))
        elif kind == "torch":
            b.add("hand_r", cylinder(0.04, 0.03, 0.08, 6, C.CLOTH).move(*top),
                  lathe([(0.0, 0), (0.06, 0.04), (0.04, 0.12), (0.0, 0.24)], 6, C.FIRE).move(*(top + (0, 0.06, 0))))
        elif kind == "broom":
            b.add("hand_r", lathe([(0.0, -0.3), (0.09, -0.3), (0.03, 0)], 7, C.REED).move(*bot))
        elif kind == "fishing_rod":
            b.add("hand_r", seg(top, top + (0, -0.8, 0.1), 0.003, 0.003, C.CREAM, 3))
    elif kind in ("hammer", "sword", "club", "katana", "gladius", "dagger", "book", "scroll", "fan", "lantern", "basket", "coin_purse", "phone"):
        hn = H("hand_r") if kind not in ("basket", "book", "lantern") else H("hand_l")
        jn = "hand_r" if kind not in ("basket", "book", "lantern") else "hand_l"
        g = hn + (0, -0.03, 0.02)
        if kind == "hammer":
            b.add(jn, seg(g - (0, 0.08, 0), g + (0, 0.0, 0.35), 0.018, 0.018, C.WOOD, 5), box(0.07, 0.07, 0.15, C.METAL).move(*(g + (0, -0.035, 0.38))).rot("x", 0))
        elif kind in ("sword", "gladius", "katana", "dagger"):
            L = {"sword": 0.8, "gladius": 0.55, "katana": 0.85, "dagger": 0.3}[kind]
            dirv = np.array((0, -0.45, 0.9)); dirv /= np.linalg.norm(dirv)
            tip = g + dirv * L
            b.add(jn, seg(g - dirv * 0.08, g + dirv * 0.04, 0.02, 0.02, C.TRIM_DARK if kind != "katana" else C.CLOTH, 5))
            b.add(jn, box(0.16 if kind != "katana" else 0.06, 0.03, 0.03, C.FLOWER_YELLOW if kind != "katana" else C.TRIM_DARK).move(*(g + dirv * 0.05 - (0, 0.015, 0))))
            b.add(jn, seg(g + dirv * 0.06, tip, 0.022, 0.006, C.STONE_LIGHT, 4))
        elif kind == "club":
            b.add(jn, seg(g - (0, 0, 0.05), g + (0, 0.02, 0.5), 0.025, 0.06, C.WOOD, 6))
        elif kind == "book":
            b.add(jn, box(0.16, 0.2, 0.04, col).move(*(g + (0, -0.1, 0.06))))
        elif kind == "scroll":
            b.add(jn, cylinder(0.025, 0.025, 0.26, 6, C.PAPER).rot("z", 90).move(*(g + (0, 0, 0.04))))
        elif kind == "fan":
            b.add(jn, lathe([(0.0, 0), (0.1, 0.0), (0.0, 0.001)], 7, col).rot("x", -90).move(*(g + (0, 0.05, 0.05))))
        elif kind == "lantern":
            b.add(jn, seg(g, g - (0, 0.1, 0), 0.006, 0.006, C.METAL, 3), box(0.1, 0.14, 0.1, C.LAMP).move(*(g - (0, 0.24, 0))),
                  box(0.12, 0.02, 0.12, C.METAL).move(*(g - (0, 0.1, 0))))
        elif kind == "basket":
            b.add(jn, lathe([(0.0, 0), (0.12, 0.02), (0.15, 0.14), (0.0, 0.14)], 8, C.WOOD_LIGHT).move(*(g - (0, 0.2, -0.08))),
                  blob(0.05, C.RED, g - (0, 0.04, -0.08), sub=0), blob(0.05, C.FLOWER_YELLOW, g - (0, 0.05, -0.12), sub=0))
        elif kind == "coin_purse":
            b.add("hips", blob(0.06, C.TRIM, H("hips") + (0.17, -0.1, 0.05), (1, 1.3, 1)))
        elif kind == "phone":
            b.add(jn, box(0.06, 0.11, 0.01, C.TRIM_DARK).move(*(g + (0, 0.02, 0.06))))
    elif kind == "shield":
        hn = H("forearm_l")
        rnd = lathe([(0.0, 0), (0.25, 0.0), (0.25, 0.04), (0.0, 0.06)], 12, col).rot("z", 90)
        b.add("forearm_l", rnd.move(*(hn + (0.07, -0.1, 0.02))), blob(0.05, C.METAL, hn + (0.13, -0.1, 0.02)))
    elif kind == "scutum":
        hn = H("forearm_l")
        b.add("forearm_l", box(0.06, 0.7, 0.42, col).move(*(hn + (0.1, -0.45, 0.04))), blob(0.05, C.FLOWER_YELLOW, hn + (0.13, -0.1, 0.04)))
    elif kind == "glow_eyes":
        for s in (-1, 1):
            b.add("head", box(0.03, 0.03, 0.01, C.LAVA).move(s * 0.045, hc[1], 0.125))


def _half(m, back=False, top=None):
    """Keep only back-half (z < 0.02) or upper part (y > top) of a mesh."""
    cen = m.v[m.f].mean(1)
    sel = np.ones(len(m.f), bool)
    if back:
        sel &= cen[:, 2] < 0.02
    if top is not None:
        sel &= cen[:, 1] > top
    return Mesh(m.v, m.f[sel], m.c[sel])


def _cut_face(m, hc):
    """Open a hood / scarf in front of the face."""
    cen = m.v[m.f].mean(1)
    sel = ~((cen[:, 2] > 0.05) & (np.abs(cen[:, 1] - hc[1]) < 0.11) & (np.abs(cen[:, 0]) < 0.11))
    return Mesh(m.v, m.f[sel], m.c[sel])


# ===================================================================== skeleton (undead)
def skeleton_body(o, rng):
    b = Body(HUMAN)
    H = lambda n: b.head(n)
    bone = C.CREAM
    for s, side in ((1, "l"), (-1, "r")):
        b.add(f"thigh_{side}", seg(H(f"thigh_{side}"), H(f"shin_{side}"), 0.025, 0.02, bone, 5), blob(0.04, bone, H(f"shin_{side}")))
        b.add(f"shin_{side}", seg(H(f"shin_{side}"), H(f"foot_{side}"), 0.022, 0.018, bone, 5))
        b.add(f"foot_{side}", box(0.07, 0.04, 0.16, bone).move(H(f"foot_{side}")[0], 0.0, 0.04))
        b.add(f"upperarm_{side}", seg(H(f"upperarm_{side}"), H(f"forearm_{side}"), 0.022, 0.02, bone, 5), blob(0.035, bone, H(f"forearm_{side}")))
        b.add(f"forearm_{side}", seg(H(f"forearm_{side}"), H(f"hand_{side}"), 0.02, 0.016, bone, 5))
        b.add(f"hand_{side}", box(0.05, 0.08, 0.03, bone).move(*(H(f"hand_{side}") - (0, 0.05, 0))))
    hp, sp, ch, hd = H("hips"), H("spine"), H("chest"), H("head")
    b.add("hips", lathe([(0.0, -0.14), (0.05, -0.14), (0.12, -0.1), (0.15, 0)], 8, bone).scale(1, 1, 0.6).move(0, hp[1] + 0.03, 0))
    for k in range(5):
        b.add("spine", box(0.06, 0.035, 0.05, bone).move(0, sp[1] - 0.1 + k * 0.045, -0.04))
    for k in range(5):                                        # ribs
        y = ch[1] + 0.16 - k * 0.055
        r = 0.15 - abs(k - 1.5) * 0.015
        b.add("chest", lathe([(r, 0), (r, 0.025), (r - 0.02, 0.025), (r - 0.02, 0)], 10, bone).scale(1, 1, 0.7).move(0, y, 0))
    b.add("chest", box(0.04, 0.26, 0.03, bone).move(0, ch[1] - 0.02, 0.1), seg(ch + (0, 0.18, 0), hd, 0.025, 0.025, bone, 5),
          box(0.42, 0.04, 0.05, bone).move(0, ch[1] + 0.17, 0))
    hc = hd + (0, 0.13, 0)
    b.add("head", icosphere(0.12, 1, bone).scale(0.95, 1.05, 1.05).move(*hc), box(0.15, 0.06, 0.1, bone).move(hc[0], hc[1] - 0.12, 0.04))
    for s in (-1, 1):
        b.add("head", box(0.045, 0.045, 0.02, C.SOIL_DARK).move(s * 0.045, hc[1], 0.11), box(0.02, 0.02, 0.01, C.LAVA).move(s * 0.045, hc[1], 0.12))
    b.add("head", box(0.03, 0.04, 0.02, C.SOIL_DARK).move(0, hc[1] - 0.05, 0.115))
    for piece in o.get("wear", []):
        _wear(b, piece, o, H, rng)
    _big_head(b, hd, 1.15)
    return b


# ===================================================================== quadrupeds
def quadruped(o, rng):
    """Chunky low-poly four-legger. o: L (body length), leg (ground to belly), bh/bw (body height/width),
    neck (length), neck_a (deg above horizontal), hr (skull radius), ml (muzzle length), pitch (muzzle
    down-angle), plus colors and features (ears, horns, antlers, mane, tail, wool, hump, spots, trunk ...)."""
    L, leg, bh, bw = o["L"], o["leg"], o["bh"], o["bw"]
    col, col2 = o.get("color", C.SOIL), o.get("color2", C.CREAM)
    cy = leg + bh / 2                                             # body centre height
    na = math.radians(o.get("neck_a", 40))
    nk = np.array((0, cy + bh * 0.25, L * 0.4))
    hd = nk + np.array((0, math.sin(na), math.cos(na))) * o.get("neck", 0.2)
    lx, lz = bw * 0.3, L * 0.33
    spec = [("body", None, (0, cy, 0)), ("neck", "body", tuple(nk)), ("head", "neck", tuple(hd)),
            ("tail", "body", (0, cy + bh * 0.3, -L * 0.48)),
            ("leg_fl", "body", (lx, leg + bh * 0.2, lz)), ("leg_fr", "body", (-lx, leg + bh * 0.2, lz)),
            ("leg_bl", "body", (lx, leg + bh * 0.2, -lz)), ("leg_br", "body", (-lx, leg + bh * 0.2, -lz))]
    b = Body(spec); H = lambda n: b.head(n)
    # --- body: barrel + chest + haunch, belly in second colour
    b.add("body", icosphere(0.5, 1, col).scale(bw, bh, L * 0.92).move(0, cy, 0),
          icosphere(0.5, 1, col).scale(bw * 1.04, bh * 1.04, L * 0.45).move(0, cy + bh * 0.04, L * 0.22),
          icosphere(0.5, 1, col).scale(bw * 1.02, bh * 1.0, L * 0.42).move(0, cy + bh * 0.02, -L * 0.24))
    if o.get("belly", True):
        b.add("body", icosphere(0.5, 1, col2).scale(bw * 0.8, bh * 0.5, L * 0.7).move(0, cy - bh * 0.24, 0))
    if o.get("wool"):
        for _ in range(int(30 * max(1, L / 0.8))):
            a_ = rng.uniform(-0.4, math.pi + 0.4); z = rng.uniform(-L * 0.45, L * 0.45)
            rr = 1 - (z / (L * 0.55)) ** 2
            b.add("body", icosphere(bw * 0.17, 0, o["wool"]).move(math.cos(a_) * bw * 0.45 * rr ** 0.5, cy + math.sin(a_) * bh * 0.45 * rr ** 0.5, z))
    if o.get("hump"):
        b.add("body", icosphere(0.5, 1, col).scale(bw * 0.7, bh * 0.8, L * 0.35).move(0, cy + bh * 0.5, -L * 0.02))
    if o.get("spots"):
        cen = [np.array((rng.choice([-1, 1]) * bw * 0.5, cy + rng.uniform(-0.1, 0.45) * bh, rng.uniform(-0.4, 0.4) * L)) for _ in range(7)]
        cen += [np.array((0, cy + bh * 0.5, rng.uniform(-0.3, 0.3) * L))]
        rad = [rng.uniform(0.12, 0.2) * L for _ in cen]
        for i, (j, m) in enumerate(b.parts):
            if j == "body":
                b.parts[i] = (j, m.paint(lambda n_, c_: o["spots"] if any(np.linalg.norm((c_ - q_) * (1, 1.3, 1)) < r_ for q_, r_ in zip(cen, rad)) else None))
    if o.get("udder"):
        b.add("body", icosphere(bw * 0.14, 0, C.SKIN_LIGHT).move(0, cy - bh * 0.48, -L * 0.2))
    if o.get("saddle"):
        b.add("body", icosphere(0.5, 1, o["saddle"]).scale(bw * 1.1, bh * 0.25, L * 0.3).move(0, cy + bh * 0.42, L * 0.02),
              box(bw * 1.12, bh * 0.55, L * 0.08, o["saddle"]).move(0, cy - bh * 0.1, L * 0.02),
              box(0.03, 0.12, 0.05, C.METAL).move(bw * 0.58, cy - bh * 0.3, L * 0.02), box(0.03, 0.12, 0.05, C.METAL).move(-bw * 0.58, cy - bh * 0.3, L * 0.02))
    # --- legs: thigh blob, tapered leg, hoof / paw
    lr = o.get("leg_r", bw * 0.13)
    for side in ("fl", "fr", "bl", "br"):
        top = H(f"leg_{side}")
        back = side[0] == "b"
        thigh_r = lr * (o.get("haunch", 2.1) if back else 1.7)
        foot = np.array((top[0], 0.0, top[2] + (0.0 if not back else lr * 0.3)))
        knee = (top + foot) / 2 + (0, 0, -lr * 0.6 if back else lr * 0.3)
        b.add(f"leg_{side}", icosphere(thigh_r, 1, col).scale(0.75, 1.6, 1.15).move(*(top + (0, thigh_r * 0.15, 0))),
              seg(top, knee, lr * 1.1, lr * 0.9, col, 6), seg(knee, foot + (0, 0.03, 0), lr * 0.9, lr * 0.75, o.get("sock", col), 6))
        hoof = o.get("hoof")
        if hoof:
            b.add(f"leg_{side}", cylinder(lr * 0.85, lr * 0.75, min(0.07, leg * 0.18), 6, hoof).move(foot[0], 0, foot[2]))
        else:
            b.add(f"leg_{side}", icosphere(lr * 1.0, 0, o.get("sock", col)).scale(1.1, 0.6, 1.5).move(foot[0], lr * 0.4, foot[2] + lr * 0.4))
    # --- neck
    nr = o.get("neck_r", min(bw, bh) * 0.3)
    b.add("neck", seg(nk - (0, bh * 0.1, 0.0), hd, nr * 1.2, nr * 0.85, col, 7))
    if o.get("mane"):
        steps = 7
        for k in range(steps):
            t = 0.85 * k / (steps - 1)
            pnt = nk + (hd - nk) * t + (0, nr * 0.9, -nr * 0.4)
            b.add("neck", box(nr * 0.35, nr * 0.9, nr * 0.9, o["mane"]).move(*pnt))
    # --- head: skull + muzzle along the pitch direction
    hr, ml = o.get("hr", 0.1), o.get("ml", 0.1)
    pt = math.radians(o.get("pitch", 20))
    fwd = np.array((0, -math.sin(pt), math.cos(pt)))
    hcol = o.get("head_color", col)
    b.add("head", icosphere(hr, 1, hcol).scale(0.95, 1.0, 1.1).move(*hd))
    tip = hd + fwd * (hr * 0.6 + ml)
    mr = o.get("muzzle_r", hr * 0.62)
    if o.get("trunk"):
        mid = hd + fwd * hr + (0, -0.05, 0.1)
        end = mid + (0, -o["trunk"], 0.08)
        b.add("head", seg(hd, mid, mr, mr * 0.75, hcol, 7), seg(mid, end, mr * 0.75, mr * 0.45, hcol, 7))
        tip = end
    else:
        b.add("head", seg(hd + fwd * hr * 0.2, tip, mr, mr * o.get("snout", 0.75), hcol, 7))
        b.add("head", icosphere(mr * o.get("snout", 0.75) * 1.05, 0, o.get("nose", C.TRIM_DARK)).scale(1, 0.8, 0.55).move(*tip))
    eye_r = hr * 0.17
    for s in (-1, 1):
        eye = hd + fwd * hr * 0.35 + (s * hr * 0.78, hr * 0.32, 0)
        b.add("head", icosphere(eye_r, 0, C.HAIR_BLACK).move(*eye), icosphere(eye_r * 0.4, 0, C.FLOWER_WHITE).move(*(eye + (s * eye_r * 0.4, eye_r * 0.5, eye_r * 0.6))))
        ear = o.get("ears", "point")
        base_ = hd + (s * hr * 0.55, hr * 0.7, -hr * 0.15)
        er = o.get("ear_size", 1.0) * hr
        if ear == "point":
            b.add("head", lathe([(er * 0.38, 0), (0.0, er * 0.95)], 4, col).scale(1, 1, 0.55).rot("z", -s * 18).move(*base_),
                  lathe([(er * 0.22, 0), (0.0, er * 0.7)], 4, col2).scale(1, 1, 0.3).rot("z", -s * 18).move(*(base_ + (0, 0.005, er * 0.12))))
        elif ear == "long":
            b.add("head", icosphere(0.5, 1, col).scale(er * 0.4, er * 1.8, er * 0.22).rot("z", -s * 8).move(*(base_ + (0, er * 0.8, 0))),
                  icosphere(0.5, 1, col2).scale(er * 0.25, er * 1.5, er * 0.1).rot("z", -s * 8).move(*(base_ + (0, er * 0.8, er * 0.06))))
        elif ear == "floppy":
            b.add("head", icosphere(0.5, 1, o.get("ear_color", col)).scale(er * 0.22, er * 0.95, er * 0.5).rot("z", s * 22).move(*(hd + (s * hr * 0.92, hr * 0.1, -hr * 0.1))))
        elif ear == "side":
            b.add("head", icosphere(0.5, 1, col).scale(er * 0.85, er * 0.3, er * 0.45).rot("z", s * 20).move(*(hd + (s * hr * 1.05, hr * 0.35, -hr * 0.1))))
        elif ear == "round":
            b.add("head", icosphere(er * 0.3, 1, col).scale(1, 1, 0.55).move(*(hd + (s * hr * 0.62, hr * 0.8, -hr * 0.2))))
        elif ear == "big":
            b.add("head", icosphere(0.5, 1, col).scale(er * 0.15, er * 1.5, er * 1.3).rot("y", s * 25).move(*(hd + (s * hr * 1.05, hr * 0.1, -hr * 0.4))))
        if o.get("horns") == "cow":
            b.add("head", seg(hd + (s * hr * 0.5, hr * 0.7, -hr * 0.1), hd + (s * hr * 1.1, hr * 1.05, hr * 0.05), hr * 0.12, hr * 0.04, C.CREAM, 5))
        elif o.get("horns") == "goat":
            p0 = hd + (s * hr * 0.3, hr * 0.8, -hr * 0.1)
            p1 = p0 + (s * hr * 0.1, hr * 0.5, -hr * 0.4); p2 = p1 + (s * hr * 0.15, -hr * 0.1, -hr * 0.45)
            b.add("head", seg(p0, p1, hr * 0.13, hr * 0.1, C.STONE, 5), seg(p1, p2, hr * 0.1, hr * 0.03, C.STONE, 5))
        elif o.get("horns") == "tusk":
            p0 = hd + fwd * hr * 0.9 + (s * mr * 0.7, -mr * 0.5, 0)
            b.add("head", seg(p0, p0 + (s * 0.02, hr * 0.35 if not o.get("trunk") else -0.1, hr * 0.5), hr * 0.08, hr * 0.03, C.FLOWER_WHITE, 5))
        if o.get("antlers"):
            p0 = hd + (s * hr * 0.4, hr * 0.85, -hr * 0.1)
            p1 = p0 + (s * hr * 1.2, hr * 2.6, -hr * 0.6)
            b.add("head", seg(p0, p1, hr * 0.1, hr * 0.05, C.WOOD_LIGHT, 4))
            for t, d in ((0.35, (s * hr * 0.2, hr * 0.8, hr * 0.7)), (0.7, (s * hr * 0.6, hr * 0.7, hr * 0.4)), (0.55, (s * hr * 0.8, hr * 0.3, -hr * 0.5))):
                q0 = p0 + (p1 - p0) * t
                b.add("head", seg(q0, q0 + d, hr * 0.07, hr * 0.03, C.WOOD_LIGHT, 4))
    if o.get("beard"):
        b.add("head", lathe([(0.0, 0), (hr * 0.25, hr * 0.5), (0.0, hr * 0.7)], 5, col2).rot("x", 180).move(*(hd + fwd * hr * 0.9 - (0, mr * 0.7, 0))))
    if o.get("blaze"):
        b.add("head", box(hr * 0.35, hr * 0.05, ml * 0.9, C.FLOWER_WHITE).rot("x", math.degrees(pt)).move(*(hd + fwd * hr * 0.3 + (0, mr * 0.85, 0))))
    if o.get("mask"):
        b.add("head", seg(hd + fwd * hr * 0.4 - (0, mr * 0.25, 0), tip - (0, mr * 0.2, 0), mr * 0.85, mr * 0.6, o["mask"], 7))
    # --- tail
    tb = H("tail"); tl = o.get("tail_len", L * 0.4); tcol = o.get("tail_color", col)
    tk = o.get("tail", "thin")
    if tk == "thin":
        mid = tb + (0, -tl * 0.2, -tl * 0.5)
        b.add("tail", seg(tb, mid, bw * 0.07, bw * 0.05, col, 5), seg(mid, mid + (0, -tl * 0.45, -tl * 0.25), bw * 0.05, bw * 0.03, col, 5))
    elif tk == "bushy":
        end = tb + (0, tl * 0.3, -tl)
        r = bw * o.get("tail_w", 0.22)
        b.add("tail", spindle(tb + (0, 0, 0.06), end * 1 - (0, 0, 0) , [(0.0, 0), (r * 0.45, 0.12), (r, 0.5), (r * 0.8, 0.78), (0.0, 1.0)], tcol),
              spindle(tb + (tb - tb) + (end - tb) * 0.78 + (0, 0, 0), end + (end - tb) * 0.1, [(r * 0.8, 0), (r * 0.5, 0.5), (0.0, 1.0)], o.get("tail_tip", col2)))
    elif tk == "up":
        mid = tb + (0, tl * 0.5, -tl * 0.3)
        b.add("tail", seg(tb, mid, bw * 0.09, bw * 0.07, col, 5), seg(mid, mid + (0, tl * 0.45, tl * 0.15), bw * 0.07, bw * 0.05, col, 5))
    elif tk == "hair":
        tc = o.get("tail_color", o.get("mane", col))
        b.add("tail", seg(tb, tb + (0, -tl * 0.15, -tl * 0.3), bw * 0.08, bw * 0.12, tc, 6),
              seg(tb + (0, -tl * 0.15, -tl * 0.3), tb + (0, -tl * 0.95, -tl * 0.4), bw * 0.12, bw * 0.06, tc, 6))
    elif tk == "curl":
        b.add("tail", seg(tb, tb + (0.02, 0.04, -0.05), bw * 0.04, bw * 0.03, col, 4), seg(tb + (0.02, 0.04, -0.05), tb + (-0.02, 0.07, -0.03), bw * 0.03, bw * 0.02, col, 4))
    elif tk == "stub":
        b.add("tail", icosphere(bw * 0.14, 1, o.get("tail_tip", col2)).move(*(tb + (0, 0, -bw * 0.05))))
    return b


def quad_clips(o):
    J = ["body", "neck", "head", "tail", "leg_fl", "leg_fr", "leg_bl", "leg_br"]
    sp = o.get("speed", 1.0)

    def idle(u):
        return {"neck": {"rotation": (3 * S(u), 0, 0)}, "head": {"rotation": (4 * S(u + 0.25), 8 * S(u * 2) if o.get("look", True) else 0, 0)},
                "tail": {"rotation": (0, 25 * S(u * 3), 0)}, "body": {"translation": (0, 0.005 * S(u), 0)}}

    def flex(p, leg, ph, u, amp):
        """Lower leg folds while the leg swings forward: carpus lifts the hoof back, hock brings it forward."""
        k = max(0.0, Cc(u + ph))
        p[leg + "_lo"] = {"rotation": ((1 if leg[4] == "f" else -1) * amp * 1.1 * k, 0, 0)}

    def walk(u, amp=22, bob=0.02):
        p = idle(u)
        for leg, ph in (("leg_fl", 0), ("leg_br", 0), ("leg_fr", 0.5), ("leg_bl", 0.5)):
            p[leg] = {"rotation": (-amp * S(u + ph), 0, 0)}
            flex(p, leg, ph, u, amp)
        p["body"] = {"translation": (0, bob * abs(S(u * 2)) - bob / 2, 0)}
        p["head"] = {"rotation": (5 * S(u * 2), 0, 0)}
        return p

    def run(u):
        p = walk(u, amp=40, bob=0.06)
        for leg, ph in (("leg_fl", 0), ("leg_fr", 0.1), ("leg_bl", 0.5), ("leg_br", 0.6)):
            p[leg] = {"rotation": (-40 * S(u + ph), 0, 0)}
            flex(p, leg, ph, u, 45)
        p["body"]["rotation"] = (6 * S(u), 0, 0)
        return p

    def eat(u):
        p = idle(u)
        p["neck"] = {"rotation": (55 + 4 * S(u * 2), 0, 0)}
        p["head"] = {"rotation": (20 + 6 * S(u * 4), 0, 0)}
        return p
    def attack(u):                       # lunge and bite / butt
        p = idle(u)
        w = min(1, u / 0.35); h = max(0.0, min(1, (u - 0.35) / 0.15)) * (1 - max(0.0, min(1, (u - 0.6) / 0.4)))
        p["body"] = {"translation": (0, -0.03 * w * (1 - h), 0.12 * h - 0.06 * w * (1 - h)), "rotation": (6 * w * (1 - h) - 8 * h, 0, 0)}
        p["neck"] = {"rotation": (-15 * w * (1 - h) + 30 * h, 0, 0)}
        p["head"] = {"rotation": (-20 * w * (1 - h) + 25 * h, 0, 0)}
        p["leg_bl"] = {"rotation": (12 * w, 0, 0)}; p["leg_br"] = {"rotation": (12 * w, 0, 0)}
        p["leg_fl"] = {"rotation": (-25 * h, 0, 0)}; p["leg_fr"] = {"rotation": (-20 * h, 0, 0)}
        p["tail"] = {"rotation": (-20 * w, 0, 0)}
        return p

    def hit(u):
        p = idle(u)
        k = min(1, u / 0.2) * (1 - max(0.0, (u - 0.35) / 0.65))
        p["body"] = {"translation": (0, 0, -0.08 * k), "rotation": (-8 * k, 0, 10 * k)}
        p["neck"] = {"rotation": (-25 * k, 15 * k, 0)}
        return p

    def die(u):
        e = 1 - (1 - min(1, u * 1.5)) ** 2
        lh = o.get("leg", 0.4) + o.get("bh", 0.3) * 0.3
        p = {"body": {"translation": (0, -lh * 0.55 * e, 0), "rotation": (0, 0, 80 * e)},
             "neck": {"rotation": (30 * e, 0, 0)}, "head": {"rotation": (20 * e, 0, 0)}, "tail": {"rotation": (30 * e, 0, 0)}}
        for leg, k in (("leg_fl", 1), ("leg_fr", -1), ("leg_bl", 1), ("leg_br", -1)):
            p[leg] = {"rotation": (-15 * e * k, 0, 0)}
        return p

    def sleep(u):
        lh = o.get("leg", 0.4) * 0.85
        p = {"body": {"translation": (0, -lh + 0.008 * S(u), 0)}, "neck": {"rotation": (35, 25, 0)}, "head": {"rotation": (25, 0, 0)},
             "tail": {"rotation": (10, 40, 0)}}
        p["leg_fl"] = {"rotation": (-75, 0, 0)}; p["leg_fr"] = {"rotation": (-75, 0, 0)}
        p["leg_bl"] = {"rotation": (70, 0, 0)}; p["leg_br"] = {"rotation": (70, 0, 0)}
        for lg in ("leg_fl", "leg_fr"):
            p[lg + "_lo"] = {"rotation": (60, 0, 0)}
        for lg in ("leg_bl", "leg_br"):
            p[lg + "_lo"] = {"rotation": (-60, 0, 0)}
        return p
    return {"idle": clip(2.0, idle, J), "walk": clip(0.9 / sp, walk, J), "run": clip(0.5 / sp, run, J), "eat": clip(1.6, eat, J),
            "attack": clip(0.8, attack, J), "hit": clip(0.5, hit, J), "die": clip(1.2, die, J), "sleep": clip(3.0, sleep, J)}


# ===================================================================== small creatures
def bird(o, rng):
    """Ground bird (chicken, duck) or flyer (gull, crow): body, head, 2 legs, 2 wings, tail."""
    s = o.get("size", 1.0)
    col, col2 = o.get("color", C.CREAM), o.get("color2", C.FLOWER_WHITE)
    spec = [("body", None, (0, 0.21 * s, 0)), ("head", "body", (0, 0.35 * s, 0.1 * s)),
            ("leg_l", "body", (0.05 * s, 0.13 * s, 0)), ("leg_r", "body", (-0.05 * s, 0.13 * s, 0)),
            ("wing_l", "body", (0.09 * s, 0.25 * s, 0)), ("wing_r", "body", (-0.09 * s, 0.25 * s, 0)), ("tail", "body", (0, 0.25 * s, -0.12 * s))]
    b = Body(spec); H = lambda n: b.head(n)
    b.add("body", blob(0.13 * s, col, (0, 0.23 * s, 0), (0.85, 0.85, 1.2)), blob(0.08 * s, col2, (0, 0.17 * s, 0.07 * s), (1, 0.8, 0.9)))
    hd = H("head")
    b.add("head", seg((0, 0.26 * s, 0.09 * s), hd, 0.05 * s, 0.045 * s, col, 6), blob(0.065 * s, col, hd + (0, 0.04 * s, 0.01 * s)),
          lathe([(0.025 * s, 0), (0.0, 0.07 * s)], 4, o.get("beak", C.FIRE)).rot("x", 90).move(*(hd + (0, 0.03 * s, 0.06 * s))))
    if o.get("bill"):
        b.parts[-1] = ("head", box(0.05 * s, 0.02 * s, 0.08 * s, o["beak"]).move(*(hd + (0, 0.02 * s, 0.08 * s))))
    for sx in (-1, 1):
        b.add("head", box(0.015 * s, 0.015 * s, 0.01 * s, C.HAIR_BLACK).move(sx * 0.05 * s, hd[1] + 0.05 * s, hd[2] + 0.04 * s))
    if o.get("comb"):
        b.add("head", box(0.015 * s, 0.05 * s, 0.07 * s, C.RED).move(0, hd[1] + 0.11 * s, hd[2]), box(0.02 * s, 0.04 * s, 0.02 * s, C.RED).move(0, hd[1] - 0.01 * s, hd[2] + 0.06 * s))
    for sx, side in ((1, "l"), (-1, "r")):
        lg = H(f"leg_{side}")
        b.add(f"leg_{side}", seg(lg, lg * (1, 0, 1) + (0, 0.01, 0), 0.012 * s, 0.01 * s, o.get("legs", C.FIRE), 4),
              box(0.05 * s, 0.01 * s, 0.07 * s, o.get("legs", C.FIRE)).move(lg[0], 0, 0.02 * s))
        wg = H(f"wing_{side}")
        span = o.get("span", 0.14) * s
        w = Mesh([(0, 0, 0.06 * s), (sx * span, -0.02 * s, 0.0), (sx * span * 0.7, -0.04 * s, -0.12 * s), (0, -0.05 * s, -0.1 * s)],
                 [(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2)], [o.get("wing_color", col)] * 4).move(*wg)
        b.add(f"wing_{side}", w)
    tl = H("tail")
    b.add("tail", lathe([(0.05 * s, 0), (0.0, 0.12 * s)], 4, o.get("tail_color", col)).rot("x", -70).move(*tl))
    return b


def bird_clips(o):
    J = ["body", "head", "leg_l", "leg_r", "wing_l", "wing_r", "tail"]

    fold = 1.0 if o.get("span") else 0.0      # flyers are modelled with open wings and fold them on the ground

    def idle(u):
        return {"head": {"rotation": (6 * S(u), 20 * S(u * 0.5), 0)}, "tail": {"rotation": (5 * S(u * 2), 0, 0)},
                "wing_l": {"rotation": (-68 * fold, 80 * fold, 4 * S(u))}, "wing_r": {"rotation": (-68 * fold, -80 * fold, -4 * S(u))}}

    def walk(u):
        p = idle(u)
        p["leg_l"] = {"rotation": (-35 * S(u), 0, 0)}; p["leg_r"] = {"rotation": (35 * S(u), 0, 0)}
        p["body"] = {"translation": (0, 0.015 * abs(S(u)), 0), "rotation": (0, 0, 5 * S(u))}
        p["head"] = {"rotation": (12 * S(u * 2), 0, 0), "translation": (0, 0, 0.02 * S(u * 2))}
        return p

    def peck(u):
        p = idle(u)
        k = (u * 2) % 1
        p["body"] = {"rotation": (35 * max(0, S(k)), 0, 0)}
        p["head"] = {"rotation": (40 * max(0, S(k)), 0, 0)}
        return p

    def fly(u):
        return {"wing_l": {"rotation": (0, 0, 55 * S(u))}, "wing_r": {"rotation": (0, 0, -55 * S(u))},
                "body": {"translation": (0, 0.04 * S(u) + 0.6, 0), "rotation": (-10, 0, 0)},
                "leg_l": {"rotation": (60, 0, 0)}, "leg_r": {"rotation": (60, 0, 0)}, "tail": {"rotation": (-10, 0, 0)}}
    def die(u):
        e = 1 - (1 - min(1, u * 1.5)) ** 2
        s = o.get("size", 1.0)
        return {"body": {"translation": (0, -0.1 * s * e, 0), "rotation": (0, 0, 85 * e)}, "head": {"rotation": (40 * e, 0, 0)},
                "wing_l": {"rotation": (-68 * fold, 80 * fold, 30 * e)}, "wing_r": {"rotation": (-68 * fold, -80 * fold, 0)}, "leg_l": {"rotation": (-40 * e, 0, 0)}, "leg_r": {"rotation": (-20 * e, 0, 0)}}
    return {"idle": clip(2.0, idle, J), "walk": clip(0.5, walk, J), "peck": clip(1.2, peck, J), "fly": clip(0.45 if o.get("small") else 0.7, fly, J),
            "die": clip(1.0, die, J)}


def bat(o, rng):
    spec = [("body", None, (0, 1.6, 0)), ("wing_l", "body", (0.06, 1.62, 0)), ("wing_r", "body", (-0.06, 1.62, 0))]
    b = Body(spec)
    col = o.get("color", C.TRIM_DARK)
    b.add("body", blob(0.08, col, (0, 1.6, 0), (0.9, 1.1, 1)), blob(0.06, col, (0, 1.7, 0.03)))
    for sx in (-1, 1):
        b.add("body", lathe([(0.025, 0), (0.0, 0.07)], 4, col).move(sx * 0.035, 1.74, 0.02), box(0.02, 0.02, 0.01, C.LAVA).move(sx * 0.025, 1.71, 0.085))
        side = "l" if sx > 0 else "r"
        pts = [(0.04 * sx, 1.64, 0), (0.22 * sx, 1.72, 0.0), (0.4 * sx, 1.62, -0.02), (0.3 * sx, 1.56, -0.03), (0.2 * sx, 1.58, -0.03), (0.1 * sx, 1.55, -0.02)]
        V = pts; F = [(0, 1, 5), (1, 4, 5), (1, 3, 4), (1, 2, 3)]
        w = Mesh(V, F + [(a, c, b_) for a, b_, c in F], [o.get("wing", C.SOIL_DARK)] * 8)
        b.add(f"wing_{side}", w, seg(pts[0], pts[1], 0.008, 0.006, col, 3), seg(pts[1], pts[2], 0.006, 0.004, col, 3))
    return b


def bat_clips(o):
    J = ["body", "wing_l", "wing_r"]

    def fly(u):
        return {"wing_l": {"rotation": (0, 0, 60 * S(u))}, "wing_r": {"rotation": (0, 0, -60 * S(u))},
                "body": {"translation": (0.05 * S(u * 0.5), 0.06 * S(u + 0.25), 0)}}
    def attack(u):
        p = fly(u * 2 % 1)
        k = math.sin(math.pi * u)
        p["body"] = {"translation": (0, -0.9 * k, 0.6 * k), "rotation": (35 * k, 0, 0)}
        return p

    def die(u):
        e = min(1, u * 1.2)
        return {"body": {"translation": (0, -1.55 * e * e, 0), "rotation": (0, 0, 160 * e)},
                "wing_l": {"rotation": (0, 0, 40 * e)}, "wing_r": {"rotation": (0, 0, -40 * e)}}
    return {"fly": clip(0.3, fly, J), "idle": clip(0.3, fly, J), "attack": clip(0.8, attack, J), "die": clip(1.0, die, J)}


def spider(o, rng):
    s = o.get("size", 1.0)
    spec = [("body", None, (0, 0.25 * s, 0))] + [(f"leg_{k}", "body", ((1 if k < 4 else -1) * 0.1 * s, 0.27 * s, (0.12 - (k % 4) * 0.08) * s)) for k in range(8)]
    b = Body(spec)
    col = o.get("color", C.TRIM_DARK)
    b.add("body", blob(0.16 * s, col, (0, 0.3 * s, -0.17 * s), (1, 0.85, 1.2)), blob(0.1 * s, col, (0, 0.27 * s, 0.07 * s)))
    if o.get("mark"):
        b.add("body", box(0.08 * s, 0.01 * s, 0.1 * s, o["mark"]).move(0, 0.43 * s, -0.17 * s))
    for k, (x, y) in enumerate(((-0.03, 0.3), (0.03, 0.3), (-0.05, 0.28), (0.05, 0.28))):
        b.add("body", blob(0.015 * s, C.LAVA, (x * s, y * s, 0.16 * s), sub=0))
    b.add("body", box(0.02 * s, 0.05 * s, 0.03 * s, C.HAIR_BLACK).move(-0.025 * s, 0.2 * s, 0.16 * s), box(0.02 * s, 0.05 * s, 0.03 * s, C.HAIR_BLACK).move(0.025 * s, 0.2 * s, 0.16 * s))
    for k in range(8):
        hp = b.head(f"leg_{k}") / 1.0
        sx = 1 if k < 4 else -1
        knee = hp + (sx * 0.16 * s, 0.12 * s, (0.08 - (k % 4) * 0.05) * s)
        foot = knee * (1, 0, 1) + (sx * 0.12 * s, 0, 0)
        b.add(f"leg_{k}", seg(hp, knee, 0.022 * s, 0.018 * s, col, 4), seg(knee, foot, 0.018 * s, 0.008 * s, col, 4))
    return b


def spider_clips(o):
    J = ["body"] + [f"leg_{k}" for k in range(8)]

    def walk(u):
        p = {"body": {"translation": (0, 0.01 * abs(S(u * 2)), 0)}}
        for k in range(8):
            ph = (k % 2) * 0.5 + (k >= 4) * 0.5
            p[f"leg_{k}"] = {"rotation": (0, 18 * S(u + ph), 12 * max(0, S(u + ph + 0.25)) * (1 if k < 4 else -1))}
        return p

    def idle(u):
        p = {"body": {"translation": (0, 0.008 * S(u), 0)}}
        for k in range(8):
            p[f"leg_{k}"] = {"rotation": (0, 3 * S(u + k * 0.1), 0)}
        return p
    def attack(u):
        k = math.sin(math.pi * min(1, u / 0.6))
        p = {"body": {"rotation": (-25 * k, 0, 0), "translation": (0, 0.04 * k, 0.05 * k)}}
        for i in range(8):
            front = i % 4 == 0
            p[f"leg_{i}"] = {"rotation": (-50 * k if front else 0, 0, (15 * k if front else 4 * k) * (1 if i < 4 else -1))}
        return p

    def die(u):
        e = min(1, u * 1.5)
        p = {"body": {"translation": (0, 0.05 * e, 0), "rotation": (0, 0, 180 * e)}}
        for i in range(8):
            p[f"leg_{i}"] = {"rotation": (0, 0, -60 * e * (1 if i < 4 else -1))}
        return p
    return {"idle": clip(2.0, idle, J), "walk": clip(0.5, walk, J), "attack": clip(0.9, attack, J), "die": clip(1.0, die, J)}


def slime(o, rng):
    b = Body([("body", None, (0, 0.0, 0))])
    col = o.get("color", C.ACCENT)
    b.add("body", lathe([(0.0, 0), (0.42, 0.0), (0.45, 0.12), (0.36, 0.32), (0.18, 0.45), (0.0, 0.48)], 12, col))
    for sx in (-1, 1):
        b.add("body", blob(0.06, C.FLOWER_WHITE, (sx * 0.13, 0.3, 0.3)), blob(0.03, C.HAIR_BLACK, (sx * 0.13, 0.3, 0.35), sub=0))
    b.add("body", box(0.14, 0.03, 0.02, C.ACCENT_DARK).move(0, 0.18, 0.38))
    for _ in range(5):
        a = rng.uniform(0, 2 * math.pi)
        b.add("body", blob(0.04, C.FLOWER_WHITE, (math.cos(a) * 0.2, rng.uniform(0.1, 0.35), math.sin(a) * 0.15), sub=0))
    return b


def slime_clips(o):
    def idle(u):
        return {"body": {"scale": (1 + 0.05 * S(u), 1 - 0.06 * S(u), 1 + 0.05 * S(u))}}

    def hop(u):
        k = u
        air = max(0, S(k * 1.0 - 0.0)) if k < 0.5 else 0
        squash = 0.15 * max(0, -S(k))
        return {"body": {"translation": (0, 0.5 * air, 0), "scale": (1 + squash, 1 - squash + 0.1 * air, 1 + squash)}}
    def attack(u):
        k = math.sin(math.pi * min(1, u / 0.5)); pre = max(0, 1 - u / 0.2) * min(1, u / 0.1)
        return {"body": {"translation": (0, 0.25 * k, 0.4 * k), "scale": (1 + 0.15 * pre - 0.1 * k, 1 - 0.2 * pre + 0.25 * k, 1 + 0.15 * pre - 0.1 * k)}}

    def hit(u):
        k = math.sin(math.pi * u)
        return {"body": {"scale": (1 + 0.25 * k, 1 - 0.3 * k, 1 + 0.25 * k)}}

    def die(u):
        e = min(1, u * 1.3)
        return {"body": {"scale": (1 + 0.6 * e, max(0.05, 1 - 0.95 * e), 1 + 0.6 * e)}}
    return {"idle": clip(1.2, idle, ["body"], paths=("scale",)), "walk": clip(0.9, hop, ["body"]),
            "attack": clip(0.8, attack, ["body"]), "hit": clip(0.5, hit, ["body"]), "die": clip(1.0, die, ["body"])}


def fish(o, rng):
    s = o.get("size", 1.0)
    b = Body([("body", None, (0, 0.0, 0.05 * s)), ("tail", "body", (0, 0.0, -0.12 * s))])
    col = o.get("color", C.STONE_LIGHT)
    body = lathe([(0.0, -0.15), (0.05, -0.1), (0.07, 0.02), (0.04, 0.13), (0.0, 0.16)], 7, col).rot("x", 90).scale(0.55 * s, 1 * s, 1 * s)
    b.add("body", body, blob(0.012 * s, C.HAIR_BLACK, (0.035 * s, 0.015 * s, 0.1 * s), sub=0), blob(0.012 * s, C.HAIR_BLACK, (-0.035 * s, 0.015 * s, 0.1 * s), sub=0),
          Mesh([(0, 0.06 * s, 0.04 * s), (0, 0.12 * s, -0.04 * s), (0, 0.06 * s, -0.08 * s)], [(0, 1, 2), (0, 2, 1)], [o.get("fin", col)] * 2))
    b.add("tail", Mesh([(0, 0, -0.12 * s), (0, 0.08 * s, -0.24 * s), (0, -0.08 * s, -0.24 * s)], [(0, 1, 2), (0, 2, 1)], [o.get("fin", col)] * 2))
    return b


def fish_clips(o):
    def swim(u):
        return {"body": {"rotation": (0, 10 * S(u), 0)}, "tail": {"rotation": (0, -35 * S(u), 0)}}
    return {"idle": clip(1.0, swim, ["body", "tail"]), "walk": clip(0.5, swim, ["body", "tail"])}
