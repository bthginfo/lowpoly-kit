"""Kit: fx. Animated effects as ordinary GLBs (rigid-skinned, same palette).

Loops (clip "ambient", play on spawn): rain, snowfall, falling leaves, chimney smoke, fire, fireflies,
magic circle, healing aura, clouds, magic bolt. Bursts (clip "play", once): sword slash, hit spark,
explosion, lightning, splash, dust puff. Rest pose = the effect at a representative moment, so a
static import still shows something sensible.

Weather volumes (rain, snow, leaves) cover 4 x 4 m and 6 m of height: tile them around the camera.
"""
import math
import numpy as np

from lpk.geo import Mesh, merge, box, cylinder, icosphere, lathe
from lpk.palette import C
from lpk.recipe import asset
from lpk.animate import Rig, S
from lpk.characters import seg

AREA, HEIGHT = 4.0, 6.0


class Fx:
    """Collect meshes per joint and build parts + rig."""

    def __init__(self, duration=4.0, clip="ambient"):
        self.rig = Rig(duration, clip)
        self.meshes = []          # (joint, mesh)

    def add(self, ji, *ms):
        for m in ms:
            self.meshes.append((ji, m))

    def joint(self, name, head, parent=0):
        return self.rig.joint(name, head, parent)

    def result(self, extras=None, collider=None):
        mesh = merge(*[m for _, m in self.meshes])
        fj = np.concatenate([np.full(len(m.f), j) for j, m in self.meshes])
        return {"parts": [(mesh, "palette")], "rig": self.rig.build([fj]), "collider": collider,
                "extras": {"fx": extras or {}}}


def _local(m, head):
    """Mesh authored around the origin -> placed at the joint head (rest pose)."""
    return m.move(*head)


# ------------------------------------------------------------------ weather
@asset("fx_rain", "fx", ["fx", "weather", "rain", "loop"], [{"seed": 9001, "suffix": "", "heavy": False},
       {"seed": 9002, "suffix": "heavy", "heavy": True}], name="Regen")
def fx_rain(rng, heavy=False):
    fx = Fx()
    n = 110 if heavy else 70
    for k in range(n):
        x, z = rng.uniform(-AREA / 2, AREA / 2, 2)
        y0 = rng.uniform(0, HEIGHT)
        L = rng.uniform(0.35, 0.6)
        head = (x, 0.0, z)
        ji = fx.joint(f"drop_{k}", head)
        fx.add(ji, box(0.012, L, 0.012, C.GLASS if k % 3 else C.ICE).move(x, 0, z).rot("x", 0))
        ph = (y0 / HEIGHT)
        cyc = int(rng.integers(5, 7)) if heavy else int(rng.integers(4, 6))
        drift = 0.25 if heavy else 0.12
        fx.rig.cycle(ji, (drift, HEIGHT, 0), (-drift, -HEIGHT, 0), cycles=cyc, phase=ph)
    for k in range(10):                                    # splash rings on the ground
        x, z = rng.uniform(-AREA / 2, AREA / 2, 2)
        ji = fx.joint(f"splash_{k}", (x, 0.01, z))
        ring = lathe([(0.06, 0), (0.09, 0.01), (0.07, 0.02)], 6, C.GLASS).move(x, 0.01, z)
        fx.add(ji, ring)
        ph = rng.uniform(0, 1)
        fx.rig.cycle(ji, (0, 0, 0), (0, 0, 0), cycles=4, phase=ph, path="scale",
                     shape=lambda f: (0.2 + 1.8 * f, 1.0 - 0.9 * f, 0.2 + 1.8 * f))
    return fx.result({"area": [AREA, HEIGHT, AREA], "weather": "rain"})


@asset("fx_snowfall", "fx", ["fx", "weather", "snow", "loop"], [{"seed": 9011, "suffix": ""}], name="Schneefall")
def fx_snowfall(rng):
    fx = Fx(8.0)
    for k in range(90):
        x, z = rng.uniform(-AREA / 2, AREA / 2, 2)
        y0 = rng.uniform(0, HEIGHT)
        r = rng.uniform(0.025, 0.045)
        ji = fx.joint(f"flake_{k}", (x, 0.0, z))
        fx.add(ji, icosphere(r, 0, C.SNOW).move(x, 0, z))
        ph = y0 / HEIGHT
        a, f = rng.uniform(0.1, 0.3), int(rng.integers(1, 4))
        p = rng.uniform(0, 1)
        fx.rig.cycle(ji, (0, HEIGHT, 0), (0, -HEIGHT, 0), cycles=int(rng.integers(1, 3)), phase=ph,
                     wobble=lambda u, a=a, f=f, p=p: (a * S(u, f, p), 0, a * 0.7 * S(u, f, p + 0.25)))
    return fx.result({"area": [AREA, HEIGHT, AREA], "weather": "snow"})


@asset("fx_falling_leaves", "fx", ["fx", "weather", "autumn", "loop"], [{"seed": 9021, "suffix": ""}], name="Fallendes Laub")
def fx_falling_leaves(rng):
    fx = Fx(8.0)
    cols = [C.FIRE, C.RED, C.FLOWER_YELLOW, C.SOIL, C.LEAF_LIGHT]
    for k in range(36):
        x, z = rng.uniform(-AREA / 2, AREA / 2, 2)
        ji = fx.joint(f"leaf_{k}", (x, 0.0, z))
        leaf = Mesh([(-0.05, 0, 0), (0, 0, 0.07), (0.05, 0, 0), (0, 0, -0.06)], [(0, 1, 2), (0, 2, 3), (0, 2, 1), (0, 3, 2)],
                    [cols[k % len(cols)]] * 4)
        fx.add(ji, leaf.move(x, 0, z))
        a, p = rng.uniform(0.3, 0.6), rng.uniform(0, 1)
        fx.rig.cycle(ji, (0, HEIGHT, 0), (0, -HEIGHT, 0), cycles=1, phase=rng.uniform(0, 1),
                     wobble=lambda u, a=a, p=p: (a * S(u, 3, p), 0, a * S(u, 2, p + 0.3)))
        sp = rng.uniform(0, 1)
        fx.rig.track(ji, lambda u, sp=sp: (50 * S(u, 4, sp), 360 * u * 2, 40 * S(u, 3, sp)))
    return fx.result({"area": [AREA, HEIGHT, AREA], "weather": "leaves"})


@asset("fx_cloud", "fx", ["fx", "weather", "cloud", "loop"], [{"seed": 9031, "suffix": "", "storm": False},
       {"seed": 9032, "suffix": "storm", "storm": True}], name="Wolke")
def fx_cloud(rng, storm=False):
    fx = Fx(8.0)
    ji = fx.joint("cloud", (0, 0, 0))
    parts = []
    for k in range(9):
        r = rng.uniform(0.8, 1.4) * (1.3 if k == 0 else 1)
        x, z = rng.uniform(-2.0, 2.0), rng.uniform(-1.0, 1.0)
        b = icosphere(r, 1, C.FLOWER_WHITE if not storm else C.STONE).scale(1, 0.65, 1).jitter(rng, r * 0.08).move(x, rng.uniform(-0.1, 0.3), z)
        parts.append(b)
    m = merge(*parts)
    m = m.paint(lambda n, c: (C.STONE_LIGHT if not storm else C.STONE_DARK) if n[1] < -0.3 else None)
    m.v[:, 1] = np.maximum(m.v[:, 1], -0.25)               # flat bottom
    fx.add(ji, m)
    fx.rig.track(ji, lambda u: (0.2 * S(u), 0.06 * S(u, 1, 0.25), 0), "translation")
    return fx.result({"altitude": 12.0, "weather": "storm" if storm else "cloud"})


@asset("fx_lightning", "fx", ["fx", "weather", "storm", "burst"], [{"seed": 9041, "suffix": ""}], name="Blitz")
def fx_lightning(rng):
    fx = Fx(0.7, "play")
    ji = fx.joint("bolt", (0, 12, 0))
    p = np.array((0.0, 12.0, 0.0)); parts = []
    while p[1] > 0.1:
        nxt = p + (rng.uniform(-0.8, 0.8), -rng.uniform(0.8, 1.6), rng.uniform(-0.8, 0.8))
        nxt[1] = max(nxt[1], 0.0)
        parts.append(seg(p, nxt, 0.07, 0.06, C.LAMP, 4))
        if rng.random() < 0.35:
            br = nxt + (rng.uniform(-1.2, 1.2), -rng.uniform(0.6, 1.4), rng.uniform(-1.2, 1.2))
            parts.append(seg(nxt, br, 0.04, 0.01, C.LAMP, 3))
        p = nxt
    fx.add(ji, merge(*parts))
    off, dim = (0.001,) * 3, (0.7, 1, 0.7)
    flash = [(0.0, off), (0.04, (1, 1, 1)), (0.12, (1, 1, 1)), (0.16, dim), (0.24, dim), (0.28, (1, 1, 1)),
             (0.4, (1, 1, 1)), (0.5, off), (0.7, off)]
    fx.rig.keys(ji, "scale", flash)
    return fx.result({"weather": "storm", "height": 12.0})


# ------------------------------------------------------------------ fire and smoke
def _puff(rng, r, col):
    return icosphere(r, 1, col).jitter(rng, r * 0.12)


@asset("fx_smoke", "fx", ["fx", "smoke", "chimney", "loop"], [{"seed": 9051, "suffix": "", "dark": False},
       {"seed": 9052, "suffix": "dark", "dark": True}], name="Rauch")
def fx_smoke(rng, dark=False):
    fx = Fx(4.0)
    n = 7
    for k in range(n):
        ji = fx.joint(f"puff_{k}", (0, 0, 0))
        col = (C.STONE if k % 2 else C.STONE_DARK) if dark else (C.STONE_LIGHT if k % 2 else C.FLOWER_WHITE)
        fx.add(ji, _puff(rng, 0.22, col))
        ph = k / n
        drift = rng.uniform(0.4, 0.7)
        fx.rig.cycle(ji, (0, 0, 0), (drift, 2.6, drift * 0.3), cycles=1, phase=ph,
                     shape=lambda f, drift=drift: (drift * f * f, 2.6 * f, drift * 0.3 * f))
        fx.rig.cycle(ji, (0, 0, 0), (0, 0, 0), cycles=1, phase=ph, path="scale",
                     shape=lambda f: (lambda s: (s, s, s))(0.35 + 1.6 * f if f < 0.8 else (0.35 + 1.28) * (1 - (f - 0.8) / 0.2)))
    return fx.result({"source": "place at a chimney top"})


def _flame(rng, h, r, core=False):
    out = lathe([(0.0, 0), (r, h * 0.12), (r * 0.8, h * 0.45), (r * 0.35, h * 0.8), (0.0, h)], 6, C.FIRE)
    if core:
        out = merge(out, lathe([(0.0, 0), (r * 0.55, h * 0.1), (r * 0.4, h * 0.4), (0.0, h * 0.7)], 5, C.FIRE_CORE).move(0, 0.01, 0))
    return out


@asset("fx_fire", "fx", ["fx", "fire", "light", "loop"], [{"seed": 9061, "suffix": "", "size": 1.0},
       {"seed": 9062, "suffix": "large", "size": 2.2}], name="Feuer")
def fx_fire(rng, size=1.0):
    fx = Fx(4.0)
    for k in range(7 if size > 1.5 else 5):
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0, 0.18) * size if k else 0
        head = (math.cos(a) * d, 0.0, math.sin(a) * d)
        h = (0.9 if k == 0 else rng.uniform(0.45, 0.7)) * size
        ji = fx.joint(f"flame_{k}", head)
        fx.add(ji, _flame(rng, h, 0.16 * size * (1.2 if k == 0 else 0.8), core=k < 2).rot("y", rng.uniform(0, 72)).move(*head))
        p1, p2 = rng.uniform(0, 1, 2); f1, f2 = int(rng.integers(3, 6)), int(rng.integers(7, 11))
        fx.rig.track(ji, lambda u, p1=p1, p2=p2, f1=f1, f2=f2: (1 - 0.08 * S(u, f2, p2), 1 + 0.2 * S(u, f1, p1) + 0.1 * S(u, f2, p2), 1 - 0.08 * S(u, f1, p1)), "scale")
        fx.rig.track(ji, lambda u, p1=p1, f1=f1: (5 * S(u, f1, p1), 20 * S(u, 2, p1), 5 * S(u, f1 + 1, p1)))
    for k in range(10):                                         # embers rising
        ji = fx.joint(f"ember_{k}", (0, 0, 0))
        fx.add(ji, box(0.025, 0.025, 0.025, C.FIRE_CORE if k % 2 else C.LAVA))
        x0, z0 = rng.uniform(-0.15, 0.15, 2) * size
        dx, dz = rng.uniform(-0.4, 0.4, 2) * size
        fx.rig.cycle(ji, (x0, 0.3 * size, z0), (dx, 1.6 * size, dz), cycles=int(rng.integers(2, 4)), phase=rng.uniform(0, 1))
    return fx.result({"light": {"color": "#ffb04a", "intensity": 2.0 * size, "range": 6 * size}})


@asset("fx_fireflies", "fx", ["fx", "night", "light", "loop"], [{"seed": 9071, "suffix": ""}], name="Glühwürmchen")
def fx_fireflies(rng):
    fx = Fx(8.0)
    for k in range(14):
        c = rng.uniform(-1.5, 1.5, 3) * (1, 0, 1) + (0, rng.uniform(0.4, 1.6), 0)
        ji = fx.joint(f"fly_{k}", tuple(c))
        fx.add(ji, icosphere(0.025, 0, C.LAMP).move(*c))
        a, b, f1, f2, p = rng.uniform(0.3, 0.8), rng.uniform(0.1, 0.3), int(rng.integers(1, 3)), int(rng.integers(2, 4)), rng.uniform(0, 1)
        fx.rig.track(ji, lambda u, a=a, b=b, f1=f1, f2=f2, p=p: (a * S(u, f1, p), b * S(u, f2, p + 0.3), a * S(u, f1, p + 0.25)), "translation")
        fx.rig.track(ji, lambda u, p=p: (lambda s: (s, s, s))(max(0.05, 0.6 + 0.6 * S(u, 3, p))), "scale")
    return fx.result({"light": {"color": "#fff1a0", "intensity": 0.3}})


# ------------------------------------------------------------------ magic
def _ring(r, w, n, col, h=0.02):
    return lathe([(r - w, 0), (r, 0), (r, h), (r - w, h), (r - w, 0.0001)], n, col)


@asset("fx_magic_circle", "fx", ["fx", "magic", "loop"], [{"seed": 9081, "suffix": "", "col": "accent"},
       {"seed": 9082, "suffix": "fire", "col": "fire"}], name="Magiekreis")
def fx_magic_circle(rng, col="accent"):
    c1, c2 = (C.ACCENT, C.LAMP) if col == "accent" else (C.FIRE, C.FIRE_CORE)
    fx = Fx(4.0)
    ji = fx.joint("ring", (0, 0.03, 0))
    rings = [_ring(1.0, 0.05, 24, c1), _ring(0.75, 0.03, 24, c2), _ring(0.45, 0.03, 18, c1)]
    for k in range(8):                                         # runes
        a = 2 * math.pi * k / 8
        rings.append(box(0.08, 0.02, 0.14, c2).rot("y", -math.degrees(a)).move(math.cos(a) * 0.88, 0, math.sin(a) * 0.88))
    for k in range(6):                                         # star lines
        a, b_ = 2 * math.pi * k / 6, 2 * math.pi * (k + 2) / 6
        p0, p1 = np.array((math.cos(a), 0, math.sin(a))) * 0.75, np.array((math.cos(b_), 0, math.sin(b_))) * 0.75
        mid = (p0 + p1) / 2; L = np.linalg.norm(p1 - p0)
        rings.append(box(0.025, 0.015, L, c1).rot("y", -math.degrees(math.atan2(p1[2] - p0[2], p1[0] - p0[0])) + 90).move(*mid))
    fx.add(ji, merge(*rings).move(0, 0.03, 0))
    fx.rig.track(ji, lambda u: (0, -90 * u, 0))
    fx.rig.track(ji, lambda u: (lambda s: (s, 1, s))(1 + 0.04 * S(u, 4)), "scale")
    for k in range(12):                                        # rising sparks
        ja = fx.joint(f"spark_{k}", (0, 0, 0))
        fx.add(ja, icosphere(0.03, 0, c2))
        a = 2 * math.pi * k / 12
        x, z = math.cos(a) * 0.9, math.sin(a) * 0.9
        fx.rig.cycle(ja, (x, 0, z), (-x * 0.3, 1.4, -z * 0.3), cycles=2, phase=rng.uniform(0, 1))
    return fx.result({"light": {"color": "#8fd0ff" if col == "accent" else "#ffb04a", "intensity": 1.0}})


@asset("fx_heal", "fx", ["fx", "magic", "heal", "loop"], [{"seed": 9091, "suffix": ""}], name="Heilung")
def fx_heal(rng):
    fx = Fx(4.0)
    for k in range(16):
        ji = fx.joint(f"mote_{k}", (0, 0, 0))
        if k % 3 == 0:
            m = merge(box(0.05, 0.14, 0.03, C.LEAF_LIGHT).move(0, -0.07, 0), box(0.14, 0.05, 0.03, C.LEAF_LIGHT).move(0, -0.025, 0))
        else:
            m = icosphere(0.03, 0, C.LEAF_LIGHT if k % 2 else C.LAMP)
        fx.add(ji, m)
        a = rng.uniform(0, 2 * math.pi); r = rng.uniform(0.25, 0.5)
        fx.rig.cycle(ji, (math.cos(a) * r, 0.1, math.sin(a) * r), (0, 1.9, 0), cycles=int(rng.integers(1, 3)), phase=rng.uniform(0, 1),
                     wobble=lambda u, a=a: (0.08 * S(u, 2, a), 0, 0.08 * S(u, 2, a + 0.25)))
    return fx.result({"light": {"color": "#a6ff9a", "intensity": 0.6}})


@asset("fx_magic_bolt", "fx", ["fx", "magic", "projectile", "loop"], [{"seed": 9101, "suffix": "", "col": "accent"},
       {"seed": 9102, "suffix": "fire", "col": "fire"}], name="Zauberblitz")
def fx_magic_bolt(rng, col="accent"):
    c1, c2 = (C.ACCENT, C.LAMP) if col == "accent" else (C.FIRE, C.FIRE_CORE)
    fx = Fx(1.0)
    jc = fx.joint("core", (0, 0, 0))
    fx.add(jc, icosphere(0.14, 1, c2), icosphere(0.2, 1, c1).scale(1, 1, 1.4).move(0, 0, -0.05))
    fx.rig.track(jc, lambda u: (lambda s: (s, s, s))(1 + 0.12 * S(u, 4)), "scale")
    jr = fx.joint("rings", (0, 0, 0))
    fx.add(jr, _ring(0.3, 0.03, 12, c1, 0.03).rot("x", 90), _ring(0.24, 0.025, 10, c2, 0.03).rot("z", 90))
    fx.rig.track(jr, lambda u: (0, 0, 720 * u))
    for k in range(6):                                         # trail sparks (forward = +Z)
        ji = fx.joint(f"trail_{k}", (0, 0, 0))
        fx.add(ji, box(0.05, 0.05, 0.05, c1 if k % 2 else c2))
        a = 2 * math.pi * k / 6
        fx.rig.cycle(ji, (math.cos(a) * 0.1, math.sin(a) * 0.1, -0.1), (math.cos(a) * 0.15, math.sin(a) * 0.15, -0.9), cycles=2, phase=k / 6)
    return fx.result({"projectile": True, "forward": "+Z", "light": {"color": "#8fd0ff" if col == "accent" else "#ffb04a", "intensity": 1.0}})


# ------------------------------------------------------------------ combat bursts
@asset("fx_slash", "fx", ["fx", "combat", "burst"], [{"seed": 9111, "suffix": ""}], name="Hiebspur")
def fx_slash(rng):
    """Sword swoosh in front of a figure (place at the figure, facing +Z), 0.35 s."""
    fx = Fx(0.35, "play")
    ji = fx.joint("arc", (0, 1.1, 0))
    V, F = [], []
    n = 12
    for i in range(n + 1):
        a = math.radians(-70 + 140 * i / n)
        w = 0.06 + 0.22 * math.sin(math.pi * i / n)
        for r in (0.55, 0.55 + w):
            V.append((math.sin(a) * r, 1.1 + 0.25 * math.sin(a), math.cos(a) * r))
    for i in range(n):
        a, b_, c_, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        F += [(a, c_, b_), (b_, c_, d), (a, b_, c_), (b_, d, c_)]
    fx.add(ji, Mesh(V, F, [C.FLOWER_WHITE if i % 4 < 2 else C.ICE for i in range(len(F))]))
    fx.rig.keys(ji, "rotation", [(0.0, (0, 70, 0)), (0.18, (0, -20, 0)), (0.35, (0, -60, 0))])
    fx.rig.keys(ji, "scale", [(0.0, (0.2, 0.2, 0.2)), (0.08, (1, 1, 1)), (0.22, (1.05, 1, 1.05)), (0.35, (0.01, 0.01, 0.01))])
    return fx.result({"duration": 0.35})


@asset("fx_hit", "fx", ["fx", "combat", "burst"], [{"seed": 9121, "suffix": ""}], name="Treffer")
def fx_hit(rng):
    fx = Fx(0.4, "play")
    jc = fx.joint("flash", (0, 0, 0))
    fx.add(jc, icosphere(0.12, 0, C.FLOWER_WHITE), icosphere(0.18, 0, C.FLOWER_YELLOW).scale(1, 1, 0.3))
    fx.rig.keys(jc, "scale", [(0.0, (0.3, 0.3, 0.3)), (0.06, (1.3, 1.3, 1.3)), (0.2, (0.6, 0.6, 0.6)), (0.4, (0.01, 0.01, 0.01))])
    for k in range(8):
        a = 2 * math.pi * k / 8 + rng.uniform(-0.2, 0.2)
        d = np.array((math.cos(a), math.sin(a), rng.uniform(-0.3, 0.3)))
        ji = fx.joint(f"spike_{k}", (0, 0, 0))
        fx.add(ji, seg((0, 0, 0), d * 0.25, 0.035, 0.0, C.FLOWER_YELLOW if k % 2 else C.FIRE, 4))
        fx.rig.keys(ji, "translation", [(0.0, (0, 0, 0)), (0.25, tuple(d * 0.35)), (0.4, tuple(d * 0.45))])
        fx.rig.keys(ji, "scale", [(0.0, (0.2, 0.2, 0.2)), (0.08, (1, 1, 1)), (0.4, (0.01, 0.01, 0.01))])
    return fx.result({"duration": 0.4})


@asset("fx_explosion", "fx", ["fx", "combat", "fire", "burst"], [{"seed": 9131, "suffix": ""}], name="Explosion")
def fx_explosion(rng):
    fx = Fx(1.4, "play")
    for k in range(7):                                         # fire ball cluster
        c = rng.uniform(-0.3, 0.3, 3) * (1, 0.5, 1) + (0, 0.6, 0)
        ji = fx.joint(f"ball_{k}", tuple(c))
        fx.add(ji, icosphere(0.45, 1, C.FIRE if k % 3 else C.FIRE_CORE).jitter(rng, 0.05).move(*c))
        s0 = rng.uniform(0.9, 1.3)
        fx.rig.keys(ji, "scale", [(0.0, (0.1,) * 3), (0.12, (s0,) * 3), (0.35, (s0 * 1.25,) * 3), (0.7, (s0 * 0.6,) * 3), (0.9, (0.01,) * 3), (1.4, (0.01,) * 3)])
        fx.rig.keys(ji, "translation", [(0.0, (0, 0, 0)), (0.6, tuple(c * 0.6 + (0, 0.6, 0))), (1.4, tuple(c * 0.6 + (0, 0.9, 0)))])
    for k in range(6):                                         # smoke left behind
        c = rng.uniform(-0.6, 0.6, 3) * (1, 0.3, 1) + (0, 1.0, 0)
        ji = fx.joint(f"smoke_{k}", tuple(c))
        fx.add(ji, icosphere(0.5, 1, C.STONE_DARK if k % 2 else C.STONE).jitter(rng, 0.06).move(*c))
        fx.rig.keys(ji, "scale", [(0.0, (0.01,) * 3), (0.3, (0.01,) * 3), (0.6, (1.0,) * 3), (1.1, (1.3,) * 3), (1.4, (0.01,) * 3)])
        fx.rig.keys(ji, "translation", [(0.0, (0, 0, 0)), (1.4, (0, 1.4, 0))])
    for k in range(10):                                        # debris
        ji = fx.joint(f"debris_{k}", (0, 0.3, 0))
        fx.add(ji, box(0.1, 0.1, 0.1, C.STONE if k % 2 else C.SOIL_DARK).move(0, 0.3, 0))
        v = np.array((rng.uniform(-3, 3), rng.uniform(3, 6), rng.uniform(-3, 3)))
        keys = []
        for t in np.linspace(0, 1.4, 15):
            pnt = v * t + (0, -9.8 * t * t / 2, 0)
            pnt[1] = max(pnt[1], -0.25)
            keys.append((float(t), tuple(pnt)))
        fx.rig.keys(ji, "translation", keys)
        fx.rig.keys(ji, "rotation", [(float(t), (360 * t * 2, 200 * t, 0)) for t in np.linspace(0, 1.4, 8)])
    return fx.result({"duration": 1.4, "light": {"color": "#ff9a3a", "intensity": 4.0}})


@asset("fx_splash", "fx", ["fx", "water", "burst"], [{"seed": 9141, "suffix": ""}], name="Spritzer")
def fx_splash(rng):
    fx = Fx(0.8, "play")
    jr = fx.joint("ring", (0, 0, 0))
    fx.add(jr, _ring(0.3, 0.06, 14, C.GLASS, 0.05))
    fx.rig.keys(jr, "scale", [(0.0, (0.2, 1, 0.2)), (0.5, (2.0, 0.5, 2.0)), (0.8, (2.4, 0.01, 2.4))])
    for k in range(12):
        a = 2 * math.pi * k / 12
        ji = fx.joint(f"drop_{k}", (0, 0, 0))
        fx.add(ji, icosphere(0.04, 0, C.GLASS if k % 2 else C.ICE))
        v = np.array((math.cos(a) * rng.uniform(0.8, 1.4), rng.uniform(2.0, 3.0), math.sin(a) * rng.uniform(0.8, 1.4)))
        fx.rig.keys(ji, "translation", [(float(t), tuple(np.maximum(v * t + (0, -9.8 * t * t / 2, 0), (-9, -0.1, -9)))) for t in np.linspace(0, 0.8, 9)])
    return fx.result({"duration": 0.8})


@asset("fx_dust", "fx", ["fx", "ground", "burst"], [{"seed": 9151, "suffix": ""}], name="Staubwolke")
def fx_dust(rng):
    fx = Fx(0.9, "play")
    for k in range(6):
        a = 2 * math.pi * k / 6
        ji = fx.joint(f"puff_{k}", (0, 0.1, 0))
        fx.add(ji, _puff(rng, 0.14, C.SAND if k % 2 else C.CREAM).move(0, 0.1, 0))
        d = np.array((math.cos(a), 0.3, math.sin(a)))
        fx.rig.keys(ji, "translation", [(0.0, (0, 0, 0)), (0.5, tuple(d * 0.45)), (0.9, tuple(d * 0.6 + (0, 0.1, 0)))])
        fx.rig.keys(ji, "scale", [(0.0, (0.3,) * 3), (0.3, (1.2,) * 3), (0.9, (0.01,) * 3)])
    return fx.result({"duration": 0.9})


@asset("fx_arrow", "fx", ["fx", "combat", "projectile"], [{"seed": 9161, "suffix": ""}], name="Pfeil")
def fx_arrow(rng):
    """Projectile, flies along +Z (static)."""
    shaft = seg((0, 0, -0.35), (0, 0, 0.3), 0.012, 0.012, C.WOOD, 4)
    tip = lathe([(0.03, 0), (0.0, 0.09)], 4, C.METAL).rot("x", 90).move(0, 0, 0.3)
    fl = [Mesh([(0, 0, -0.35), (0, 0, -0.2), (0, 0.06, -0.38)], [(0, 1, 2), (0, 2, 1)], [C.RED] * 2).rot("z", a) for a in (0, 120, 240)]
    return merge(shaft, tip, *fl), None
