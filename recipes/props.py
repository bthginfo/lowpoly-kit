"""Kit: camp props. Crates, barrels, fences, campfire, signpost."""
import math
from lpk.geo import merge, box, cylinder, lathe, extrude
from lpk.palette import C
from lpk.recipe import asset
from recipes.nature import _rock


def _centered(m, h):
    return m.move(y=-h / 2)


@asset("crate", "camp", ["crate", "box", "container"], [
    {"seed": 20, "size": 0.6, "suffix": "small"}, {"seed": 21, "size": 1.0, "suffix": "large"},
])
def crate(rng, size=1.0):
    s, t = size, size * 0.12
    parts = [box(s * 0.94, s * 0.94, s * 0.94, C.WOOD).move(y=s * 0.03)]
    o = (s - t) / 2
    for x in (-o, o):
        for z in (-o, o):
            parts.append(box(t, s, t, C.WOOD_LIGHT).move(x, 0, z))
    for y in (0, s - t):
        for z in (-o, o):
            parts.append(box(s, t, t, C.WOOD_LIGHT).move(0, y, z))
        for x in (-o, o):
            parts.append(box(t, t, s, C.WOOD_LIGHT).move(x, y, 0))
    diag = (s - 2 * t) * math.sqrt(2)
    for side in (-1, 1):
        d = _centered(box(t * 0.8, diag, t * 0.5, C.WOOD_LIGHT), diag).rot("z", 45 * side)
        parts.append(d.move(0, s / 2, side * s * 0.48))
        d = _centered(box(t * 0.5, diag, t * 0.8, C.WOOD_LIGHT), diag).rot("x", 45 * side)
        parts.append(d.move(side * s * 0.48, s / 2, 0))
    return merge(*parts).rot("y", rng.uniform(-3, 3))


@asset("barrel", "camp", ["barrel", "container"], [
    {"seed": 22, "suffix": "a"},
])
def barrel(rng):
    prof = [(0.27, 0), (0.32, 0.2), (0.335, 0.4), (0.32, 0.6), (0.27, 0.8)]
    body = lathe(prof, 10, C.WOOD).paint(lambda n, c: C.WOOD_LIGHT if abs(n[1]) > 0.95 else None)
    hoops = []
    for y, r in ((0.08, 0.285), (0.62, 0.315)):
        hoops.append(cylinder(r + 0.014, r + 0.014, 0.05, 10, C.METAL).move(y=y))
    return merge(body, *hoops)


@asset("fence", "camp", ["fence", "wall", "modular"], [
    {"seed": 23, "length": 2.0, "suffix": "2m"}, {"seed": 24, "length": 1.0, "suffix": "1m"},
])
def fence(rng, length=2.0):
    parts = []
    for x in (-length / 2 + 0.07, length / 2 - 0.07):
        post = box(0.14, 1.0, 0.14, C.BARK).jitter(rng, 0.01, (1, 0, 1))
        cap = cylinder(0.1, 0, 0.12, 4, C.BARK, phase=math.pi / 4).move(y=1.0)
        parts += [post.move(x=x), cap.move(x=x)]
    for y in (0.3, 0.68):
        rail = box(length, 0.12, 0.05, C.WOOD).move(y=-0.06).rot("z", rng.uniform(-1.5, 1.5))
        parts.append(rail.move(0, y + 0.06, 0.085))
    return merge(*parts)


@asset("campfire", "camp", ["fire", "light", "camp"], [
    {"seed": 25, "suffix": "lit"},
])
def campfire(rng):
    parts = []
    n = 8
    for k in range(n):
        a = 2 * math.pi * k / n + rng.uniform(-0.12, 0.12)
        st = _rock(rng, rng.uniform(0.2, 0.27)).paint(lambda nr, c: C.STONE_DARK if nr[1] < 0.3 else None)
        parts.append(st.move(math.cos(a) * 0.45, 0, math.sin(a) * 0.45))
    for k in range(4):
        log = cylinder(0.055, 0.045, 0.62, 6, C.BARK).rot("x", 32).move(z=-0.27)
        parts.append(log.rot("y", k * 90 + rng.uniform(-12, 12)))
    for k in range(3):
        a = 2 * math.pi * k / 3
        h = rng.uniform(0.3, 0.42)
        parts.append(cylinder(0.12, 0, h, 5, C.FIRE).rot("y", rng.uniform(0, 72))
                     .move(math.cos(a) * 0.06, 0.02, math.sin(a) * 0.06))
    parts.append(cylinder(0.07, 0, 0.55, 5, C.FIRE_CORE).move(y=0.02))
    return merge(*parts), {"shape": "cylinder", "radius": 0.55, "height": 0.3}


@asset("signpost", "camp", ["sign", "marker"], [
    {"seed": 26, "suffix": "a"},
])
def signpost(rng):
    post = box(0.12, 1.5, 0.12, C.BARK)
    arrow = [(0, 0), (0.62, 0), (0.74, 0.12), (0.62, 0.24), (0, 0.24)]
    parts = [post]
    for y, ang in ((1.12, rng.uniform(-15, 15)), (0.82, 180 + rng.uniform(-25, 25))):
        b = extrude(arrow, 0.05, C.WOOD_LIGHT).move(x=-0.08).rot("z", rng.uniform(-3, 3))
        parts.append(b.rot("y", ang).move(y=y))
    return merge(*parts)
