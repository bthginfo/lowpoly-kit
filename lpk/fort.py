"""Free-standing walls on the grid (cell-centred, like paths): castle wall, ruined castle wall,
garden wall, palisade, plus gates and castle towers. Shapes come from the 4-neighbour mask
(N, E, S, W = 1, 2, 4, 8); every arm ends exactly at the cell edge with the same profile,
and repeating details (merlons, stakes, stones) sit at fixed distances from the edge, so
neighbouring pieces continue each other."""
from __future__ import annotations
import math
import numpy as np

from .geo import Mesh, merge, box, cylinder, icosphere, lathe
from .palette import C
from .terrain import SIDES, SIDE_VEC
from .walls import slab, prism, arch_poly, stone_row, glass_window

TYPES = {
    "castle": {"t": 1.0, "h": 3.0},
    "castle_ruin": {"t": 1.0, "h": 2.2},
    "garden": {"t": 0.42, "h": 1.0},
    "palisade": {"t": 0.3, "h": 2.1},
}
SHAPES = {0: "post", 1: "end", 5: "straight", 3: "corner", 7: "t", 15: "cross"}
ARM_ANGLE = {"N": 0, "E": -90, "S": 180, "W": 90}       # rotate an arm built towards -Z (N)


def _arm_dirs(mask):
    return [s for i, s in enumerate(SIDES) if mask & (1 << i)]


def _face_stones(length, y0, y1, rng, colors, depth=(0.02, 0.05), lmin=0.25, lmax=0.5, row_h=0.3):
    """Courses of stones on a face lying in the XY plane (x in [0, length]), protruding to -Z."""
    parts = []
    y = y0
    while y < y1 - 0.05:
        h = min(row_h, y1 - y)
        parts += stone_row(0, length, y, y + h, 0.0, rng, colors, depth, lmin, lmax, 0.03)
        y += h
    return parts


def _on_face(parts, x0, z0, angle):
    """Place face-local parts (face along +X at z=0, outside -Z) at (x0, z0) turned by angle."""
    m = merge(*parts) if parts else Mesh()
    return m.rot("y", angle).move(x0, 0, z0)


# ---------------------------------------------------------------- castle
def _castle_arm(rng, t, h, ruined, seed_off=0.0):
    """Arm from the centre block edge (z=-t/2) to the cell edge (z=-1), built towards -Z."""
    parts = []
    L = 1 - t / 2
    if ruined:
        # jagged top, fixed height at the cell edge so neighbours meet
        xs = np.linspace(-t / 2, -1, 6)
        hs = [1.6] + [rng.uniform(1.0, 2.3) for _ in range(4)] + [1.6]
        for k in range(5):
            top = (hs[k] + hs[k + 1]) / 2
            parts.append(slab(-t / 2, t / 2, 0, top, xs[k + 1], xs[k], C.WALL_DARK))
            parts.append(slab(-t / 2 + 0.05, t / 2 - 0.05, top - 0.05, top + 0.02, xs[k + 1], xs[k], C.CLIFF_MOSS))
        body_h = 1.0
    else:
        parts.append(slab(-t / 2, t / 2, 0, h, -1, -t / 2, C.WALL_DARK))
        parts.append(slab(-t / 2 + 0.25, t / 2 - 0.25, h - 0.02, h + 0.02, -1, -t / 2, C.STONE))       # walkway
        for sx in (-1, 1):                                                                            # parapets
            xin = sx * (t / 2 - 0.25)
            a, b = sorted((xin, sx * t / 2))
            parts.append(slab(a, b, h, h + 0.5, -1, -t / 2, C.WALL))
            for zc in (-t / 2 - 0.0, ):
                pass
            for dz in (0.25, 0.75):                    # merlons at fixed distances from the edge
                z = -1 + dz
                if z < -t / 2 - 0.15:
                    parts.append(slab(a, b, h + 0.5, h + 0.95, z - 0.15, z + 0.15, C.WALL))
                    parts.append(slab(a - 0.02, b + 0.02, h + 0.95, h + 1.0, z - 0.17, z + 0.17, C.TRIM))
        body_h = h
    # stones on both faces + plinth
    for sx in (-1, 1):
        face = _face_stones(L, 0.35, body_h, rng, [C.WALL, C.WALL, C.PLINTH], (0.02, 0.05), 0.3, 0.55)
        # face along +X at z=0 -> along -Z at x = sx*t/2, outside towards sx
        parts.append(_on_face(face, t / 2, -1, -90) if sx > 0 else _on_face(face, -t / 2, -t / 2, 90))
        parts.append(slab(min(sx * t / 2, sx * (t / 2 + 0.08)), max(sx * t / 2, sx * (t / 2 + 0.08)), 0, 0.35, -1, -t / 2, C.PLINTH))
    if not ruined:
        for sx in (-1, 1):   # arrow slits
            parts.append(slab(sx * t / 2 - 0.02 if sx > 0 else sx * t / 2 - 0.01, sx * t / 2 + 0.01 if sx > 0 else sx * t / 2 + 0.02,
                              1.6, 2.3, -0.62, -0.56, C.SOIL_DARK))
    return parts


def _castle_center(rng, t, h, mask, ruined):
    parts = [slab(-t / 2, t / 2, 0, (1.8 if ruined else h), -t / 2, t / 2, C.WALL_DARK)]
    arms = _arm_dirs(mask)
    for s in SIDES:
        if s in arms:
            continue
        nx, nz = SIDE_VEC[s]
        # outer face stones + plinth + (intact) parapet on this side
        face = _face_stones(t, 0.35, 1.8 if ruined else h, rng, [C.WALL, C.WALL, C.PLINTH], (0.02, 0.05), 0.3, 0.55)
        ang = {"N": 0, "E": -90, "S": 180, "W": 90}[s]
        parts.append(merge(*face).move(-t / 2, 0, -t / 2).rot("y", ang))
        parts.append(slab(-t / 2 - 0.08, t / 2 + 0.08, 0, 0.35, -t / 2 - 0.08, -t / 2, C.PLINTH).rot("y", ang))
        if not ruined:
            parts.append(slab(-t / 2, t / 2, h, h + 0.5, -t / 2, -t / 2 + 0.25, C.WALL).rot("y", ang))
            parts.append(slab(-0.15, 0.15, h + 0.5, h + 0.95, -t / 2, -t / 2 + 0.25, C.WALL).rot("y", ang))
    if not ruined:
        parts.append(slab(-t / 2 + 0.25, t / 2 - 0.25, h - 0.02, h + 0.02, -t / 2 + 0.25, t / 2 - 0.25, C.STONE))
    else:
        for _ in range(int(rng.integers(5, 9))):     # rubble at the foot
            r = rng.uniform(0.12, 0.25)
            st = icosphere(r, 0, [C.WALL, C.PLINTH, C.STONE_DARK][int(rng.integers(3))]).jitter(rng, r * 0.2)
            a = rng.uniform(0, 2 * math.pi)
            parts.append(st.move(math.cos(a) * rng.uniform(0.6, 0.9), r * 0.5, math.sin(a) * rng.uniform(0.6, 0.9)))
    return parts


# ------------------------------------------------------------- garden wall
def _garden_arm(rng, t, h):
    parts = [slab(-t / 2, t / 2, 0, h, -1, -t / 2, C.WALL_DARK)]
    L = 1 - t / 2
    for sx in (-1, 1):
        face = _face_stones(L, 0.0, h, rng, [C.WALL, C.PLINTH, C.STONE], (0.02, 0.045), 0.18, 0.34, 0.25)
        parts.append(_on_face(face, t / 2, -1, -90) if sx > 0 else _on_face(face, -t / 2, -t / 2, 90))
    # cap stones at fixed positions from the edge
    for k in range(4):
        z0 = -1 + k * 0.25
        if z0 + 0.25 > -t / 2 + 0.25:
            break
        parts.append(slab(-t / 2 - 0.05, t / 2 + 0.05, h, h + 0.1, z0 + 0.01, min(z0 + 0.24, -t / 2 + 0.24),
                          C.STONE if k % 2 else C.PLINTH))
    if rng.random() < 0.7:
        z = rng.uniform(-0.9, -0.5)
        parts.append(slab(-t / 2 - 0.06, -t / 2 + 0.05, h - 0.25, h + 0.12, z, z + 0.25, C.CLIFF_MOSS))
    return parts


def _garden_center(rng, t, h, mask):
    parts = [slab(-t / 2, t / 2, 0, h, -t / 2, t / 2, C.WALL_DARK),
             slab(-t / 2 - 0.05, t / 2 + 0.05, h, h + 0.1, -t / 2 - 0.05, t / 2 + 0.05, C.PLINTH)]
    arms = _arm_dirs(mask)
    for s in SIDES:
        if s in arms:
            continue
        ang = {"N": 0, "E": -90, "S": 180, "W": 90}[s]
        face = _face_stones(t, 0.0, h, rng, [C.WALL, C.PLINTH, C.STONE], (0.02, 0.045), 0.18, 0.3, 0.25)
        parts.append(merge(*face).move(-t / 2, 0, -t / 2).rot("y", ang))
    if len(arms) != 2 or mask in (3, 6, 12, 9):   # pillar with ball where the wall turns or ends
        parts.append(slab(-t / 2 - 0.08, t / 2 + 0.08, 0, h + 0.25, -t / 2 - 0.08, t / 2 + 0.08, C.PLINTH))
        parts.append(slab(-t / 2 - 0.12, t / 2 + 0.12, h + 0.25, h + 0.33, -t / 2 - 0.12, t / 2 + 0.12, C.STONE))
        parts.append(icosphere(0.15, 1, C.STONE_LIGHT).move(0, h + 0.47, 0))
    return parts


# ---------------------------------------------------------------- palisade
def _palisade_arm(rng, t, h):
    parts = []
    for k in range(5):
        z = -1 + 0.1 + 0.2 * k
        if z > -0.05:
            break
        hh = h + rng.uniform(-0.15, 0.15)
        r = rng.uniform(0.095, 0.115)
        stake = cylinder(r, r * 0.92, hh, 6, C.WOOD if k % 2 else C.BARK, phase=rng.uniform(0, 1))
        tip = cylinder(r * 0.92, 0, 0.28, 6, C.WOOD_LIGHT, phase=0.3).move(y=hh)
        parts += [stake.move(rng.uniform(-0.02, 0.02), -0.15, z), tip.move(0, -0.15, z)]
    for y in (0.55, 1.55):                                         # binding rails (inside, +X)
        parts.append(slab(0.08, 0.15, y, y + 0.1, -1, -0.02, C.TRIM))
        parts.append(slab(-0.15, -0.08, y, y + 0.1, -1, -0.02, C.TRIM_DARK))
    return parts


def _palisade_center(rng, t, h, mask):
    parts = []
    r = 0.14
    parts.append(cylinder(r, r * 0.9, h + 0.25, 7, C.BARK).move(0, -0.15, 0))
    parts.append(cylinder(r * 0.9, 0, 0.32, 7, C.WOOD_LIGHT).move(0, h + 0.1, 0))
    for y in (0.55, 1.55):
        parts.append(slab(-0.17, 0.17, y, y + 0.1, -0.17, 0.17, C.TRIM))
    return parts


# ---------------------------------------------------------------- builder
def fort_piece(ftype, mask, seed=0):
    rng = np.random.default_rng(seed)
    t, h = TYPES[ftype]["t"], TYPES[ftype]["h"]
    parts = []
    for s in _arm_dirs(mask):
        if ftype in ("castle", "castle_ruin"):
            arm = _castle_arm(rng, t, h, ftype == "castle_ruin")
        elif ftype == "garden":
            arm = _garden_arm(rng, t, h)
        else:
            arm = _palisade_arm(rng, t, h)
        parts.append(merge(*[p for p in arm if len(p.f)]).rot("y", ARM_ANGLE[s]))
    if ftype in ("castle", "castle_ruin"):
        parts += _castle_center(rng, t, h, mask, ftype == "castle_ruin")
    elif ftype == "garden":
        parts += _garden_center(rng, t, h, mask)
    else:
        parts += _palisade_center(rng, t, h, mask)
    return merge(*[p for p in parts if len(p.f)])


def fort_gate(ftype, seed=0):
    """Gate in a straight wall running north-south (mask 5); passage along X."""
    rng = np.random.default_rng(seed)
    t, h = TYPES[ftype]["t"], TYPES[ftype]["h"]
    parts = []
    if ftype in ("castle", "castle_ruin"):
        hh = h + 0.6                                     # gatehouse is a bit taller
        # gatehouse block with an arched passage through X
        x0, x1 = -t / 2 - 0.1, t / 2 + 0.1
        span = (-0.6, 0.6)
        prof = [(-1, 0), (1, 0), (1, hh), (-1, hh)]
        # build as two piers + arch top in the ZY plane, extruded along X
        piers = [slab(x0, x1, 0, hh, -1, span[0], C.WALL_DARK), slab(x0, x1, 0, hh, span[1], 1, C.WALL_DARK)]
        spring = 2.0
        arc = arch_poly(span[0], span[1], spring, 10)
        top = [(span[0], spring)] + [(span[0], hh), (span[1], hh), (span[1], spring)] + arc[::-1][1:-1]
        arch = prism(top, x0, x1, C.WALL_DARK).rot("y", 90)        # polygon in (z, y) -> turn
        parts += piers + [arch]
        for sx in (-1, 1):
            rows = []
            y = 0.35
            while y < hh - 0.05:
                hgt = min(0.3, hh - y)
                spans = [(0.0, 2.0)] if y > spring + 0.65 else [(0.0, 1 + span[0] - 0.08), (1 + span[1] + 0.08, 2.0)]
                for a0, b0 in spans:
                    rows += stone_row(a0, b0, y, y + hgt, 0.0, rng, [C.WALL, C.PLINTH, C.WALL], (0.02, 0.05), 0.3, 0.55, 0.03)
                y += hgt
            parts.append(_on_face(rows, x1, -1, -90) if sx > 0 else _on_face(rows, x0, 1, 90))
            # voussoirs
            arc2 = arch_poly(span[0] - 0.08, span[1] + 0.08, spring, 9)
            for k in range(len(arc2) - 1):
                (az, ay), (bz, by) = arc2[k], arc2[k + 1]
                L = math.hypot(bz - az, by - ay); ang = math.degrees(math.atan2(by - ay, bz - az))
                v = box(0.06, 0.18, L, C.TRIM).move(y=-0.09).rot("x", -ang)
                parts.append(v.move(sx * (x1 + 0.02), (ay + by) / 2 + 0.04, (az + bz) / 2))
        # portcullis, half raised
        for zz in np.linspace(span[0] + 0.1, span[1] - 0.1, 6):
            parts.append(slab(-0.03, 0.03, 1.0, spring + 0.5, zz - 0.025, zz + 0.025, C.METAL))
        for yy in np.linspace(1.1, spring + 0.4, 5):
            parts.append(slab(-0.025, 0.025, yy, yy + 0.04, span[0], span[1], C.METAL))
        for zz in np.linspace(span[0] + 0.1, span[1] - 0.1, 6):
            parts.append(cylinder(0.03, 0, 0.12, 4, C.METAL).rot("x", 180).move(0, 1.0, zz))
        # crenellations on the gatehouse
        for sx in (-1, 1):
            parts.append(slab(min(sx * x1, sx * (x1 - 0.25)), max(sx * x1, sx * (x1 - 0.25)), hh, hh + 0.45, -1, 1, C.WALL))
            for zc in (-0.75, -0.25, 0.25, 0.75):
                parts.append(slab(min(sx * x1, sx * (x1 - 0.25)), max(sx * x1, sx * (x1 - 0.25)), hh + 0.45, hh + 0.85,
                                  zc - 0.14, zc + 0.14, C.WALL))
        parts.append(slab(x0 + 0.25, x1 - 0.25, hh - 0.02, hh + 0.02, -1, 1, C.STONE))
        # banners
        for sx in (-1, 1):
            parts.append(slab(sx * (x1 + 0.02) - 0.01, sx * (x1 + 0.02) + 0.01, spring + 0.55, hh - 0.15, -0.95, -0.65, C.RED))
            parts.append(slab(sx * (x1 + 0.02) - 0.01, sx * (x1 + 0.02) + 0.01, spring + 0.55, hh - 0.15, 0.65, 0.95, C.RED))
            parts.append(slab(sx * (x1 + 0.025) - 0.012, sx * (x1 + 0.025) + 0.012, hh - 0.6, hh - 0.4, -0.84, -0.76, C.FLOWER_YELLOW))
            parts.append(slab(sx * (x1 + 0.025) - 0.012, sx * (x1 + 0.025) + 0.012, hh - 0.6, hh - 0.4, 0.76, 0.84, C.FLOWER_YELLOW))
        if ftype == "castle_ruin":
            return fort_piece("castle_ruin", 5, seed)            # ruins have no working gate
    elif ftype == "garden":
        for zz in (-1, 0.5):                                     # wall stubs
            parts.append(slab(-t / 2, t / 2, 0, h, zz, zz + 0.5, C.WALL_DARK))
            parts.append(slab(-t / 2 - 0.05, t / 2 + 0.05, h, h + 0.1, zz, zz + 0.5, C.PLINTH))
        for zz in (-0.5, 0.5):                                   # gate pillars
            a, b = (zz - 0.12, zz) if zz < 0 else (zz, zz + 0.12)
            parts.append(slab(-t / 2 - 0.05, t / 2 + 0.05, 0, h + 0.35, a - 0.05, b + 0.05, C.PLINTH))
            parts.append(icosphere(0.14, 1, C.STONE_LIGHT).move(0, h + 0.5, (a + b) / 2))
        for zz in np.linspace(-0.45, 0.45, 9):                   # picket gate, slightly open
            parts.append(slab(-0.03, 0.03, 0.12, 0.95 - 0.05 * math.cos(zz * 3), zz - 0.035, zz + 0.035, C.WOOD_LIGHT))
        for y in (0.3, 0.75):
            parts.append(slab(-0.05, -0.03, y, y + 0.07, -0.45, 0.45, C.WOOD))
        parts.append(beam_z(-0.04, 0.3, -0.45, 0.82, 0.45, C.WOOD))
    else:  # palisade gate
        for zz in (-0.62, 0.62):
            parts.append(cylinder(0.16, 0.15, h + 0.7, 7, C.BARK).move(0, -0.1, zz))
        parts.append(slab(-0.16, 0.16, h + 0.35, h + 0.55, -0.85, 0.85, C.TRIM))
        parts.append(slab(-0.2, 0.2, h + 0.55, h + 0.72, -0.5, 0.5, C.TRIM_DARK))
        for zz in np.linspace(-0.45, 0.45, 7):
            parts.append(slab(-0.05, 0.05, 0.05, h - 0.1, zz - 0.07, zz + 0.07, C.WOOD if int(zz * 10) % 2 else C.BARK))
        parts.append(beam_z(0.06, 0.3, -0.45, h - 0.4, 0.45, C.TRIM))
        for y in (0.4, h - 0.5):
            parts.append(slab(0.05, 0.09, y, y + 0.1, -0.48, 0.48, C.TRIM))
        # skull-free, friendly: a lantern on the post
        parts.append(slab(-0.08, 0.08, h + 0.05, h + 0.25, -0.86, -0.74, C.LAMP))
        # stakes to the cell edges
        parts += [m.rot("y", ARM_ANGLE[s]) for s in ("N", "S") for m in [merge(*_short_stakes(rng, h))]]
    return merge(*[p for p in parts if len(p.f)])


def _short_stakes(rng, h):
    parts = []
    for z in (-0.9,):
        hh = h + rng.uniform(-0.1, 0.1)
        parts.append(cylinder(0.1, 0.092, hh, 6, C.WOOD).move(0, -0.15, z))
        parts.append(cylinder(0.092, 0, 0.28, 6, C.WOOD_LIGHT).move(0, hh - 0.15, z))
    return parts


def beam_z(x, y0, z0, y1, z1, color, w=0.06, d=0.04):
    """Diagonal brace in the ZY plane at x."""
    L = math.hypot(z1 - z0, y1 - y0)
    ang = math.degrees(math.atan2(y1 - y0, z1 - z0))
    return box(d, w, L, color).move(y=-w / 2).rot("x", -ang).move(x, (y0 + y1) / 2, (z0 + z1) / 2)


def castle_tower(mask, seed=0):
    """Round tower filling the cell; short wall stubs towards connected sides."""
    rng = np.random.default_rng(seed)
    parts = []
    R, H = 0.98, 4.4
    parts.append(lathe([(R + 0.08, 0), (R + 0.04, 0.35), (R, 0.4), (R, H), (R + 0.12, H + 0.05), (R + 0.12, H + 0.25), (0, H + 0.25)],
                       16, C.WALL_DARK).paint(lambda n, c: C.TRIM if c[1] > H - 0.05 else (C.PLINTH if c[1] < 0.4 else None)))
    # stones on the round wall
    for k in range(13):
        y0 = 0.45 + k * 0.3
        if y0 > H - 0.3:
            break
        off = (k % 2) * 0.2
        for j in range(16):
            a = 2 * math.pi * (j + off) / 16 + rng.uniform(-0.03, 0.03)
            w = rng.uniform(0.28, 0.36)
            st = slab(-w / 2, w / 2, y0 + 0.015, y0 + 0.285, -0.03, 0.0, [C.WALL, C.PLINTH, C.WALL][int(rng.integers(3))])
            parts.append(st.move(0, 0, -R - rng.uniform(0.0, 0.02)).rot("y", math.degrees(a)))
    # crenellations
    for j in range(12):
        a = 360 * j / 12
        parts.append(slab(-0.16, 0.16, H + 0.25, H + 0.65, -R - 0.12, -R + 0.12, C.WALL).rot("y", a))
    parts.append(cylinder(R - 0.05, R - 0.05, 0.03, 16, C.STONE).move(y=H + 0.24))
    # conical roof on posts? keep a flag pole and a little banner
    parts.append(cylinder(0.035, 0.03, 1.6, 6, C.WOOD).move(0, H + 0.25, 0))
    parts.append(slab(0.03, 0.55, H + 1.35, H + 1.75, -0.01, 0.01, C.RED))
    # arrow slits and a door
    for j, a in enumerate((45, 135, 225, 315)):
        parts.append(slab(-0.04, 0.04, 1.4, 2.2, -R - 0.03, -R + 0.05, C.SOIL_DARK).rot("y", a))
        parts.append(slab(-0.04, 0.04, 3.0, 3.7, -R - 0.03, -R + 0.05, C.SOIL_DARK).rot("y", a + 22))
    # stubs towards connected walls (castle wall profile)
    for s in _arm_dirs(mask):
        stub = [slab(-0.5, 0.5, 0, 3.0, -1, -0.7, C.WALL_DARK),
                slab(-0.25, 0.25, 2.98, 3.02, -1, -0.7, C.STONE)]
        for sx in (-1, 1):
            a, b = sorted((sx * 0.25, sx * 0.5))
            stub.append(slab(a, b, 3.0, 3.5, -1, -0.7, C.WALL))
            stub.append(slab(min(sx * 0.5, sx * 0.58), max(sx * 0.5, sx * 0.58), 0, 0.35, -1, -0.75, C.PLINTH))
        parts.append(merge(*stub).rot("y", ARM_ANGLE[s]))
    return merge(*[p for p in parts if len(p.f)])
