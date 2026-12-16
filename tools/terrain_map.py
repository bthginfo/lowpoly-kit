"""Reference autotiler (Python) + GLB reader, used by the seam test.

Map text format: one row per line, cells separated by spaces, each cell = level digit +
kind:  .  ground    =  path    ~  water    b  water with bridge
       ^  ramp (grass)        /  ramp with path      (ramps rise towards the higher neighbor)
"""
import json
import random
import struct
import numpy as np

DIRS = {"N": (0, -1), "E": (1, 0), "S": (0, 1), "W": (-1, 0)}
ORDER = ["N", "E", "S", "W"]
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}
NB8 = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)]
RAMP_ROT = {"N": 0, "W": 1, "S": 2, "E": 3}     # canonical high side N, rotated


def split_layers(text):
    """Map text = terrain block, optionally followed by a line '---' and a building block."""
    parts = text.split("\n---")
    return parts[0], (parts[1] if len(parts) > 1 else "")


def parse(text):
    """Cell = level digit + kind + optional biome letter (default meadow), e.g. 0.  1=f  0~o"""
    text = split_layers(text)[0]
    rows = [ln.split() for ln in text.strip().splitlines() if ln.strip()]
    return [[(int(c[0]), c[1], c[2] if len(c) > 2 else "m") for c in row] for row in rows]


def resolve(grid, catalog):
    """-> list of placements {id, cell:(i,j), level, rot, kind, biome, [fringe], [prop]}."""
    grid = [[c if len(c) == 3 else (c[0], c[1], "m") for c in row] for row in grid]
    H, W = len(grid), len(grid[0])
    auto = catalog["terrain"]["autotile"]
    biomes = catalog["biomes"]
    by_letter = {v["letter"]: k for k, v in biomes.items()}
    biome_of = lambda c: by_letter[c[2]]

    def cell(i, j):
        return grid[j][i] if 0 <= i < W and 0 <= j < H else None

    def ramp_dir(i, j):
        L, k = cell(i, j)[:2]
        cands = [d for d in ORDER if (c := cell(i + DIRS[d][0], j + DIRS[d][1])) and c[0] == L + 1]
        if k == "/":
            pref = [d for d in cands if cell(i + DIRS[d][0], j + DIRS[d][1])[1] in "=/"]
            cands = pref or cands
        assert cands, f"ramp at {(i, j)} has no higher neighbor"
        return cands[0]

    def top_toward(i, j, d):
        """Height of cell (i,j)'s top at its edge facing direction d."""
        L, k = cell(i, j)[:2]
        if k in "^/" and ramp_dir(i, j) == d:
            return L + 1
        return L

    def exposed(i, j):
        L, k = cell(i, j)[:2]
        m, drop = 0, 0
        for b, d in enumerate(ORDER):
            n = cell(i + DIRS[d][0], j + DIRS[d][1])
            if n is None:
                continue
            h = top_toward(i + DIRS[d][0], j + DIRS[d][1], OPP[d])
            if h < L:
                m |= 1 << b; drop = max(drop, L - h)
        return m, drop

    def bridge_axis(i, j):
        e, w = cell(i + 1, j), cell(i - 1, j)
        return "EW" if (e and e[1] in "=/") and (w and w[1] in "=/") else "NS"

    kinds = {}
    for j in range(H):
        for i in range(W):
            L, k = grid[j][i][:2]
            if k in "~b":
                kinds[(i, j)] = "water"
            elif k in "^/":
                kinds[(i, j)] = "ramp"
            elif exposed(i, j)[0]:
                kinds[(i, j)] = "cliff"
            else:
                kinds[(i, j)] = "path" if k == "=" else "ground"

    def path_link(i, j, d):
        L = grid[j][i][0]
        ni, nj = i + DIRS[d][0], j + DIRS[d][1]
        n = cell(ni, nj)
        if n is None:
            return False
        nk = kinds[(ni, nj)]
        if nk == "path":
            return n[0] == L
        if nk == "ramp" and n[1] == "/":
            rd = ramp_dir(ni, nj)
            if n[0] == L and rd == d:            # we sit at the ramp's low end
                return True
            if n[0] + 1 == L and rd == OPP[d]:   # we sit at its high end
                return True
        if n[1] == "b" and n[0] == L:
            ax = bridge_axis(ni, nj)
            return (ax == "EW") == (d in "EW")
        return False

    def fringe(i, j):
        """Strongest neighboring biome that grows into this ground cell, and its 8-mask."""
        L = grid[j][i][0]
        own = biomes[biome_of(grid[j][i])]["priority"]
        cand = {}
        for b, (dx, dz) in enumerate(NB8):
            n = cell(i + dx, j + dz)
            if n is None or n[0] != L or kinds[(i + dx, j + dz)] not in ("ground", "path", "cliff"):
                continue
            nb = biome_of(n)
            if biomes[nb]["priority"] > own:
                cand.setdefault(nb, 0)
                cand[nb] |= 1 << b
        if not cand:
            return None, 0
        best = max(cand, key=lambda x: biomes[x]["priority"])
        return best, cand[best]

    out = []
    for j in range(H):
        for i in range(W):
            L, k = grid[j][i][:2]
            kind = kinds[(i, j)]
            p = {"cell": (i, j), "level": L, "kind": kind, "biome": biome_of(grid[j][i])}
            if kind == "water":
                m = 0
                for b, (dx, dz) in enumerate(NB8):
                    n = cell(i + dx, j + dz)
                    if n is not None and n[1] not in "~b":
                        m |= 1 << b
                p["id"], p["rot"] = auto["water"]["table"][str(m)]
                if k == "b":
                    p["prop"] = {"id": "bridge", "rot": 1 if bridge_axis(i, j) == "EW" else 0}
            elif kind == "ramp":
                d = ramp_dir(i, j)
                p["id"], p["rot"] = ("ramp_path" if k == "/" else "ramp_grass"), RAMP_ROT[d]
                p["high"] = d
            elif kind == "cliff":
                m, drop = exposed(i, j)
                depth = min(3, max(1, drop))
                p["id"], p["rot"] = auto[f"cliff{depth}"]["table"][str(m)]
                p["exposed"] = m
            elif kind == "path":
                m = sum(1 << b for b, d in enumerate(ORDER) if path_link(i, j, d))
                p["id"], p["rot"] = auto["path"]["table"][str(m)]
            else:
                fb, fm = fringe(i, j)
                fid, fr = auto["fringe"]["table"][str(fm)] if fb else (None, 0)
                if fid:
                    p["id"], p["rot"], p["fringe"] = fid, fr, fb
                else:
                    p["id"], p["rot"] = "ground_" + "abc"[(i * 7 + j * 13) % 3], 0
            out.append(p)
    return out


# ------------------------------------------------------------------- GLB read
def read_glb(path):
    data = open(path, "rb").read()
    jlen = struct.unpack_from("<I", data, 12)[0]
    js = json.loads(data[20:20 + jlen])
    bin_ = data[20 + jlen + 8:]
    prims = []
    for p in js["meshes"][0]["primitives"]:
        acc = js["accessors"][p["attributes"]["POSITION"]]
        bv = js["bufferViews"][acc["bufferView"]]
        pos = np.frombuffer(bin_, np.float32, acc["count"] * 3, bv.get("byteOffset", 0)).reshape(-1, 3)
        prims.append((js["materials"][p["material"]]["name"], pos.astype(float)))
    return prims


def rotate(v, r):
    v = v.copy()
    for _ in range(r % 4):
        x, z = v[:, 0].copy(), v[:, 2].copy()
        v[:, 0], v[:, 2] = z, -x
    return v


def random_map(rng, W=12, H=10):
    lv = [[0] * W for _ in range(H)]
    for _ in range(rng.randint(1, 3)):                       # plateaus
        cx, cy, rx, ry = rng.randrange(W), rng.randrange(H), rng.randint(1, 4), rng.randint(1, 3)
        up = rng.choice([1, 1, 2])
        for j in range(H):
            for i in range(W):
                if abs(i - cx) <= rx and abs(j - cy) <= ry:
                    lv[j][i] = max(lv[j][i], up)
    letters = "mfdasrwvo"
    bio = [["m"] * W for _ in range(H)]
    for _ in range(rng.randint(1, 4)):                       # biome blobs
        cx, cy, r, b = rng.randrange(W), rng.randrange(H), rng.randint(1, 4), rng.choice(letters)
        for j in range(H):
            for i in range(W):
                if (i - cx) ** 2 + (j - cy) ** 2 <= r * r + rng.random() * 3:
                    bio[j][i] = b
    g = [[f"{lv[j][i]}." for i in range(W)] for j in range(H)]
    for _ in range(rng.randint(1, 3)):                       # lakes at level 0
        cx, cy, r = rng.randrange(W), rng.randrange(H), rng.randint(1, 3)
        for j in range(H):
            for i in range(W):
                if lv[j][i] == 0 and (i - cx) ** 2 + (j - cy) ** 2 <= r * r + rng.random() * 2:
                    g[j][i] = "0~"
    for _ in range(rng.randint(1, 4)):                       # random walk paths
        i, j = rng.randrange(W), rng.randrange(H)
        for _ in range(rng.randint(4, 18)):
            if g[j][i][1] == ".":
                g[j][i] = g[j][i][0] + "="
            d = DIRS[rng.choice(ORDER)]
            i, j = max(0, min(W - 1, i + d[0])), max(0, min(H - 1, j + d[1]))
    for j in range(H):                                       # a few ramps
        for i in range(W):
            L = int(g[j][i][0])
            if g[j][i][1] in ".=" and rng.random() < 0.08:
                ups = [d for d in ORDER if 0 <= i + DIRS[d][0] < W and 0 <= j + DIRS[d][1] < H
                       and int(g[j + DIRS[d][1]][i + DIRS[d][0]][0]) == L + 1]
                if ups:
                    g[j][i] = f"{L}{'/' if g[j][i][1] == '=' else '^'}"
    return [[(int(c[0]), c[1], bio[j][i]) for i, c in enumerate(row)] for j, row in enumerate(g)]



# ------------------------------------------------------------------ buildings
EDGE_ROT = {"N": 0, "W": 1, "S": 2, "E": 3}


FORT_TYPES = {"#": "castle", "%": "castle_ruin", "+": "garden", "!": "palisade"}


def parse_buildings(text):
    """Building layer: '.' none; building = storeys digit + style letter + modifiers (door sides
    NESW, x = ruined), e.g. 2t 1sS 3wNE 2tx; free-standing wall = type (# castle, % castle ruin,
    + garden, ! palisade) + style letter + optional G (gate) / T (tower), e.g. #s #sG #sT +t !l."""
    text = split_layers(text)[1]
    rows = [ln.split() for ln in text.strip().splitlines() if ln.strip()]
    if not rows:
        return None
    out = []
    for row in rows:
        r = []
        for c in row:
            if c == ".":
                r.append(None)
            elif c[0] in FORT_TYPES:
                r.append(("f", FORT_TYPES[c[0]], c[1], c[2:]))
            else:
                r.append(("b", int(c[0]), c[1], c[2:]))
        out.append(r)
    return out


def _hash(*v):
    return (v[0] * 7 + v[1] * 13 + v[2] * 5 + v[3] * 11) % 10


def resolve_buildings(bgrid, tgrid, catalog):
    """-> placements {id, pos:(x,y,z), rot, style, cell}."""
    if not bgrid:
        return []
    styles = {v["letter"]: k for k, v in catalog["styles"].items()}
    fam_of = {k: v["family"] for k, v in catalog["styles"].items()}
    prof_of = {k: v.get("roof", "hip") for k, v in catalog["styles"].items()}
    conv = catalog["building"]["conventions"]
    SH, TS = conv["storey_height"], catalog["terrain"]["conventions"]["tile_size"]
    LH = catalog["terrain"]["conventions"]["level_height"]
    roof_table = catalog["building"]["roof"]["table"]
    fort_tables = catalog["building"]["fort"]["tables"]
    roof_y = conv["roof"]["y_offset"]
    H, W = len(bgrid), len(bgrid[0])

    def cell(i, j):
        return bgrid[j][i] if 0 <= i < W and 0 <= j < H else None

    def bld(i, j):
        c = cell(i, j)
        return c if c and c[0] == "b" else None

    def intact(i, j):
        c = bld(i, j)
        return c[1] if c and "x" not in c[3] else 0

    def profile(i, j):
        c = bld(i, j)
        return prof_of[styles[c[2]]] if c else None

    def any_storeys(i, j):
        c = bld(i, j)
        return c[1] if c else 0

    def base(i, j):
        return tgrid[j][i][0] * LH if tgrid else 0.0

    def path_at(i, j):
        return bool(tgrid) and 0 <= i < W and 0 <= j < H and tgrid[j][i][1] in "=/"

    out, pillars = [], {}

    def add(pid, pos, rot, style, ij):
        out.append({"id": pid, "pos": tuple(pos), "rot": rot, "style": style, "cell": ij})

    for j in range(H):
        for i in range(W):
            c = cell(i, j)
            if not c:
                continue
            y0 = base(i, j)
            cx, cz = i * TS, j * TS
            if c[0] == "f":
                _, ftype, st, mods = c
                style = styles[st]
                m = 0
                for b, d in enumerate(ORDER):
                    if cell(i + DIRS[d][0], j + DIRS[d][1]):
                        m |= 1 << b
                if "T" in mods and ftype == "castle":
                    pid, rot = fort_tables["castle_tower"][str(m)]
                elif "G" in mods and ftype != "castle_ruin" and m in (5, 10):
                    pid, rot = f"fort_{ftype}_gate", (0 if m == 5 else 1)
                else:
                    pid, rot = fort_tables[ftype][str(m)]
                add(pid, (cx, y0, cz), rot, style, (i, j))
                continue
            _, n, st, mods = c
            style, fam = styles[st], fam_of[styles[st]]
            doors = [d for d in mods if d in "NESW"]
            if "x" in mods:                                    # ---------- ruin
                add("bld_floor_ruin", (cx, y0, cz), 0, style, (i, j))
                for si, d in enumerate(ORDER):
                    dx, dz = DIRS[d]
                    if any_storeys(i + dx, j + dz):
                        continue
                    h = _hash(i, j, si, 0)
                    var = (["a", "b", "tall"] if n >= 2 else ["a", "b", "c"])[h % 3]
                    add(f"bld_{fam}_ruin_{var}", (cx + dx * TS / 2, y0, cz + dz * TS / 2), EDGE_ROT[d], style, (i, j))
                    tx, tz = -dz, dx
                    for sgn in (-1, 1):
                        pillars.setdefault((2 * i + dx + sgn * tx, 2 * j + dz + sgn * tz, -1), (style, y0, fam))
                if (i + j) % 2 == 0:
                    add("roof_ruin_" + ("a" if (i * 3 + j) % 4 < 2 else "b"), (cx, y0, cz), (i + 2 * j) % 4, style, (i, j))
                if (i * 3 + j) % 3 == 0:
                    add("rubble_large", (cx + 0.2, y0, cz - 0.1), (i + j) % 4, style, (i, j))
                continue
            for k in range(n):                                 # ---------- intact
                add("bld_floor_ground" if k == 0 else "bld_floor_upper", (cx, y0 + k * SH, cz), 0, style, (i, j))
                for si, d in enumerate(ORDER):
                    dx, dz = DIRS[d]
                    if intact(i + dx, j + dz) > k:
                        continue
                    h = _hash(i, j, si, k)
                    facing_path = path_at(i + dx, j + dz)
                    if k == 0:
                        if d in doors:
                            kind = "door_double" if (i * 3 + j) % 4 == 0 else "door"
                        elif facing_path and h < 4:
                            kind = "shop"
                        elif h < 2:
                            kind = "plain"
                        elif h < 7:
                            kind = "window"
                        else:
                            kind = "window2"
                    else:
                        if facing_path and h < 3:
                            kind = "balcony"
                        elif h < 2:
                            kind = "plain"
                        elif h < 7:
                            kind = "window"
                        else:
                            kind = "window2"
                    lvl = "ground" if k == 0 else "upper"
                    add(f"bld_{fam}_wall_{kind}_{lvl}", (cx + dx * TS / 2, y0 + k * SH, cz + dz * TS / 2),
                        EDGE_ROT[d], style, (i, j))
                    tx, tz = -dz, dx
                    for sgn in (-1, 1):
                        pillars.setdefault((2 * i + dx + sgn * tx, 2 * j + dz + sgn * tz, k), (style, y0, fam))
            m = 0
            prof = prof_of[style]
            for bit, (dx, dz) in enumerate(NB8):
                if intact(i + dx, j + dz) >= n and profile(i + dx, j + dz) == prof:
                    m |= 1 << bit
            rid, rr = roof_table[str(m)]
            if prof != "hip":
                rid = f"roof_{prof}_{rid[5:]}"
            add(rid, (cx, y0 + n * SH + roof_y, cz), rr, style, (i, j))
            for si, d in enumerate(ORDER):                       # dormers on long straight eaves
                dx, dz = DIRS[d]
                tx, tz = -dz, dx
                same = lambda a, b: intact(a, b) >= n and profile(a, b) == prof
                if prof == "hip" and (not same(i + dx, j + dz) and same(i + tx, j + tz) and same(i - tx, j - tz)
                                      and same(i - dx, j - dz) and (i * 5 + j * 3 + si) % 3 == 0):
                    add("dormer", (cx + dx * TS / 2, y0 + n * SH + roof_y, cz + dz * TS / 2), EDGE_ROT[d], style, (i, j))
    for (vx, vz, k), (style, y0, fam) in sorted(pillars.items()):
        if k < 0:
            if (vx, vz, 0) in pillars:
                continue
            pid = f"bld_{fam}_ruin_pillar"
            out.append({"id": pid, "pos": (vx * TS / 2, y0, vz * TS / 2), "rot": 0, "style": style, "cell": (vx // 2, vz // 2)})
            continue
        top = "" if (vx, vz, k + 1) in pillars else "_top"
        pid = f"bld_{fam}_pillar_{'ground' if k == 0 else 'upper'}{top}"
        out.append({"id": pid, "pos": (vx * TS / 2, y0 + k * SH, vz * TS / 2), "rot": 0, "style": style,
                    "cell": (vx // 2, vz // 2)})
    return out


def random_buildings(rng, grid):
    """Random building layer text on ground cells (for cross-checks)."""
    H, W = len(grid), len(grid[0])
    b = [["."] * W for _ in range(H)]
    for _ in range(rng.randint(1, 4)):
        cx, cy = rng.randrange(W), rng.randrange(H)
        n, st = rng.randint(1, 3), rng.choice("tsawlokjcrgbynup")
        ruin = "x" if rng.random() < 0.25 else ""
        for _ in range(rng.randint(1, 6)):
            if grid[cy][cx][1] == ".":
                doors = "".join(d for d in "NESW" if rng.random() < 0.2)
                b[cy][cx] = f"{max(1, n - rng.randint(0, 1))}{st}{doors}{ruin}"
            d = DIRS[rng.choice(ORDER)]
            cx, cy = max(0, min(W - 1, cx + d[0])), max(0, min(H - 1, cy + d[1]))
    for _ in range(rng.randint(0, 3)):                      # free-standing walls
        cx, cy = rng.randrange(W), rng.randrange(H)
        t, st = rng.choice("#%+!"), rng.choice("tsawl")
        for _ in range(rng.randint(2, 8)):
            if b[cy][cx] == "." and grid[cy][cx][1] == ".":
                mod = rng.choice(["", "", "", "G", "T" if t == "#" else ""])
                b[cy][cx] = f"{t}{st}{mod}"
            d = DIRS[rng.choice(ORDER)]
            cx, cy = max(0, min(W - 1, cx + d[0])), max(0, min(H - 1, cy + d[1]))
    return "\n".join(" ".join(r) for r in b)
