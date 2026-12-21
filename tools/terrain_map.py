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
    for p in [p for m in js["meshes"] for p in m["primitives"]]:      # water lives in its own mesh
        acc = js["accessors"][p["attributes"]["POSITION"]]
        bv = js["bufferViews"][acc["bufferView"]]
        pos = np.frombuffer(bin_, np.float32, acc["count"] * 3, bv.get("byteOffset", 0)).reshape(-1, 3)
        ia = js["accessors"][p["indices"]]; iv = js["bufferViews"][ia["bufferView"]]
        idx = np.frombuffer(bin_, np.uint16 if ia["componentType"] == 5123 else np.uint32, ia["count"], iv.get("byteOffset", 0))
        prims.append((js["materials"][p["material"]]["name"], pos[idx].astype(float)))      # one row per triangle corner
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


# ------------------------------------------------------------------------ rooms
ROOM_FEATURES = {">": "stairs_down", "<": "stairs_up", "~": "floor_water", "!": "floor_trap"}
FLOOR_VARIANT = ["a", "a", "a", "b", "a", "c", "a", "b", "a", "a"]


def parse_rooms(text):
    """-> (default_theme, {room letter: theme}, levels) with levels = [grid, ...] (bottom up, 3 m
    apart, separated by '---' lines) and cells (letter, door cell, feature, door sides) or None."""
    chunks, cur = [], []
    for ln in text.splitlines():
        if ln.strip() == "---":
            chunks.append(cur); cur = []
        else:
            cur.append(ln)
    chunks.append(cur)
    head, bodies = (chunks[0], chunks[1:]) if len(chunks) > 1 else ([], chunks)
    default, themes = "crypt", {}
    for ln in head:
        w = ln.split()
        if len(w) == 2 and w[0] == "theme":
            default = w[1]
        elif len(w) == 3 and w[0] == "room":
            themes[w[1]] = w[2]
    levels = []
    for body in bodies:
        grid = []
        for ln in body:
            if not ln.strip():
                continue
            row = []
            for tok in ln.split():
                c = tok[0]
                if not c.isalpha():
                    row.append(None)
                    continue
                feat = next((ch for ch in tok[1:] if ch in ROOM_FEATURES), "")
                sides = "".join(d for d in ORDER if d in tok[1:])
                row.append((c.lower(), c.isupper(), feat, sides))
            grid.append(row)
        levels.append(grid)
    return default, themes, levels


def resolve_rooms(parsed, catalog):
    """-> placements {id, pos, rot, theme}: per level floors (incl. stairs, water, traps and the
    stairwell hole above stairs up), ceilings (only where no room is above), walls (decorated face
    into the owning cell), pillars."""
    default, themes, levels = parsed
    TS = catalog["terrain"]["conventions"]["tile_size"]
    SH = 3.0
    out = []

    def at(k, i, j):
        if 0 <= k < len(levels):
            g = levels[k]
            if 0 <= j < len(g) and 0 <= i < len(g[j]):
                return g[j][i]
        return None

    def solid_first(k, i, j):
        return next((d for d in ORDER if not at(k, i + DIRS[d][0], j + DIRS[d][1])), None)

    for k, grid in enumerate(levels):
        y = k * SH
        cell = lambda i, j: at(k, i, j)
        doors = set()
        for j in range(len(grid)):
            for i in range(len(grid[j])):
                c = cell(i, j)
                if not c:
                    continue
                sides = list(c[3])
                if c[1]:
                    other = [d for d in ORDER if cell(i + DIRS[d][0], j + DIRS[d][1]) and cell(i + DIRS[d][0], j + DIRS[d][1])[0] != c[0]]
                    if not other and not sides:
                        other = [d for d in ORDER if not cell(i + DIRS[d][0], j + DIRS[d][1])][:1]
                    sides += other
                for d in sides:
                    doors.add((i, j, d))
                    doors.add((i + DIRS[d][0], j + DIRS[d][1], OPP[d]))
        pillars = {}
        for j in range(len(grid)):
            for i in range(len(grid[j])):
                c = cell(i, j)
                if not c:
                    continue
                th = themes.get(c[0], default)
                cx, cz = i * TS, j * TS
                feat = ROOM_FEATURES.get(c[2])
                below = at(k - 1, i, j)
                rot = 0
                if below and below[2] == "<":                             # stairwell from the level below
                    sd = solid_first(k - 1, i, j)
                    fid, rot = f"room_{th}_floor_hole", (EDGE_ROT[sd] if sd else 0)
                elif feat in ("stairs_down", "stairs_up"):
                    sd = solid_first(k, i, j)
                    rot = EDGE_ROT[sd] if sd else 0
                    fid = f"room_{th}_{feat}"
                elif feat == "floor_water":
                    n = cell(i, j - 1); s_ = cell(i, j + 1)
                    rot = 0 if ((n and n[2] == "~") or (s_ and s_[2] == "~")) else 1
                    fid = f"room_{th}_floor_water"
                elif feat == "floor_trap":
                    fid = f"room_{th}_floor_trap"
                else:
                    fid = f"room_{th}_floor_{FLOOR_VARIANT[_hash(i, j, k, 0)]}"
                    rot = (i * 3 + j * 5 + k) % 4
                out.append({"id": fid, "pos": (cx, y, cz), "rot": rot, "theme": th})
                if not at(k + 1, i, j):
                    out.append({"id": f"room_{th}_ceiling", "pos": (cx, y, cz), "rot": 0, "theme": th})
                for si, d in enumerate(ORDER):
                    dx, dz = DIRS[d]
                    n = cell(i + dx, j + dz)
                    if n and n[0] == c[0]:
                        continue
                    if n and n[0] < c[0]:
                        continue
                    if (i, j, d) in doors:
                        kind = "door"
                    else:
                        h = _hash(i, j, si, 1 + k)
                        kind = "plain" if h < 6 else ("deco1" if h < 8 else "deco2")
                    out.append({"id": f"room_{th}_wall_{kind}", "pos": (cx + dx * TS / 2, y, cz + dz * TS / 2),
                                "rot": EDGE_ROT[d], "theme": th})
                    tx, tz = -dz, dx
                    for sgn in (-1, 1):
                        pillars.setdefault((2 * i + dx + sgn * tx, 2 * j + dz + sgn * tz), th)
        for (vx, vz), th in sorted(pillars.items()):
            out.append({"id": f"room_{th}_pillar", "pos": (vx * TS / 2, y, vz * TS / 2), "rot": 0, "theme": th})
    return out


def random_rooms(rng, W=12, H=9):
    themes = ["cozy", "hall", "riad", "washitsu", "loft", "crypt", "cave", "sewer", "temple"]
    g = [["#"] * W for _ in range(H)]
    letters = "abcdef"
    for k in range(rng.randint(2, 6)):
        w, h = rng.randint(1, 5), rng.randint(1, 4)
        x, y = rng.randint(0, W - w), rng.randint(0, H - h)
        for j in range(y, y + h):
            for i in range(x, x + w):
                tok = letters[k]
                if rng.random() < 0.12:
                    tok = tok.upper()
                if rng.random() < 0.1:
                    tok += rng.choice("><~!")
                if rng.random() < 0.06:
                    tok += rng.choice("NESW")
                g[j][i] = tok
    head = f"theme {rng.choice(themes)}\n" + "".join(f"room {l} {rng.choice(themes)}\n" for l in letters[:3] if rng.random() < 0.6)
    text = head + "---\n" + "\n".join(" ".join(r) for r in g) + "\n"
    if rng.random() < 0.5:                                    # an upper level over part of it
        g2 = [[(t[0] + ("" if rng.random() < 0.8 else rng.choice("NESW<"))) if t != "#" and rng.random() < 0.6 else "#" for t in r] for r in g]
        text += "---\n" + "\n".join(" ".join(r) for r in g2) + "\n"
    return text


def building_interior(bgrid, i0, j0, catalog):
    """Room map text for the house that contains building cell (i0, j0): same footprint, one level
    per storey, the building's doors as exits, stairs where an upper storey exists. Returns
    (text, (di, dj)) with di, dj = cell offset of the room map's column/row 0 in the town grid."""
    styles = {v["letter"]: k for k, v in catalog["styles"].items()}
    H, W = len(bgrid), len(bgrid[0])

    def bld(i, j):
        c = bgrid[j][i] if 0 <= i < W and 0 <= j < H else None
        return c if c and c[0] == "b" and "x" not in c[3] else None
    start = bld(i0, j0)
    if not start:
        return None, None
    st = start[2]
    comp, todo = set(), [(i0, j0)]
    while todo:
        i, j = todo.pop()
        if (i, j) in comp:
            continue
        comp.add((i, j))
        for d in ORDER:
            n = (i + DIRS[d][0], j + DIRS[d][1])
            c = bld(*n)
            if c and c[2] == st and n not in comp:
                todo.append(n)
    xs, zs = [i for i, _ in comp], [j for _, j in comp]
    ia, ib, ja, jb = min(xs) - 1, max(xs) + 1, min(zs) - 1, max(zs) + 1
    style = styles[st]
    theme = catalog["styles"][style].get("interior", "cozy")
    top = max(bld(i, j)[1] for i, j in comp)
    has_door = any(d in bld(i, j)[3] for i, j in comp for d in ORDER)
    first = min(comp, key=lambda c: (c[1], c[0]))
    levels, prev = [], None
    for k in range(top):
        cells = {c for c in comp if bld(*c)[1] > k}
        up = {c for c in comp if bld(*c)[1] > k + 1}
        stairs = None
        if up:
            def solids(c):
                return sum(1 for d in ORDER if (c[0] + DIRS[d][0], c[1] + DIRS[d][1]) not in cells)
            cand = [c for c in sorted(up, key=lambda c: (c[1], c[0])) if c != prev and not (k == 0 and any(d in bld(*c)[3] for d in ORDER))]
            cand = [c for c in cand if solids(c) > 0] or cand
            if cand:
                stairs = max(cand, key=lambda c: (solids(c), -c[1], -c[0]))
        rows = []
        for j in range(ja, jb + 1):
            row = []
            for i in range(ia, ib + 1):
                if (i, j) not in cells:
                    row.append("#")
                    continue
                tok = "a"
                if (i, j) == stairs:
                    tok += "<"
                if k == 0:
                    sides = "".join(d for d in ORDER if d in bld(i, j)[3])
                    if not has_door and (i, j) == first:
                        sides = next(d for d in ORDER if (i + DIRS[d][0], j + DIRS[d][1]) not in cells)
                    tok += sides
                row.append(tok)
            rows.append(" ".join(row))
        levels.append("\n".join(rows))
        prev = stairs
    text = f"theme {theme}\n" + "".join("---\n" + lv + "\n" for lv in levels)
    return text, (ia, ja)


def interior_components(bgrid):
    """First cell (row-major) of every house (same-style component of intact building cells)."""
    H, W = len(bgrid), len(bgrid[0])
    seen, firsts = set(), []
    for j in range(H):
        for i in range(W):
            c = bgrid[j][i]
            if not c or c[0] != "b" or "x" in c[3] or (i, j) in seen:
                continue
            firsts.append((i, j))
            todo = [(i, j)]
            while todo:
                a, b = todo.pop()
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                for d in ORDER:
                    n = (a + DIRS[d][0], b + DIRS[d][1])
                    if 0 <= n[0] < W and 0 <= n[1] < H:
                        cc = bgrid[n[1]][n[0]]
                        if cc and cc[0] == "b" and "x" not in cc[3] and cc[2] == c[2]:
                            todo.append(n)
    return firsts
