"""Seam test: builds random maps from the GLBs in dist/ with the catalog's autotile tables
and checks that neighboring tiles share exactly the same edge profile (no cracks, no
steps, no T-junction gaps). Exit 1 on any mismatch.

python tools/check_seams.py [dist] [maps]
"""
import re
import json
import pathlib
import random
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from terrain_map import (resolve, read_glb, rotate, random_map, random_buildings, parse_buildings,  # noqa: E402
                         resolve_buildings, DIRS, ORDER)

DIST = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
MAPS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
catalog = files = None
cache = {}


def tile_prims(tid):
    if tid not in cache:
        cache[tid] = read_glb(files[tid])
    return cache[tid]


def placed(p):
    i, j = p["cell"]
    out = []
    for mat, pos in tile_prims(p["id"]):
        v = rotate(pos, p["rot"]) + (2 * i, p["level"], 2 * j)
        out.append((mat, v))
    return out


def edge_profile(verts, axis, value):
    """Top-most y per position along a world edge line (axis 0: x = value, axis 2: z = value)."""
    sel = verts[np.abs(verts[:, axis] - value) < 1e-4]
    other = 2 if axis == 0 else 0
    prof = {}
    for v in sel:
        k = round(v[other], 4)
        prof[k] = max(prof.get(k, -1e9), round(v[1], 4))
    return prof


def continuous(pa, pb, tol=2e-4):
    """Both edge profiles describe the same polyline (extra collinear points are fine)."""
    if not pa or not pb or min(pa) != min(pb) or max(pa) != max(pb):
        return pa == pb
    def interp(prof, k):
        ks = sorted(prof)
        return float(np.interp(k, ks, [prof[q] for q in ks]))
    return all(abs(interp(pb, k) - y) < tol for k, y in pa.items()) and \
        all(abs(interp(pa, k) - y) < tol for k, y in pb.items())


def biome_at(tris, pt):
    """tris: list of (Nx3x3 array, biome). Biome of the top-surface triangle under pt (x, z)."""
    x, z = pt
    for T, b in tris:
        a, b_, c = T[:, 0], T[:, 1], T[:, 2]
        d1 = (x - b_[:, 0]) * (a[:, 2] - b_[:, 2]) - (a[:, 0] - b_[:, 0]) * (z - b_[:, 2])
        d2 = (x - c[:, 0]) * (b_[:, 2] - c[:, 2]) - (b_[:, 0] - c[:, 0]) * (z - c[:, 2])
        d3 = (x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (z - a[:, 2])
        neg = (d1 < 0) | (d2 < 0) | (d3 < 0); pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
        if np.any(~(neg & pos)):
            return b
    return None


def top_tris(p, geo):
    out = []
    for mat, v in geo:
        if mat == "water":
            continue
        T = v.reshape(-1, 3, 3)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        up = n[:, 1] / (np.linalg.norm(n, axis=1) + 1e-12) > 0.5
        out.append((T[up], p.get("fringe") if mat == "palette_fringe" else p["biome"]))
    return out


def check(grid):
    pl = resolve(grid, catalog)
    at = {p["cell"]: p for p in pl}
    geo = {p["cell"]: placed(p) for p in pl}
    errors, compared = [], 0
    for p in pl:
        i, j = p["cell"]
        for d in ("E", "S"):
            q = at.get((i + DIRS[d][0], j + DIRS[d][1]))
            if q is None:
                continue
            # same-height seam? (cliff walls and ramp sides are intentional steps)
            if p["kind"] == "cliff" and p["exposed"] & (1 << ORDER.index(d)):
                continue
            if q["kind"] == "cliff" and q["exposed"] & (1 << ORDER.index({"E": "W", "S": "N"}[d])):
                continue
            if p["kind"] == "ramp" and p["high"] not in (d, {"E": "W", "S": "N"}[d]) or \
               q["kind"] == "ramp" and q["high"] not in (d, {"E": "W", "S": "N"}[d]):
                continue
            if p["level"] != q["level"] and "ramp" in (p["kind"], q["kind"]):
                continue        # ramp in front of a lower cell: map design issue, not a seam
            axis, value = (0, 2 * i + 1) if d == "E" else (2, 2 * j + 1)
            for mat in (("palette", "palette_fringe"), ("water",)):
                a = np.vstack([v for m, v in geo[(i, j)] if m in mat] or [np.zeros((0, 3))])
                b = np.vstack([v for m, v in geo[q["cell"]] if m in mat] or [np.zeros((0, 3))])
                pa, pb = edge_profile(a, axis, value), edge_profile(b, axis, value)
                if mat == ("water",) and not (pa and pb):
                    if pa or pb:
                        errors.append((p["id"], q["id"], d, "water on one side only"))
                    continue
                compared += 1
                if not continuous(pa, pb):
                    diff = sorted(set(pa.items()) ^ set(pb.items()))[:4]
                    errors.append((p["id"], p["rot"], q["id"], q["rot"], d, mat, diff))
    # biome colors must continue across edges between ground tiles (transitions)
    for p in pl:
        i, j = p["cell"]
        if p["kind"] != "ground":
            continue
        for d in ("E", "S"):
            q = at.get((i + DIRS[d][0], j + DIRS[d][1]))
            if q is None or q["kind"] != "ground" or q["level"] != p["level"]:
                continue
            if len({p["biome"], p.get("fringe"), q["biome"], q.get("fringe")} - {None}) > 2:
                continue    # three biomes meet: a tile carries only one transition (documented)
            tp, tq = top_tris(p, geo[(i, j)]), top_tris(q, geo[q["cell"]])
            for t in np.linspace(0.03, 0.97, 24):
                if d == "E":
                    x = 2 * i + 1; z = 2 * j - 1 + 2 * t
                    a, b = biome_at(tp, (x - 0.004, z)), biome_at(tq, (x + 0.004, z))
                else:
                    z = 2 * j + 1; x = 2 * i - 1 + 2 * t
                    a, b = biome_at(tp, (x, z - 0.004)), biome_at(tq, (x, z + 0.004))
                compared += 1
                if a != b:
                    errors.append(("biome", p["id"], p["rot"], p["biome"], p.get("fringe"),
                                   q["id"], q["rot"], q["biome"], q.get("fringe"), d, round(t, 2), a, b))
                    break
    return errors, compared


def cheb_to_cells(cells, x, z):
    best = 1e9
    for i, j in cells:
        dx = max(2 * i - 1 - x, 0, x - 2 * i - 1); dz = max(2 * j - 1 - z, 0, z - 2 * j - 1)
        best = min(best, max(dx, dz))
    return best


def check_roofs(rng, W=9, H=7):
    """Roof tiles of each height cover the roof area exactly once, at exactly the height of the
    global roof field (hips, valleys, miters included)."""
    flat = [[(0, ".", "m")] * W for _ in range(H)]
    btext = random_buildings(rng, flat)
    hip = "".join(v["letter"] for v in catalog["styles"].values() if v.get("roof", "hip") == "hip")
    btext = re.sub(r"(\d)([a-z])", lambda m: m.group(1) + (m.group(2) if m.group(2) in hip else "t"), btext)
    bgrid = parse_buildings("x\n---\n" + btext)
    if not bgrid:
        return [], 0
    conv = catalog["building"]["conventions"]
    SH, OV, SL, CAP = conv["storey_height"], conv["roof"]["overhang"], conv["roof"]["slope"], None
    ridge = conv["roof"]["ridge_height"]
    ry = conv["roof"]["y_offset"]
    pl = [p for p in resolve_buildings(bgrid, flat, catalog) if p["id"].startswith("roof_")]
    st = {(i, j): bgrid[j][i][1] for j in range(H) for i in range(W)
          if bgrid[j][i] and bgrid[j][i][0] == "b" and "x" not in bgrid[j][i][3]}
    errors, n_checked = [], 0
    for n in sorted(set(st.values())):
        tiles = [p for p in pl if abs(p["pos"][1] - (n * SH + ry)) < 1e-6]
        T = []
        for p in tiles:
            for mat, v in tile_prims(p["id"]):
                if mat != "palette":
                    continue
                v = rotate(v, p["rot"]) + p["pos"]
                tri = v.reshape(-1, 3, 3)
                nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                T.append(tri[nrm[:, 1] > 1e-9])
        if not T:
            continue
        T = np.vstack(T)
        cells_n = [c for c, v in st.items() if v == n]
        cells_ge = [c for c, v in st.items() if v >= n]
        taller = [c for c, v in st.items() if v > n]
        lt = [(i, j) for j in range(-2, H + 2) for i in range(-2, W + 2) if st.get((i, j), 0) < n]
        for _ in range(1500):
            x, z = rng.uniform(-2, 2 * W), rng.uniform(-2, 2 * H)
            dn = cheb_to_cells(cells_n, x, z)
            if dn > OV + 0.02 or (taller and cheb_to_cells(taller, x, z) < 2.6):
                continue
            dge = cheb_to_cells(cells_ge, x, z)
            if abs(dge - OV) < 1e-3:
                continue
            a, b, c = T[:, 0], T[:, 1], T[:, 2]
            d1 = (x - b[:, 0]) * (a[:, 2] - b[:, 2]) - (a[:, 0] - b[:, 0]) * (z - b[:, 2])
            d2 = (x - c[:, 0]) * (b[:, 2] - c[:, 2]) - (b[:, 0] - c[:, 0]) * (z - c[:, 2])
            d3 = (x - a[:, 0]) * (c[:, 2] - a[:, 2]) - (c[:, 0] - a[:, 0]) * (z - a[:, 2])
            hit = ~(((d1 < 0) | (d2 < 0) | (d3 < 0)) & ((d1 > 0) | (d2 > 0) | (d3 > 0)))
            cnt = int(hit.sum())
            n_checked += 1
            want_cnt = 1 if dge < OV else 0
            if cnt != want_cnt:
                errors.append(("roof coverage", n, round(x, 3), round(z, 3), cnt, want_cnt)); continue
            if cnt == 1:
                tri = T[np.argmax(hit)]
                A = np.array([[tri[0, 0], tri[1, 0], tri[2, 0]], [tri[0, 2], tri[1, 2], tri[2, 2]], [1, 1, 1]])
                h = np.linalg.solve(A, [x, z, 1]) @ tri[:, 1]
                field = min(ridge, SL * cheb_to_cells(lt, x, z)) if dge == 0 else -SL * dge
                if abs(h - (n * SH + ry + field)) > 1e-4:
                    errors.append(("roof height", n, round(x, 3), round(z, 3), round(h, 4), round(n * SH + ry + field, 4)))
    return errors, n_checked


def main():
    global catalog, files
    catalog = json.loads((DIST / "catalog.json").read_text())
    files = {a["id"]: DIST / a["file"] for a in catalog["assets"]}
    rng = random.Random(7)
    total, errs = 0, []
    for _ in range(MAPS):
        e, c = check(random_map(rng))
        total += c; errs += e
    demo = pathlib.Path(__file__).parent.parent / "viewer" / "demo_map.txt"
    if demo.exists():
        from terrain_map import parse
        e, c = check(parse(demo.read_text()))
        total += c; errs += e
    roof_checked = 0
    for _ in range(max(10, MAPS // 2)):
        e, c = check_roofs(rng)
        roof_checked += c; errs += e
    print(f"{roof_checked} Dachpunkte geprüft")
    for e in errs[:15]:
        print("✗", e)
    print(f"{total} Kanten verglichen, {len(errs)} Fehler")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
