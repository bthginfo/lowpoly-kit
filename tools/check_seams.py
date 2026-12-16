"""Seam test: builds random maps from the GLBs in dist/ with the catalog's autotile tables
and checks that neighboring tiles share exactly the same edge profile (no cracks, no
steps, no T-junction gaps). Exit 1 on any mismatch.

python tools/check_seams.py [dist] [maps]
"""
import json
import pathlib
import random
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from terrain_map import resolve, read_glb, rotate, random_map, DIRS, ORDER   # noqa: E402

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
    for e in errs[:15]:
        print("✗", e)
    print(f"{total} Kanten verglichen, {len(errs)} Fehler")
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
