"""Build every recipe variant into dist/: GLBs, palettes and catalog.json."""
import faulthandler
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lpk import animate, characters, palette, gltf, season             # noqa: E402
from lpk.geo import Mesh                          # noqa: E402
from lpk.recipe import REGISTRY                   # noqa: E402
import recipes.nature, recipes.props, recipes.terrain, recipes.terrain_props, recipes.biome_props  # noqa: E402,F401
import recipes.buildings, recipes.building_props, recipes.landmarks, recipes.rooms, recipes.furniture  # noqa: E402,F401
import recipes.characters, recipes.fx  # noqa: E402,F401

VERSION = "0.18.0"
OUT = pathlib.Path(__file__).parent / "dist"


# soft carved edges per kit (lpk/bevel.py): tile = module that meets neighbours at x/z = +-1
EDGES = {"nature": {"sharp": 24}, "camp": {}, "biome": {"sharp": 24}, "building": {"tile": True, "budget": 1.0}, "fort": {"tile": True, "budget": 1.0}, "village": {},
         "debris": {}, "landmark": {"budget": 2.4}, "room": {"tile": True, "budget": 1.0}, "furniture": {"budget": 1.6}, "dungeon": {"budget": 1.6}}


TERRAIN_PROPS = {"bridge": {"budget": 1.6, "width": 0.014}, "stepping_stones": {}, "lilypads": {"width": 0.006}, "reeds": {"width": 0.004}}


def seasonal(r, var, parts):
    """Snow caps (winter) and fallen leaves (autumn) as extra primitives."""
    aid = r["id"]
    if r["kit"] in ("terrain", "room", "furniture", "dungeon") or aid.startswith("bld_floor") or "snowy" in aid or aid in ("igloo", "ice_crystals"):
        return []
    base = [m for m, k in parts if k == "palette"]
    tiled = aid.startswith("roof_") or r["kit"] == "fort"
    on_border = lambda p0, p1: any(abs(abs(p0[i]) - 1) < 1e-4 and abs(p0[i] - p1[i]) < 1e-4 for i in (0, 2))
    out = []
    snow = season.snow_layer(base, seam=on_border if tiled else None)
    if len(snow.f):
        out.append((snow, "snow"))
    if r["kit"] in ("building", "fort", "landmark", "village", "camp", "debris") and not aid.startswith("bld_"):
        rng = np.random.default_rng(var["seed"] * 7 + 3)
        lv = season.leaf_litter(base, rng, density=9.0 if aid.startswith(("roof", "dormer")) else 3.0, size=(0.06, 0.11))
        if len(lv.f):
            out.append((lv, "leaves"))
    return out


def build_one(job):
    r, var = job
    params = {k: v for k, v in var.items() if k not in ("seed", "suffix")}
    res = r["fn"](np.random.default_rng(var["seed"]), **params)
    extra, rig, movers = {}, None, None
    if isinstance(res, dict):
        rig = res.get("rig")
        parts, collider, extra = list(res["parts"]), res.get("collider", "aabb"), res.get("extras", {})
        movers = res.get("movers")
    else:
        mesh, collider = res if isinstance(res, tuple) else (res, "aabb")
        parts = [(mesh, "palette")]
    if movers:                                  # moving sub-meshes join the main mesh as face ranges
        m0 = parts[0][0]
        for mv in movers:
            n0 = len(m0.f)
            m0 = m0 + mv["mesh"]
            mv["faces"] = np.arange(n0, len(m0.f))
        parts[0] = (m0, parts[0][1])
    parts = parts + ([] if rig else seasonal(r, var, parts))
    if not rig:
        rig = animate.ambient(r["id"], r["kit"], parts, np.random.default_rng(var["seed"] * 13 + 5), movers)
    allv = np.vstack([m.v for m, k in parts if len(m.v) and k not in ("snow", "leaves")])
    lo, hi = allv.min(0), allv.max(0)
    if collider == "aabb":
        collider = {"shape": "box", "center": ((lo + hi) / 2).round(3).tolist(),
                    "size": (hi - lo).round(3).tolist()}
    vid = f"{r['id']}_{var['suffix']}" if var["suffix"] else r["id"]
    extras = {"id": vid, "kit": r["kit"], "collider": collider, **extra}
    has_water = any(k == "water" for m, k in parts if len(m.f))
    if rig or has_water:
        clips = {k: round(c["duration"], 3) for k, c in (rig["clips"] if rig else {}).items()}
        if has_water and "ambient" not in clips:
            clips["ambient"] = gltf.WAVE_PERIOD
        info = {"joints": [j["name"] for j in rig["joints"]] if rig else [], "clips": clips, "clip_order": list(clips),
                "autoplay": "ambient" if "ambient" in clips else None,
                "once": [c for c in clips if c in characters.ONCE]}
        extra = {**extra, "rig": info}
        extras["rig"] = info
    tris, order, _ = gltf.write_glb(OUT / "models" / f"{vid}.glb", parts, vid, extras, rig=rig,
                                    finish=r["kit"] not in ("terrain", "fx"), edges=(dict(EDGES[r["kit"]], strict=r["id"].startswith("roof_")) if r["kit"] in EDGES else TERRAIN_PROPS.get(r["id"])) if not (rig or {}).get("part_skin") else None)
    if (rig or has_water) and order != extra["rig"]["clip_order"]:
        raise RuntimeError(f"{vid}: clip order {order} != {extra['rig']['clip_order']}")
    return {
        "id": vid, "asset": r["id"], "name": f"{r['name']} ({var['suffix']})" if var["suffix"] else r["name"], "kit": r["kit"],
        "tags": r["tags"], "file": f"models/{vid}.glb", "triangles": tris,
        "bounds": {"min": lo.round(3).tolist(), "max": hi.round(3).tolist()},
        "collider": collider, "seed": var["seed"], "params": params, **extra,
    }


def _group(idx, jobs):
    out = {}
    for i in idx:
        it = build_one(jobs[i]); out[it["id"]] = it
    return out


STALL = 600                     # seconds without a finished asset before a worker counts as stuck


def worker(path):
    """Builds the groups listed in <path>/todo.json, one result file per group."""
    faulthandler.register(signal.SIGUSR1)
    path = pathlib.Path(path); jobs = [(r, v) for r in REGISTRY for v in r["variants"]]
    for g in json.loads((path / "todo.json").read_text()):
        f = path / f"g{g[0]}.json"
        if not f.exists():
            tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(_group(g, jobs))); tmp.rename(f)
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)                 # Blender's module sometimes never returns from its own clean-up


def run_workers(bins):
    """One sub-process per bin. A stuck one shows its stack, is stopped and picks up where it was."""
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        dirs = []
        for k, gs in enumerate(bins):
            d = pathlib.Path(tmp) / str(k); d.mkdir(); (d / "todo.json").write_text(json.dumps(gs)); dirs.append(d)
        start = lambda d: subprocess.Popen([sys.executable, __file__, "--worker", str(d)])
        live = {k: [start(d), time.monotonic(), 0, 0] for k, d in enumerate(dirs)}          # process, last progress, results, restarts
        try:
            while live:
                time.sleep(0.5)
                for k, st in list(live.items()):
                    rc, n, now = st[0].poll(), len(list(dirs[k].glob("g*.json"))), time.monotonic()
                    if n != st[2]:
                        st[1:3] = now, n
                    if rc == 0 or n == len(bins[k]) and now - st[1] > 30:
                        st[0].kill(); st[0].wait(); del live[k]
                    elif rc is not None:
                        raise SystemExit(f"build worker {k} failed ({rc})")
                    elif now - st[1] > STALL:
                        print(f"worker {k} is stuck after {n} of {len(bins[k])} groups, restarting it", file=sys.stderr, flush=True)
                        st[0].send_signal(signal.SIGUSR1); time.sleep(2); st[0].kill(); st[0].wait()
                        if st[3] == 3:
                            raise SystemExit(f"build worker {k} got stuck four times")
                        live[k] = [start(dirs[k]), time.monotonic(), n, st[3] + 1]
        finally:
            for st in live.values():
                st[0].kill()
        for d in dirs:
            for f in sorted(d.glob("g*.json")):
                out.update(json.loads(f.read_text()))
    return out


def main():
    """python build.py [regex]: with a pattern only matching ids are rebuilt, the rest of dist/ stays."""
    only = re.compile(sys.argv[1]) if len(sys.argv) > 1 else None
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / "palettes").mkdir(exist_ok=True)
    for cw in palette.COLORWAYS:
        (OUT / "palettes" / f"{cw}.png").write_bytes(palette.png(cw))
        (OUT / "palettes" / f"{cw}_emissive.png").write_bytes(palette.png(cw, emissive=True))
        for b in list(palette.BIOMES) + list(palette.STYLES):
            (OUT / "palettes" / f"{cw}_{b}.png").write_bytes(palette.png(cw, biome=b))
            (OUT / "palettes" / f"{cw}_{b}_emissive.png").write_bytes(palette.png(cw, emissive=True, biome=b))

    jobs = [(r, v) for r in REGISTRY for v in r["variants"]]
    ids = [f"{r['id']}_{v['suffix']}" if v["suffix"] else r["id"] for r, v in jobs]
    todo = [i for i, n in enumerate(ids) if only is None or only.search(n)]
    done = {}
    if only:
        done = {a["id"]: a for a in json.loads((OUT / "catalog.json").read_text())["assets"]}
    # figures share geometry between their colour variants, so variants of one asset stay in one worker
    groups = {}
    for i in todo:
        groups.setdefault(jobs[i][0]["id"], []).append(i)
    work = sorted(groups.values(), key=lambda g: -len(g) * (8 if jobs[g[0]][0]["kit"] in ("character", "enemy", "animal") else 1))
    n = min(int(os.environ.get("LPK_JOBS", os.cpu_count() or 1)), len(work))
    if n > 1:                    # plain sub-processes: Blender's module does not like forked or spawned pools
        weight = lambda g: 25 + 4 * len(g) if jobs[g[0]][0]["kit"] in ("character", "enemy", "animal") else 0.06 * len(g)
        bins = [[0.0, []] for _ in range(n)]
        for g in sorted(work, key=lambda g: (-weight(g), g[0])):
            b = min(bins, key=lambda b: b[0]); b[0] += weight(g); b[1].append(g)
        done.update(run_workers([gs for _, gs in bins]))
    else:
        for g in work:
            done.update(_group(g, jobs))
    items = [done[k] for k in ids if k in done]
    catalog = {
        "name": "lowpoly-kit", "version": VERSION, "license": "TBD",
        "units": "meters", "up": "+Y", "origin": "base-center",
        "palette": {"grid": palette.GRID, "names": palette.NAMES, "seasonal": season.SEASONAL,
                    "colorways": {cw: f"palettes/{cw}.png" for cw in palette.COLORWAYS},
                    "emissive": {cw: f"palettes/{cw}_emissive.png" for cw in palette.COLORWAYS}},
        "kits": sorted({i["kit"] for i in items}),
        "terrain": {"conventions": recipes.terrain.CONVENTIONS, "autotile": recipes.terrain.AUTOTILE},
        "biomes": {b: {"letter": v["letter"], "name": v["name"], "priority": v["priority"],
                       "seasonal": v["seasonal"], "liquid": v.get("liquid", palette.LIQUID_DEFAULT),
                       "palettes": {cw: f"palettes/{cw}_{b}.png" for cw in palette.COLORWAYS},
                       "emissive": {cw: f"palettes/{cw}_{b}_emissive.png" for cw in palette.COLORWAYS}}
                   for b, v in palette.BIOMES.items()},
        "default_biome": "meadow",
        "styles": {k: {"letter": v["letter"], "name": v["name"], "family": v["family"], "roof": v["roof"],
                       "region": v["region"], "epoch": v["epoch"], "kind": v.get("kind", "building"),
                       **({"interior": palette.INTERIOR_BY_FAMILY[v["family"]]} if v["family"] in palette.INTERIOR_BY_FAMILY else {}),
                       "palettes": {cw: f"palettes/{cw}_{k}.png" for cw in palette.COLORWAYS},
                       "emissive": {cw: f"palettes/{cw}_{k}_emissive.png" for cw in palette.COLORWAYS}}
                   for k, v in palette.STYLES.items()},
        "building": {"conventions": recipes.buildings.BUILDING, "roof": recipes.buildings.ROOF,
                     "fort": recipes.buildings.FORT},
        "rooms": recipes.rooms.ROOMS,
        "characters": recipes.characters.CHARACTERS,
        "assets": items,
    }
    (OUT / "catalog.json").write_text(json.dumps(catalog, indent=2))
    root = pathlib.Path(__file__).parent
    shutil.copy(root / "viewer" / "index.html", OUT / "index.html")
    shutil.copy(root / "adapters" / "three" / "lowpoly-kit-three.js", OUT / "lowpoly-kit-three.js")
    shutil.copy(root / "adapters" / "three" / "lowpoly-kit-terrain.js", OUT / "lowpoly-kit-terrain.js")
    shutil.copy(root / "viewer" / "demo_map.txt", OUT / "demo_map.txt")
    shutil.copy(root / "viewer" / "towns_map.txt", OUT / "towns_map.txt")
    for n in ("interior_map.txt", "dungeon_map.txt"):
        shutil.copy(root / "viewer" / n, OUT / n)
    print(f"{len(items)} models, {sum(i['triangles'] for i in items)} triangles total")
    for i in (items if only is None else [done[ids[t]] for t in todo]):
        print(f"  {i['id']:22} {i['triangles']:5} tris")


if __name__ == "__main__":
    worker(sys.argv[2]) if sys.argv[1:2] == ["--worker"] else main()
