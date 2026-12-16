"""Build every recipe variant into dist/: GLBs, palettes and catalog.json."""
import json
import pathlib
import shutil
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lpk import palette, gltf                     # noqa: E402
from lpk.geo import Mesh                          # noqa: E402
from lpk.recipe import REGISTRY                   # noqa: E402
import recipes.nature, recipes.props              # noqa: E402,F401

VERSION = "0.1.0"
OUT = pathlib.Path(__file__).parent / "dist"


def main():
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    (OUT / "palettes").mkdir(exist_ok=True)
    for cw in palette.COLORWAYS:
        (OUT / "palettes" / f"{cw}.png").write_bytes(palette.png(cw))
        (OUT / "palettes" / f"{cw}_emissive.png").write_bytes(palette.png(cw, emissive=True))

    items = []
    for r in REGISTRY:
        for var in r["variants"]:
            params = {k: v for k, v in var.items() if k not in ("seed", "suffix")}
            res = r["fn"](np.random.default_rng(var["seed"]), **params)
            mesh, collider = res if isinstance(res, tuple) else (res, "aabb")
            assert isinstance(mesh, Mesh)
            lo, hi = mesh.bounds()
            if collider == "aabb":
                collider = {"shape": "box", "center": ((lo + hi) / 2).round(3).tolist(),
                            "size": (hi - lo).round(3).tolist()}
            vid = f"{r['id']}_{var['suffix']}"
            extras = {"id": vid, "kit": r["kit"], "collider": collider}
            tris = gltf.write_glb(OUT / "models" / f"{vid}.glb", mesh, vid, extras)
            items.append({
                "id": vid, "asset": r["id"], "name": f"{r['name']} ({var['suffix']})", "kit": r["kit"],
                "tags": r["tags"], "file": f"models/{vid}.glb", "triangles": tris,
                "bounds": {"min": lo.round(3).tolist(), "max": hi.round(3).tolist()},
                "collider": collider, "seed": var["seed"], "params": params,
            })
    catalog = {
        "name": "lowpoly-kit", "version": VERSION, "license": "TBD",
        "units": "meters", "up": "+Y", "origin": "base-center",
        "palette": {"grid": palette.GRID, "names": palette.NAMES,
                    "colorways": {cw: f"palettes/{cw}.png" for cw in palette.COLORWAYS},
                    "emissive": {cw: f"palettes/{cw}_emissive.png" for cw in palette.COLORWAYS}},
        "kits": sorted({i["kit"] for i in items}),
        "assets": items,
    }
    (OUT / "catalog.json").write_text(json.dumps(catalog, indent=2))
    root = pathlib.Path(__file__).parent
    shutil.copy(root / "viewer" / "index.html", OUT / "index.html")
    shutil.copy(root / "adapters" / "three" / "lowpoly-kit-three.js", OUT / "lowpoly-kit-three.js")
    print(f"{len(items)} models, {sum(i['triangles'] for i in items)} triangles total")
    for i in items:
        print(f"  {i['id']:22} {i['triangles']:5} tris")


if __name__ == "__main__":
    main()
