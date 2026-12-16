"""Cross-check: Python, JavaScript and (optionally) Rust autotilers must agree on many maps.

python tools/check_autotile.py dist [path/to/resolve_map binary]
"""
import json
import pathlib
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from terrain_map import resolve, parse, random_map, parse_buildings, resolve_buildings, random_buildings, parse_rooms, resolve_rooms, random_rooms, building_interior, interior_components   # noqa: E402

root = pathlib.Path(__file__).parent.parent
dist = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "dist")
rust = sys.argv[2] if len(sys.argv) > 2 else None
catalog = json.loads((dist / "catalog.json").read_text())

maps = [(root / "viewer" / "demo_map.txt").read_text(), (root / "viewer" / "towns_map.txt").read_text()]
rng = random.Random(11)
for _ in range(60):
    g = random_map(rng)
    maps.append("\n".join(" ".join(f"{l}{k}{b}" for l, k, b in row) for row in g) + "\n---\n" + random_buildings(rng, g))

for name in ("interior_map.txt", "dungeon_map.txt"):
    if (root / "viewer" / name).exists():
        maps.append((root / "viewer" / name).read_text())
for _ in range(40):
    maps.append(random_rooms(rng))
_bg = parse_buildings(maps[1])                 # every house of the example town, entered
maps += [building_interior(_bg, i, j, catalog)[0] for i, j in interior_components(_bg)]

bad = 0
with tempfile.TemporaryDirectory() as tmp:
    for n, text in enumerate(maps):
        f = pathlib.Path(tmp) / f"m{n}.txt"; f.write_text(text)
        if text.lstrip().startswith("theme"):
            py = [["R", p["id"], [round(v * 1000) / 1000 for v in p["pos"]], p["rot"], p["theme"]]
                  for p in resolve_rooms(parse_rooms(text), catalog)]
        else:
            py = [[list(p["cell"]), p["id"], p["rot"], p["biome"], p.get("fringe"), p.get("prop")]
                  for p in resolve(parse(text), catalog)]
            py += [["B", p["id"], [round(v * 1000) / 1000 for v in p["pos"]], p["rot"], p["style"]]
                   for p in resolve_buildings(parse_buildings(text), parse(text), catalog)]
            bg = parse_buildings(text)
            for i, j in (interior_components(bg) if bg else []):
                t, off = building_interior(bg, i, j, catalog)
                if t:
                    py.append(["I", i, j, t, off[0], off[1]])
        runs = {"js": ["node", str(root / "tools" / "resolve_js.mjs"), str(dist / "catalog.json"), str(f)]}
        if rust:
            runs["rust"] = [rust, str(dist / "catalog.json"), str(f)]
        for name, cmd in runs.items():
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            other = [json.loads(l) for l in out.splitlines() if l.strip()]
            if other != py:
                bad += 1
                diff = [(a, b) for a, b in zip(py, other) if a != b][:3]
                print(f"✗ map {n} {name}: {diff}")
print(f"{len(maps)} Karten, Python/JS{'/Rust' if rust else ''}: {bad} Abweichungen")
sys.exit(1 if bad else 0)
