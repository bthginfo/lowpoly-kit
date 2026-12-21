"""Kit: terrain. Grid tiles (2 x 2 m, 1 m levels) that fit any neighbor.

Autotiling: every set publishes a table mask -> [tile id, rotation] in catalog.json, so
engines never hard-code tile logic. See lpk/terrain.py for the rules.
"""
from lpk import terrain as T
from lpk.recipe import asset

AUTOTILE = {}
CONVENTIONS = {
    "tile_size": T.TILE, "level_height": T.LEVEL, "water_y": T.WATER_Y, "north": "-Z",
    "rotation": "Ry(r * 90deg), counter-clockwise seen from above (east turns into north)",
    "mask4_bits": {"N": 1, "E": 2, "S": 4, "W": 8},
    "mask8_bits": {"N": 1, "NE": 2, "E": 4, "SE": 8, "S": 16, "SW": 32, "W": 64, "NW": 128},
    "top": "walkable top at local y=0; place tile at y = level * level_height",
}


def _tile(res, mask_meta):
    parts = [(res["top"] + res["rest"], "palette")]
    if "carved" in res and len(res["carved"].f):
        parts.append((res["carved"], "carved"))
    if "fringe" in res and len(res["fringe"].f):
        parts.append((res["fringe"], "fringe"))
    if "water" in res and len(res["water"].f):
        parts.append((res["water"], "water"))
    return {"parts": parts, "collider": {"shape": "mesh"}, "extras": {"tile": mask_meta}}


# ---------------------------------------------------------------- ground ---
@asset("ground", "terrain", ["tile", "ground", "grass"], [
    {"seed": 100, "suffix": "a"}, {"seed": 101, "suffix": "b"}, {"seed": 102, "suffix": "c"},
], name="Boden")
def ground(rng):
    return _tile(T.ground_tile(rng, seed=rng.uniform(0, 9)), {"set": "ground"})


# ------------------------------------------------------------------ paths ---
PATH_SHAPES = {0: "plaza", 1: "end", 5: "straight", 3: "corner", 7: "t", 15: "cross"}
AUTOTILE["path"] = {"mask": "mask4", "neighbors": "path, ramp_path ends, bridges", "table": {}}
for m in range(16):
    c, r = T.canonical(m, T.rot4)
    AUTOTILE["path"]["table"][m] = [f"path_{PATH_SHAPES[c]}", r]

for _mask, _shape in PATH_SHAPES.items():
    def _make(mask=_mask):
        def fn(rng):
            return _tile(T.path_tile(mask, rng, seed=rng.uniform(0, 9)), {"set": "path", "mask": mask})
        return fn
    asset("path_" + _shape, "terrain", ["tile", "path"], [{"seed": 110 + _mask, "suffix": ""}],
          name="Weg " + _shape)(_make())


# ------------------------------------------------------------------ water ---
AUTOTILE["water"] = {"mask": "mask8", "neighbors": "land = any non-water cell (ground, path, cliff, ramp)",
                     "table": {}}
_water_canon = sorted({T.canonical(T.blob8(m), T.rot8)[0] for m in range(256)})
for m in range(256):
    c, r = T.canonical(T.blob8(m), T.rot8)
    AUTOTILE["water"]["table"][m] = [f"water_{c:03d}", r]

for _mask in _water_canon:
    def _make(mask=_mask):
        def fn(rng):
            return _tile(T.water_tile(mask, rng, seed=rng.uniform(0, 9)), {"set": "water", "mask": mask})
        return fn
    asset(f"water_{_mask:03d}", "terrain", ["tile", "water", "shore"], [{"seed": 200 + _mask, "suffix": ""}],
          name=f"Wasser {_mask:03d}")(_make())


# ----------------------------------------------------------------- cliffs ---
CLIFF_SHAPES = {0: "flat", 1: "edge", 3: "corner", 5: "ridge", 7: "end", 15: "pillar"}
for _depth in (1, 2, 3):
    AUTOTILE[f"cliff{_depth}"] = {"mask": "mask4", "neighbors": "exposed = neighbor top is lower (a ramp leading up counts as same height); depth = largest drop, max 3",
                                  "table": {}}
    for m in range(16):
        c, r = T.canonical(m, T.rot4)
        AUTOTILE[f"cliff{_depth}"]["table"][m] = [f"cliff{_depth}_{CLIFF_SHAPES[c]}", r]
    for _mask, _shape in CLIFF_SHAPES.items():
        def _make(mask=_mask, depth=_depth):
            def fn(rng):
                return _tile(T.cliff_tile(mask, depth, rng, seed=rng.uniform(0, 9)),
                             {"set": f"cliff{depth}", "mask": mask, "depth": depth})
            return fn
        asset(f"cliff{_depth}_{_shape}", "terrain", ["tile", "cliff", "rock"],
              [{"seed": 300 + _depth * 20 + _mask, "suffix": ""}], name=f"Klippe {_depth} m {_shape}")(_make())


# --------------------------------------------------------- biome borders ---
AUTOTILE["fringe"] = {"mask": "mask8", "neighbors": "same-level ground/path/cliff-top cells of the strongest neighboring biome with higher priority",
                      "table": {}}
_fringe_canon = sorted({T.canonical(T.blob8(m), T.rot8)[0] for m in range(1, 256)})
for m in range(256):
    c, r = T.canonical(T.blob8(m), T.rot8)
    AUTOTILE["fringe"]["table"][m] = [f"fringe_{c:03d}" if c else None, r]

for _mask in _fringe_canon:
    def _make(mask=_mask):
        def fn(rng):
            return _tile(T.fringe_tile(mask, rng, seed=rng.uniform(0, 9)), {"set": "fringe", "mask": mask})
        return fn
    asset(f"fringe_{_mask:03d}", "terrain", ["tile", "ground", "biome", "transition"],
          [{"seed": 600 + _mask, "suffix": ""}], name=f"Biom-Übergang {_mask:03d}")(_make())


# ------------------------------------------------------------------ ramps ---
@asset("ramp", "terrain", ["tile", "ramp", "slope"], [
    {"seed": 400, "with_path": False, "suffix": "grass"}, {"seed": 401, "with_path": True, "suffix": "path"},
], name="Rampe")
def ramp(rng, with_path=False):
    res = T.ramp_tile(rng, with_path=with_path, seed=rng.uniform(0, 9))
    return _tile(res, {"set": "ramp", "high_side": "N", "rise": T.LEVEL, "path": with_path})
