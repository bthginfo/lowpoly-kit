"""Kit: buildings. Walls on cell edges, pillars on corners, floors in cells, roofs autotiled.
See lpk/building.py for the rules."""
from lpk import building as B
from lpk import terrain as T
from lpk.recipe import asset

BUILDING = {
    "storey_height": B.STOREY, "wall_thickness": B.WALL_T, "pillar": B.PILLAR,
    "wall_rotation": {"N": 0, "W": 1, "S": 2, "E": 3},
    "wall_outside": "-Z (wall pieces are modeled along X, centered on the cell edge)",
    "roof": {"slope": B.SLOPE, "ridge_height": round(B.SLOPE * B.CAP_D, 4), "overhang": B.OVER,
             "y_offset": B.ROOF_Y},
    "pillar_top": "use bld_pillar_*_top where no pillar continues above (stays under the eaves)",
}
ROOF = {"mask": "mask8", "neighbors": "cells of any building with at least as many storeys", "table": {}}

for _kind in ("plain", "window", "door"):
    for _ground in (True, False):
        if _kind == "door" and not _ground:
            continue
        def _make(kind=_kind, ground=_ground):
            def fn(rng):
                return {"parts": [(B.wall(kind, ground), "palette")], "collider": "aabb",
                        "extras": {"building": {"piece": "wall", "kind": kind, "ground": ground}}}
            return fn
        asset(f"bld_wall_{_kind}_{'ground' if _ground else 'upper'}", "building", ["building", "wall", _kind],
              [{"seed": 0, "suffix": ""}], name=f"Wand {_kind} {'EG' if _ground else 'OG'}")(_make())

for _ground in (True, False):
    for _top in (False, True):
        def _mk(ground=_ground, top=_top):
            def fn(rng):
                return {"parts": [(B.pillar(ground, top), "palette")], "collider": "aabb",
                        "extras": {"building": {"piece": "pillar", "ground": ground, "top": top}}}
            return fn
        asset(f"bld_pillar_{'ground' if _ground else 'upper'}{'_top' if _top else ''}", "building",
              ["building", "pillar"], [{"seed": 0, "suffix": ""}],
              name=f"Pfosten {'EG' if _ground else 'OG'}{' oben' if _top else ''}")(_mk())

    def _mf(ground=_ground):
        def fn(rng):
            return {"parts": [(B.floor_tile(ground), "palette")], "collider": "aabb",
                    "extras": {"building": {"piece": "floor", "ground": ground}}}
        return fn
    asset(f"bld_floor_{'ground' if _ground else 'upper'}", "building", ["building", "floor"],
          [{"seed": 0, "suffix": ""}], name=f"Boden {'EG' if _ground else 'OG'}")(_mf())

_roof_canon = sorted({T.canonical(m, T.rot8)[0] for m in range(256)})
for m in range(256):
    c, r = T.canonical(m, T.rot8)
    ROOF["table"][m] = [f"roof_{c:03d}", r]
for _mask in _roof_canon:
    def _mr(mask=_mask):
        def fn(rng):
            res = B.roof_tile(mask)
            return {"parts": [(res["top"] + res["rest"], "palette")], "collider": {"shape": "mesh"},
                    "extras": {"building": {"piece": "roof", "mask": mask}}}
        return fn
    asset(f"roof_{_mask:03d}", "building", ["building", "roof"], [{"seed": 0, "suffix": ""}],
          name=f"Dach {_mask:03d}")(_mr())
