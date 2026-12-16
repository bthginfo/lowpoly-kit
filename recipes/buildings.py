"""Kit: buildings. Walls on cell edges, pillars on corners, floors in cells, roofs autotiled,
four building traditions (families), ruins and free-standing walls. Rules: lpk/building.py,
lpk/walls.py, lpk/fort.py."""
from lpk import building as B
from lpk import walls as Wl
from lpk import fort as F
from lpk import terrain as T
from lpk.recipe import asset

BUILDING = {
    "storey_height": B.STOREY, "wall_thickness": B.WALL_T, "pillar": B.PILLAR,
    "wall_rotation": {"N": 0, "W": 1, "S": 2, "E": 3},
    "wall_outside": "-Z (wall pieces are modeled along X, centered on the cell edge)",
    "roof": {"slope": B.SLOPE, "ridge_height": round(B.SLOPE * B.CAP_D, 4), "overhang": B.OVER,
             "y_offset": B.ROOF_Y},
    "families": list(Wl.ALL_FAMILIES),
    "ground_kinds": list(Wl.GROUND_KINDS), "upper_kinds": list(Wl.UPPER_KINDS),
    "pillar_top": "use *_top pillars where no pillar continues above (stays under the eaves)",
    "dormer": "on a top-storey edge whose neighbours along the edge and the cell behind belong to the building",
}
ROOF = {"mask": "mask8", "neighbors": "intact cells with at least as many storeys and the same roof profile",
        "profiles": ["hip", "curved", "thatch", "flat", "flatc"],
        "profile_ids": "hip: roof_<mask> from the table; other profiles: roof_<profile>_<mask> (same mask and rotation)",
        "dormer": "only on hip roofs", "table": {}}
FORT = {"mask": "mask4", "neighbors": "fort cells and building cells", "types": list(F.TYPES), "tables": {}}


def _piece(mesh, extras, collider="aabb"):
    return {"parts": [(mesh, "palette")], "collider": collider, "extras": {"building": extras}}


# ---------------------------------------------------------------- walls ---
_seed = [1000]
for fam in Wl.ALL_FAMILIES:
    for lvl, kinds in (("ground", Wl.GROUND_KINDS), ("upper", Wl.UPPER_KINDS)):
        for kind in kinds:
            _seed[0] += 1
            def _mk(fam=fam, kind=kind, ground=(lvl == "ground"), seed=_seed[0]):
                return lambda rng: _piece(Wl.wall(fam, kind, ground, seed), {"piece": "wall", "family": fam, "kind": kind, "ground": ground})
            asset(f"bld_{fam}_wall_{kind}_{lvl}", "building", ["building", "wall", fam, kind], [{"seed": 0, "suffix": ""}],
                  name=f"{fam} Wand {kind} {'EG' if lvl == 'ground' else 'OG'}")(_mk())
    for lvl in ("ground", "upper"):
        for top in (False, True):
            def _mp(fam=fam, ground=(lvl == "ground"), top=top):
                return lambda rng: _piece(Wl.pillar(fam, ground, top), {"piece": "pillar", "family": fam, "ground": ground, "top": top})
            asset(f"bld_{fam}_pillar_{lvl}{'_top' if top else ''}", "building", ["building", "pillar", fam],
                  [{"seed": 0, "suffix": ""}], name=f"{fam} Pfosten {lvl}{' oben' if top else ''}")(_mp())
    for v in ("a", "b", "c", "tall"):
        _seed[0] += 1
        def _mr(fam=fam, v=v, seed=_seed[0]):
            return lambda rng: _piece(Wl.ruin_wall(fam, v, seed), {"piece": "ruin_wall", "family": fam, "variant": v})
        asset(f"bld_{fam}_ruin_{v}", "building", ["building", "ruin", fam], [{"seed": 0, "suffix": ""}],
              name=f"{fam} Ruine {v}")(_mr())
    def _mrp(fam=fam):
        return lambda rng: _piece(Wl.ruin_pillar(fam, 7), {"piece": "ruin_pillar", "family": fam})
    asset(f"bld_{fam}_ruin_pillar", "building", ["building", "ruin", "pillar", fam], [{"seed": 0, "suffix": ""}],
          name=f"{fam} Ruinenpfosten")(_mrp())

# --------------------------------------------------------------- floors ---
for _ground in (True, False):
    def _mf(ground=_ground):
        return lambda rng: _piece(B.floor_tile(ground), {"piece": "floor", "ground": ground})
    asset(f"bld_floor_{'ground' if _ground else 'upper'}", "building", ["building", "floor"],
          [{"seed": 0, "suffix": ""}], name=f"Boden {'EG' if _ground else 'OG'}")(_mf())
asset("bld_floor_ruin", "building", ["building", "floor", "ruin"], [{"seed": 0, "suffix": ""}], name="Boden Ruine")(
    lambda rng: _piece(B.floor_ruin(11), {"piece": "floor", "ruin": True}))
for _v in ("a", "b"):
    asset(f"roof_ruin_{_v}", "building", ["building", "roof", "ruin"], [{"seed": 0, "suffix": ""}], name=f"Dachreste {_v}")(
        (lambda v: lambda rng: _piece(B.roof_ruin(21 if v == "a" else 22), {"piece": "roof_ruin"}))(_v))
asset("dormer", "building", ["building", "roof", "window"], [{"seed": 0, "suffix": ""}], name="Gaube")(
    lambda rng: _piece(B.dormer(), {"piece": "dormer"}))

# ----------------------------------------------------------------- roofs ---
_roof_canon = sorted({T.canonical(m, T.rot8)[0] for m in range(256)})
for m in range(256):
    c, r = T.canonical(m, T.rot8)
    ROOF["table"][m] = [f"roof_{c:03d}", r]
for _mask in _roof_canon:
    def _mrf(mask=_mask):
        def fn(rng):
            res = B.roof_tile(mask)
            parts = [(res["top"] + res["rest"], "palette")]
            if len(res["detail"].f):
                parts.append((res["detail"], "detail"))
            return {"parts": parts, "collider": {"shape": "mesh"}, "extras": {"building": {"piece": "roof", "mask": mask}}}
        return fn
    asset(f"roof_{_mask:03d}", "building", ["building", "roof"], [{"seed": 0, "suffix": ""}],
          name=f"Dach {_mask:03d}")(_mrf())
    for _prof in ("curved", "thatch", "flat", "flatc"):
        def _mrp2(mask=_mask, prof=_prof):
            def fn(rng):
                res = B.roof_tile(mask, prof) if prof in B.PROFILES else B.flat_roof_tile(mask, prof == "flatc")
                parts = [(res["top"] + res["rest"], "palette")]
                if len(res["detail"].f):
                    parts.append((res["detail"], "detail"))
                return {"parts": parts, "collider": {"shape": "mesh"}, "extras": {"building": {"piece": "roof", "mask": mask, "profile": prof}}}
            return fn
        asset(f"roof_{_prof}_{_mask:03d}", "building", ["building", "roof", _prof], [{"seed": 0, "suffix": ""}],
              name=f"Dach {_prof} {_mask:03d}")(_mrp2())

# ----------------------------------------------------------------- forts ---
for ft in F.TYPES:
    FORT["tables"][ft] = {}
    for m in range(16):
        c, r = T.canonical(m, T.rot4)
        FORT["tables"][ft][m] = [f"fort_{ft}_{F.SHAPES[c]}", r]
    for mask, shape in F.SHAPES.items():
        def _mfo(ft=ft, mask=mask):
            return lambda rng: _piece(F.fort_piece(ft, mask, seed=sum(map(ord, ft)) * 17 + mask), {"piece": "fort", "type": ft, "mask": mask}, {"shape": "mesh"})
        asset(f"fort_{ft}_{shape}", "fort", ["fort", "wall", ft], [{"seed": 0, "suffix": ""}], name=f"Mauer {ft} {shape}")(_mfo())
    if ft != "castle_ruin":
        asset(f"fort_{ft}_gate", "fort", ["fort", "gate", ft], [{"seed": 0, "suffix": ""}], name=f"Tor {ft}")(
            (lambda ft: lambda rng: _piece(F.fort_gate(ft, 3), {"piece": "gate", "type": ft}, {"shape": "mesh"}))(ft))
FORT["tables"]["castle_tower"] = {}
for m in range(16):
    c, r = T.canonical(m, T.rot4)
    FORT["tables"]["castle_tower"][m] = [f"fort_castle_tower_{F.SHAPES[c]}", r]
for mask, shape in F.SHAPES.items():
    asset(f"fort_castle_tower_{shape}", "fort", ["fort", "tower", "castle"], [{"seed": 0, "suffix": ""}], name=f"Turm {shape}")(
        (lambda mask: lambda rng: _piece(F.castle_tower(mask, 5), {"piece": "tower", "mask": mask}, {"shape": "mesh"}))(mask))
