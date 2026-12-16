"""Kit: rooms (interiors and dungeons). Rules: lpk/rooms.py. Resolver: tools/terrain_map.py resolve_rooms."""
from lpk import rooms as R
from lpk.recipe import asset

ROOMS = {
    "themes": list(R.THEMES), "storey_height": R.H, "wall_thickness": 2 * R.T, "pillar": R.PL,
    "wall_rotation": {"N": 0, "W": 1, "S": 2, "E": 3},
    "wall_inside": "+Z (the decorated face looks into the cell the wall belongs to)",
    "wall_kinds": ["plain", "deco1", "deco2", "door"],
    "floor_variants": ["a", "b", "c"],
    "features": {">": "stairs_down", "<": "stairs_up", "~": "floor_water", "!": "floor_trap"},
    "stairs": "stairs_up rises 3 m from +Z to -Z; stairs_down sinks 3 m from +Z to -Z",
    "map": "header lines 'theme <name>' and 'room <letter> <theme>', then one grid per level (3 m apart, bottom "
           "up), each after a '---' line. Cells: '#' solid, or a room letter (upper case = doors to neighbouring "
           "rooms, else an exit) plus optional feature char and door sides N E S W",
    "levels": "stairs_up ('<') leads to the level above, which gets floor_hole in that cell; ceilings only where no room is above",
}


def _p(mesh, extras, collider="aabb"):
    return {"parts": [(mesh, "palette")], "collider": collider, "extras": {"room": extras}}


_seed = [3000]
for th in R.THEMES:
    for kind in ("plain", "deco1", "deco2", "door"):
        _seed[0] += 1
        asset(f"room_{th}_wall_{kind}", "room", ["room", "wall", th, kind], [{"seed": 0, "suffix": ""}], name=f"{th} Wand {kind}")(
            (lambda th, kind, sd: lambda rng: _p(R.room_wall(th, kind, sd), {"piece": "wall", "theme": th, "kind": kind}))(th, kind, _seed[0]))
    asset(f"room_{th}_pillar", "room", ["room", "pillar", th], [{"seed": 0, "suffix": ""}], name=f"{th} Pfeiler")(
        (lambda th: lambda rng: _p(R.room_pillar(th, 5), {"piece": "pillar", "theme": th}))(th))
    for v in "abc":
        _seed[0] += 1
        asset(f"room_{th}_floor_{v}", "room", ["room", "floor", th], [{"seed": 0, "suffix": ""}], name=f"{th} Boden {v}")(
            (lambda th, v, sd: lambda rng: _p(R.room_floor(th, v, sd), {"piece": "floor", "theme": th}))(th, v, _seed[0]))

    def _water(th=th):
        def fn(rng):
            m, w = R.room_floor_water(th, 7)
            return {"parts": [(m, "palette"), (w, "water")], "collider": "aabb", "extras": {"room": {"piece": "floor", "theme": th, "feature": "water"}}}
        return fn
    asset(f"room_{th}_floor_water", "room", ["room", "floor", "water", th], [{"seed": 0, "suffix": ""}], name=f"{th} Wasserrinne")(_water())
    asset(f"room_{th}_floor_hole", "room", ["room", "floor", "stairwell", th], [{"seed": 0, "suffix": ""}], name=f"{th} Treppenloch")(
        (lambda th: lambda rng: _p(R.room_floor_hole(th, 8), {"piece": "floor", "theme": th, "feature": "stairwell"}, {"shape": "mesh"}))(th))
    asset(f"room_{th}_floor_trap", "room", ["room", "floor", "trap", th], [{"seed": 0, "suffix": ""}], name=f"{th} Fallgrube")(
        (lambda th: lambda rng: _p(R.room_floor_trap(th, 9), {"piece": "floor", "theme": th, "feature": "trap"}, {"shape": "mesh"}))(th))
    for up in (True, False):
        asset(f"room_{th}_stairs_{'up' if up else 'down'}", "room", ["room", "stairs", th], [{"seed": 0, "suffix": ""}],
              name=f"{th} Treppe {'hoch' if up else 'runter'}")(
            (lambda th, up: lambda rng: _p(R.room_stairs(th, up, 4), {"piece": "stairs", "theme": th, "up": up}, {"shape": "mesh"}))(th, up))
    asset(f"room_{th}_ceiling", "room", ["room", "ceiling", th], [{"seed": 0, "suffix": ""}], name=f"{th} Decke")(
        (lambda th: lambda rng: _p(R.room_ceiling(th, 3), {"piece": "ceiling", "theme": th}))(th))
