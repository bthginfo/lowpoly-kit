"""Kit: building props (attach to walls and roofs)."""
import math
from lpk.geo import merge, box, cylinder, icosphere
from lpk.palette import C
from lpk.recipe import asset
from lpk.building import slab, WALL_T


@asset("chimney", "building", ["building", "roof", "chimney"], [{"seed": 900, "suffix": ""}], name="Schornstein")
def chimney(rng):
    """Base at y=0 reaches 2.2 m; place it on a roof (it sinks into the slope)."""
    parts = [slab(-0.28, 0.28, -0.6, 2.0, -0.28, 0.28, C.PLINTH), slab(-0.34, 0.34, 2.0, 2.18, -0.34, 0.34, C.STONE_DARK)]
    for k in range(5):
        y = -0.4 + k * 0.48
        parts.append(slab(-0.29, 0.29, y, y + 0.05, -0.29, 0.29, C.STONE))
    parts.append(slab(-0.2, 0.2, 2.0, 2.2, -0.2, 0.2, C.SOIL_DARK))
    return merge(*parts), "aabb"


@asset("wall_lantern", "building", ["building", "light", "lantern"], [{"seed": 901, "suffix": ""}], name="Wandlaterne")
def wall_lantern(rng):
    """Mount on a wall's outside face at y=2.2 m (origin = wall surface)."""
    out = -WALL_T / 2
    parts = [slab(-0.04, 0.04, 2.1, 2.5, out - 0.04, out, C.METAL),
             slab(-0.025, 0.025, 2.42, 2.47, out - 0.32, out - 0.04, C.METAL)]
    cx, cz = 0.0, out - 0.32
    parts += [slab(cx - 0.11, cx + 0.11, 2.1, 2.14, cz - 0.11, cz + 0.11, C.METAL),
              slab(cx - 0.08, cx + 0.08, 2.14, 2.36, cz - 0.08, cz + 0.08, C.LAMP),
              cylinder(0.15, 0.0, 0.14, 4, C.METAL, phase=math.pi / 4).move(cx, 2.36, cz),
              slab(-0.01, 0.01, 2.36, 2.43, cz - 0.01, cz + 0.01, C.METAL)]
    return merge(*parts), None


@asset("flower_box", "building", ["building", "flower", "window"], [{"seed": 902, "suffix": ""}], name="Blumenkasten")
def flower_box(rng):
    """Hangs under a window (origin = wall centre, y = 0 of the storey)."""
    out = -WALL_T / 2
    parts = [slab(-0.42, 0.42, 0.82, 0.98, out - 0.26, out - 0.06, C.TRIM_DARK)]
    for k in range(7):
        x = -0.36 + k * 0.12
        col = [C.FLOWER_YELLOW, C.RED, C.FLOWER_WHITE, C.FLOWER_PURPLE][k % 4]
        parts.append(icosphere(0.07, 1, C.LEAF).scale(1, 0.7, 1).move(x, 1.0, out - 0.16))
        parts.append(icosphere(0.04, 0, col).move(x + rng.uniform(-0.02, 0.02), 1.07, out - 0.18))
    return merge(*parts), None
