"""One shared 4x4 palette for the whole library. Colorways = other PNGs, same layout.

Each mesh face samples the center of one cell, so swapping the texture recolors
every asset in any engine without special code.
"""
import io
from PIL import Image

GRID = 8      # 8x8 cells (64 slots)
CELL = 16     # px per cell -> 128x128 texture

# index -> name (stable, never reorder: assets reference these numbers)
NAMES = ["bark", "wood_light", "wood", "leaf_dark", "leaf", "leaf_light", "stone", "stone_light",
         "stone_dark", "metal", "red", "cream", "fire", "fire_core", "grass", "snow",
         # 16+: terrain
         "ground", "ground_dark", "dirt", "dirt_dark", "sand", "sand_wet", "lakebed", "soil",
         "soil_dark", "water", "flower_yellow", "flower_white", "flower_purple", "reed", "cliff_moss"]
C = type("C", (), {n.upper(): i for i, n in enumerate(NAMES)})

EMISSIVE = {C.FIRE, C.FIRE_CORE}

COLORWAYS = {
    "summer": {
        "bark": "#5b3d2b", "wood_light": "#c79a63", "wood": "#9a6b3f", "leaf_dark": "#2f5d3a",
        "leaf": "#4f8a3c", "leaf_light": "#7fb24a", "stone": "#8a8f96", "stone_light": "#b4b8bd",
        "stone_dark": "#5e636b", "metal": "#3d4148", "red": "#c8423a", "cream": "#efe3c8",
        "fire": "#ff7a1a", "fire_core": "#ffd23f", "grass": "#6aa84f", "snow": "#f4f7fb",
        "ground": "#8bb661", "ground_dark": "#7fac58", "dirt": "#c8a571", "dirt_dark": "#b38f5c",
        "sand": "#e6d4a0", "sand_wet": "#c4ad7c", "lakebed": "#8c8a66", "soil": "#7b5a3d",
        "soil_dark": "#5f4530", "water": "#4aa3c9", "flower_yellow": "#f2c53d",
        "flower_white": "#f5f1e6", "flower_purple": "#9b6fc6", "reed": "#9aa857", "cliff_moss": "#6f8f4e",
    },
    "autumn": {
        "leaf_dark": "#2f5240", "leaf": "#d0702a", "leaf_light": "#e8b23a", "grass": "#9a9a4a",
        "ground": "#a8a85c", "ground_dark": "#979650", "reed": "#b59a4f", "cliff_moss": "#8a7f45",
        "flower_purple": "#b8573c",
    },
    "winter": {
        "leaf_dark": "#2c4a3e", "leaf": "#dfe8ef", "leaf_light": "#f4f7fb", "grass": "#c9d6cf",
        "stone_light": "#eef2f6",
        "ground": "#eef3f7", "ground_dark": "#dde6ee", "dirt": "#c9c3b8", "dirt_dark": "#b3aa9c",
        "sand": "#e9eef2", "sand_wet": "#b9b6a6", "water": "#5f95b0", "reed": "#b8ad86",
        "cliff_moss": "#dfe8ee", "flower_yellow": "#e9eef2", "flower_white": "#f4f7fb",
        "flower_purple": "#e9eef2",
    },
}


def colors(name):
    base = dict(COLORWAYS["summer"]); base.update(COLORWAYS[name]); return base


def png(name, emissive=False):
    cols = colors(name)
    img = Image.new("RGB", (GRID * CELL, GRID * CELL))
    img.paste("#808080", (0, 0, GRID * CELL, GRID * CELL))   # unused slots
    for i, n in enumerate(NAMES):
        col = cols[n] if (not emissive or i in EMISSIVE) else "#000000"
        x, y = (i % GRID) * CELL, (i // GRID) * CELL
        img.paste(col, (x, y, x + CELL, y + CELL))
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()


def uv(idx):
    """Cell center; glTF UV origin is the top-left of the image."""
    return ((idx % GRID) + 0.5) / GRID, ((idx // GRID) + 0.5) / GRID
