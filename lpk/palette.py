"""One shared 4x4 palette for the whole library. Colorways = other PNGs, same layout.

Each mesh face samples the center of one cell, so swapping the texture recolors
every asset in any engine without special code.
"""
import io
from PIL import Image

GRID = 4      # 4x4 cells
CELL = 16     # px per cell -> 64x64 texture

# index -> name (stable, never reorder: assets reference these numbers)
NAMES = ["bark", "wood_light", "wood", "leaf_dark", "leaf", "leaf_light", "stone", "stone_light",
         "stone_dark", "metal", "red", "cream", "fire", "fire_core", "grass", "snow"]
C = type("C", (), {n.upper(): i for i, n in enumerate(NAMES)})

EMISSIVE = {C.FIRE, C.FIRE_CORE}

COLORWAYS = {
    "summer": {
        "bark": "#5b3d2b", "wood_light": "#c79a63", "wood": "#9a6b3f", "leaf_dark": "#2f5d3a",
        "leaf": "#4f8a3c", "leaf_light": "#7fb24a", "stone": "#8a8f96", "stone_light": "#b4b8bd",
        "stone_dark": "#5e636b", "metal": "#3d4148", "red": "#c8423a", "cream": "#efe3c8",
        "fire": "#ff7a1a", "fire_core": "#ffd23f", "grass": "#6aa84f", "snow": "#f4f7fb",
    },
    "autumn": {
        "leaf_dark": "#2f5240", "leaf": "#d0702a", "leaf_light": "#e8b23a", "grass": "#9a9a4a",
    },
    "winter": {
        "leaf_dark": "#2c4a3e", "leaf": "#dfe8ef", "leaf_light": "#f4f7fb", "grass": "#c9d6cf",
        "stone_light": "#eef2f6",
    },
}


def colors(name):
    base = dict(COLORWAYS["summer"]); base.update(COLORWAYS[name]); return base


def png(name, emissive=False):
    cols = colors(name)
    img = Image.new("RGB", (GRID * CELL, GRID * CELL))
    for i, n in enumerate(NAMES):
        col = cols[n] if (not emissive or i in EMISSIVE) else "#000000"
        x, y = (i % GRID) * CELL, (i // GRID) * CELL
        img.paste(col, (x, y, x + CELL, y + CELL))
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()


def uv(idx):
    """Cell center; glTF UV origin is the top-left of the image."""
    return ((idx % GRID) + 0.5) / GRID, ((idx // GRID) + 0.5) / GRID
