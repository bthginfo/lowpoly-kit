"""One shared 16x16 palette for the whole library.

Every face samples the center of one cell. Colorways (seasons) and biomes are just other
PNGs with the same layout, so recoloring is a texture swap in any engine.

    palette(colorway, biome)  =  summer base  <- colorway overrides  <- biome overrides

Biomes marked seasonal take the season into account (biome overrides per season);
the others look the same all year.
"""
import io
from PIL import Image

GRID = 16     # 16x16 cells (256 slots)
CELL = 4      # px per cell (sampled at cell centres, nearest filter) -> 64x64 texture

# index -> name (stable, never reorder: assets reference these numbers)
NAMES = ["bark", "wood_light", "wood", "leaf_dark", "leaf", "leaf_light", "stone", "stone_light",
         "stone_dark", "metal", "red", "cream", "fire", "fire_core", "grass", "snow",
         # 16+: terrain
         "ground", "ground_dark", "dirt", "dirt_dark", "sand", "sand_wet", "lakebed", "soil",
         "soil_dark", "water", "flower_yellow", "flower_white", "flower_purple", "reed", "cliff_moss",
         # 31+: biome props
         "cactus", "cactus_dark", "coral", "coral_light", "kelp", "lava", "ice", "ice_dark",
         # 39+: buildings
         "wall", "wall_dark", "trim", "trim_dark", "roof", "roof_dark", "glass", "door", "plinth", "lamp",
         # 49+: world building styles (tiles, lacquer, cloth, paper)
         "accent", "accent_dark", "cloth", "paper",
         # 53+: people
         "skin_light", "skin_mid", "skin_tan", "skin_dark", "hair_blond", "hair_brown", "hair_black", "hair_red", "hair_grey", "skin_green",
         # 63+: character accents
         "navy", "periwinkle", "turquoise", "gold", "gold_dark", "fur_mid", "fur_dark"]
C = type("C", (), {n.upper(): i for i, n in enumerate(NAMES)})

EMISSIVE = {C.FIRE, C.FIRE_CORE, C.LAVA, C.LAMP}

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
        "cactus": "#5f9a4a", "cactus_dark": "#4a7f3c", "coral": "#ff7f6b", "coral_light": "#ffb08f",
        "kelp": "#4f7a35", "lava": "#ff5a14", "ice": "#cfeaf5", "ice_dark": "#9fcde0",
        "wall": "#efe2c4", "wall_dark": "#dccca8", "trim": "#5e3f2b", "trim_dark": "#47301f",
        "roof": "#b5543a", "roof_dark": "#94412d", "glass": "#3f5f7a", "door": "#7a4f30",
        "plinth": "#8f8a80", "lamp": "#ffcf6a",
        "accent": "#3f8fa0", "accent_dark": "#2f6a7a", "cloth": "#b84a4a", "paper": "#f3ead6",
        "skin_light": "#f2cfb0", "skin_mid": "#d9a67c", "skin_tan": "#b07a52", "skin_dark": "#7a4f35",
        "hair_blond": "#e0c070", "hair_brown": "#6a4430", "hair_black": "#2a2422", "hair_red": "#b0502a", "hair_grey": "#b8b4ae", "skin_green": "#7f9a4a",
        "navy": "#2c3c84", "periwinkle": "#6d86cc", "turquoise": "#45c2d6", "gold": "#e8aa2c", "gold_dark": "#a86d1c", "fur_mid": "#dde4f1", "fur_dark": "#aebbd6",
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

# Building styles: palette sets for building pieces (same idea as biomes, own namespace).
STYLES = {
    # roof: hip (Walmdach), curved (geschwungen, Ostasien), flatc (Flachdach mit Zinnen),
    #       flat (Flachdach mit Attika), thatch (Strohdach, steil)
    "timber": {"letter": "t", "name": "Fachwerk", "family": "timber", "roof": "hip", "region": "Mitteleuropa",
               "epoch": "Mittelalter", "colors": {}},
    "stone": {"letter": "s", "name": "Stein", "family": "masonry", "roof": "hip", "region": "Mitteleuropa",
              "epoch": "Mittelalter", "colors": {
        "wall": "#a9a69e", "wall_dark": "#8f8c85", "trim": "#6f6c66", "trim_dark": "#55534e",
        "roof": "#5f6b78", "roof_dark": "#4d5763", "door": "#5a3e2a", "plinth": "#76736c"}},
    "adobe": {"letter": "a", "name": "Lehm", "family": "plaster", "roof": "hip", "region": "Südwesten",
              "epoch": "Mittelalter", "colors": {
        "wall": "#d9a66f", "wall_dark": "#c4915c", "trim": "#9a6b3f", "trim_dark": "#7f5632",
        "roof": "#c9774a", "roof_dark": "#a96039", "door": "#5f9aa8", "plinth": "#b3804f",
        "glass": "#2f4f5f"}},
    "white": {"letter": "w", "name": "Mediterran", "family": "plaster", "roof": "hip", "region": "Mittelmeer",
              "epoch": "Mittelalter", "colors": {
        "wall": "#f4f1ea", "wall_dark": "#e2ddd2", "trim": "#3f78b5", "trim_dark": "#2f5f94",
        "roof": "#c96a42", "roof_dark": "#a9553a", "door": "#3f78b5", "plinth": "#d9d3c6"}},
    "log": {"letter": "l", "name": "Holzhütte", "family": "log", "roof": "hip", "region": "Norden",
            "epoch": "Mittelalter", "colors": {
        "wall": "#9a6b3f", "wall_dark": "#7f5632", "trim": "#5b3d2b", "trim_dark": "#47301f",
        "roof": "#4f5f4a", "roof_dark": "#3f4d3b", "door": "#5b3d2b", "plinth": "#7a756c"}},
    # --- Orient
    "orient": {"letter": "o", "name": "Orient", "family": "oriental", "roof": "flatc", "region": "Orient",
               "epoch": "Mittelalter", "colors": {
        "wall": "#e6cf9f", "wall_dark": "#d2b886", "trim": "#7a5434", "trim_dark": "#5a3c24",
        "roof": "#d8bd8a", "roof_dark": "#c4a674", "door": "#3f6f8a", "plinth": "#c9ad7c",
        "accent": "#2f9aa8", "accent_dark": "#1f6f8f", "cloth": "#b8403a", "glass": "#2f4a5a"}},
    "kasbah": {"letter": "k", "name": "Kasbah", "family": "oriental", "roof": "flatc", "region": "Orient",
               "epoch": "Mittelalter", "colors": {
        "wall": "#c9764a", "wall_dark": "#b0623c", "trim": "#5a3a26", "trim_dark": "#42291a",
        "roof": "#bf6c42", "roof_dark": "#a85c37", "door": "#2f7a5a", "plinth": "#a8603a",
        "accent": "#2f8a5f", "accent_dark": "#1f6a48", "cloth": "#e0b040", "glass": "#2f4a4a"}},
    # --- Ostasien
    "japan": {"letter": "j", "name": "Japan", "family": "asian", "roof": "curved", "region": "Ostasien",
              "epoch": "Edo", "colors": {
        "wall": "#f1ece0", "wall_dark": "#ded6c4", "trim": "#4a342a", "trim_dark": "#33241d",
        "roof": "#5a626b", "roof_dark": "#454b53", "door": "#f3ead6", "plinth": "#9a968c",
        "accent": "#b8443a", "accent_dark": "#8f3029", "cloth": "#2f3f6a", "paper": "#f6efdc"}},
    "china": {"letter": "c", "name": "China", "family": "asian", "roof": "curved", "region": "Ostasien",
              "epoch": "Ming", "colors": {
        "wall": "#ead9bf", "wall_dark": "#d6c2a2", "trim": "#a8322d", "trim_dark": "#7f2420",
        "roof": "#3f7a5a", "roof_dark": "#2f5f45", "door": "#a8322d", "plinth": "#8f8a82",
        "accent": "#d9a53a", "accent_dark": "#b0802a", "cloth": "#c8302a", "paper": "#f2e2c0"}},
    # --- Antike
    "roman": {"letter": "r", "name": "Römisch", "family": "classical", "roof": "hip", "region": "Mittelmeer",
              "epoch": "Antike", "colors": {
        "wall": "#ece4d4", "wall_dark": "#d9cfbb", "trim": "#d2c6ae", "trim_dark": "#b3a68c",
        "roof": "#c4673f", "roof_dark": "#a4532f", "door": "#6f4a2a", "plinth": "#c2b8a4",
        "accent": "#a8322d", "accent_dark": "#7f2420", "cloth": "#a8322d"}},
    "greek": {"letter": "g", "name": "Griechisch", "family": "classical", "roof": "hip", "region": "Mittelmeer",
              "epoch": "Antike", "colors": {
        "wall": "#f5f2ea", "wall_dark": "#e4dfd2", "trim": "#e9e4d8", "trim_dark": "#c9c2b2",
        "roof": "#c97a4a", "roof_dark": "#a9603a", "door": "#3f5f8a", "plinth": "#d4cdbd",
        "accent": "#3f6fa8", "accent_dark": "#2f548a", "cloth": "#3f6fa8"}},
    # --- Industrialisierung
    "brick": {"letter": "b", "name": "Backstein", "family": "brick", "roof": "hip", "region": "Mitteleuropa",
              "epoch": "Gründerzeit", "colors": {
        "wall": "#a8513a", "wall_dark": "#c9bba6", "trim": "#dcd3c2", "trim_dark": "#b9ae9a",
        "roof": "#4f5560", "roof_dark": "#3f444d", "door": "#2f4a3a", "plinth": "#8a857c",
        "accent": "#2f4a3a", "accent_dark": "#223629", "cloth": "#2f4a3a", "paper": "#f2ead8"}},
    "clinker": {"letter": "y", "name": "Klinker gelb", "family": "brick", "roof": "hip", "region": "Mitteleuropa",
                "epoch": "Gründerzeit", "colors": {
        "wall": "#d6b46e", "wall_dark": "#efe4cc", "trim": "#8a3f2d", "trim_dark": "#6f3123",
        "roof": "#5a5f66", "roof_dark": "#474b52", "door": "#5a2f2a", "plinth": "#8a857c",
        "accent": "#5a2f2a", "accent_dark": "#401f1b", "cloth": "#3f5f8a"}},
    # --- Moderne
    "modern": {"letter": "n", "name": "Modern", "family": "modern", "roof": "flat", "region": "überall",
               "epoch": "Moderne", "colors": {
        "wall": "#f1f0ec", "wall_dark": "#d8d7d2", "trim": "#3b3f45", "trim_dark": "#2a2d31",
        "roof": "#a7a59e", "roof_dark": "#8f8d87", "door": "#3b3f45", "plinth": "#5a5d62",
        "glass": "#5a7c93", "accent": "#e08a3a", "accent_dark": "#b86a2a", "cloth": "#e08a3a"}},
    "concrete": {"letter": "u", "name": "Beton", "family": "modern", "roof": "flat", "region": "überall",
                 "epoch": "Moderne", "colors": {
        "wall": "#b7b5ae", "wall_dark": "#9e9c95", "trim": "#5b4a3a", "trim_dark": "#43362a",
        "roof": "#8f8d87", "roof_dark": "#7a7872", "door": "#7a5a3a", "plinth": "#6f6d68",
        "glass": "#4f6b7a", "accent": "#3f8f6a", "accent_dark": "#2f6f52", "cloth": "#3f8f6a"}},
    # --- Tropen
    "tropic": {"letter": "p", "name": "Tropen", "family": "bamboo", "roof": "thatch", "region": "Tropen",
               "epoch": "zeitlos", "colors": {
        "wall": "#c9ae68", "wall_dark": "#a88f50", "trim": "#7a5a32", "trim_dark": "#5a4024",
        "roof": "#b8964f", "roof_dark": "#987a3c", "door": "#a88f50", "plinth": "#7a6a52",
        "accent": "#c8502a", "accent_dark": "#a03f22", "cloth": "#2f8a8f", "paper": "#e6d6a8"}},
    # --- room themes (interiors and dungeons; kind "room", no roof). Floors use roof/roof_dark.
    "cozy": {"letter": "h", "name": "Stube", "family": "cozy", "roof": "none", "kind": "room", "region": "Mitteleuropa",
             "epoch": "Mittelalter", "colors": {
        "wall": "#efe2c4", "wall_dark": "#dccca8", "trim": "#6a4630", "trim_dark": "#4a301f", "roof": "#b07a48",
        "roof_dark": "#93633a", "door": "#7a4f30", "plinth": "#8f8a80", "accent": "#3f6f4a", "accent_dark": "#2f5338",
        "cloth": "#b84a4a", "paper": "#f3ead6"}},
    "hall": {"letter": "e", "name": "Burghalle", "family": "hall", "roof": "none", "kind": "room", "region": "Mitteleuropa",
             "epoch": "Mittelalter", "colors": {
        "wall": "#a09a90", "wall_dark": "#858077", "trim": "#76716a", "trim_dark": "#57534d", "roof": "#8d877d",
        "roof_dark": "#75706a", "door": "#5a3e2a", "plinth": "#6a665f", "accent": "#8a2f2a", "accent_dark": "#6a221e",
        "cloth": "#8a2f2a"}},
    "riad": {"letter": "i", "name": "Riad", "family": "riad", "roof": "none", "kind": "room", "region": "Orient",
             "epoch": "Mittelalter", "colors": {
        "wall": "#f0e4cc", "wall_dark": "#e0cfae", "trim": "#8a5a34", "trim_dark": "#6a4426", "roof": "#e9dcc0",
        "roof_dark": "#c9b48e", "door": "#3f6f8a", "plinth": "#c9ad7c", "accent": "#2f9aa8", "accent_dark": "#1f6f8f",
        "cloth": "#b8403a", "paper": "#f3ead6"}},
    "washitsu": {"letter": "q", "name": "Washitsu", "family": "washitsu", "roof": "none", "kind": "room", "region": "Ostasien",
                 "epoch": "Edo", "colors": {
        "wall": "#e9e0cc", "wall_dark": "#d6c9ae", "trim": "#5a4232", "trim_dark": "#3f2d22", "roof": "#bdb873",
        "roof_dark": "#a39e5c", "door": "#efe6d0", "plinth": "#8a8478", "accent": "#2f3f6a", "accent_dark": "#1f2a4a",
        "cloth": "#2f3f6a", "paper": "#f6efdc"}},
    "loft": {"letter": "m", "name": "Loft", "family": "loft", "roof": "none", "kind": "room", "region": "überall",
             "epoch": "Moderne", "colors": {
        "wall": "#eeece6", "wall_dark": "#d9d6ce", "trim": "#3b3f45", "trim_dark": "#2a2d31", "roof": "#c49a6a",
        "roof_dark": "#a87f52", "door": "#f5f3ee", "plinth": "#5a5d62", "glass": "#7fa3bb", "accent": "#e08a3a",
        "accent_dark": "#b86a2a", "cloth": "#3f6f8f"}},
    "crypt": {"letter": "d", "name": "Gruft", "family": "crypt", "roof": "none", "kind": "room", "region": "Dungeon",
              "epoch": "zeitlos", "colors": {
        "wall": "#6f6b66", "wall_dark": "#57534f", "trim": "#85807a", "trim_dark": "#3e3b37", "roof": "#5f5b56",
        "roof_dark": "#4a4743", "door": "#4a3424", "plinth": "#4f4b47", "accent": "#4f6f4a", "accent_dark": "#3a523a",
        "cloth": "#5a2a2a", "water": "#3f5a5f"}},
    "cave": {"letter": "v", "name": "Höhle", "family": "cave", "roof": "none", "kind": "room", "region": "Dungeon",
             "epoch": "zeitlos", "colors": {
        "wall": "#7a6a5a", "wall_dark": "#5f5244", "trim": "#8c7c6a", "trim_dark": "#4a3f34", "roof": "#6f6152",
        "roof_dark": "#574b3f", "door": "#6a4a2a", "plinth": "#5a4e42", "accent": "#4fb0c0", "accent_dark": "#2f7f90",
        "cloth": "#6a4a2a", "water": "#2f6f7f"}},
    "sewer": {"letter": "z", "name": "Kanalisation", "family": "sewer", "roof": "none", "kind": "room", "region": "Dungeon",
              "epoch": "Gründerzeit", "colors": {
        "wall": "#7f5e48", "wall_dark": "#5f463a", "trim": "#8f8a80", "trim_dark": "#4f4b45", "roof": "#6a5a4c",
        "roof_dark": "#4f4339", "door": "#4a4f4a", "plinth": "#5a564e", "accent": "#6f8a3a", "accent_dark": "#4f6a2a",
        "cloth": "#4a4f4a", "water": "#5f7a4a"}},
    "temple": {"letter": "f", "name": "Tempelgrab", "family": "temple", "roof": "none", "kind": "room", "region": "Dungeon",
               "epoch": "Antike", "colors": {
        "wall": "#c9a46a", "wall_dark": "#ad8a55", "trim": "#d9b87a", "trim_dark": "#7f6238", "roof": "#b89660",
        "roof_dark": "#9a7a4a", "door": "#8f7040", "plinth": "#a8884f", "accent": "#2f5f9a", "accent_dark": "#1f3f6a",
        "cloth": "#a8322d", "water": "#3f8a8f"}},
}

# Interior theme (room kit) used when a building of a family is entered.
INTERIOR_BY_FAMILY = {"timber": "cozy", "masonry": "hall", "log": "cozy", "plaster": "riad", "oriental": "riad",
                      "asian": "washitsu", "classical": "hall", "brick": "loft", "modern": "loft", "bamboo": "cozy"}

# Liquid material per biome (the "water" material of water tiles).
LIQUID_DEFAULT = {"alpha": 0.72, "roughness": 0.15, "emissive": 0.0}

BIOMES = {
    # letter: used in map text. priority: who grows into whom at flat borders (higher wins).
    "meadow": {"letter": "m", "name": "Wiese", "priority": 5, "seasonal": True, "colors": {}},
    "forest": {
        "letter": "f", "name": "Wald", "priority": 7, "seasonal": True,
        "colors": {
            "ground": "#5f8f45", "ground_dark": "#557f3e", "dirt": "#8f6c48", "dirt_dark": "#7a5b3c",
            "sand": "#b5a476", "sand_wet": "#8f8058", "lakebed": "#4f5a3a", "water": "#3f7f86",
            "cliff_moss": "#4f7f3a", "grass": "#4f8f3c", "leaf_dark": "#264f30", "leaf": "#3f7a35",
            "leaf_light": "#5f9a3f", "soil": "#5f4632",
        },
        "autumn": {"ground": "#8f8a48", "ground_dark": "#807a40", "leaf": "#c4602a", "leaf_light": "#d99a30",
                   "grass": "#8f8a40", "cliff_moss": "#7a6f3a"},
        "winter": {"ground": "#e6edf2", "ground_dark": "#d5e0e8", "dirt": "#b8b2a6", "leaf": "#d5e0e8",
                   "leaf_light": "#eef3f7", "grass": "#bfccc4", "cliff_moss": "#dfe8ee", "sand": "#dfe6ea",
                   "water": "#5f8fa6"},
    },
    "desert": {
        "letter": "d", "name": "Wüste", "priority": 3, "seasonal": False,
        "liquid": {"alpha": 0.75, "roughness": 0.12, "emissive": 0.0},
        "colors": {
            "ground": "#e8c88f", "ground_dark": "#ddbb80", "dirt": "#c9966a", "dirt_dark": "#b8865c",
            "sand": "#f1dcab", "sand_wet": "#cdb07a", "lakebed": "#8a8a5a", "water": "#35b5ae",
            "stone": "#cf9461", "stone_light": "#e3b07a", "stone_dark": "#a6704a", "cliff_moss": "#dcb47a",
            "soil": "#b37a4a", "soil_dark": "#8f5c36", "grass": "#b8b05a", "leaf": "#6f9a3f",
            "leaf_light": "#8fb04a", "leaf_dark": "#4f7a35",
        },
    },
    "savanna": {
        "letter": "a", "name": "Savanne", "priority": 4, "seasonal": False,
        "colors": {
            "ground": "#c8b56b", "ground_dark": "#bba75f", "dirt": "#b5804f", "dirt_dark": "#a37045",
            "sand": "#dcc38c", "sand_wet": "#b59f6a", "lakebed": "#7a6f4a", "water": "#5a9fae",
            "stone": "#a8907a", "stone_light": "#c4ad94", "stone_dark": "#7f6a58", "cliff_moss": "#a99a55",
            "soil": "#8f5f3a", "soil_dark": "#6f4a2c", "grass": "#c4ad5a", "reed": "#c4ad5a",
            "leaf": "#7f9a3f", "leaf_light": "#a3ae4f", "leaf_dark": "#566f33",
        },
    },
    "snow": {
        "letter": "s", "name": "Schnee", "priority": 8, "seasonal": False,
        "liquid": {"alpha": 0.93, "roughness": 0.06, "emissive": 0.0},
        "colors": {
            "ground": "#eef3f7", "ground_dark": "#dfe7ee", "dirt": "#c6c6c0", "dirt_dark": "#b0aea6",
            "sand": "#dde5ea", "sand_wet": "#a9b8c0", "lakebed": "#6f8a99", "water": "#c4e6f2",
            "stone": "#8a95a2", "stone_light": "#c6d0da", "stone_dark": "#5b6471", "cliff_moss": "#f4f7fb",
            "soil": "#6b5a4d", "soil_dark": "#4f4239", "grass": "#c9d6cf", "reed": "#b8ad86",
            "leaf": "#dfe8ef", "leaf_light": "#f4f7fb", "leaf_dark": "#2c4a3e",
            "flower_yellow": "#e9eef2", "flower_purple": "#e9eef2",
        },
    },
    "swamp": {
        "letter": "w", "name": "Sumpf", "priority": 6, "seasonal": False,
        "liquid": {"alpha": 0.9, "roughness": 0.35, "emissive": 0.0},
        "colors": {
            "ground": "#6f8045", "ground_dark": "#63733f", "dirt": "#6b5a3a", "dirt_dark": "#5a4b30",
            "sand": "#7f7550", "sand_wet": "#5f5a3c", "lakebed": "#3f4a2f", "water": "#5b6a3a",
            "stone": "#6f7368", "stone_light": "#8a8f80", "stone_dark": "#4a4e45", "cliff_moss": "#56713a",
            "soil": "#4f4230", "soil_dark": "#3a3024", "grass": "#6f8a45", "reed": "#8a8f4f",
            "leaf": "#5f7a3a", "leaf_light": "#7a8f45", "leaf_dark": "#3f5a33",
        },
    },
    "mountain": {
        "letter": "r", "name": "Gebirge", "priority": 2, "seasonal": False,
        "liquid": {"alpha": 0.78, "roughness": 0.1, "emissive": 0.0},
        "colors": {
            "ground": "#8e9487", "ground_dark": "#80867a", "dirt": "#a39a88", "dirt_dark": "#8f8775",
            "sand": "#b5b0a3", "sand_wet": "#8f8b80", "lakebed": "#5c6168", "water": "#5598b8",
            "stone": "#858c94", "stone_light": "#aab1b9", "stone_dark": "#5a6068", "cliff_moss": "#9aa38f",
            "soil": "#6a6560", "soil_dark": "#4f4b47", "grass": "#7f9a5f", "leaf_dark": "#2a4a36",
        },
    },
    "volcanic": {
        "letter": "v", "name": "Vulkan", "priority": 1, "seasonal": False,
        "liquid": {"alpha": 1.0, "roughness": 0.7, "emissive": 1.0},     # lava
        "emissive_slots": ["water", "sand_wet"],
        "colors": {
            "ground": "#3f3b3b", "ground_dark": "#332f30", "dirt": "#5a4a42", "dirt_dark": "#4a3c35",
            "sand": "#4b4442", "sand_wet": "#b8380e", "lakebed": "#2a2222", "water": "#ff6a1a",
            "stone": "#4a4646", "stone_light": "#6a6464", "stone_dark": "#2a2626", "cliff_moss": "#6b3a2a",
            "soil": "#3a2d28", "soil_dark": "#241b18", "grass": "#5a5a3a", "reed": "#4a4438",
            "leaf": "#4a3f35", "leaf_light": "#5c4f42", "leaf_dark": "#2f2a26", "bark": "#2a2220",
        },
    },
    "ocean": {
        "letter": "o", "name": "Meer & Strand", "priority": 0, "seasonal": False,
        "liquid": {"alpha": 0.86, "roughness": 0.1, "emissive": 0.0},
        "colors": {
            "ground": "#ead8a6", "ground_dark": "#e1cd98", "dirt": "#d4b47c", "dirt_dark": "#c4a46c",
            "sand": "#f2e4bb", "sand_wet": "#c9b98a", "lakebed": "#1d3a5c", "water": "#1d5f9e",
            "stone": "#9a978a", "stone_light": "#bdb9aa", "stone_dark": "#6f6c62", "cliff_moss": "#8fb070",
            "soil": "#c9a46b", "soil_dark": "#a8834f", "grass": "#8fb070", "reed": "#b5b070",
        },
    },
}
BIOME_BY_LETTER = {b["letter"]: k for k, b in BIOMES.items()}


def colors(colorway="summer", biome=None):
    base = dict(COLORWAYS["summer"])
    if biome in STYLES:
        base.update(COLORWAYS[colorway])
        base.update(STYLES[biome]["colors"])
        return base
    b = BIOMES.get(biome) if biome else None
    if b is None or b["seasonal"]:
        base.update(COLORWAYS[colorway])
    if b:
        base.update(b["colors"])
        if b["seasonal"] and colorway in b:
            base.update(b[colorway])
    return base


def emissive_slots(biome=None):
    slots = set(EMISSIVE)
    if biome in BIOMES:
        slots |= {NAMES.index(n) for n in BIOMES[biome].get("emissive_slots", [])}
    return slots


def png(colorway="summer", emissive=False, biome=None):
    cols = colors(colorway, biome)
    em = emissive_slots(biome)
    img = Image.new("RGB", (GRID * CELL, GRID * CELL))
    img.paste("#808080", (0, 0, GRID * CELL, GRID * CELL))   # unused slots
    for i, n in enumerate(NAMES):
        col = cols[n] if (not emissive or i in em) else "#000000"
        x, y = (i % GRID) * CELL, (i // GRID) * CELL
        img.paste(col, (x, y, x + CELL, y + CELL))
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()


# Per-slot surface: (roughness, metalness). Only these slots differ from the default (0.9, 0);
# a model that uses one of them gets a metallic-roughness texture of the same grid.
GLOSS = {"gold": (0.38, 0.5), "gold_dark": (0.5, 0.45), "navy": (0.45, 0.0), "periwinkle": (0.55, 0.0), "turquoise": (0.4, 0.0)}
GLOSS_SLOTS = {NAMES.index(n) for n in GLOSS}


def mr_png():
    """glTF metallicRoughness texture on the palette grid: G = roughness, B = metalness."""
    img = Image.new("RGB", (GRID * CELL, GRID * CELL), (255, round(0.9 * 255), 0))
    for n, (r, m) in GLOSS.items():
        i = NAMES.index(n)
        x, y = (i % GRID) * CELL, (i // GRID) * CELL
        img.paste((255, round(r * 255), round(m * 255)), (x, y, x + CELL, y + CELL))
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()


def uv(idx):
    """Cell center; glTF UV origin is the top-left of the image."""
    return ((idx % GRID) + 0.5) / GRID, ((idx // GRID) + 0.5) / GRID
