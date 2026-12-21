"""Kits: character (people of every region and epoch), enemy (dungeon creatures), animal.

Every figure is rigged (rigid skinning) and animated. Origin = between the feet on the ground,
facing +Z. extras.character: {"rig": "human" | "quadruped" | "bird" | ..., "role", "region",
"height"}. Clips: see catalog item rig.clips (idle, walk, run, work, wave, attack, sit, die for
humans; idle, walk, run, eat for quadrupeds; idle, walk, peck, fly for birds).
"""
import numpy as np

from lpk.palette import C
from lpk.recipe import asset
from lpk import characters as K
from lpk import figure as FG
from lpk import creature as CR
from lpk import beasts as BS
from lpk import people as PP


CHARACTERS = {
    "conventions": {"origin": "between the feet on the ground", "forward": "+Z", "skinning": "rigid (one joint per face)",
                    "clips_in_place": True, "loop": "clips listed in rig.once play once and hold the last pose; all others loop"},
    "rigs": {
        "human": {"clips": list(K.human_clips()), "walk_speed": 1.3, "run_speed": 3.6, "sneak_speed": 0.7},
        "quadruped": {"clips": list(K.quad_clips({"leg": 0.4, "bh": 0.3})), "walk_speed": 1.2, "run_speed": 4.0},
        "bird": {"clips": list(K.bird_clips({})), "walk_speed": 0.5},
        "bat": {"clips": list(K.bat_clips({}))}, "spider": {"clips": list(K.spider_clips({})), "walk_speed": 1.0},
        "blob": {"clips": list(K.slime_clips({})), "walk_speed": 0.8}, "fish": {"clips": ["idle", "walk"], "walk_speed": 0.6},
    },
    "once": K.ONCE,
    "roles": ["resident", "worker", "trader", "guard", "noble", "priest", "child", "hero", "enemy", "animal"],
}


def _scale_tr(clips, s):
    if s == 1:
        return clips
    for c in clips.values():
        for tr in c["tracks"].values():
            if "translation" in tr:
                tr["translation"] = [(t, tuple(np.array(v) * s)) for t, v in tr["translation"]]
    return clips


def _figure(res, clips, info, collider="aabb"):
    rig = dict(res["rig"], clips=clips)
    return {"parts": res["parts"], "rig": rig, "collider": collider, "extras": {"character": info}}


def _pack(b, clips, info, collider="aabb"):
    mesh, fj = b.build()
    rig = {"joints": b.joints, "face_joint": fj, "clips": clips}
    return {"parts": [(mesh, "palette")], "rig": rig, "collider": collider, "extras": {"character": info}}


SKINS = [C.SKIN_LIGHT, C.SKIN_MID, C.SKIN_TAN, C.SKIN_DARK]
HAIRS = [C.HAIR_BLOND, C.HAIR_BROWN, C.HAIR_BLACK, C.HAIR_RED, C.HAIR_GREY]


def _vars(seed, looks):
    """looks: list of (suffix, skin, hair)."""
    return [{"seed": seed + k, "suffix": s, "skin": sk, "hair": h} for k, (s, sk, h) in enumerate(looks)]


EU = [("a", C.SKIN_LIGHT, C.HAIR_BROWN), ("b", C.SKIN_MID, C.HAIR_BLOND), ("c", C.SKIN_LIGHT, C.HAIR_RED)]
EU2 = [("a", C.SKIN_LIGHT, C.HAIR_BROWN), ("b", C.SKIN_MID, C.HAIR_BLACK)]
OR = [("a", C.SKIN_TAN, C.HAIR_BLACK), ("b", C.SKIN_MID, C.HAIR_BROWN)]
AS = [("a", C.SKIN_LIGHT, C.HAIR_BLACK), ("b", C.SKIN_MID, C.HAIR_BLACK)]
MED = [("a", C.SKIN_MID, C.HAIR_BLACK), ("b", C.SKIN_TAN, C.HAIR_BROWN)]
WORLD = [("a", C.SKIN_LIGHT, C.HAIR_BLOND), ("b", C.SKIN_DARK, C.HAIR_BLACK), ("c", C.SKIN_TAN, C.HAIR_BROWN), ("d", C.SKIN_MID, C.HAIR_RED)]
TROP = [("a", C.SKIN_DARK, C.HAIR_BLACK), ("b", C.SKIN_TAN, C.HAIR_BLACK)]
OLD = [("a", C.SKIN_LIGHT, C.HAIR_GREY), ("b", C.SKIN_TAN, C.HAIR_GREY)]

PEOPLE = {
    # id: (name, region, role, looks, outfit, clip-style)
    # ---- Mittelalter / Europa
    "villager_m": ("Dorfbewohner", "europe", "resident", EU, dict(shirt=C.CLOTH, pants=C.TRIM, wear=[("vest", C.TRIM_DARK)]), None),
    "villager_f": ("Dorfbewohnerin", "europe", "resident", EU, dict(female=True, hair_style="bun", shirt=C.CREAM, sleeve=C.CREAM,
                   wear=[("skirt", C.ACCENT_DARK, 0.75), ("apron", C.FLOWER_WHITE), ("basket",)]), None),
    "farmer": ("Bauer", "europe", "worker", EU, dict(shirt=C.CREAM, pants=C.SOIL, boots=C.TRIM_DARK, wear=[("straw_hat", C.RED), ("pitchfork",)]), None),
    "farmer_f": ("Bäuerin", "europe", "worker", EU2, dict(female=True, hair_style="long", shirt=C.FLOWER_WHITE,
                 wear=[("skirt", C.SOIL, 0.75), ("apron", C.CREAM), ("headscarf", C.RED), ("broom",)]), None),
    "blacksmith": ("Schmied", "europe", "worker", EU2, dict(bulk=1.35, shirt=C.CREAM, pants=C.TRIM_DARK, long_sleeve=False, beard=True, belly=True,
                   gloves=C.TRIM_DARK, wear=[("apron", C.TRIM), ("hammer",)], hair_style="bald"), "heavy"),
    "merchant": ("Händler", "europe", "trader", EU, dict(shirt=C.ACCENT, pants=C.TRIM_DARK, belly=True, beard=True,
                 wear=[("cap", C.ACCENT_DARK), ("coin_purse",), ("book", C.RED)]), None),
    "baker": ("Bäckerin", "europe", "trader", EU2, dict(female=True, hair_style="pony", shirt=C.FLOWER_WHITE, sleeve=C.FLOWER_WHITE,
               wear=[("skirt", C.ACCENT, 0.7), ("apron", C.CREAM), ("headband", C.FLOWER_WHITE), ("basket",)]), None),
    "guard": ("Wache", "europe", "guard", EU, dict(shirt=C.ACCENT_DARK, pants=C.TRIM_DARK, boots=C.TRIM_DARK, wear=[("mail",), ("tabard", C.RED), ("helmet",), ("spear",), ("shield", C.RED)]), "heavy"),
    "knight": ("Ritter", "europe", "guard", EU2, dict(bulk=1.15, shirt=C.METAL, sleeve=C.METAL, pants=C.METAL, boots=C.STONE_LIGHT, gloves=C.METAL, wear=[("mail",), ("tabard", C.ACCENT), ("cape", C.RED), ("helmet",), ("sword",), ("shield", C.ACCENT)]), "heavy"),
    "noble": ("Adlige", "europe", "noble", EU, dict(female=True, hair_style="long", shirt=C.ACCENT, sleeve=C.ACCENT, wear=[("skirt", C.ACCENT, 0.92), ("cape", C.ACCENT_DARK), ("headband", C.FLOWER_YELLOW), ("fan", C.PAPER)]), None),
    "king": ("König", "europe", "noble", OLD, dict(shirt=C.RED, sleeve=C.RED, pants=C.TRIM_DARK, beard=True, belly=True, wear=[("skirt", C.RED, 0.6), ("cape", C.ACCENT_DARK), ("crown",), ("staff", C.FLOWER_YELLOW)]), "heavy"),
    "monk": ("Mönch", "europe", "priest", OLD, dict(shirt=C.SOIL, sleeve=C.SOIL, hair_style="bald", wear=[("skirt", C.SOIL, 0.88), ("hood", C.SOIL), ("sash", C.CREAM), ("book", C.TRIM_DARK)]), None),
    "bard": ("Barde", "europe", "resident", EU, dict(shirt=C.FLOWER_YELLOW, sleeve=C.RED, pants=C.ACCENT, wear=[("cap", C.RED), ("cape", C.ACCENT_DARK), ("lantern",)]), None),
    "child": ("Kind", "europe", "child", EU, dict(scale=0.62, shirt=C.ACCENT, pants=C.SOIL, hair_style="short"), None),
    "child_f": ("Mädchen", "europe", "child", WORLD[:2], dict(scale=0.6, female=False, shirt=C.FLOWER_WHITE, hair_style="pony", wear=[("skirt", C.RED, 0.55)]), None),
    "elder": ("Alter Mann", "europe", "resident", OLD, dict(shirt=C.CREAM, pants=C.SOIL, beard=True, wear=[("vest", C.SOIL), ("staff", C.WOOD)], hair_style="bald"), "creep"),
    "viking": ("Wikinger", "north", "guard", EU, dict(bulk=1.3, beard="long", shirt=C.SOIL, pants=C.TRIM, boots=C.TRIM_DARK, hair_style="long", wear=[("vest", C.HAIR_GREY), ("helmet",), ("club",), ("shield", C.WOOD)]), "heavy"),
    "hunter": ("Jägerin", "north", "worker", EU, dict(female=True, hair_style="pony", shirt=C.LEAF_DARK, pants=C.SOIL, boots=C.TRIM_DARK, wear=[("hood", C.LEAF_DARK), ("backpack", C.SOIL), ("dagger",)]), None),
    # ---- Orient
    "orient_merchant": ("Basarhändler", "orient", "trader", OR, dict(shirt=C.CREAM, sleeve=C.CREAM, beard=True, belly=True, wear=[("skirt", C.ACCENT, 0.85), ("vest", C.ACCENT_DARK), ("sash", C.RED), ("turban", C.FLOWER_WHITE), ("coin_purse",)]), None),
    "nomad": ("Nomade", "orient", "resident", OR, dict(shoe_kind="sandal", shoes=C.SOIL, shirt=C.SAND, sleeve=C.SAND, wear=[("skirt", C.SAND, 0.88), ("headscarf", C.DIRT), ("veil", C.DIRT), ("staff", C.WOOD)]), None),
    "orient_woman": ("Dame im Schleier", "orient", "resident", OR, dict(female=True, shirt=C.ACCENT_DARK, sleeve=C.ACCENT_DARK, wear=[("skirt", C.ACCENT_DARK, 0.92), ("headscarf", C.ACCENT), ("veil", C.ACCENT), ("basket",)]), None),
    "orient_guard": ("Palastwache", "orient", "guard", OR, dict(shirt=C.RED, sleeve=C.RED, pants=C.FLOWER_WHITE, beard=True, wear=[("vest", C.FLOWER_YELLOW), ("sash", C.FLOWER_YELLOW), ("turban", C.RED), ("sword",), ("shield", C.FLOWER_YELLOW)]), "heavy"),
    "genie_lamp_seller": ("Laternenverkäufer", "orient", "trader", OLD, dict(shirt=C.FLOWER_WHITE, sleeve=C.FLOWER_WHITE, beard=True, wear=[("skirt", C.SOIL, 0.88), ("turban", C.ACCENT), ("lantern",)]), "creep"),
    # ---- Japan / China
    "samurai": ("Samurai", "asia", "guard", AS, dict(shirt=C.RED, sleeve=C.TRIM_DARK, pants=C.TRIM_DARK, hair_style="topknot", wear=[("segmented",), ("obi", C.TRIM_DARK), ("katana",)]), "heavy"),
    "kimono_woman": ("Frau im Kimono", "asia", "resident", AS, dict(female=True, hair_style="bun", shirt=C.ACCENT, sleeve=C.ACCENT, wear=[("skirt", C.ACCENT, 0.95), ("obi", C.FLOWER_YELLOW), ("fan", C.RED)]), None),
    "rice_farmer": ("Reisbauer", "asia", "worker", AS, dict(shirt=C.CREAM, pants=C.CREAM, long_sleeve=False, trousers="knee", shoe_kind="sandal", shoes=C.WOOD_LIGHT, wear=[("kasa",), ("sash", C.ACCENT_DARK), ("basket",)]), None),
    "asia_monk": ("Wandermönch", "asia", "priest", AS, dict(shoe_kind="sandal", shoes=C.WOOD, shirt=C.FIRE, sleeve=C.FIRE, hair_style="bald", wear=[("skirt", C.FIRE, 0.9), ("sash", C.RED), ("staff", C.WOOD)]), None),
    "scholar": ("Gelehrter", "asia", "noble", AS, dict(shirt=C.ACCENT_DARK, sleeve=C.ACCENT_DARK, beard=True, wear=[("skirt", C.ACCENT_DARK, 0.92), ("sash", C.FLOWER_YELLOW), ("scholar_hat",), ("scroll",)]), None),
    "ninja": ("Ninja", "asia", "enemy", AS[:1], dict(shirt=C.TRIM_DARK, sleeve=C.TRIM_DARK, pants=C.TRIM_DARK, gloves=C.TRIM_DARK, wear=[("hood", C.TRIM_DARK), ("veil", C.TRIM_DARK), ("katana",)]), None),
    # ---- Antike
    "legionary": ("Legionär", "classical", "guard", MED, dict(bulk=1.15, shirt=C.RED, trousers="shorts", pants=C.RED, long_sleeve=False, shoe_kind="sandal", shoes=C.SOIL, wear=[("segmented",), ("skirt", C.RED, 0.35), ("crest_helmet", C.RED), ("gladius",), ("scutum", C.RED)]), "heavy"),
    "greek_citizen": ("Bürger in Toga", "classical", "resident", MED, dict(shirt=C.FLOWER_WHITE, long_sleeve=False, beard=True, shoe_kind="sandal", shoes=C.SOIL, wear=[("skirt", C.FLOWER_WHITE, 0.85), ("sash", C.ACCENT), ("scroll",)]), None),
    "greek_woman": ("Bürgerin", "classical", "resident", MED, dict(female=True, hair_style="bun", shirt=C.CREAM, long_sleeve=False, shoe_kind="sandal", shoes=C.SOIL, wear=[("skirt", C.CREAM, 0.95), ("sash", C.ACCENT), ("headband", C.FLOWER_YELLOW)]), None),
    # ---- Moderne
    "citizen": ("Passant", "modern", "resident", WORLD, dict(shirt=C.ACCENT, pants=C.TRIM, shoes=C.FLOWER_WHITE, wear=[("jacket", C.TRIM_DARK), ("phone",)]), None),
    "citizen_f": ("Passantin", "modern", "resident", WORLD, dict(female=True, hair_style="long", shirt=C.RED, pants=C.ACCENT_DARK, shoes=C.TRIM_DARK, wear=[("backpack", C.FLOWER_YELLOW)]), None),
    "worker": ("Bauarbeiter", "modern", "worker", WORLD, dict(bulk=1.15, shirt=C.CLOTH, pants=C.ACCENT_DARK, boots=C.SOIL, gloves=C.SOIL, wear=[("hivis",), ("helmet_work",), ("hammer",)]), None),
    "police": ("Polizistin", "modern", "guard", WORLD, dict(female=True, hair_style="pony", shirt=C.ACCENT_DARK, pants=C.TRIM_DARK, shoes=C.TRIM_DARK, wear=[("cap", C.TRIM_DARK), ("vest", C.TRIM_DARK)]), None),
    # ---- Tropen
    "fisher": ("Fischer", "tropical", "worker", TROP, dict(shirt=C.FLOWER_WHITE, pants=C.ACCENT, long_sleeve=False, shoe_kind="sandal", shoes=C.WOOD, trousers="knee", wear=[("straw_hat", C.ACCENT), ("fishing_rod",)]), None),
    "islander": ("Inselbewohnerin", "tropical", "resident", TROP, dict(female=True, hair_style="long", shirt=C.RED, long_sleeve=False, shoe_kind="bare", wear=[("skirt", C.REED, 0.6), ("headband", C.FLOWER_YELLOW), ("basket",)]), None),
    # ---- Fantasy
    "adventurer": ("Abenteurerin", "fantasy", "hero", WORLD, dict(female=True, hair_style="pony", shirt=C.LEAF, pants=C.SOIL, boots=C.TRIM, wear=[("vest", C.SOIL), ("backpack", C.SOIL), ("sword",), ("torch",)][::2] + [("cape", C.LEAF_DARK)]), None),
    "wizard": ("Zauberer", "fantasy", "hero", OLD, dict(shirt=C.ACCENT_DARK, sleeve=C.ACCENT_DARK, beard="long", beard_color=C.HAIR_GREY, wear=[("skirt", C.ACCENT_DARK, 0.95), ("wizard_hat", C.ACCENT_DARK), ("sash", C.FLOWER_YELLOW), ("staff", C.LAMP)]), "creep"),
    "explorer": ("Entdecker", "fantasy", "hero", WORLD[:2], dict(shirt=C.SAND, pants=C.SOIL, boots=C.TRIM_DARK, wear=[("vest", C.SOIL), ("cap", C.DIRT), ("backpack", C.LEAF_DARK), ("torch",)]), None),
}


def _person_recipe(pid, name, region, role, looks, outfit, cstyle):
    @asset(f"chr_{pid}", "character", ["character", region, role],
           [{"seed": 4000 + k * 7 + sum(map(ord, pid)), "suffix": s, "skin": sk, "hair": h} for k, (s, sk, h) in enumerate(looks)], name=name)
    def fn(rng, skin, hair):
        o = dict(outfit, skin=skin, hair=hair)
        sc = o.get("scale", 1.0)
        return _figure(PP.human(o, rng), _scale_tr(K.human_clips(cstyle), sc * PP.CLIP_SCALE),
                       {"rig": "human", "role": role, "region": region, "height": round(1.66 * sc, 2)})
    return fn


for _pid, _spec in PEOPLE.items():
    _person_recipe(_pid, *_spec)


# ======================================================================== enemies
@asset("enemy_skeleton", "enemy", ["enemy", "dungeon", "undead"], [{"seed": 5001, "suffix": "warrior", "kind": "warrior"},
       {"seed": 5002, "suffix": "archer", "kind": "rogue"}, {"seed": 5003, "suffix": "king", "kind": "king"}], name="Skelett")
def enemy_skeleton(rng, kind):
    wear = {"warrior": [("sword",), ("shield", C.WOOD), ("helmet",)], "rogue": [("dagger",), ("hood", C.SOIL_DARK)],
            "king": [("crown",), ("cape", C.ACCENT_DARK), ("staff", C.LAVA)]}[kind]
    return _figure(PP.skeleton({"wear": wear}, rng), _scale_tr(K.human_clips("creep"), PP.CLIP_SCALE), {"rig": "human", "role": "enemy", "region": "dungeon", "height": 1.65})


ORC = dict(skin=C.SKIN_GREEN, hair=C.HAIR_BLACK, beard=False, belly=True, bulk=1.35, tusks=True, jaw=1.5, nose=1.3, ears="pointy")
MONSTERS = {
    "goblin": ("Goblin", dict(scale=0.7, ears="pointy", nose=1.7, jaw=1.2, bulk=0.85, skin=C.SKIN_GREEN, hair=C.HAIR_BLACK, hair_style="bald", no_brows=True, shirt=C.SOIL, pants=C.SOIL_DARK, long_sleeve=False,
               wear=[("sash", C.RED), ("dagger",), ("glow_eyes",)]), "creep"),
    "goblin_shaman": ("Goblin-Schamane", dict(scale=0.72, ears="pointy", nose=1.8, skin=C.SKIN_GREEN, hair=C.HAIR_GREY, hair_style="long", shirt=C.ACCENT_DARK, sleeve=C.ACCENT_DARK,
                      wear=[("skirt", C.ACCENT_DARK, 0.7), ("hood", C.SOIL), ("staff", C.LAVA), ("glow_eyes",)]), "creep"),
    "orc": ("Ork", dict(scale=1.15, **ORC, shirt=C.TRIM, pants=C.TRIM_DARK, long_sleeve=False, hair_style="topknot", boots=C.TRIM_DARK,
            wear=[("mail",), ("sash", C.RED), ("club",), ("glow_eyes",)]), "heavy"),
    "cultist": ("Kultist", dict(skin=C.SKIN_LIGHT, hair=C.HAIR_BLACK, shirt=C.RED, sleeve=C.RED, gloves=C.TRIM_DARK,
                wear=[("skirt", C.RED, 0.95), ("hood", C.TRIM_DARK), ("sash", C.TRIM_DARK), ("glow_eyes",), ("dagger",)]), "creep"),
    "mummy": ("Mumie", dict(bandage=True, no_brows=True, skin=C.CREAM, hair=C.CREAM, hair_style="bald", shirt=C.CREAM, sleeve=C.CREAM, pants=C.CREAM, shoes=C.CREAM, belt=C.DIRT,
              eyes=False, wear=[("headband", C.SAND), ("sash", C.SAND), ("glow_eyes",)]), "creep"),
    "zombie": ("Zombie", dict(skin=C.SKIN_GREEN, hair=C.HAIR_BROWN, hair_style="short", shirt=C.STONE_DARK, pants=C.ACCENT_DARK, long_sleeve=False, eyes=False,
               wear=[("vest", C.SOIL_DARK), ("glow_eyes",)]), "creep"),
    "dark_knight": ("Schwarzer Ritter", dict(scale=1.1, bulk=1.3, skin=C.TRIM_DARK, hair=C.TRIM_DARK, shirt=C.TRIM_DARK, sleeve=C.TRIM_DARK, pants=C.TRIM_DARK, gloves=C.TRIM_DARK,
                    boots=C.TRIM_DARK, wear=[("mail",), ("tabard", C.RED), ("cape", C.TRIM_DARK), ("helmet",), ("glow_eyes",), ("sword",), ("shield", C.TRIM_DARK)]), "heavy"),
}


def _monster(mid, name, o, cstyle):
    @asset(f"enemy_{mid}", "enemy", ["enemy", "dungeon"], [{"seed": 5100 + sum(map(ord, mid)), "suffix": ""}], name=name)
    def fn(rng):
        sc = o.get("scale", 1.0)
        return _figure(PP.human(o, rng), _scale_tr(K.human_clips(cstyle), sc * PP.CLIP_SCALE), {"rig": "human", "role": "enemy", "region": "dungeon", "height": round(1.66 * sc, 2)})
    return fn


for _mid, _spec in MONSTERS.items():
    _monster(_mid, *_spec)


@asset("enemy_slime", "enemy", ["enemy", "dungeon"], [{"seed": 5201, "suffix": "green", "color": "leaf"}, {"seed": 5202, "suffix": "blue", "color": "accent"},
       {"seed": 5203, "suffix": "lava", "color": "lava"}], name="Schleim")
def enemy_slime(rng, color):
    col = {"leaf": C.LEAF, "accent": C.ACCENT, "lava": C.LAVA}[color]
    return _figure(BS.slime({"color": col}, rng), K.slime_clips({}), {"rig": "blob", "role": "enemy", "region": "dungeon", "height": 0.5})


@asset("enemy_bat", "enemy", ["enemy", "dungeon", "flying"], [{"seed": 5301, "suffix": ""}], name="Fledermaus")
def enemy_bat(rng):
    return _figure(BS.bat({}, rng), K.bat_clips({}), {"rig": "bat", "role": "enemy", "region": "dungeon", "height": 0.3, "hover": 1.6})


@asset("enemy_spider", "enemy", ["enemy", "dungeon"], [{"seed": 5401, "suffix": "", "size": 1.0, "mark": True}, {"seed": 5402, "suffix": "giant", "size": 2.2, "mark": True}], name="Spinne")
def enemy_spider(rng, size, mark):
    return _figure(BS.spider({"size": size, "mark": C.RED if mark else None}, rng), K.spider_clips({}), {"rig": "spider", "role": "enemy", "region": "dungeon", "height": round(0.45 * size, 2)})


# ======================================================================== animals
QUADS = {
    "dog": ("Hund", dict(L=0.62, leg=0.26, bh=0.26, bw=0.22, neck=0.16, neck_a=55, hr=0.1, ml=0.1, pitch=10, color=C.SOIL, color2=C.CREAM,
            ears="floppy", ear_color=C.SOIL_DARK, ear_size=1.3, tail="up", tail_len=0.28, mask=C.CREAM, look=True), ["farm", "pet"]),
    "dog_shepherd": ("Hütehund", dict(L=0.7, leg=0.3, bh=0.28, bw=0.23, neck=0.18, neck_a=55, hr=0.1, ml=0.13, pitch=8, color=C.TRIM_DARK, color2=C.FLOWER_WHITE,
                     ears="point", ear_size=1.1, tail="bushy", tail_len=0.4, tail_tip=C.FLOWER_WHITE, mask=C.FLOWER_WHITE), ["farm", "pet"]),
    "cat": ("Katze", dict(L=0.42, leg=0.17, bh=0.17, bw=0.14, neck=0.09, neck_a=60, hr=0.078, ml=0.035, pitch=5, color=C.FIRE, color2=C.CREAM,
            ears="point", ear_size=1.0, tail="up", tail_len=0.38, leg_r=0.022, mask=C.CREAM, nose="#e58a86"), ["pet"]),
    "sheep": ("Schaf", dict(L=0.78, leg=0.3, bh=0.42, bw=0.4, neck=0.12, neck_a=40, hr=0.1, ml=0.1, pitch=30, color=C.FLOWER_WHITE, color2=C.FLOWER_WHITE,
              head_color=C.TRIM_DARK, sock=C.TRIM_DARK, ears="side", wool=C.FLOWER_WHITE, shag=((C.FLOWER_WHITE, C.FLOWER_WHITE, C.CREAM), 0.07), tail="stub", leg_r=0.035, hoof=C.TRIM_DARK, speed=0.8), ["farm"]),
    "cow": ("Kuh", dict(L=1.45, leg=0.5, bh=0.62, bw=0.55, neck=0.22, neck_a=20, hr=0.17, ml=0.2, pitch=35, color=C.FLOWER_WHITE, color2=C.FLOWER_WHITE,
            spots=C.TRIM_DARK, ears="side", horns="cow", tail="hair", tail_color=C.TRIM_DARK, tail_len=0.7, udder=True, nose=C.SKIN_LIGHT, muzzle_r=0.12, snout=1.0,
            hoof=C.TRIM_DARK, leg_r=0.08, speed=0.7), ["farm"]),
    "horse": ("Pferd", dict(L=1.35, leg=0.82, bh=0.52, bw=0.4, neck=0.55, neck_a=58, hr=0.13, ml=0.3, pitch=60, color=C.SOIL, color2=C.SOIL, mane=C.TRIM_DARK,
              ears="point", ear_size=0.9, tail="hair", tail_len=0.8, leg_r=0.065, hoof=C.TRIM_DARK, sock=C.FLOWER_WHITE, blaze=True, muzzle_r=0.085, snout=0.9, speed=1.2), ["farm", "mount"]),
    "horse_saddled": ("Reitpferd", dict(L=1.35, leg=0.82, bh=0.52, bw=0.4, neck=0.55, neck_a=58, hr=0.13, ml=0.3, pitch=60, color=C.FLOWER_WHITE, color2=C.FLOWER_WHITE,
                      mane=C.STONE_LIGHT, ears="point", ear_size=0.9, tail="hair", tail_len=0.8, leg_r=0.065, hoof=C.TRIM_DARK, saddle=C.RED, muzzle_r=0.085, snout=0.9, speed=1.2), ["mount"]),
    "pig": ("Schwein", dict(L=0.85, leg=0.18, bh=0.42, bw=0.42, neck=0.05, neck_a=10, hr=0.16, ml=0.08, pitch=10, color=C.SKIN_LIGHT, color2=C.SKIN_LIGHT,
            ears="floppy", ear_size=1.0, tail="curl", nose=C.SKIN_MID, muzzle_r=0.08, snout=1.1, leg_r=0.045, hoof=C.SKIN_MID, speed=0.8), ["farm"]),
    "goat": ("Ziege", dict(L=0.72, leg=0.42, bh=0.32, bw=0.26, neck=0.22, neck_a=60, hr=0.09, ml=0.12, pitch=40, color=C.CREAM, color2=C.FLOWER_WHITE,
             ears="side", horns="goat", beard=True, tail="up", tail_len=0.1, leg_r=0.03, hoof=C.TRIM_DARK), ["farm", "mountain"]),
    "camel": ("Kamel", dict(L=1.35, leg=0.95, bh=0.52, bw=0.42, neck=0.55, neck_a=45, hr=0.12, ml=0.22, pitch=0, color=C.SAND, color2=C.SAND, hump=True,
              ears="round", tail="hair", tail_color=C.DIRT, tail_len=0.5, leg_r=0.065, haunch=1.6, muzzle_r=0.08, snout=0.9, speed=0.8), ["desert", "mount"]),
    "deer": ("Hirsch", dict(L=1.05, leg=0.72, bh=0.38, bw=0.3, neck=0.38, neck_a=65, hr=0.1, ml=0.16, pitch=35, color=C.SOIL, color2=C.CREAM, ears="point", ear_size=1.2,
             antlers=True, tail="stub", tail_tip=C.FLOWER_WHITE, leg_r=0.045, hoof=C.TRIM_DARK, speed=1.3), ["forest", "wild"]),
    "fox": ("Fuchs", dict(L=0.55, leg=0.2, bh=0.2, bw=0.17, neck=0.1, neck_a=45, hr=0.09, ml=0.12, pitch=5, color=C.FIRE, color2=C.FLOWER_WHITE, ears="point", ear_size=1.15,
            tail="bushy", tail_len=0.42, tail_tip=C.FLOWER_WHITE, sock=C.TRIM_DARK, mask=C.FLOWER_WHITE, muzzle_r=0.05, snout=0.5, leg_r=0.025), ["forest", "wild"]),
    "wolf": ("Wolf", dict(L=0.95, leg=0.42, bh=0.34, bw=0.28, neck=0.18, neck_a=40, hr=0.12, ml=0.15, pitch=5, color=C.STONE, color2=C.STONE_LIGHT, ears="point", ear_size=1.1,
             tail="bushy", tail_len=0.5, tail_tip=C.STONE_DARK, mask=C.STONE_LIGHT, muzzle_r=0.065, snout=0.7, leg_r=0.04, speed=1.2), ["forest", "wild", "enemy"]),
    "bear": ("Bär", dict(L=1.3, leg=0.4, bh=0.7, bw=0.65, neck=0.15, neck_a=15, hr=0.2, ml=0.14, pitch=10, color=C.SOIL_DARK, color2=C.SOIL_DARK, belly=False, ears="round", shag=((C.SOIL_DARK, C.SOIL_DARK, C.SOIL), 0.08),
             tail="stub", tail_tip=C.SOIL_DARK, mask=C.SOIL, muzzle_r=0.1, snout=0.8, leg_r=0.1, haunch=1.6, speed=0.7), ["forest", "wild", "enemy"]),
    "polar_bear": ("Eisbär", dict(L=1.45, leg=0.45, bh=0.72, bw=0.66, neck=0.3, neck_a=20, hr=0.19, ml=0.17, pitch=10, color=C.FLOWER_WHITE, color2=C.FLOWER_WHITE, belly=False,
                   shag=((C.FLOWER_WHITE, C.FLOWER_WHITE, C.STONE_LIGHT), 0.08),
                   ears="round", tail="stub", tail_tip=C.FLOWER_WHITE, muzzle_r=0.1, snout=0.8, leg_r=0.1, haunch=1.6, speed=0.7), ["snow", "wild"]),
    "rabbit": ("Hase", dict(L=0.3, leg=0.07, bh=0.2, bw=0.18, neck=0.05, neck_a=60, hr=0.075, ml=0.03, pitch=10, color=C.CREAM, color2=C.FLOWER_WHITE, ears="long",
               ear_size=1.0, tail="stub", tail_tip=C.FLOWER_WHITE, nose=C.SKIN_LIGHT, leg_r=0.022, haunch=3.0, speed=1.4), ["forest", "wild"]),
    "boar": ("Wildschwein", dict(L=0.95, leg=0.3, bh=0.45, bw=0.4, neck=0.08, neck_a=10, hr=0.17, ml=0.13, pitch=20, color=C.SOIL_DARK, color2=C.SOIL_DARK, mane=C.TRIM_DARK,
             ears="point", ear_size=0.6, horns="tusk", tail="thin", tail_len=0.2, muzzle_r=0.075, snout=1.0, nose=C.SKIN_MID, leg_r=0.04, hoof=C.TRIM_DARK), ["forest", "wild", "enemy"]),
    "yak": ("Yak", dict(hero="yak", L=1.3, leg=0.42, bh=0.72, bw=0.66, neck=0.16, neck_a=12, hr=0.17, ml=0.1, pitch=30, color=C.FLOWER_WHITE, color2=C.FLOWER_WHITE,
            shag=((C.FLOWER_WHITE, C.FLOWER_WHITE, C.STONE_LIGHT), 0.26), ears="side", ear_size=0.8, horns="yak", horn_color=C.ACCENT_DARK,
            bells=(C.FLOWER_YELLOW, C.ACCENT), head_color=C.FLOWER_WHITE, nose=C.ACCENT_DARK, nose_len=0.9, muzzle_r=0.13, snout=1.05, tail="hair", tail_color=C.FLOWER_WHITE,
            tail_len=0.5, leg_r=0.085, hoof=C.ACCENT_DARK, sock=C.ACCENT_DARK, haunch=1.5, speed=0.7), ["mountain", "snow", "mount"]),
    "elephant": ("Elefant", dict(L=2.3, leg=1.0, bh=1.2, bw=1.1, neck=0.25, neck_a=20, hr=0.45, ml=0.1, pitch=60, color=C.STONE, color2=C.STONE, belly=False, ears="big", ear_size=1.0,
                 trunk=0.75, horns="tusk", tail="thin", tail_len=0.6, leg_r=0.2, hoof=C.STONE_LIGHT, haunch=1.15, speed=0.6), ["tropical", "savanna", "mount"]),
}

for _qid, (_name, _o, _tags) in QUADS.items():
    def _mk(qid=_qid, name=_name, o=_o, tags=_tags):
        @asset(f"animal_{qid}", "animal", ["animal"] + tags, [{"seed": 6000 + sum(map(ord, qid)), "suffix": ""}], name=name)
        def fn(rng):
            clips = K.quad_clips(o)
            return _figure((BS.horse if qid.startswith("horse") else BS.quadruped)(dict(o, tags=tags), rng), clips, {"rig": "quadruped", "role": "animal", "height": round(o["leg"] + o["bh"] + o.get("neck", 0) * 0.7, 2)})
    _mk()

BIRDS = {
    "chicken": ("Huhn", dict(color=C.FLOWER_WHITE, color2=C.CREAM, comb=True, beak=C.FLOWER_YELLOW, legs=C.FLOWER_YELLOW), ["farm"]),
    "rooster": ("Hahn", dict(color=C.FIRE, color2=C.SOIL, wing_color=C.SOIL_DARK, tail_color=C.TRIM_DARK, comb=True, beak=C.FLOWER_YELLOW, legs=C.FLOWER_YELLOW, size=1.15), ["farm"]),
    "duck": ("Ente", dict(color=C.CREAM, color2=C.FLOWER_WHITE, wing_color=C.SOIL, beak=C.FIRE, bill=True, legs=C.FIRE), ["farm", "water"]),
    "crow": ("Krähe", dict(color="#3b3d4a", color2="#3b3d4a", beak="#22232b", legs="#22232b", span=0.24, size=0.8, small=True), ["wild", "flying"]),
    "gull": ("Möwe", dict(color=C.FLOWER_WHITE, color2=C.FLOWER_WHITE, wing_color=C.STONE_LIGHT, beak=C.FLOWER_YELLOW, legs=C.FIRE, span=0.3, size=0.9), ["coast", "flying"]),
    "parrot": ("Papagei", dict(color=C.RED, color2=C.FLOWER_YELLOW, wing_color=C.ACCENT, tail_color=C.ACCENT, beak=C.TRIM_DARK, legs=C.TRIM_DARK, span=0.22, size=0.8, small=True), ["tropical", "flying"]),
}
for _bid, (_name, _o, _tags) in BIRDS.items():
    def _mkb(bid=_bid, name=_name, o=_o, tags=_tags):
        @asset(f"animal_{bid}", "animal", ["animal", "bird"] + tags, [{"seed": 6500 + sum(map(ord, bid)), "suffix": ""}], name=name)
        def fn(rng):
            return _figure(BS.bird(o, rng), K.bird_clips(o), {"rig": "bird", "role": "animal", "height": round(0.5 * o.get("size", 1), 2)})
    _mkb()

FISH = {"fish": ("Fisch", dict(color=C.STONE_LIGHT, fin=C.ACCENT)), "koi": ("Koi", dict(color=C.FIRE, fin=C.FLOWER_WHITE, size=1.4)),
        "tropical_fish": ("Tropenfisch", dict(color=C.FLOWER_YELLOW, fin=C.ACCENT, size=0.8))}
for _fid, (_name, _o) in FISH.items():
    def _mkf(fid=_fid, name=_name, o=_o):
        @asset(f"animal_{fid}", "animal", ["animal", "fish", "water"], [{"seed": 6800 + sum(map(ord, fid)), "suffix": ""}], name=name)
        def fn(rng):
            return _figure(BS.fish(o, rng), K.fish_clips(o), {"rig": "fish", "role": "animal", "height": 0.15, "swim": True})
    _mkf()
