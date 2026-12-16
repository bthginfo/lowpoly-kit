//! Terrain autotiling (same rules as tools/terrain_map.py and the three.js adapter).
//!
//! Map text: one row per line, cells separated by spaces, each cell = level digit + kind:
//! `.` ground, `=` path, `~` water, `b` water with bridge, `^` ramp, `/` ramp with path,
//! optionally followed by a biome letter (default `m`, meadow), e.g. `0.d`, `1=f`, `0~o`.
use std::collections::{HashMap, HashSet};

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct TerrainInfo {
    pub conventions: Conventions,
    pub autotile: HashMap<String, AutotileSet>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Conventions {
    pub tile_size: f32,
    pub level_height: f32,
    pub water_y: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AutotileSet {
    pub table: HashMap<String, (Option<String>, u8)>,
}

/// A biome: palette per season and liquid look (water, ice, lava ...).
#[derive(Debug, Clone, Deserialize)]
pub struct BiomeInfo {
    pub letter: String,
    pub name: String,
    pub priority: i32,
    pub seasonal: bool,
    pub liquid: LiquidInfo,
    pub palettes: HashMap<String, String>,
    pub emissive: HashMap<String, String>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
pub struct LiquidInfo {
    pub alpha: f32,
    pub roughness: f32,
    pub emissive: f32,
}

impl TerrainInfo {
    /// `(tile id, rotation)` for a set ("path", "water", "cliff1", "cliff2") and neighbor mask.
    pub fn autotile(&self, set: &str, mask: u8) -> Option<(&str, u8)> {
        let (id, r) = self.autotile.get(set)?.table.get(&mask.to_string())?;
        id.as_deref().map(|id| (id, *r))
    }
}

/// One resolved map cell.
#[derive(Debug, Clone, PartialEq)]
pub struct TilePlacement {
    pub cell: (usize, usize),
    pub level: u8,
    pub id: String,
    /// Quarter turns counter-clockwise seen from above: `Quat::from_rotation_y(rot * PI/2)`.
    pub rot: u8,
    /// Biome of the cell (palette for the tile's `palette` and `water` materials).
    pub biome: String,
    /// Neighbor biome for the `palette_fringe` material of transition tiles.
    pub fringe: Option<String>,
    pub prop: Option<(String, u8)>,
}

const ORDER: [char; 4] = ['N', 'E', 'S', 'W'];
const NB8: [(i32, i32); 8] = [(0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)];

fn dir(d: char) -> (i32, i32) {
    match d { 'N' => (0, -1), 'E' => (1, 0), 'S' => (0, 1), _ => (-1, 0) }
}
fn opp(d: char) -> char {
    match d { 'N' => 'S', 'S' => 'N', 'E' => 'W', _ => 'E' }
}
fn ramp_rot(d: char) -> u8 {
    match d { 'N' => 0, 'W' => 1, 'S' => 2, _ => 3 }
}

pub type Cell = (u8, char, char);

/// Terrain block of a map (everything before a line `---`).
fn terrain_part(text: &str) -> &str {
    text.split("\n---").next().unwrap_or("")
}

pub fn parse_map(text: &str) -> Vec<Vec<Cell>> {
    terrain_part(text).lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|c| {
                    let mut ch = c.chars();
                    (ch.next().unwrap().to_digit(10).unwrap() as u8, ch.next().unwrap(), ch.next().unwrap_or('m'))
                })
                .collect()
        })
        .collect()
}

pub fn resolve(grid: &[Vec<Cell>], info: &TerrainInfo, biomes: &HashMap<String, BiomeInfo>) -> Vec<TilePlacement> {
    let h = grid.len() as i32;
    let w = grid[0].len() as i32;
    let by_letter: HashMap<char, &str> = biomes.iter()
        .map(|(k, v)| (v.letter.chars().next().unwrap(), k.as_str())).collect();
    let biome_of = |c: Cell| -> &str { by_letter[&c.2] };
    let prio = |b: &str| biomes[b].priority;
    let cell = |i: i32, j: i32| -> Option<Cell> {
        (i >= 0 && i < w && j >= 0 && j < h).then(|| grid[j as usize][i as usize])
    };
    let ramp_dir = |i: i32, j: i32| -> char {
        let (l, k, _) = cell(i, j).unwrap();
        let mut c: Vec<char> = ORDER.iter().copied()
            .filter(|&d| cell(i + dir(d).0, j + dir(d).1).is_some_and(|n| n.0 == l + 1))
            .collect();
        if k == '/' {
            let p: Vec<char> = c.iter().copied()
                .filter(|&d| matches!(cell(i + dir(d).0, j + dir(d).1).unwrap().1, '=' | '/'))
                .collect();
            if !p.is_empty() { c = p; }
        }
        *c.first().unwrap_or_else(|| panic!("ramp at {i},{j} has no higher neighbor"))
    };
    let top_toward = |i: i32, j: i32, d: char| -> u8 {
        let (l, k, _) = cell(i, j).unwrap();
        if matches!(k, '^' | '/') && ramp_dir(i, j) == d { l + 1 } else { l }
    };
    let exposed = |i: i32, j: i32| -> (u8, u8) {
        let l = cell(i, j).unwrap().0;
        let (mut m, mut drop) = (0u8, 0u8);
        for (b, &d) in ORDER.iter().enumerate() {
            let (ni, nj) = (i + dir(d).0, j + dir(d).1);
            if cell(ni, nj).is_none() { continue; }
            let ht = top_toward(ni, nj, opp(d));
            if ht < l { m |= 1 << b; drop = drop.max(l - ht); }
        }
        (m, drop)
    };
    let is_pathish = |c: Option<Cell>| c.is_some_and(|c| matches!(c.1, '=' | '/'));
    let bridge_ew = |i: i32, j: i32| is_pathish(cell(i + 1, j)) && is_pathish(cell(i - 1, j));

    let mut kinds = HashMap::new();
    for j in 0..h {
        for i in 0..w {
            let k = grid[j as usize][i as usize].1;
            let kind = match k {
                '~' | 'b' => "water",
                '^' | '/' => "ramp",
                _ if exposed(i, j).0 != 0 => "cliff",
                '=' => "path",
                _ => "ground",
            };
            kinds.insert((i, j), kind);
        }
    }
    let path_link = |i: i32, j: i32, d: char| -> bool {
        let l = grid[j as usize][i as usize].0;
        let (ni, nj) = (i + dir(d).0, j + dir(d).1);
        let Some(n) = cell(ni, nj) else { return false };
        match kinds[&(ni, nj)] {
            "path" => n.0 == l,
            "ramp" if n.1 == '/' => {
                let rd = ramp_dir(ni, nj);
                (n.0 == l && rd == d) || (n.0 + 1 == l && rd == opp(d))
            }
            _ if n.1 == 'b' && n.0 == l => bridge_ew(ni, nj) == matches!(d, 'E' | 'W'),
            _ => false,
        }
    };

    let fringe = |i: i32, j: i32| -> Option<(String, u8)> {
        let c = grid[j as usize][i as usize];
        let own = prio(biome_of(c));
        let mut cand: Vec<(&str, u8)> = Vec::new();
        for (b, (dx, dz)) in NB8.iter().enumerate() {
            let Some(n) = cell(i + dx, j + dz) else { continue };
            if n.0 != c.0 || !matches!(kinds[&(i + dx, j + dz)], "ground" | "path" | "cliff") { continue; }
            let nb = biome_of(n);
            if prio(nb) > own {
                match cand.iter_mut().find(|e| e.0 == nb) {
                    Some(e) => e.1 |= 1 << b,
                    None => cand.push((nb, 1 << b)),
                }
            }
        }
        cand.into_iter().max_by_key(|e| prio(e.0)).map(|(b, m)| (b.to_string(), m))
    };

    let mut out = Vec::new();
    for j in 0..h {
        for i in 0..w {
            let (l, k, _) = grid[j as usize][i as usize];
            let biome = biome_of(grid[j as usize][i as usize]).to_string();
            let mut fringe_biome = None;
            let (id, rot, prop) = match kinds[&(i, j)] {
                "water" => {
                    let mut m = 0u8;
                    for (b, (dx, dz)) in NB8.iter().enumerate() {
                        if cell(i + dx, j + dz).is_some_and(|n| !matches!(n.1, '~' | 'b')) { m |= 1 << b; }
                    }
                    let (id, r) = info.autotile("water", m).expect("water table");
                    let prop = (k == 'b').then(|| ("bridge".to_string(), if bridge_ew(i, j) { 1 } else { 0 }));
                    (id.to_string(), r, prop)
                }
                "ramp" => {
                    let d = ramp_dir(i, j);
                    ((if k == '/' { "ramp_path" } else { "ramp_grass" }).to_string(), ramp_rot(d), None)
                }
                "cliff" => {
                    let (m, drop) = exposed(i, j);
                    let (id, r) = info.autotile(&format!("cliff{}", drop.clamp(1, 3)), m).expect("cliff table");
                    (id.to_string(), r, None)
                }
                "path" => {
                    let m = ORDER.iter().enumerate()
                        .fold(0u8, |a, (b, &d)| a | if path_link(i, j, d) { 1 << b } else { 0 });
                    let (id, r) = info.autotile("path", m).expect("path table");
                    (id.to_string(), r, None)
                }
                _ => match fringe(i, j).and_then(|(b, m)| info.autotile("fringe", m).map(|(id, r)| (b, id.to_string(), r))) {
                    Some((b, id, r)) => { fringe_biome = Some(b); (id, r, None) }
                    None => (format!("ground_{}", ['a', 'b', 'c'][((i * 7 + j * 13) % 3) as usize]), 0, None),
                },
            };
            out.push(TilePlacement { cell: (i as usize, j as usize), level: l, id, rot, biome, fringe: fringe_biome, prop });
        }
    }
    out
}


// ---------------------------------------------------------------- buildings ---

/// Building layer cell.
#[derive(Debug, Clone, PartialEq)]
pub enum BuildingCell {
    /// storeys, style letter, modifiers (door sides NESW, `x` = ruined)
    Building(u8, char, String),
    /// fort type (castle, castle_ruin, garden, palisade), style letter, modifiers (G gate, T tower)
    Fort(String, char, String),
}

#[derive(Debug, Clone, Deserialize)]
pub struct BuildingInfo {
    pub conventions: BuildingConventions,
    pub roof: AutotileSet,
    pub fort: FortInfo,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FortInfo {
    pub tables: HashMap<String, HashMap<String, (String, u8)>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BuildingConventions {
    pub storey_height: f32,
    pub roof: RoofInfo,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RoofInfo {
    pub y_offset: f32,
}

fn hip_roof() -> String { "hip".into() }

/// A building style: palette per season, building tradition (wall family) and roof profile.
#[derive(Debug, Clone, Deserialize)]
pub struct StyleInfo {
    /// Room theme used when a building of this style is entered.
    #[serde(default)]
    pub interior: Option<String>,
    pub letter: String,
    pub name: String,
    pub family: String,
    #[serde(default = "hip_roof")]
    pub roof: String,
    pub palettes: HashMap<String, String>,
    pub emissive: HashMap<String, String>,
}

/// One building piece (wall, pillar, floor, roof, fort ...) in world units.
#[derive(Debug, Clone, PartialEq)]
pub struct PiecePlacement {
    pub id: String,
    pub pos: [f32; 3],
    pub rot: u8,
    pub style: String,
}

fn fort_type(c: char) -> Option<&'static str> {
    match c { '#' => Some("castle"), '%' => Some("castle_ruin"), '+' => Some("garden"), '!' => Some("palisade"), _ => None }
}

/// Building layer after a line `---` (see the module docs of the map format).
pub fn parse_buildings(text: &str) -> Vec<Vec<Option<BuildingCell>>> {
    let Some(part) = text.split("\n---").nth(1) else { return Vec::new() };
    part.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split_whitespace()
                .map(|c| {
                    if c == "." { return None; }
                    let mut ch = c.chars();
                    let first = ch.next().unwrap();
                    let st = ch.next().unwrap();
                    let mods: String = ch.collect();
                    Some(match fort_type(first) {
                        Some(t) => BuildingCell::Fort(t.to_string(), st, mods),
                        None => BuildingCell::Building(first.to_digit(10).unwrap() as u8, st, mods),
                    })
                })
                .collect()
        })
        .collect()
}

fn hash4(a: i32, b: i32, c: i32, d: i32) -> i32 { (a * 7 + b * 13 + c * 5 + d * 11).rem_euclid(10) }

pub fn resolve_buildings(
    bgrid: &[Vec<Option<BuildingCell>>],
    tgrid: &[Vec<Cell>],
    terrain: &TerrainInfo,
    building: &BuildingInfo,
    styles: &HashMap<String, StyleInfo>,
) -> Vec<PiecePlacement> {
    if bgrid.is_empty() { return Vec::new(); }
    let by_letter: HashMap<char, &str> = styles.iter().map(|(k, v)| (v.letter.chars().next().unwrap(), k.as_str())).collect();
    let sh = building.conventions.storey_height;
    let ts = terrain.conventions.tile_size;
    let lh = terrain.conventions.level_height;
    let roof_y = building.conventions.roof.y_offset;
    let h = bgrid.len() as i32;
    let w = bgrid[0].len() as i32;
    let cell = |i: i32, j: i32| -> Option<&BuildingCell> {
        if i >= 0 && i < w && j >= 0 && j < h { bgrid[j as usize][i as usize].as_ref() } else { None }
    };
    let intact = |i: i32, j: i32| -> u8 {
        match cell(i, j) { Some(BuildingCell::Building(n, _, m)) if !m.contains('x') => *n, _ => 0 }
    };
    let profile = |i: i32, j: i32| -> Option<&str> {
        match cell(i, j) {
            Some(BuildingCell::Building(_, st, _)) => by_letter.get(st).map(|k| styles[*k].roof.as_str()),
            _ => None,
        }
    };
    let any_storeys = |i: i32, j: i32| -> u8 {
        match cell(i, j) { Some(BuildingCell::Building(n, _, _)) => *n, _ => 0 }
    };
    let base = |i: i32, j: i32| -> f32 {
        tgrid.get(j as usize).and_then(|r| r.get(i as usize)).map(|c| c.0 as f32 * lh).unwrap_or(0.0)
    };
    let path_at = |i: i32, j: i32| -> bool {
        tgrid.get(j as usize).and_then(|r| r.get(i as usize)).is_some_and(|c| matches!(c.1, '=' | '/')) && i >= 0 && j >= 0
    };
    let edge_rot = |d: char| -> u8 { match d { 'N' => 0, 'W' => 1, 'S' => 2, _ => 3 } };
    let mut out = Vec::new();
    let mut pillars: std::collections::BTreeMap<(i32, i32, i32), (String, f32, String)> = Default::default();
    let add = |out: &mut Vec<PiecePlacement>, id: String, pos: [f32; 3], rot: u8, style: &str| {
        out.push(PiecePlacement { id, pos, rot, style: style.to_string() });
    };
    for j in 0..h {
        for i in 0..w {
            let Some(c) = cell(i, j) else { continue };
            let y0 = base(i, j);
            let (cx, cz) = (i as f32 * ts, j as f32 * ts);
            match c {
                BuildingCell::Fort(ftype, st, mods) => {
                    let style = by_letter[st];
                    let mut m = 0u8;
                    for (b, &d) in ORDER.iter().enumerate() {
                        if cell(i + dir(d).0, j + dir(d).1).is_some() { m |= 1 << b; }
                    }
                    let (id, rot) = if mods.contains('T') && ftype == "castle" {
                        building.fort.tables["castle_tower"][&m.to_string()].clone()
                    } else if mods.contains('G') && ftype != "castle_ruin" && (m == 5 || m == 10) {
                        (format!("fort_{ftype}_gate"), if m == 5 { 0 } else { 1 })
                    } else {
                        building.fort.tables[ftype.as_str()][&m.to_string()].clone()
                    };
                    add(&mut out, id, [cx, y0, cz], rot, style);
                }
                BuildingCell::Building(n, st, mods) => {
                    let n = *n;
                    let style = by_letter[st];
                    let fam = styles[style].family.as_str();
                    if mods.contains('x') {
                        add(&mut out, "bld_floor_ruin".into(), [cx, y0, cz], 0, style);
                        for (si, &d) in ORDER.iter().enumerate() {
                            let (dx, dz) = dir(d);
                            if any_storeys(i + dx, j + dz) > 0 { continue; }
                            let hh = hash4(i, j, si as i32, 0);
                            let vars = if n >= 2 { ["a", "b", "tall"] } else { ["a", "b", "c"] };
                            add(&mut out, format!("bld_{fam}_ruin_{}", vars[(hh % 3) as usize]),
                                [cx + dx as f32 * ts / 2.0, y0, cz + dz as f32 * ts / 2.0], edge_rot(d), style);
                            let (tx, tz) = (-dz, dx);
                            for sg in [-1, 1] {
                                pillars.entry((2 * i + dx + sg * tx, 2 * j + dz + sg * tz, -1))
                                    .or_insert((style.to_string(), y0, fam.to_string()));
                            }
                        }
                        if (i + j) % 2 == 0 {
                            let v = if (i * 3 + j) % 4 < 2 { "a" } else { "b" };
                            add(&mut out, format!("roof_ruin_{v}"), [cx, y0, cz], ((i + 2 * j) % 4) as u8, style);
                        }
                        if (i * 3 + j) % 3 == 0 {
                            add(&mut out, "rubble_large".into(), [cx + 0.2, y0, cz - 0.1], ((i + j) % 4) as u8, style);
                        }
                        continue;
                    }
                    for k in 0..n {
                        let fid = if k == 0 { "bld_floor_ground" } else { "bld_floor_upper" };
                        add(&mut out, fid.into(), [cx, y0 + k as f32 * sh, cz], 0, style);
                        for (si, &d) in ORDER.iter().enumerate() {
                            let (dx, dz) = dir(d);
                            if intact(i + dx, j + dz) > k { continue; }
                            let hh = hash4(i, j, si as i32, k as i32);
                            let facing = path_at(i + dx, j + dz);
                            let kind = if k == 0 {
                                if mods.contains(d) { if (i * 3 + j) % 4 == 0 { "door_double" } else { "door" } }
                                else if facing && hh < 4 { "shop" }
                                else if hh < 2 { "plain" } else if hh < 7 { "window" } else { "window2" }
                            } else if facing && hh < 3 { "balcony" }
                            else if hh < 2 { "plain" } else if hh < 7 { "window" } else { "window2" };
                            let lvl = if k == 0 { "ground" } else { "upper" };
                            add(&mut out, format!("bld_{fam}_wall_{kind}_{lvl}"),
                                [cx + dx as f32 * ts / 2.0, y0 + k as f32 * sh, cz + dz as f32 * ts / 2.0], edge_rot(d), style);
                            let (tx, tz) = (-dz, dx);
                            for sg in [-1, 1] {
                                pillars.entry((2 * i + dx + sg * tx, 2 * j + dz + sg * tz, k as i32))
                                    .or_insert((style.to_string(), y0, fam.to_string()));
                            }
                        }
                    }
                    let prof = styles[style].roof.as_str();
                    let same = |a: i32, b: i32| intact(a, b) >= n && profile(a, b) == Some(prof);
                    let mut m = 0u8;
                    for (bit, (dx, dz)) in NB8.iter().enumerate() {
                        if same(i + dx, j + dz) { m |= 1 << bit; }
                    }
                    let (rid, rr) = building.roof.table[&m.to_string()].clone();
                    let mut rid = rid.unwrap();
                    if prof != "hip" { rid = format!("roof_{}_{}", prof, &rid[5..]); }
                    add(&mut out, rid, [cx, y0 + n as f32 * sh + roof_y, cz], rr, style);
                    for (si, &d) in ORDER.iter().enumerate() {
                        let (dx, dz) = dir(d);
                        let (tx, tz) = (-dz, dx);
                        if prof == "hip" && !same(i + dx, j + dz) && same(i + tx, j + tz) && same(i - tx, j - tz)
                            && same(i - dx, j - dz) && (i * 5 + j * 3 + si as i32) % 3 == 0 {
                            add(&mut out, "dormer".into(), [cx + dx as f32 * ts / 2.0, y0 + n as f32 * sh + roof_y, cz + dz as f32 * ts / 2.0],
                                edge_rot(d), style);
                        }
                    }
                }
            }
        }
    }
    for (&(vx, vz, k), (style, y0, fam)) in pillars.iter() {
        if k < 0 {
            if pillars.contains_key(&(vx, vz, 0)) { continue; }
            out.push(PiecePlacement { id: format!("bld_{fam}_ruin_pillar"), pos: [vx as f32 * ts / 2.0, *y0, vz as f32 * ts / 2.0], rot: 0, style: style.clone() });
            continue;
        }
        let top = if pillars.contains_key(&(vx, vz, k + 1)) { "" } else { "_top" };
        let lvl = if k == 0 { "ground" } else { "upper" };
        out.push(PiecePlacement { id: format!("bld_{fam}_pillar_{lvl}{top}"),
            pos: [vx as f32 * ts / 2.0, y0 + k as f32 * sh, vz as f32 * ts / 2.0], rot: 0, style: style.clone() });
    }
    out
}

// ------------------------------------------------------------------- rooms

/// One room cell: room letter (lower case), door cell, feature char ('>' '<' '~' '!' or ' '),
/// explicit door sides ("NESW" subset).
#[derive(Debug, Clone, PartialEq)]
pub struct RoomCell {
    pub room: char,
    pub door: bool,
    pub feature: char,
    pub sides: String,
}

/// Parsed room map: default theme, per-room themes, levels (bottom up, 3 m apart; None = solid).
#[derive(Debug, Clone)]
pub struct RoomMap {
    pub default_theme: String,
    pub themes: HashMap<char, String>,
    pub levels: Vec<Vec<Vec<Option<RoomCell>>>>,
}

const ROOM_FEATURES: [char; 4] = ['>', '<', '~', '!'];
const FLOOR_VARIANT: [&str; 10] = ["a", "a", "a", "b", "a", "c", "a", "b", "a", "a"];

/// Parses an interior / dungeon map: `theme <name>`, `room <letter> <name>`, then one grid per
/// level, each after a `---` line.
pub fn parse_rooms(text: &str) -> RoomMap {
    let mut chunks: Vec<Vec<&str>> = vec![Vec::new()];
    for ln in text.lines() {
        if ln.trim() == "---" { chunks.push(Vec::new()); } else { chunks.last_mut().unwrap().push(ln); }
    }
    let (head, bodies): (Vec<&str>, Vec<Vec<&str>>) =
        if chunks.len() > 1 { (chunks[0].clone(), chunks[1..].to_vec()) } else { (Vec::new(), chunks) };
    let mut default_theme = "crypt".to_string();
    let mut themes = HashMap::new();
    for ln in head {
        let w: Vec<&str> = ln.split_whitespace().collect();
        if w.len() == 2 && w[0] == "theme" { default_theme = w[1].to_string(); }
        if w.len() == 3 && w[0] == "room" { themes.insert(w[1].chars().next().unwrap(), w[2].to_string()); }
    }
    let levels = bodies.iter().map(|body| {
        body.iter().filter(|l| !l.trim().is_empty()).map(|l| {
            l.split_whitespace().map(|t| {
                let c = t.chars().next().unwrap();
                if !c.is_ascii_alphabetic() { return None; }
                let rest: Vec<char> = t.chars().skip(1).collect();
                let feature = rest.iter().copied().find(|f| ROOM_FEATURES.contains(f)).unwrap_or(' ');
                let sides: String = ORDER.iter().copied().filter(|d| rest.contains(d)).collect();
                Some(RoomCell { room: c.to_ascii_lowercase(), door: c.is_ascii_uppercase(), feature, sides })
            }).collect()
        }).collect()
    }).collect();
    RoomMap { default_theme, themes, levels }
}

/// Floors (with stairs, water channels, traps and stairwell holes), ceilings (where no room is
/// above), walls (decorated face into the owning cell) and pillars of every level.
/// `style` of each placement is the room theme.
pub fn resolve_rooms(map: &RoomMap, terrain: &TerrainInfo) -> Vec<PiecePlacement> {
    let ts = terrain.conventions.tile_size;
    let sh = 3.0f32;
    let at = |k: i32, i: i32, j: i32| -> Option<&RoomCell> {
        if k < 0 || k as usize >= map.levels.len() { return None; }
        let g = &map.levels[k as usize];
        if j >= 0 && (j as usize) < g.len() && i >= 0 && (i as usize) < g[j as usize].len() { g[j as usize][i as usize].as_ref() } else { None }
    };
    let solid_first = |k: i32, i: i32, j: i32| ORDER.iter().copied().find(|&d| { let (dx, dz) = dir(d); at(k, i + dx, j + dz).is_none() });
    let rot_of = |d: char| -> u8 { match d { 'N' => 0, 'W' => 1, 'S' => 2, _ => 3 } };
    let mut out = Vec::new();
    for (k, grid) in map.levels.iter().enumerate() {
        let k = k as i32;
        let y = k as f32 * sh;
        let cell = |i: i32, j: i32| at(k, i, j);
        let mut doors: HashSet<(i32, i32, char)> = HashSet::new();
        for j in 0..grid.len() as i32 {
            for i in 0..grid[j as usize].len() as i32 {
                let Some(c) = cell(i, j) else { continue };
                let mut sides: Vec<char> = c.sides.chars().collect();
                if c.door {
                    let mut other: Vec<char> = ORDER.iter().copied().filter(|&d| {
                        let (dx, dz) = dir(d);
                        cell(i + dx, j + dz).is_some_and(|n| n.room != c.room)
                    }).collect();
                    if other.is_empty() && sides.is_empty() {
                        other = ORDER.iter().copied().filter(|&d| { let (dx, dz) = dir(d); cell(i + dx, j + dz).is_none() }).take(1).collect();
                    }
                    sides.extend(other);
                }
                for d in sides {
                    let (dx, dz) = dir(d);
                    doors.insert((i, j, d));
                    doors.insert((i + dx, j + dz, opp(d)));
                }
            }
        }
        let mut pillars: std::collections::BTreeMap<(i32, i32), String> = std::collections::BTreeMap::new();
        for j in 0..grid.len() as i32 {
            for i in 0..grid[j as usize].len() as i32 {
                let Some(c) = cell(i, j) else { continue };
                let th = map.themes.get(&c.room).cloned().unwrap_or_else(|| map.default_theme.clone());
                let (cx, cz) = (i as f32 * ts, j as f32 * ts);
                let below_stairs = at(k - 1, i, j).is_some_and(|b| b.feature == '<');
                let (fid, rot) = if below_stairs {
                    (format!("room_{th}_floor_hole"), solid_first(k - 1, i, j).map(rot_of).unwrap_or(0))
                } else {
                    match c.feature {
                        '>' | '<' => {
                            let f = if c.feature == '>' { "stairs_down" } else { "stairs_up" };
                            (format!("room_{th}_{f}"), solid_first(k, i, j).map(rot_of).unwrap_or(0))
                        }
                        '~' => {
                            let along = cell(i, j - 1).is_some_and(|n| n.feature == '~') || cell(i, j + 1).is_some_and(|n| n.feature == '~');
                            (format!("room_{th}_floor_water"), if along { 0 } else { 1 })
                        }
                        '!' => (format!("room_{th}_floor_trap"), 0),
                        _ => (format!("room_{th}_floor_{}", FLOOR_VARIANT[hash4(i, j, k, 0) as usize]), ((i * 3 + j * 5 + k) % 4) as u8),
                    }
                };
                out.push(PiecePlacement { id: fid, pos: [cx, y, cz], rot, style: th.clone() });
                if at(k + 1, i, j).is_none() {
                    out.push(PiecePlacement { id: format!("room_{th}_ceiling"), pos: [cx, y, cz], rot: 0, style: th.clone() });
                }
                for (si, &d) in ORDER.iter().enumerate() {
                    let (dx, dz) = dir(d);
                    if let Some(n) = cell(i + dx, j + dz) {
                        if n.room == c.room || n.room < c.room { continue; }
                    }
                    let kind = if doors.contains(&(i, j, d)) { "door" } else {
                        let hh = hash4(i, j, si as i32, 1 + k);
                        if hh < 6 { "plain" } else if hh < 8 { "deco1" } else { "deco2" }
                    };
                    out.push(PiecePlacement { id: format!("room_{th}_wall_{kind}"),
                        pos: [cx + dx as f32 * ts / 2.0, y, cz + dz as f32 * ts / 2.0], rot: rot_of(d), style: th.clone() });
                    let (tx, tz) = (-dz, dx);
                    for sg in [-1, 1] {
                        pillars.entry((2 * i + dx + sg * tx, 2 * j + dz + sg * tz)).or_insert_with(|| th.clone());
                    }
                }
            }
        }
        for ((vx, vz), th) in pillars {
            out.push(PiecePlacement { id: format!("room_{th}_pillar"), pos: [vx as f32 * ts / 2.0, y, vz as f32 * ts / 2.0], rot: 0, style: th });
        }
    }
    out
}

// -------------------------------------------------------- entering buildings

/// Room map text for the house containing building cell (i0, j0) of a town map (same footprint,
/// one level per storey, the building's doors as exits, stairs to upper storeys) and the cell
/// offset of the room map's column/row 0 in the town grid.
pub fn building_interior(
    bgrid: &[Vec<Option<BuildingCell>>], i0: i32, j0: i32, styles: &HashMap<String, StyleInfo>,
) -> Option<(String, (i32, i32))> {
    let h = bgrid.len() as i32;
    let w = bgrid.first().map(|r| r.len()).unwrap_or(0) as i32;
    let bld = |i: i32, j: i32| -> Option<(u8, char, &str)> {
        if i < 0 || i >= w || j < 0 || j >= h { return None; }
        match &bgrid[j as usize][i as usize] {
            Some(BuildingCell::Building(n, st, m)) if !m.contains('x') => Some((*n, *st, m.as_str())),
            _ => None,
        }
    };
    let (_, st, _) = bld(i0, j0)?;
    let mut comp: HashSet<(i32, i32)> = HashSet::new();
    let mut todo = vec![(i0, j0)];
    while let Some((i, j)) = todo.pop() {
        if !comp.insert((i, j)) { continue; }
        for &d in ORDER.iter() {
            let (dx, dz) = dir(d);
            if let Some((_, s2, _)) = bld(i + dx, j + dz) {
                if s2 == st && !comp.contains(&(i + dx, j + dz)) { todo.push((i + dx, j + dz)); }
            }
        }
    }
    let mut cells0: Vec<(i32, i32)> = comp.iter().copied().collect();
    cells0.sort_by_key(|&(i, j)| (j, i));
    let ia = cells0.iter().map(|c| c.0).min().unwrap() - 1;
    let ib = cells0.iter().map(|c| c.0).max().unwrap() + 1;
    let ja = cells0.iter().map(|c| c.1).min().unwrap() - 1;
    let jb = cells0.iter().map(|c| c.1).max().unwrap() + 1;
    let theme = styles.values().find(|v| v.letter.starts_with(st)).and_then(|v| v.interior.clone()).unwrap_or_else(|| "cozy".into());
    let top = cells0.iter().map(|&(i, j)| bld(i, j).unwrap().0).max().unwrap();
    let mods = |c: (i32, i32)| bld(c.0, c.1).unwrap().2;
    let has_door = cells0.iter().any(|&c| ORDER.iter().any(|d| mods(c).contains(*d)));
    let first = cells0[0];
    let mut text = format!("theme {theme}\n");
    let mut prev: Option<(i32, i32)> = None;
    for k in 0..top {
        let cells: HashSet<(i32, i32)> = cells0.iter().copied().filter(|&(i, j)| bld(i, j).unwrap().0 > k).collect();
        let up: Vec<(i32, i32)> = cells0.iter().copied().filter(|&(i, j)| bld(i, j).unwrap().0 > k + 1).collect();
        let solids = |c: (i32, i32)| ORDER.iter().filter(|&&d| { let (dx, dz) = dir(d); !cells.contains(&(c.0 + dx, c.1 + dz)) }).count();
        let mut cand: Vec<(i32, i32)> = up.iter().copied()
            .filter(|&c| Some(c) != prev && !(k == 0 && ORDER.iter().any(|d| mods(c).contains(*d)))).collect();
        let walled: Vec<(i32, i32)> = cand.iter().copied().filter(|&c| solids(c) > 0).collect();
        if !walled.is_empty() { cand = walled; }
        let mut stairs: Option<(i32, i32)> = None;
        for c in cand {
            if stairs.is_none_or(|s| solids(c) > solids(s)) { stairs = Some(c); }
        }
        text.push_str("---\n");
        for j in ja..=jb {
            let row: Vec<String> = (ia..=ib).map(|i| {
                if !cells.contains(&(i, j)) { return "#".to_string(); }
                let mut tok = "a".to_string();
                if stairs == Some((i, j)) { tok.push('<'); }
                if k == 0 {
                    let mut sides: String = ORDER.iter().copied().filter(|d| mods((i, j)).contains(*d)).collect();
                    if !has_door && (i, j) == first {
                        sides = ORDER.iter().copied().find(|&d| { let (dx, dz) = dir(d); !cells.contains(&(i + dx, j + dz)) }).map(String::from).unwrap_or_default();
                    }
                    tok.push_str(&sides);
                }
                tok
            }).collect();
            text.push_str(&row.join(" "));
            text.push('\n');
        }
        prev = stairs;
    }
    Some((text, (ia, ja)))
}

/// First cell (row-major) of every house (same-style component of intact building cells).
pub fn interior_components(bgrid: &[Vec<Option<BuildingCell>>]) -> Vec<(i32, i32)> {
    let h = bgrid.len() as i32;
    let w = bgrid.first().map(|r| r.len()).unwrap_or(0) as i32;
    let key = |i: i32, j: i32| -> Option<char> {
        if i < 0 || i >= w || j < 0 || j >= h { return None; }
        match &bgrid[j as usize][i as usize] { Some(BuildingCell::Building(_, st, m)) if !m.contains('x') => Some(*st), _ => None }
    };
    let mut seen: HashSet<(i32, i32)> = HashSet::new();
    let mut firsts = Vec::new();
    for j in 0..h {
        for i in 0..w {
            let Some(st) = key(i, j) else { continue };
            if seen.contains(&(i, j)) { continue; }
            firsts.push((i, j));
            let mut todo = vec![(i, j)];
            while let Some((a, b)) = todo.pop() {
                if !seen.insert((a, b)) { continue; }
                for &d in ORDER.iter() {
                    let (dx, dz) = dir(d);
                    if key(a + dx, b + dz) == Some(st) { todo.push((a + dx, b + dz)); }
                }
            }
        }
    }
    firsts
}
