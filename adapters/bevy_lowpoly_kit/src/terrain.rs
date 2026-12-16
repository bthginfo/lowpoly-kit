//! Terrain autotiling (same rules as tools/terrain_map.py and the three.js adapter).
//!
//! Map text: one row per line, cells separated by spaces, each cell = level digit + kind:
//! `.` ground, `=` path, `~` water, `b` water with bridge, `^` ramp, `/` ramp with path,
//! optionally followed by a biome letter (default `m`, meadow), e.g. `0.d`, `1=f`, `0~o`.
use std::collections::HashMap;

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

pub fn parse_map(text: &str) -> Vec<Vec<Cell>> {
    text.lines()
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
