//! Bevy adapter for lowpoly-kit.
//!
//! Put the built `dist/` folder into your assets (e.g. `assets/lowpoly/`), add
//! [`LowpolyKitPlugin`], then spawn assets by catalog id:
//!
//! ```ignore
//! app.add_plugins(LowpolyKitPlugin::new("lowpoly/catalog.json"));
//! commands.spawn((KitAsset::new("pine_tall"), Transform::from_xyz(2.0, 0.0, 0.0)));
//! commands.spawn((KitAsset::new("rock_large").biome("desert"), Transform::default()));
//! commands.insert_resource(Colorway::new("autumn")); // recolors every kit asset
//! commands.spawn((KitAsset::new("chr_guard_a"), KitAnimation::new("walk"), Transform::default()));
//! ```
//!
//! Rigged figures play `idle` by default; insert or change [`KitAnimation`] to switch clips
//! (cross-faded). Clips are in place: move the entity yourself.
use bevy::asset::io::Reader;
use bevy::asset::{AssetLoader, LoadContext};
use bevy::gltf::{GltfAssetLabel, GltfMaterialName};
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::world_serialization::{WorldAssetRoot, WorldInstanceReady};
use serde::Deserialize;

pub mod terrain;
pub use terrain::{
    building_interior, interior_components, parse_buildings, parse_map, parse_rooms, resolve, resolve_buildings, resolve_rooms, RoomCell, RoomMap, BiomeInfo, BuildingInfo, LiquidInfo, PiecePlacement,
    StyleInfo, TerrainInfo, TilePlacement,
};

// ---------------------------------------------------------------- catalog ---

/// `catalog.json` as written by `build.py`.
#[derive(Asset, TypePath, Debug, Clone, Deserialize)]
pub struct KitCatalog {
    pub name: String,
    pub version: String,
    pub license: String,
    pub palette: PaletteInfo,
    pub kits: Vec<String>,
    pub assets: Vec<CatalogEntry>,
    /// Grid rules and autotile tables (present when the terrain kit is included).
    #[serde(default)]
    pub terrain: Option<TerrainInfo>,
    /// Biome palettes and liquids.
    #[serde(default)]
    pub biomes: std::collections::HashMap<String, BiomeInfo>,
    /// Building styles (palette sets for building pieces).
    #[serde(default)]
    pub styles: std::collections::HashMap<String, StyleInfo>,
    /// Building rules and roof autotile table.
    #[serde(default)]
    pub building: Option<BuildingInfo>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PaletteInfo {
    pub grid: u32,
    pub names: Vec<String>,
    pub colorways: HashMap<String, String>,
    pub emissive: HashMap<String, String>,
    /// Seasonal overlay materials (season_snow, season_leaves) -> colorways that show them.
    #[serde(default)]
    pub seasonal: HashMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CatalogEntry {
    pub id: String,
    pub asset: String,
    pub name: String,
    pub kit: String,
    pub tags: Vec<String>,
    pub file: String,
    pub triangles: u32,
    pub bounds: Bounds,
    pub collider: Option<ColliderInfo>,
    /// Skeleton and animation clips of rigged figures (characters, enemies, animals).
    #[serde(default)]
    pub rig: Option<RigInfo>,
}

/// `rig` of a catalog entry: joint names and clips (name -> seconds), in glTF animation order.
#[derive(Debug, Clone, Deserialize)]
pub struct RigInfo {
    pub joints: Vec<String>,
    pub clips: HashMap<String, f32>,
    pub clip_order: Vec<String>,
    /// Clip that loops on its own (wind, flames, water waves, windmill sails), if any.
    #[serde(default)]
    pub autoplay: Option<String>,
    /// Clips that play once and hold their last pose (die, hit, attacks ...); all others loop.
    #[serde(default)]
    pub once: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// Engine-agnostic collider hint. Feed it to avian, rapier or your own physics.
#[derive(Component, Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "shape", rename_all = "lowercase")]
pub enum ColliderInfo {
    Box { center: [f32; 3], size: [f32; 3] },
    Cylinder { radius: f32, height: f32 },
    /// Use the render mesh as collider (terrain tiles, bridges).
    Mesh,
}

impl KitCatalog {
    pub fn get(&self, id: &str) -> Option<&CatalogEntry> {
        self.assets.iter().find(|a| a.id == id)
    }

    /// Palette set (biome or building style) and season -> (palette, emissive) paths.
    pub fn palette_paths(&self, set: Option<&str>, colorway: &str) -> Option<(&str, &str)> {
        match set {
            None => Some((self.palette.colorways.get(colorway)?, self.palette.emissive.get(colorway)?)),
            Some(s) => {
                if let Some(b) = self.biomes.get(s) {
                    Some((b.palettes.get(colorway)?, b.emissive.get(colorway)?))
                } else {
                    let st = self.styles.get(s)?;
                    Some((st.palettes.get(colorway)?, st.emissive.get(colorway)?))
                }
            }
        }
    }

    /// Autotiled terrain from map text: one `(KitAsset, Transform)` per tile, prop and, if the
    /// map has a building layer after `---`, per building piece.
    /// Spawn them as children of one entity to move the whole map.
    pub fn terrain_bundles(&self, map: &str) -> Vec<(KitAsset, Transform)> {
        let info = self.terrain.as_ref().expect("catalog has no terrain kit");
        let (ts, lh) = (info.conventions.tile_size, info.conventions.level_height);
        let mut out = Vec::new();
        let rot = |r: u8| Quat::from_rotation_y(r as f32 * std::f32::consts::FRAC_PI_2);
        for t in resolve(&parse_map(map), info, &self.biomes) {
            let pos = Vec3::new(t.cell.0 as f32 * ts, t.level as f32 * lh, t.cell.1 as f32 * ts);
            let mut a = KitAsset::new(t.id.clone()).biome(t.biome.clone());
            a.fringe = t.fringe.clone();
            out.push((a, Transform::from_translation(pos).with_rotation(rot(t.rot))));
            if let Some((id, r)) = &t.prop {
                out.push((KitAsset::new(id.clone()).biome(t.biome.clone()), Transform::from_translation(pos).with_rotation(rot(*r))));
            }
        }
        if let Some(b) = &self.building {
            let grid = parse_map(map);
            for p in resolve_buildings(&parse_buildings(map), &grid, info, b, &self.styles) {
                out.push((KitAsset::new(p.id).biome(p.style),
                          Transform::from_translation(Vec3::from(p.pos)).with_rotation(rot(p.rot))));
            }
        }
        out
    }

    /// Spawnable pieces of an interior / dungeon map (see `parse_rooms`). `ceilings`: include ceiling tiles.
    pub fn room_bundles(&self, map: &str, ceilings: bool) -> Vec<(KitAsset, Transform)> {
        let info = self.terrain.as_ref().expect("catalog has no terrain conventions");
        let rot = |r: u8| Quat::from_rotation_y(r as f32 * std::f32::consts::FRAC_PI_2);
        resolve_rooms(&parse_rooms(map), info).into_iter()
            .filter(|p| ceilings || !p.id.ends_with("_ceiling"))
            .map(|p| (KitAsset::new(p.id).biome(p.style), Transform::from_translation(Vec3::from(p.pos)).with_rotation(rot(p.rot))))
            .collect()
    }
}

#[derive(Default, TypePath)]
struct CatalogLoader;

impl AssetLoader for CatalogLoader {
    type Asset = KitCatalog;
    type Settings = ();
    type Error = BevyError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _ctx: &mut LoadContext<'_>,
    ) -> Result<KitCatalog, BevyError> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    fn extensions(&self) -> &[&str] {
        &["catalog.json"]
    }
}

// ------------------------------------------------------------- public API ---

/// Spawn a catalog asset on this entity, e.g. `KitAsset::new("oak_b").biome("desert")`.
#[derive(Component, Debug, Clone)]
#[require(Transform, Visibility)]
pub struct KitAsset {
    pub id: String,
    /// Palette for this instance (`None` = default palette). Terrain tiles: the cell's biome.
    pub biome: Option<String>,
    /// Biome for the `palette_fringe` material of transition tiles.
    pub fringe: Option<String>,
}

impl KitAsset {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into(), biome: None, fringe: None }
    }
    pub fn biome(mut self, biome: impl Into<String>) -> Self {
        self.biome = Some(biome.into());
        self
    }
    pub fn fringe(mut self, biome: impl Into<String>) -> Self {
        self.fringe = Some(biome.into());
        self
    }
}

/// Inserted once the glTF scene of a [`KitAsset`] is spawned and recolored.
#[derive(Component, Debug, Clone, Copy)]
pub struct KitReady;

/// Active colorway / season (palette PNG). Change it to recolor every kit asset.
#[derive(Resource, Debug, Clone, PartialEq, Eq)]
pub struct Colorway(pub String);

impl Colorway {
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }
}

impl Default for Colorway {
    fn default() -> Self {
        Self::new("summer")
    }
}

/// The loaded catalog handle and base folder.
#[derive(Resource, Debug, Clone)]
pub struct Kit {
    pub catalog: Handle<KitCatalog>,
    base: String,
}

impl Kit {
    fn path(&self, rel: &str) -> String {
        if self.base.is_empty() { rel.to_string() } else { format!("{}/{}", self.base, rel) }
    }
}

pub struct LowpolyKitPlugin {
    pub catalog_path: String,
}

impl LowpolyKitPlugin {
    pub fn new(catalog_path: impl Into<String>) -> Self {
        Self { catalog_path: catalog_path.into() }
    }
}

impl Plugin for LowpolyKitPlugin {
    fn build(&self, app: &mut App) {
        let path = self.catalog_path.clone();
        let base = path.rsplit_once('/').map(|(b, _)| b.to_string()).unwrap_or_default();
        app.init_asset::<KitCatalog>()
            .register_asset_loader(CatalogLoader)
            .init_resource::<Colorway>()
            .init_resource::<KitMaterials>()
            .add_systems(Startup, move |mut commands: Commands, server: Res<AssetServer>| {
                commands.insert_resource(Kit { catalog: server.load(path.clone()), base: base.clone() });
            })
            .init_resource::<KitGraphs>()
            .add_systems(Update, (spawn_kit_assets, apply_colorway, drive_animations).chain())
            .add_observer(collect_materials)
            .add_observer(link_animation_player);
    }
}

// ---------------------------------------------------------------- systems ---

#[derive(Component)]
struct KitSpawned;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum Role {
    Palette,
    Liquid,
    /// Snow / leaves: visible only in the colorways listed in catalog.palette.seasonal.
    Season(String),
}

/// Kit materials: one clone per (glTF material, biome), recolored together.
#[derive(Resource, Default)]
struct KitMaterials {
    clones: HashMap<(AssetId<StandardMaterial>, Option<String>), Handle<StandardMaterial>>,
    managed: Vec<(Handle<StandardMaterial>, Option<String>, Role)>,
    dirty: bool,
    /// Roots whose materials were collected but not yet recolored.
    pending: Vec<Entity>,
}

fn spawn_kit_assets(
    mut commands: Commands,
    kit: Option<Res<Kit>>,
    catalogs: Res<Assets<KitCatalog>>,
    server: Res<AssetServer>,
    pending: Query<(Entity, &KitAsset), Without<KitSpawned>>,
    mut graphs: ResMut<KitGraphs>,
    mut graph_assets: ResMut<Assets<AnimationGraph>>,
) {
    let Some(kit) = kit else { return };
    let Some(catalog) = catalogs.get(&kit.catalog) else { return };
    for (entity, asset) in &pending {
        let mut e = commands.entity(entity);
        e.insert(KitSpawned);
        let Some(entry) = catalog.get(&asset.id) else {
            warn!("lowpoly-kit: unknown asset id '{}'", asset.id);
            continue;
        };
        let scene = server.load(GltfAssetLabel::Scene(0).from_asset(kit.path(&entry.file)));
        if let Some(rig) = &entry.rig {
            let rig_graph = graphs.0.entry(entry.id.clone()).or_insert_with(|| {
                let clips: Vec<Handle<AnimationClip>> = (0..rig.clip_order.len())
                    .map(|i| server.load(GltfAssetLabel::Animation(i).from_asset(kit.path(&entry.file))))
                    .collect();
                let (graph, nodes) = AnimationGraph::from_clips(clips);
                KitRig {
                    graph: graph_assets.add(graph),
                    nodes: rig.clip_order.iter().cloned().zip(nodes).collect(),
                    autoplay: rig.autoplay.clone(),
                    once: rig.once.clone(),
                }
            });
            e.insert(rig_graph.clone());
        }
        e.insert((WorldAssetRoot(scene), Name::new(entry.id.clone())));
        if let Some(c) = &entry.collider {
            e.insert(c.clone());
        }
    }
}

fn collect_materials(
    ev: On<WorldInstanceReady>,
    kits: Query<&KitAsset>,
    children: Query<&Children>,
    mut mats: Query<(&mut MeshMaterial3d<StandardMaterial>, Option<&GltfMaterialName>)>,
    mut store: ResMut<KitMaterials>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let root = ev.entity;
    let Ok(asset) = kits.get(root) else { return };
    for e in children.iter_descendants(root) {
        let Ok((mut m, name)) = mats.get_mut(e) else { continue };
        let name = name.map(|n| n.0.as_str()).unwrap_or("palette");
        if name.starts_with("painted_") {
            continue; // hero parts keep their own painted texture
        }
        let (role, biome) = match name {
            "water" => (Role::Liquid, asset.biome.clone()),
            n if n.starts_with("season_") => (Role::Season(n.to_string()), asset.biome.clone()),
            "palette_fringe" => (Role::Palette, asset.fringe.clone().or_else(|| asset.biome.clone())),
            _ => (Role::Palette, asset.biome.clone()),
        };
        let key = (m.0.id(), biome.clone());
        let handle = match store.clones.get(&key) {
            Some(h) => h.clone(),
            None => {
                let Some(src) = materials.get(&m.0).cloned() else { continue };
                let h = materials.add(src);
                store.clones.insert(key, h.clone());
                store.managed.push((h.clone(), biome, role));
                h
            }
        };
        m.0 = handle;
    }
    store.pending.push(root);
    store.dirty = true;
}

fn apply_colorway(
    mut commands: Commands,
    colorway: Res<Colorway>,
    kit: Option<Res<Kit>>,
    catalogs: Res<Assets<KitCatalog>>,
    server: Res<AssetServer>,
    mut store: ResMut<KitMaterials>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if !(colorway.is_changed() || store.dirty) {
        return;
    }
    let Some(kit) = kit else { return };
    let Some(catalog) = catalogs.get(&kit.catalog) else { return };
    let cw = &colorway.0;
    if !catalog.palette.colorways.contains_key(cw) {
        warn!("lowpoly-kit: unknown colorway '{cw}', keeping current palette");
    } else {
        for (handle, biome, role) in store.managed.iter() {
            let info = biome.as_ref().and_then(|b| catalog.biomes.get(b));
            let Some((map, em)) = catalog.palette_paths(biome.as_deref(), cw) else {
                warn!("lowpoly-kit: unknown palette set '{}'", biome.as_deref().unwrap_or("-"));
                continue;
            };
            let Some(mut mat) = materials.get_mut(handle.id()) else { continue };
            let (map, em) = (map.to_string(), em.to_string());
            let (map, em) = (&map, &em);
            mat.base_color_texture = Some(server.load(kit.path(map)));
            if mat.emissive_texture.is_some() {
                mat.emissive_texture = Some(server.load(kit.path(em)));
            }
            if let Role::Season(name) = role {
                // hidden = fully alpha-masked (also drops out of the shadow pass)
                let on = catalog.palette.seasonal.get(name).is_some_and(|c| c.contains(cw));
                mat.base_color = Color::srgba(1.0, 1.0, 1.0, if on { 1.0 } else { 0.0 });
                mat.alpha_mode = if on { AlphaMode::Opaque } else { AlphaMode::Mask(0.5) };
            }
            if *role == Role::Liquid {
                let l = info.map(|b| b.liquid).unwrap_or(LiquidInfo { alpha: 0.72, roughness: 0.15, emissive: 0.0 });
                mat.base_color = Color::srgba(1.0, 1.0, 1.0, l.alpha);
                mat.alpha_mode = if l.alpha < 1.0 { AlphaMode::Blend } else { AlphaMode::Opaque };
                mat.perceptual_roughness = l.roughness;
                if l.emissive > 0.0 {
                    mat.emissive_texture = Some(server.load(kit.path(em)));
                    mat.emissive = LinearRgba::rgb(l.emissive, l.emissive, l.emissive);
                } else {
                    mat.emissive_texture = None;
                    mat.emissive = LinearRgba::BLACK;
                }
            }
        }
    }
    store.dirty = false;
    for root in std::mem::take(&mut store.pending) {
        if let Ok(mut e) = commands.get_entity(root) {
            e.insert(KitReady);
        }
    }
}

// -------------------------------------------------------------- animation ---

/// Clip to play on an animated kit asset, e.g. `KitAnimation::new("walk")`. Changing it cross-fades.
/// Clips: see the catalog entry's `rig.clips`. Without this component a figure plays `idle` and an
/// animated prop its `rig.autoplay` loop (wind, flames, water waves, sails).
#[derive(Component, Debug, Clone, PartialEq)]
pub struct KitAnimation {
    pub clip: String,
    /// Playback speed factor (1.0 = authored speed).
    pub speed: f32,
    /// Cross-fade time in seconds.
    pub fade: f32,
}

impl KitAnimation {
    pub fn new(clip: impl Into<String>) -> Self {
        Self { clip: clip.into(), speed: 1.0, fade: 0.2 }
    }
    pub fn speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }
}

/// Animation graph of a rigged asset (one per asset id, shared by all its instances).
#[derive(Component, Debug, Clone)]
pub struct KitRig {
    pub graph: Handle<AnimationGraph>,
    pub nodes: HashMap<String, AnimationNodeIndex>,
    pub autoplay: Option<String>,
    pub once: Vec<String>,
}

#[derive(Resource, Default)]
struct KitGraphs(HashMap<String, KitRig>);

/// Entity carrying the `AnimationPlayer` of a spawned rigged figure (set on the kit root).
#[derive(Component, Debug, Clone, Copy)]
pub struct KitPlayer(pub Entity);

#[derive(Component)]
struct KitPlaying(String, f32);

fn link_animation_player(
    ev: On<WorldInstanceReady>,
    mut commands: Commands,
    rigs: Query<&KitRig>,
    children: Query<&Children>,
    players: Query<(), With<AnimationPlayer>>,
) {
    let root = ev.entity;
    let Ok(rig) = rigs.get(root) else { return };
    let Some(player) = std::iter::once(root).chain(children.iter_descendants(root)).find(|e| players.contains(*e)) else {
        warn!("lowpoly-kit: rigged asset without AnimationPlayer");
        return;
    };
    commands.entity(player).insert((AnimationGraphHandle(rig.graph.clone()), AnimationTransitions::new()));
    commands.entity(root).insert(KitPlayer(player));
}

fn drive_animations(
    mut commands: Commands,
    roots: Query<(Entity, &KitRig, &KitPlayer, Option<&KitAnimation>, Option<&KitPlaying>)>,
    mut players: Query<(&mut AnimationPlayer, &mut AnimationTransitions)>,
) {
    for (root, rig, player, want, playing) in &roots {
        let want = want.cloned().unwrap_or_else(|| {
            KitAnimation::new(rig.autoplay.clone().unwrap_or_else(|| "idle".to_string()))
        });
        let Some(&node) = rig.nodes.get(&want.clip).or_else(|| rig.nodes.values().next()) else { continue };
        let Ok((mut p, mut tr)) = players.get_mut(player.0) else { continue };
        let same = playing.is_some_and(|k| k.0 == want.clip && k.1 == want.speed);
        if same && p.animation(node).is_some() {
            continue;
        }
        let fade = if playing.is_some() && !same { want.fade } else { 0.0 };
        let active = tr.play(&mut p, node, std::time::Duration::from_secs_f32(fade));
        active.set_speed(want.speed);
        if !rig.once.contains(&want.clip) {
            active.repeat();
        }
        commands.entity(root).insert(KitPlaying(want.clip.clone(), want.speed));
    }
}

/// Current palette texture of a kit material (for tests and debugging).
pub fn palette_of(materials: &Assets<StandardMaterial>, id: AssetId<StandardMaterial>) -> Option<Handle<Image>> {
    materials.get(id).and_then(|m| m.base_color_texture.clone())
}
