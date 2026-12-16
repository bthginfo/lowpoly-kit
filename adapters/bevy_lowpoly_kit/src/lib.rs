//! Bevy adapter for lowpoly-kit.
//!
//! Put the built `dist/` folder into your assets (e.g. `assets/lowpoly/`), add
//! [`LowpolyKitPlugin`], then spawn assets by catalog id:
//!
//! ```ignore
//! app.add_plugins(LowpolyKitPlugin::new("lowpoly/catalog.json"));
//! commands.spawn((KitAsset::new("pine_tall"), Transform::from_xyz(2.0, 0.0, 0.0)));
//! commands.insert_resource(Colorway::new("autumn")); // recolors every kit asset
//! ```
use bevy::asset::io::Reader;
use bevy::asset::{AssetLoader, LoadContext};
use bevy::gltf::GltfAssetLabel;
use bevy::platform::collections::{HashMap, HashSet};
use bevy::prelude::*;
use bevy::world_serialization::{WorldAssetRoot, WorldInstanceReady};
use serde::Deserialize;

pub mod terrain;
pub use terrain::{parse_map, resolve, TerrainInfo, TilePlacement};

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
}

#[derive(Debug, Clone, Deserialize)]
pub struct PaletteInfo {
    pub grid: u32,
    pub names: Vec<String>,
    pub colorways: HashMap<String, String>,
    pub emissive: HashMap<String, String>,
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

    /// Autotiled terrain from map text: one `(KitAsset, Transform)` per tile and prop.
    /// Spawn them as children of one entity to move the whole map.
    pub fn terrain_bundles(&self, map: &str) -> Vec<(KitAsset, Transform)> {
        let info = self.terrain.as_ref().expect("catalog has no terrain kit");
        let (ts, lh) = (info.conventions.tile_size, info.conventions.level_height);
        let mut out = Vec::new();
        for t in resolve(&parse_map(map), info) {
            let pos = Vec3::new(t.cell.0 as f32 * ts, t.level as f32 * lh, t.cell.1 as f32 * ts);
            let rot = |r: u8| Quat::from_rotation_y(r as f32 * std::f32::consts::FRAC_PI_2);
            out.push((KitAsset::new(t.id.clone()), Transform::from_translation(pos).with_rotation(rot(t.rot))));
            if let Some((id, r)) = &t.prop {
                out.push((KitAsset::new(id.clone()), Transform::from_translation(pos).with_rotation(rot(*r))));
            }
        }
        out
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

/// Spawn a catalog asset on this entity, e.g. `KitAsset::new("oak_b")`.
#[derive(Component, Debug, Clone)]
#[require(Transform, Visibility)]
pub struct KitAsset(pub String);

impl KitAsset {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
}

/// Inserted once the glTF scene of a [`KitAsset`] is spawned and recolored.
#[derive(Component, Debug, Clone, Copy)]
pub struct KitReady;

/// Active colorway (palette PNG). Change it to recolor every kit asset.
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
            .add_systems(Update, (spawn_kit_assets, apply_colorway).chain())
            .add_observer(collect_materials);
    }
}

// ---------------------------------------------------------------- systems ---

#[derive(Component)]
struct KitSpawned;

/// Materials that belong to kit assets (shared per GLB).
#[derive(Resource, Default)]
struct KitMaterials {
    ids: HashSet<AssetId<StandardMaterial>>,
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
) {
    let Some(kit) = kit else { return };
    let Some(catalog) = catalogs.get(&kit.catalog) else { return };
    for (entity, asset) in &pending {
        let mut e = commands.entity(entity);
        e.insert(KitSpawned);
        let Some(entry) = catalog.get(&asset.0) else {
            warn!("lowpoly-kit: unknown asset id '{}'", asset.0);
            continue;
        };
        let scene = server.load(GltfAssetLabel::Scene(0).from_asset(kit.path(&entry.file)));
        e.insert((WorldAssetRoot(scene), Name::new(entry.id.clone())));
        if let Some(c) = &entry.collider {
            e.insert(c.clone());
        }
    }
}

fn collect_materials(
    ev: On<WorldInstanceReady>,
    kits: Query<(), With<KitAsset>>,
    children: Query<&Children>,
    mats: Query<&MeshMaterial3d<StandardMaterial>>,
    mut store: ResMut<KitMaterials>,
) {
    let root = ev.entity;
    if kits.get(root).is_err() {
        return;
    }
    for e in children.iter_descendants(root) {
        if let Ok(m) = mats.get(e) {
            store.dirty |= store.ids.insert(m.0.id());
        }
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
    let (Some(map), Some(em)) = (
        catalog.palette.colorways.get(&colorway.0),
        catalog.palette.emissive.get(&colorway.0),
    ) else {
        warn!("lowpoly-kit: unknown colorway '{}', keeping current palette", colorway.0);
        store.dirty = false;
        for root in std::mem::take(&mut store.pending) {
            if let Ok(mut e) = commands.get_entity(root) {
                e.insert(KitReady);
            }
        }
        return;
    };
    let map: Handle<Image> = server.load(kit.path(map));
    let em: Handle<Image> = server.load(kit.path(em));
    for id in store.ids.iter().copied() {
        if let Some(mut mat) = materials.get_mut(id) {
            mat.base_color_texture = Some(map.clone());
            if mat.emissive_texture.is_some() {
                mat.emissive_texture = Some(em.clone());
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

/// Current palette texture of a kit material (for tests and debugging).
pub fn palette_of(materials: &Assets<StandardMaterial>, id: AssetId<StandardMaterial>) -> Option<Handle<Image>> {
    materials.get(id).and_then(|m| m.base_color_texture.clone())
}
