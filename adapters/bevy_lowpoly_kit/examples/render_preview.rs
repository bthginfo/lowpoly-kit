//! Renders every catalog asset with Bevy (no window needed) and saves a PNG.
//!
//! cargo run --release --example render_preview -- ../../dist preview.png [colorway] [map.txt]
//! With a map file it renders the autotiled terrain (or a room map) instead of the asset grid;
//! with `figures` instead of a map it renders animated figures, each in a different clip.
use std::time::Duration;

use bevy::app::ScheduleRunnerPlugin;
use bevy::camera::RenderTarget;
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use bevy::render::view::screenshot::{save_to_disk, Screenshot};
use bevy_lowpoly_kit::*;

#[derive(Resource)]
struct Shot {
    target: Handle<Image>,
    out: String,
    spawned: bool,
    ready_frames: u32,
    shot_at: Option<u32>,
    frames: u32,
    map: Option<String>,
}

fn main() -> AppExit {
    let mut args = std::env::args().skip(1);
    let dist = std::fs::canonicalize(args.next().unwrap_or_else(|| "../../dist".into())).expect("dist");
    let out = args.next().unwrap_or_else(|| "preview.png".into());
    let colorway = args.next().unwrap_or_else(|| "summer".into());
    let map = args.next().map(|p| if p == "figures" { p } else { std::fs::read_to_string(p).expect("map file") });
    let cam = if map.as_deref() == Some("figures") { (Vec3::new(2.0, 3.2, 7.5), Vec3::new(0.0, 0.8, 0.0)) } else if map.is_some() { (Vec3::new(30.0, 24.0, 40.0), Vec3::new(15.0, 0.0, 12.0)) } else { (Vec3::new(0.0, 15.0, 21.0), Vec3::new(0.0, 0.8, 0.0)) };
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(AssetPlugin { file_path: dist.to_string_lossy().into(), ..default() })
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: bevy::window::ExitCondition::DontExit,
                    ..default()
                }),
        )
        .add_plugins(ScheduleRunnerPlugin::run_loop(Duration::from_millis(2)))
        .add_plugins(LowpolyKitPlugin::new("catalog.json"))
        .insert_resource(Colorway::new(colorway))
        .insert_resource(ClearColor(Color::srgb(0.87, 0.9, 0.94)))
        .insert_resource(GlobalAmbientLight { color: Color::srgb(0.9, 0.95, 1.0), brightness: 600.0, ..default() })
        .add_systems(Startup, move |mut commands: Commands, mut images: ResMut<Assets<Image>>,
                                   mut meshes: ResMut<Assets<Mesh>>,
                                   mut mats: ResMut<Assets<StandardMaterial>>| {
            let target = images.add(Image::new_target_texture(1280, 800, TextureFormat::Rgba8UnormSrgb, None));
            commands.spawn((
                Camera3d::default(),
                RenderTarget::from(target.clone()),
                Transform::from_translation(cam.0).looking_at(cam.1, Vec3::Y),
            ));
            commands.spawn((
                DirectionalLight { illuminance: 9000.0, shadow_maps_enabled: true, ..default() },
                Transform::from_xyz(12.0, 20.0, 9.0).looking_at(Vec3::ZERO, Vec3::Y),
            ));
            if map.is_none() || map.as_deref() == Some("figures") { commands.spawn((
            ));
            commands.spawn((
                Mesh3d(meshes.add(Circle::new(40.0))),
                MeshMaterial3d(mats.add(StandardMaterial {
                    base_color: Color::srgb(0.66, 0.75, 0.52), perceptual_roughness: 1.0, ..default()
                })),
                Transform::from_rotation(Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
            )); }
            commands.insert_resource(Shot { target, out: out.clone(), spawned: false, ready_frames: 0, shot_at: None, frames: 0, map: map.clone() });
        })
        .add_systems(Update, run)
        .run()
}

fn run(
    mut commands: Commands,
    mut shot: ResMut<Shot>,
    kit: Option<Res<Kit>>,
    catalogs: Res<Assets<KitCatalog>>,
    assets: Query<Has<KitReady>, With<KitAsset>>,
    mut exit: MessageWriter<AppExit>,
) {
    shot.frames += 1;
    if shot.frames > 5000 {
        exit.write(AppExit::error());
        return;
    }
    let Some(kit) = kit else { return };
    let Some(catalog) = catalogs.get(&kit.catalog) else { return };
    if !shot.spawned && shot.map.as_deref() == Some("figures") {
        let figs = [("chr_blacksmith_a", "work"), ("chr_guard_a", "walk"), ("chr_villager_f_a", "wave"), ("chr_knight_a", "attack"),
                    ("enemy_skeleton_warrior", "run"), ("animal_horse", "eat"), ("animal_dog", "walk"), ("chr_wizard_a", "idle")];
        for (i, (id, clip)) in figs.iter().enumerate() {
            commands.spawn((KitAsset::new(*id), KitAnimation::new(*clip),
                            Transform::from_xyz((i as f32 - 3.5) * 1.3, 0.0, 0.0).with_rotation(Quat::from_rotation_y(0.5))));
        }
        shot.spawned = true;
        return;
    }
    if !shot.spawned && shot.map.is_some() {
        let m = shot.map.as_deref().unwrap();
        let bundles = if m.trim_start().starts_with("theme") { catalog.room_bundles(m, false) } else { catalog.terrain_bundles(m) };
        for b in bundles {
            commands.spawn(b);
        }
        shot.spawned = true;
        return;
    }
    if !shot.spawned {
        for (i, a) in catalog.assets.iter().enumerate() {
            let (c, r) = ((i % 5) as f32, (i / 5) as f32);
            commands.spawn((
                KitAsset::new(a.id.clone()),
                Transform::from_xyz((c - 2.0) * 3.4, 0.0, (r - 2.0) * 3.4).with_rotation(Quat::from_rotation_y(-0.35)),
            ));
        }
        shot.spawned = true;
        return;
    }
    if assets.is_empty() || assets.iter().any(|r| !r) {
        return;
    }
    shot.ready_frames += 1;
    match shot.shot_at {
        None if shot.ready_frames > 45 => {
            commands.spawn(Screenshot::image(shot.target.clone())).observe(save_to_disk(shot.out.clone()));
            shot.shot_at = Some(shot.frames);
        }
        Some(f) if shot.frames > f + 60 => {
            println!("saved {}", shot.out);
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
