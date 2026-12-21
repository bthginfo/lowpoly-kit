//! CI check: loads every catalog asset in Bevy (no window), verifies colliders and
//! that switching the colorway swaps the palette on every kit material.
//!
//! cargo run --release --example headless_check -- ../../dist
use std::time::Duration;

use bevy::app::ScheduleRunnerPlugin;
use bevy::prelude::*;
use bevy::gltf::GltfMaterialName;
use bevy_lowpoly_kit::*;

#[derive(Resource, Default)]
struct Check {
    spawned: bool,
    frames: u32,
    switched_at: Option<u32>,
}

fn main() -> AppExit {
    let dist = std::env::args().nth(1).unwrap_or_else(|| "../../dist".into());
    let dist = std::fs::canonicalize(&dist).expect("dist folder not found (run build.py first)");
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
        .init_resource::<Check>()
        .add_systems(Update, run_check)
        .run()
}

fn run_check(
    mut commands: Commands,
    mut check: ResMut<Check>,
    time: Res<Time<Real>>,
    kit: Option<Res<Kit>>,
    catalogs: Res<Assets<KitCatalog>>,
    server: Res<AssetServer>,
    materials: Res<Assets<StandardMaterial>>,
    assets: Query<(&KitAsset, Option<&ColliderInfo>, Has<KitReady>)>,
    mats: Query<(&MeshMaterial3d<StandardMaterial>, Option<&GltfMaterialName>)>,
    mut colorway: ResMut<Colorway>,
    rigged: Query<(&KitAsset, Option<&KitPlayer>), With<KitRig>>,
    players: Query<&AnimationPlayer>,
    mut exit: MessageWriter<AppExit>,
) {
    check.frames += 1;
    // wall clock, not frames: decoding the painted textures takes a while on a slow machine
    if time.elapsed_secs() > 120.0 {
        error!("timeout: not all assets became ready");
        exit.write(AppExit::error());
        return;
    }
    let Some(kit) = kit else { return };
    let Some(catalog) = catalogs.get(&kit.catalog) else { return };

    if !check.spawned {
        // LPK_CHECK_SHARD="i/n": check only every n-th asset (keeps memory low on small machines)
        let (shard, shards) = std::env::var("LPK_CHECK_SHARD").ok()
            .and_then(|s| { let (a, b) = s.split_once('/')?; Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)) })
            .unwrap_or((0, 1));
        for (i, a) in catalog.assets.iter().enumerate().filter(|(i, _)| i % shards == shard) {
            let (x, z) = ((i % 5) as f32 * 3.0, (i / 5) as f32 * 3.0);
            commands.spawn((KitAsset::new(a.id.clone()), Transform::from_xyz(x, 0.0, z)));
        }
        check.spawned = true;
        return;
    }

    let total = assets.iter().count();
    let ready = assets.iter().filter(|(_, _, r)| *r).count();
    if total == 0 || ready < total {
        return;
    }

    let palette_paths = || -> Vec<String> {
        mats.iter()
            // painted hero materials keep their own texture on purpose
            .filter(|(_, n)| !n.is_some_and(|n| n.0.starts_with("painted_")))
            .filter_map(|(m, _)| palette_of(&materials, m.0.id()))
            .filter_map(|h| server.get_path(h.id()).map(|p| p.to_string()))
            .collect()
    };

    match check.switched_at {
        None => {
            // colliders must match the catalog exactly
            for (asset, collider, _) in &assets {
                let entry = catalog.get(&asset.id).expect("asset in catalog");
                assert_eq!(entry.collider.as_ref(), collider, "collider mismatch for {}", asset.id);
            }
            let paths = palette_paths();
            assert!(!paths.is_empty(), "no kit materials found");
            assert!(paths.iter().all(|p| p.ends_with("summer.png")), "expected summer palette: {paths:?}");
            info!("{ready}/{total} assets ready, {} materials on summer palette", paths.len());
            colorway.0 = "autumn".into();
            check.switched_at = Some(check.frames);
        }
        Some(f) if check.frames > f + 2 => {
            let paths = palette_paths();
            assert!(paths.iter().all(|p| p.ends_with("autumn.png")), "expected autumn palette: {paths:?}");
            info!("colorway switch ok: {} materials now on autumn palette", paths.len());
            // rigged figures: player linked and a clip running
            let mut animated = 0;
            let mut missing = Vec::new();
            for (asset, player) in &rigged {
                match player.and_then(|p| players.get(p.0).ok()) {
                    Some(p) if p.playing_animations().count() > 0 => animated += 1,
                    _ => missing.push(asset.id.clone()),
                }
            }
            if !missing.is_empty() {
                if check.frames < f + 600 {
                    return;
                }
                panic!("{} rigged figures without a playing clip, e.g. {:?}", missing.len(), &missing[..missing.len().min(5)]);
            }
            let (shard, shards) = std::env::var("LPK_CHECK_SHARD").ok()
                .and_then(|s| { let (a, b) = s.split_once('/')?; Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)) })
                .unwrap_or((0, 1));
            let expected = catalog.assets.iter().enumerate().filter(|(i, a)| i % shards == shard && a.rig.is_some()).count();
            assert_eq!(animated, expected, "rigged figures");
            println!("HEADLESS CHECK PASSED: {total} assets, {} materials, {animated} animated assets", paths.len());
            exit.write(AppExit::Success);
        }
        _ => {}
    }
}
