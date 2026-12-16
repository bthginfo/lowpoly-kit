//! Prints the autotile result for a map as JSON lines (cross-checked against Python in CI).
//!
//! cargo run --example resolve_map -- ../../dist/catalog.json ../../viewer/demo_map.txt
use bevy_lowpoly_kit::{parse_map, resolve, KitCatalog};

fn main() {
    let mut args = std::env::args().skip(1);
    let catalog: KitCatalog = serde_json::from_str(&std::fs::read_to_string(args.next().unwrap()).unwrap()).unwrap();
    let map = std::fs::read_to_string(args.next().unwrap()).unwrap();
    let info = catalog.terrain.as_ref().unwrap();
    if map.trim_start().starts_with("theme") {
        for p in bevy_lowpoly_kit::resolve_rooms(&bevy_lowpoly_kit::parse_rooms(&map), info) {
            let r = |v: f32| (v * 1000.0).round() / 1000.0;
            println!("[\"R\",\"{}\",[{},{},{}],{},\"{}\"]", p.id, r(p.pos[0]), r(p.pos[1]), r(p.pos[2]), p.rot, p.style);
        }
        return;
    }
    for t in resolve(&parse_map(&map), info, &catalog.biomes) {
        let prop = t.prop.map(|(id, r)| format!("{{\"id\":\"{id}\",\"rot\":{r}}}")).unwrap_or("null".into());
        let fringe = t.fringe.map(|b| format!("\"{b}\"")).unwrap_or("null".into());
        println!("[[{},{}],\"{}\",{},\"{}\",{},{}]", t.cell.0, t.cell.1, t.id, t.rot, t.biome, fringe, prop);
    }
    if let Some(b) = &catalog.building {
        for p in bevy_lowpoly_kit::resolve_buildings(&bevy_lowpoly_kit::parse_buildings(&map), &parse_map(&map), info, b, &catalog.styles) {
            let r = |v: f32| (v * 1000.0).round() / 1000.0;
            println!("[\"B\",\"{}\",[{},{},{}],{},\"{}\"]", p.id, r(p.pos[0]), r(p.pos[1]), r(p.pos[2]), p.rot, p.style);
        }
        let bg = bevy_lowpoly_kit::parse_buildings(&map);
        for (i, j) in bevy_lowpoly_kit::interior_components(&bg) {
            if let Some((text, (di, dj))) = bevy_lowpoly_kit::building_interior(&bg, i, j, &catalog.styles) {
                println!("[\"I\",{},{},{},{},{}]", i, j, serde_json::to_string(&text).unwrap(), di, dj);
            }
        }
    }
}
