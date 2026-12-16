# lowpoly-kit

Eigene Low-Poly-Asset-Library. Jedes Modell ist ein **Rezept in Code**, kein fremdes Asset.
Der Generator erzeugt daraus standardkonforme GLBs (glTF 2.0), die in three.js, Bevy, Godot,
Unity (glTFast) und Blender laufen.

```
python3 build.py        # erzeugt dist/: models/*.glb, palettes/*.png, catalog.json
```

Einzige Abhängigkeiten: Python 3, numpy, Pillow. Kein Blender nötig.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `lpk/geo.py` | Mesh-Toolkit: box, cylinder, lathe, extrude, icosphere, move/rot/scale/jitter/paint |
| `lpk/palette.py` | 16-Farben-Palette (4×4) + Colorways (summer, autumn, winter) |
| `lpk/gltf.py` | GLB-Writer: flat shading, Palette-Textur, Emissive-Maske, `extras` |
| `recipes/*.py` | Rezepte, je ein `@asset(...)` mit Varianten (Seed + Parameter) |
| `viewer/index.html` | three.js-Vorschau mit Katalog, Szene und Colorway-Umschalter |

## Konventionen

- Y-up, 1 Einheit = 1 m, Ursprung = Mitte der Grundfläche (steht auf y = 0)
- Ein Material pro Modell; jede Fläche sampelt die Mitte einer Palettenzelle
- Farbvariante = anderes Paletten-PNG, gleiche UVs → funktioniert in jeder Engine
- Palettenindizes sind stabil, nie umsortieren (Assets referenzieren die Nummern)
- Feuer & Co. leuchten über `emissiveTexture` (Maske nur für Emissive-Zellen)
- Kollision steht in den Node-`extras` und in `catalog.json` (`box`, `cylinder` oder `null`)
- Gleicher Seed = exakt gleiches Modell (reproduzierbar, diffbar)

## Neues Asset

```python
@asset("stump", "nature", ["tree", "stump"], [{"seed": 30, "suffix": "a"}])
def stump(rng):
    trunk = cylinder(0.3, 0.26, 0.35, 7, C.BARK).jitter(rng, 0.02)
    top = trunk.paint(lambda n, c: C.WOOD_LIGHT if n[1] > 0.9 else None)
    return top
```

## In Engines nutzen

Den gebauten `dist/`-Ordner ins Projekt kopieren (oder ein Release-Zip entpacken).

**three.js** – `adapters/three/lowpoly-kit-three.js`

```js
import { loadKit } from './lowpoly-kit-three.js';
const kit = await loadKit('/lowpoly/');        // Ordner mit catalog.json
scene.add(await kit.spawn('pine_tall'));
await kit.setColorway('autumn');                // färbt alle gespawnten Assets um
kit.entry('crate_large').collider               // { shape: 'box', center, size }
```

**Bevy 0.20** – `adapters/bevy_lowpoly_kit` (`dist/` nach `assets/lowpoly/`)

```rust
app.add_plugins(LowpolyKitPlugin::new("lowpoly/catalog.json"));
commands.spawn((KitAsset::new("oak_b"), Transform::from_xyz(2.0, 0.0, 0.0)));
commands.insert_resource(Colorway::new("winter"));
```

Gespawnte Assets bekommen `ColliderInfo` (Box/Zylinder für avian, rapier o. ä.) und
`KitReady`, sobald sie geladen und eingefärbt sind.

```
cd adapters/bevy_lowpoly_kit
cargo run --example headless_check -- ../../dist                 # Test ohne Fenster
cargo run --example render_preview -- ../../dist out.png autumn  # Vorschaubild aus Bevy
```

**Godot / Unity / Blender:** GLB direkt importieren. Für Colorways die Albedo-Textur des
Materials gegen `palettes/<name>.png` tauschen.

## Prüfen (läuft in CI bei jedem Push)

- Build ist reproduzierbar (zweiter Build byte-identisch)
- alle GLBs fehler- und warnungsfrei im Khronos-`gltf-validator` (`npm run validate`)
- Bevy lädt alle Modelle headless, Collider stimmen, Colorway-Tausch greift

Release: Tag `v0.1.0` pushen → CI hängt `lowpoly-kit-v0.1.0.zip` + `catalog.json` an ein
GitHub-Release (zählt nicht gegen den Actions-Speicher).

## Offen

- Lizenz festlegen (`catalog.json` → `license`, aktuell `TBD`)
- `pull`-CLI für Offline-Builds (einzelne Kits ins Projekt holen)
- Godot-Addon
- mehr Kits
