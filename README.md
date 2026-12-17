# lowpoly-kit

Eigene Low-Poly-Asset-Library. Jedes Modell ist ein **Rezept in Code**, kein fremdes Asset.
Der Generator erzeugt daraus standardkonforme GLBs (glTF 2.0), die in three.js, Bevy, Godot,
Unity (glTFast) und Blender laufen.

```
python3 build.py        # erzeugt dist/: models/*.glb, palettes/*.png, catalog.json
```

Abhängigkeiten: Python 3 mit numpy, Pillow, shapely, triangle, contourpy, scipy (`pip install -r requirements.txt`). Kein Blender nötig.

## Aufbau

| Pfad | Inhalt |
|---|---|
| `lpk/geo.py` | Mesh-Toolkit: box, cylinder, lathe, extrude, icosphere, move/rot/scale/jitter/paint |
| `lpk/palette.py` | Gemeinsame Palette (16×16 Felder, 66 Farben) + Colorways (summer, autumn, winter) |
| `lpk/gltf.py` | GLB-Writer: flat shading (Hero-Teile weich), Palette-Textur, Emissive-Maske, `extras` |
| `recipes/*.py` | Rezepte, je ein `@asset(...)` mit Varianten (Seed + Parameter) |
| `lpk/walls.py`, `lpk/walls_world.py` | Wandteile aller Bauweisen |
| `lpk/building.py` | Dächer (Profile, Flachdächer), Böden, Gauben |
| `lpk/loft.py` | Ring-Loft-Kern: Superellipsen-Querschnitte zu Vierecks-Reihen, Schalen mit Dicke und Saum, konvexe Kleinteile, Gewichte über Gelenkfenster |
| `lpk/figure.py` | Menschen: Körper-Stationen, Kleidung mit Zugabe, Kopf mit Gesicht, Haare, Hüte, Rüstungen, Skelett |
| `lpk/creature.py` | Tiere und Kreaturen: Vierbeiner mit zweiteiligen Beinen, Vögel, Fische, Fledermaus, Spinne, Schleim |
| `viewer/index.html` | three.js-Vorschau: Gelände, Städte, Katalog nach Gruppen, Colorways |

## Gelände-Kit (Kacheln)

Alle Kacheln passen an jede Nachbarkachel, ohne Risse und ohne Stufen. Das prüft die CI auf
zufälligen Karten (`tools/check_seams.py`).

| Regel | Wert |
|---|---|
| Raster | 2 × 2 m pro Kachel, lokale Koordinaten −1…1 |
| Ebenen | 1 m pro Ebene, Kachel bei `y = Ebene × 1 m` platzieren |
| Oberseite | lokal `y = 0` (Rampen: 0 unten → 1 oben) |
| Norden | −Z |
| Rotation | `Ry(r × 90°)`, gegen den Uhrzeigersinn von oben (Ost wird Nord) |
| Wasserspiegel | `y = −0.28` (eigenes Material `water`, halbtransparent) |
| Kanten | feste Stützpunkte alle 0.5 m, keine Zufallsverschiebung auf Kanten |
| Ränder | Seitenwände 1 m tief → Kartenrand sieht aus wie ein Diorama |

**Kacheln:** `ground_a/b/c`, Wege (`path_end/straight/corner/t/cross/plaza`),
15 Ufer-/Wasserkacheln (`water_###`, decken alle 256 Nachbarschaften ab), Klippen 1, 2 und
3 m (`cliff{1,2,3}_edge/corner/ridge/end/pillar/flat`), Rampen (`ramp_grass`, `ramp_path`),
14 Biom-Übergänge (`fringe_###`).
**Deko:** Blumen, Schilf, Seerosen, Brücke (über eine Wasserkachel), Trittsteine.

**Autotiling:** `catalog.json → terrain.autotile` enthält für jedes Set die fertige Tabelle
`Maske → [Kachel-ID, Rotation]`. Fertige Auflöser gibt es für Python
(`tools/terrain_map.py`), JavaScript (`adapters/three/lowpoly-kit-terrain.js`) und Rust
(`bevy_lowpoly_kit::resolve`). Die CI prüft, dass alle drei identisch entscheiden.

**Kartenformat** (eine Zeile pro Reihe, Zellen mit Leerzeichen, Ziffer = Ebene):

```
0. 0. 0= 0.      .  Boden     =  Weg       ~  Wasser    b  Wasser mit Brücke
0. 1. 1/ 0.      ^  Rampe     /  Rampe mit Weg (steigt zum höheren Nachbarn)
0~ 0~ 0. 0.
```

Regeln, die der Auflöser anwendet: Erhöhte Zellen mit tieferem Nachbarn werden Klippen
(Tiefe = größter Höhenunterschied, max. 3). Wege verbinden sich mit Wegen gleicher Ebene,
mit den Enden einer Weg-Rampe und mit Brücken. Wasser hat Ufer zu jeder Nicht-Wasser-Zelle.
Plateaus nicht direkt an den Kartenrand legen, wenn der Rand als Diorama sichtbar ist.

## Biome

Ein Biom ist eine **Palette**, keine eigene Geometrie: Jede Kachel und jedes Deko-Teil kann
in jedem Biom gespawnt werden, die Engine tauscht nur die Textur (und setzt die Flüssigkeit).
Dadurch bleiben alle Kanten identisch, egal welches Biom daneben liegt.

| Biom | Buchstabe | Flüssigkeit | Priorität |
|---|---|---|---|
| Schnee | `s` | Eis (fast deckend, glatt) | 8 |
| Wald | `f` | dunkles Waldwasser | 7 |
| Sumpf | `w` | trübes Moorwasser | 6 |
| Wiese (Standard) | `m` | Wasser | 5 |
| Savanne | `a` | Wasser | 4 |
| Wüste | `d` | türkise Oase | 3 |
| Gebirge | `r` | Gletscherwasser | 2 |
| Vulkan | `v` | **Lava** (deckend, leuchtet) | 1 |
| Meer & Strand | `o` | Tiefsee | 0 |

Wiese, Wald und Savanne/Sumpf reagieren auf Jahreszeiten (`summer`, `autumn`, `winter`), die
anderen sehen ganzjährig gleich aus. Paletten: `palettes/<jahreszeit>_<biom>.png`, Flüssigkeit
und Leuchten: `catalog.json → biomes.<biom>.liquid`.

**Übergänge:** Grenzen zwei Biome auf gleicher Höhe aneinander, wächst das Biom mit höherer
Priorität mit einer welligen Kante in die Bodenkachel des anderen (`fringe_###`, 14 Formen,
zweites Material `palette_fringe`). Die Welle ist so gebaut, dass sie über jede Kachelkante
lückenlos weiterläuft (geprüft in `check_seams.py`). Grenzen an Wegen, Wasser und Klippen
bleiben gerade, und wo drei Biome an einer Kachel zusammenkommen, bekommt sie nur den
stärksten Übergang.

**Biom-Deko:** Kaktus, Kugelkaktus, Palme, Düne, Akazie, Farn, Baumstumpf, Baumstamm, toter
Baum, Felsnadel (auch verschneit), Geröll, Basaltsäulen, Lavafels (leuchtet), Eiskristalle,
verschneite Kiefer, Koralle, Seetang. Alle vorhandenen Modelle passen sich dem Biom an
(z. B. Steine werden in der Wüste zu Sandstein, Laub im Schnee weiß).

Im Kartenformat folgt das Biom als dritter Buchstabe: `0.d` Wüstenboden, `1=f` Waldweg auf
Ebene 1, `0~v` Lava, `0~o` Meer. Ohne Buchstabe gilt Wiese.

## Gebäude-Kit

Gebäude stehen auf demselben 2-m-Raster wie das Gelände und werden genauso per Tabelle
aufgelöst.

| Regel | Wert |
|---|---|
| Geschoss | 3 m = 3 Geländeebenen (Obergeschoss-Tür passt auf ein 3-m-Plateau) |
| Wände | auf den Zellkanten, 0,2 m dick, 1,7 m lang; Außenseite = −Z, Rotation N 0 · W 1 · S 2 · E 3 |
| Pfosten | auf den Zellecken, 0,3 × 0,3 m; `_top`-Variante unter dem Dach |
| Böden | füllen die Zelle (EG mit Dielen, OG mit Deckenbalken) |
| Dach | auf der obersten Etage + 0,14 m, Neigung 0,85 (≈ 40°), Überstand 0,35 m |

**Bauweisen.** Jeder Baustil gehört zu einer Bauweise mit eigener Geometrie (nicht nur
eigener Farbe):

| Bauweise | Stile | Merkmale |
|---|---|---|
| `timber` Fachwerk | `t` | Ständer, Riegel, Streben/Andreaskreuze, Stockwerksvorsprung mit Balkenköpfen, Bruchsteinsockel |
| `masonry` Stein | `s` | Quaderverband mit Farbstreuung, Rundbögen mit Keilsteinen, Gesimse, Eckquader |
| `log` Blockhaus | `l` | gestapelte Rundhölzer mit Überständen, Fensterrahmen aus Brettern, Steinsockel |
| `plaster` Putzbau | `a`, `w` | Putz mit Fleckenwaschung, Laibungen, Rundbogenfenster, Konsolen unter der Traufe |
| `oriental` Orient | `o`, `k` | dicker Putz, Spitzbögen mit Fliesenrahmen (Alfiz), Fliesenfries, Maschrabiyya-Erker, Gewürzläden |
| `asian` Ostasien | `j`, `c` | Holzrahmen auf Steinsockel, Shoji-Gitter, Pultdächer zwischen den Geschossen, Noren, Papierlaternen |
| `classical` Antike | `r`, `g` | Marmorquader, Gebälk mit Triglyphen, Giebelverdachungen, Säulen, Balustraden, Amphoren |
| `brick` Gründerzeit | `b`, `y` | Backsteinverband, Segmentbögen mit Schlussstein, Sprossenfenster, Ladenfronten mit Schild |
| `modern` Moderne | `n`, `u` | Putzfassade mit Fugen, große Verglasung, Vordächer, Glasbrüstungen, Klimageräte |
| `bamboo` Tropen | `p` | Bambusstangen auf Stelzen, Rollmatten, Perlenvorhang, Bambustreppe, Obststand |

**Wandtypen** (`bld_{bauweise}_wall_{typ}_{ground|upper}`): `plain`, `window`, `window2`,
`door`, `door_double`, `shop` (Schaufenster mit Markise und Auslage), `balcony` (nur OG).
Fenster haben Sprossen, Fensterbank, Läden; Türen Bretter, Beschläge und Stufe.
Der Auflöser wählt sie nach Lage: Türen auf den angegebenen Seiten, Läden und Balkone zur
Straße, sonst Fenster nach festem Muster.

**Ruinen:** Modifikator `x` (`2tx`). Ruinenzellen bekommen abgebrochene Mauerstücke
(`bld_{bauweise}_ruin_{a|b|c|tall}`), Stummelpfosten, einen Boden mit Schutt, hier und da
ein eingestürztes Dachstück (`roof_ruin_a/b`) und Trümmerhaufen. Intakte Nachbarn behandeln
Ruinen wie leere Zellen, also bekommt das Nachbarhaus dort eine Außenwand.

**Mauern** (eigene Zelle, verbinden sich wie Wege): `#` Burgmauer mit Zinnen und Wehrgang,
`%` Burgruine, `+` Gartenmauer mit Abdeckplatten und Kugeln, `!` Palisade. Dahinter Stil
und optional `G` (Tor, nur auf geraden Stücken) oder `T` (Rundturm, nur Burg):
`#s #sG #sT %s +t +tG !l`. Mauern verbinden sich auch mit angrenzenden Häusern.

**Dächer** bekommen Schindelreihen, Firstkappen und Gratbalken (eigenes Material
`palette_detail`) sowie Gauben an freien Seiten.

**Requisiten:** Schornstein, Wandlaterne (leuchtet), Blumenkasten, Brunnen, Marktstände
(Obst, Stoffe), Karren (Heu, Waren), Bank, Holzstapel, Laterne, Heuballen, Efeu, Trümmer
groß/klein, verkohlte Balken, Dachziegelscherben, kaputte Kiste.

**Dächer** werden aus einem einzigen Höhenfeld geschnitten
(`Neigung × min(Firsthöhe, Chebyshev-Abstand nach außen)`). Dadurch entstehen für jede
Grundform echte Walmdächer mit Graten, Kehlen und Firsten (L, T, U, Innenhof, diagonal
verbundene Häuser). Dachüberstände werden an Innenecken auf Gehrung geschnitten. Der Test
prüft auf Zufallsgebäuden, dass jede Dachfläche genau einmal bedeckt ist und überall exakt
die Feldhöhe hat.

**Baustile** sind Palettensätze wie die Biome (`catalog.json → styles`, mit Region, Epoche,
Bauweise und Dachprofil). Im Winter liegt auf jedem Dach Schnee.

| Stil | Buchstabe | Region | Epoche | Dach |
|---|---|---|---|---|
| Fachwerk, Stein, Holzhütte | `t` `s` `l` | Mitteleuropa, Norden | Mittelalter | Walm |
| Lehm, Mediterran | `a` `w` | Südwesten, Mittelmeer | Mittelalter | Walm |
| Orient, Kasbah | `o` `k` | Orient | Mittelalter | flach mit Zinnen |
| Japan, China | `j` `c` | Ostasien | Edo, Ming | geschwungen |
| Römisch, Griechisch | `r` `g` | Mittelmeer | Antike | Walm |
| Backstein, Klinker | `b` `y` | Mitteleuropa | Gründerzeit | Walm (Schiefer) |
| Modern, Beton | `n` `u` | überall | Moderne | flach mit Attika |
| Tropen | `p` | Tropen | zeitlos | Stroh |

**Dachprofile:** Alle Profile nutzen dasselbe Feld und dieselbe Maskentabelle; der Auflöser
hängt nur das Profil an die Kachel-ID (`roof_123` → `roof_curved_123`). `curved` ist unten flach
und oben steil, mit hochgezogenen Ecken. `thatch` ist steil und dick. `flat` und `flatc` sind
Flachdächer mit Attika bzw. Zinnen und Wasserspeiern. Benachbarte Zellen teilen sich ein Dach
nur bei gleichem Profil, Gauben gibt es nur auf Walmdächern.

**Wahrzeichen** sind fertige Einzelmodelle (`kit: landmark`, `extras.landmark` mit
Grundfläche in Zellen und empfohlenem Stil, Eingang nach +Z): Pagode, Torii, Pavillon,
Steinlaterne, Minarett, Kuppelbau, Beduinenzelt, Obelisk, Pyramide, Tempel, Säulenruine,
Windmühle, Kapelle, Wachturm, Leuchtturm, Fabrikschlot, Jurte, Tipi, Rundhütte, Pfahlhütte, Iglu.

`viewer/towns_map.txt` ist eine Beispielstadt mit allen Vierteln (im Viewer „Städte“).

**Kartenformat:** Nach dem Gelände folgt eine Zeile `---` und die Gebäudeebene in denselben
Maßen: `.` = nichts, sonst Geschosszahl + Stil + optionale Türseiten (+ `x` für Ruine)
oder ein Mauerzeichen (siehe oben).

```
0. 0. 0. 0.
0. 0. 0= 0.
---
. 2tS 1t .        2 Geschosse Fachwerk mit Tür nach Süden, daneben 1 Geschoss
. 2t  .  .
```

Wände entstehen überall, wo ein Nachbar weniger Geschosse hat. Unterschiedlich hohe
Teile eines Hauses sind erlaubt: Das niedrigere Dach läuft gegen die höhere Wand.

Auflöser: Python `resolve_buildings`, JavaScript `resolveBuildings` (in
`buildTerrain` eingebaut), Rust `resolve_buildings` (in `terrain_bundles` eingebaut).

## Räume: Innenräume und Dungeons

Eigenes Kartenformat auf demselben 2-m-Raster (`viewer/interior_map.txt`, `viewer/dungeon_map.txt`):

```
theme cozy              # Standardthema
room d hall             # Raum d bekommt ein anderes Thema
---
# # # # # #
# a< a A d #            # Buchstabe = Raum, Großbuchstabe = Türzelle
# a a a d~ #            # Zusatz: > Treppe runter, < Treppe hoch, ~ Wasserrinne, ! Falle
# # # # # #             # # = massiv
```

Weitere Ebenen folgen nach je einer weiteren `---`-Zeile (3 m höher, von unten nach oben).
Eine Treppe hoch (`<`) führt in die Ebene darüber, dort entsteht automatisch das Treppenloch
mit Geländer. Decken gibt es nur, wo darüber kein Raum liegt. Türen lassen sich zusätzlich
fest auf eine Seite legen: `aS` ist Raum a mit Tür nach Süden.

Der Auflöser setzt Böden (drei Varianten), Decken, Wände auf jeder Raumgrenze, Türen,
Treppen und Pfeiler. Wände schauen mit der verzierten Seite in den Raum, gewählt wird nach
festem Muster schlicht, Deko 1 oder Deko 2. Eine Türzelle bekommt Türen zu allen
Nachbarräumen. Grenzt sie an keinen anderen Raum, wird sie zum Ausgang. Python, JavaScript
(`kit.buildRooms`) und Rust (`room_bundles`) liefern dasselbe Ergebnis, die CI prüft das.

| Thema | Wände (schlicht / Deko 1 / Deko 2 / Tür) |
|---|---|
| `cozy` Stube | Holzvertäfelung und Putz / Fenster mit Vorhängen / Regal mit Krügen und Kräutern / Brettertür |
| `hall` Burghalle | Quader / Fackel / Banner mit Wappen / Bogentür mit Beschlägen |
| `riad` Orient | Zellige-Fliesen und Stuck / Nische mit Laterne / Maschrabiyya-Fenster / offener Spitzbogen mit Vorhang |
| `washitsu` Japan | Putzfelder mit Pfosten / Shoji-Fenster / Tokonoma mit Rolle und Ikebana / bemalte Fusuma |
| `loft` Moderne | Wand mit Sockelleiste / großes Fenster mit Jalousie / Wandregale und Bild / Zimmertür |
| `crypt` Gruft | Quader mit Rissen, Moos, Spinnweben / Grabnischen mit Schädeln / Fackel und Ketten / Eisengitter |
| `cave` Höhle | Felsbrocken, Tropfsteine / leuchtende Kristalle / Leuchtpilze / Grubenstempel mit Laterne |
| `sewer` Kanal | Backstein, Schleim / Abflussrohr mit Rinnsal / Leiter und Lampe / Gittertür |
| `temple` Tempelgrab | Sandstein mit Glyphen und Fries / Statuennische / Pfeillöcher (Falle) / halb offene Steinplatte |

**Häuser betreten:** `building_interior(bgrid, i, j)` (Python, JS `buildingInterior`, Rust
`building_interior`) erzeugt aus einem Haus der Stadtkarte die passende Raumkarte: gleicher
Grundriss, eine Ebene pro Geschoss, die Haustüren als Ausgänge, Treppen ins nächste Geschoss
und das Thema passend zum Baustil (Fachwerk wird Stube, Orient wird Riad, Japan wird Washitsu,
Moderne und Backstein werden Loft, Stein und Antike werden Halle). In der Vorschau: ein Haus
in „Städte“ antippen, dann „Betreten“; die Räume werden automatisch eingerichtet, die
Geschosse lassen sich einzeln ansehen.

**Möbel** (`kit: furniture`): Bett, Doppelbett, Tisch mit Gedeck, Stuhl, Hocker, Schrank,
Bücherregal, Vorratsregal, Truhe (zu/offen mit Gold), Kamin mit Feuer, Küchenbank, Tresen,
Teppiche, Kronleuchter, Kerzenständer, Rüstung, Topfpflanze, Schreibpult, Badezuber, dazu
Chabudai mit Kissen, Futon, Paravent, orientalische Sitzecke, Wasserpfeife, Sofa,
Couchtisch, Stehlampe, Kühlschrank.

**Dungeon** (`kit: dungeon`): Sarkophag, Sarg (zu/offen), Knochenhaufen, Schädel,
Spinnennetz, Käfig, Goldhaufen, Altar, Feuerschale, Hebel, Statue, Leuchtpilze,
Stalagmiten, Kristalle, Ratte, Schleimpfütze, Kistenstapel.

## Figuren: Menschen, Gegner, Tiere

Figuren und Tiere sind aus Ring-Lofts gebaut: Jeder Körperteil ist eine Folge gemessener
Querschnitte (Rumpf vom Schritt bis zum Hals, Arme von Schulter bis Handgelenk, Beine von Hüfte bis
Knöchel, Kopf aus 12 Ringen), verbunden durch gleichmäßige Vierecke. Dadurch liest sich die Fläche
als ruhige, gewollte Facettierung statt als Dreieckshaufen. Kleidung ist derselbe Querschnitt mit
Zugabe (Hemd 9 mm, Weste 18 mm, Jacke 22 mm) und hat an jedem offenen Ende einen Saum mit Dicke;
Haut unter Kleidung wird gar nicht erst gebaut. Gesichter haben eigene Kleinteile (Nase, Lider,
Augen mit Iris, Brauen, Lippen, Ohren), Haare, Bärte und Kapuzen sind Schalen über der Kopfform mit
Haaransatz und Strähnen, Hüte sind Drehkörper. Menschen haben etwa 4.500 bis 7.500 Dreiecke, Tiere
1.400 bis 1.800, Kleintiere 300 bis 1.500. Proportionen sind realistisch (1,78 m), Statur über
`bulk`, `belly`, `female`, `scale`, Gesichter über `nose`, `jaw`, `ears` (`pointy`), `tusks`.

Gewichte sind weich (zwei Gelenke pro Ecke, Überblendung nur in einem Fenster um das Gelenk), so
knicken Ellbogen und Knie in einem sauberen Band. Vierbeiner haben pro Bein ein zweites Gelenk
(`leg_fl_lo` …) für Knie und Sprunggelenk; Gang, Galopp und Schlaf beugen es mit.
Ursprung zwischen den Füßen, Blickrichtung +Z. Die Clips laufen auf der Stelle, bewegt wird die
Figur vom Spiel.

| Kit | Rig | Clips |
|---|---|---|
| `character` | `human` (16 Gelenke) | 27 Clips: idle, walk, run, sneak, work, wave, talk, cheer, dance, drink, interact, sit, sleep, jump · Kampf: combat_idle, attack (Hieb), attack_thrust (Stich), attack_heavy (beidhändig), kick, throw, shoot (Bogen), cast (Zauber), block, dodge, hit, die, die_forward |
| `enemy` | `human`, `blob`, `bat`, `spider` | wie Mensch · Schleim: idle, walk, attack, hit, die · Fledermaus: fly, attack, die · Spinne: idle, walk, attack, die |
| `animal` | `quadruped`, `bird`, `fish` | idle, walk, run, eat, attack, hit, die, sleep · idle, walk, peck, fly, die · idle, walk |

Clips in `rig.once` (Angriffe, Treffer, Tod, Sprung …) laufen einmal und halten die letzte Pose,
alle anderen loopen.

**Menschen** (`chr_*`, je 2 bis 4 Varianten mit Haut- und Haarfarben der Region):
Europa (Dorfbewohner, Bäuerin, Bauer, Schmied, Händler, Bäckerin, Wache, Ritter, Adlige, König,
Mönch, Barde, Kinder, Alter), Norden (Wikinger, Jägerin), Orient (Basarhändler, Nomade,
Dame im Schleier, Palastwache, Laternenverkäufer), Asien (Samurai, Kimono, Reisbauer,
Wandermönch, Gelehrter, Ninja), Antike (Legionär, Bürger in Toga, Bürgerin), Moderne
(Passanten, Bauarbeiter, Polizistin), Tropen (Fischer, Inselbewohnerin), Fantasy
(Abenteurerin, Zauberer, Entdecker).

**Gegner** (`enemy_*`): Skelett (Krieger, Schurke, König), Goblin, Goblin-Schamane, Ork,
Kultist, Mumie, Zombie, Schwarzer Ritter, Schleim (3 Farben), Fledermaus, Spinne (normal, riesig).

**Tiere** (`animal_*`): Hund, Hütehund, Katze, Schaf, Kuh, Pferd, Reitpferd, Schwein, Ziege,
Kamel, Yak (mit Glocken), Hirsch, Fuchs, Wolf, Bär, Eisbär, Hase, Wildschwein, Elefant, Huhn, Hahn, Ente, Krähe,
Möwe, Papagei, Fisch, Koi, Tropenfisch.

`catalog.json → characters` beschreibt Rigs, Clips und Laufgeschwindigkeiten (passend zur
Schrittlänge der Clips), jeder Eintrag hat `rig.clips` (Name → Sekunden) und
`character.{rig, role, region, height}`.

```js
const guard = await kit.spawn('chr_guard_a');
kit.play(guard, 'walk');               // Überblendung vom aktuellen Clip
renderer.setAnimationLoop(() => { kit.update(clock.getDelta()); renderer.render(scene, camera); });
```

```rust
commands.spawn((KitAsset::new("chr_guard_a"), KitAnimation::new("walk"), Transform::default()));
// Clip wechseln: KitAnimation ersetzen, der Adapter blendet über
```

Im Viewer laufen in Städten, Gelände, Innenräumen, betretenen Häusern und im Dungeon
Bewohner, Händler, Wachen, Tiere und Gegner herum; ein Tipp auf eine Figur zeigt ihre Clips.

## Animation der Welt

Nicht nur Figuren bewegen sich. Der Generator riggt passende Modelle automatisch und gibt ihnen
einen loopenden Clip `ambient` (`rig.autoplay`), den beide Adapter beim Spawnen selbst starten:

| Was | Wie |
|---|---|
| Wind | Kiefern, Eichen, Akazien, Palmen, Büsche, Totholz, Gras, Blumen, Farne, Schilf, Seetang: Krone neigt sich, Blattsektoren rascheln mit eigener Phase, Halme wiegen sich vom Boden aus |
| Feuer | jede Flamme (Lagerfeuer, Fackeln, Kamin, Kerzen, Kronleuchter, Feuerschalen) flackert einzeln |
| Wasser | Wasserflächen haben zwei Wellen-Morph-Targets; das Muster ist 2-m-periodisch und symmetrisch, deshalb laufen die Wellen nahtlos über Kachelgrenzen und gedrehte Kacheln |
| Mechanik | Windmühlenflügel drehen sich, Fahnen flattern |

Die Ruhepose ist das unveränderte Modell, Engines ohne Animation sehen also dasselbe wie vorher.
three.js: `kit.setWind(k)` ändert das Tempo aller Ambient-Loops (Sturm), `kit.setGlow(k)` die
Leuchtkraft von Feuer und Lampen (Nacht). Bevy: Ambient-Loops laufen automatisch,
`KitAnimation` überschreibt den Clip.

### Effekte (`kit: fx`)

| Loops (`ambient`) | Einmalig (`play`) |
|---|---|
| Regen, Starkregen, Schneefall, fallendes Laub (je 4 × 4 × 6 m, kachelbar), Wolke, Gewitterwolke, Rauch (hell/dunkel, auf Schornsteine), Feuer (klein/groß, mit Funken), Glühwürmchen, Magiekreis (blau/Feuer), Heilung, Zauberblitz (Projektil) | Hiebspur, Treffer, Explosion, Blitz, Spritzer, Staubwolke · statisch: Pfeil |

Im Viewer: Wetter (klar, Regen, Gewitter mit Blitzen, Schnee, Nebel) und Tageszeit (Tag, Abend,
Nacht) in der Leiste oben. Regen und Schnee folgen der Kamera, im Herbst fällt Laub, Sturm
beschleunigt den Wind, nachts leuchten Feuer und Lampen stärker. Schornsteine rauchen. In Städten,
Gelände und Dungeon kämpfen Paare gegeneinander (Angriffe, Block, Ausweichen, Treffer mit Hiebspur
und Trefferblitz).

## Jahreszeiten

Die Colorways `summer`, `autumn`, `winter` färben die Palette um. Zusätzlich hat jedes Modell
(außer Geländekacheln) zwei Overlay-Materialien, die der Generator aus seiner Geometrie ableitet:

| Material | sichtbar | Inhalt |
|---|---|---|
| `season_snow` | Winter | Schneehaube auf allen nach oben zeigenden Flächen: Dächer, Simse, Zinnen, Requisiten. Weich, leicht hügelig, mit überhängendem Rand. Auf Dachkacheln läuft der Schnee über die Zellgrenzen ohne Naht. |
| `season_leaves` | Herbst | Herabgefallene Blätter auf Dächern, Mauern, Wahrzeichen und Requisiten |

Welche Colorways ein Overlay zeigen, steht in `catalog.json → palette.seasonal`. Der
three.js-Adapter schaltet `material.visible` um, der Bevy-Adapter maskiert das Material aus.

## Details

Dächer bestehen aus einzelnen Ziegeln (Biberschwanz), Mönch-Nonne-Ziegeln (Ostasien) oder
Strohbündeln mit ausgefranster Traufe. Die Ziegel sind an festen Weltpositionen geschnitten
und reihenweise versetzt, deshalb läuft das Muster über Kachelgrenzen weiter. Putzwände haben
Abplatzer mit Ziegeln darunter, Risse und Regenschlieren, Sockel haben Moos und Grasbüschel.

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

Gelände in Bevy: `catalog.terrain_bundles(map_text)` liefert `(KitAsset, Transform)` für
jede Kachel und jedes Deko-Teil; in three.js `await kit.buildTerrain(map_text)`.
Biom oder Baustil pro Objekt: Bevy `KitAsset::new("rock_large").biome("desert")`, three.js
`kit.spawn('rock_large', { biome: 'desert' })`, Gebäudeteile genauso mit `'stone'`, `'timber'` usw.

**Godot / Unity / Blender:** GLB direkt importieren. Für Colorways die Albedo-Textur des
Materials gegen `palettes/<name>.png` tauschen.

## Prüfen (läuft in CI bei jedem Push)

- Build ist reproduzierbar (zweiter Build byte-identisch)
- alle GLBs fehler- und warnungsfrei im Khronos-`gltf-validator` (`npm run validate`)
- Gelände-Nähte und Biom-Übergänge auf 60 zufälligen Karten + Demo-Welt, Dachabdeckung und -höhe auf zufälligen Gebäuden (`tools/check_seams.py`)
- Gelände- und Gebäude-Auflösung identisch in Python, JavaScript und Rust (`tools/check_autotile.py`)
- Bevy lädt alle Modelle headless, Collider stimmen, Colorway-Tausch greift, jedes animierte Asset spielt einen Clip

Release: Tag `v0.1.0` pushen → CI hängt `lowpoly-kit-v0.1.0.zip` + `catalog.json` an ein
GitHub-Release (zählt nicht gegen den Actions-Speicher).

## Offen

- Lizenz festlegen (`catalog.json` → `license`, aktuell `TBD`)
- `pull`-CLI für Offline-Builds (einzelne Kits ins Projekt holen)
- Godot-Addon
- mehr Kits

### Hero-Modelle: verschmelzen und reduzieren (ab 0.15)

Stilisierte Hero-Modelle wie der Yak werden erst aus Einzelteilen gebaut (Fell-Lagen, Büschel, Bart),
dann verschmilzt `lpk/fuse.py` mit **Blender als Python-Modul** (`bpy`) alles zu einer geschlossenen
Form (Voxel-Remesh) und reduziert sie auf ein Dreiecksbudget (Decimate). Das ergibt die großen,
unregelmäßigen Facetten von gesculpteten und dann reduzierten Modellen. Gelenkgewichte werden danach
neu berechnet. Ohne `bpy` läuft der Build trotzdem, die Hero-Teile bleiben dann unverschmolzen.

### Gemalte Oberfläche für alle Modelle (ab 0.17)

- **Alle Modelle** außer Gelände und Effekten bekommen beim Schreiben eine gemalte Oberfläche in die
  Eckfarben: Mulden etwas kühler, vom Hauptlicht (oben vorne links) abgewandte Flächen zart
  lavendelblau, leichte Helligkeitsunterschiede pro Fläche. Offene Kanten bleiben neutral, damit
  Module (Wände, Dächer) an den Stößen gleich aussehen. Biome und Jahreszeiten funktionieren weiter.
- **Figuren und Tiere** bekommen zusätzlich einen gemalten Texturatlas pro Modell (`painted_0`).
- **Zottelfell** (Schaf, Bär, Eisbär) wird wie beim Yak zu einer Masse verschmolzen.
- Der Bevy-Headless-Test läuft in Teilen: `LPK_CHECK_SHARD=i/n`.

### Gemalte Hero-Texturen (ab 0.16)

Hero-Teile können statt der gemeinsamen Palette eine eigene, im Code gemalte Textur bekommen
(`lpk/texbake.py`): Blender wickelt das Teil ab (Smart UV Project), dann wird jedes Texel aus der
Palettenfarbe der Fläche plus prozeduraler „Pinselarbeit“ an seiner 3D-Position gemalt – weiche
Flecken und Körnung, ein kühl-warmer Farbdrift im Fell, angelaufenes Gold mit blanken Kratzern,
hellere Streifen auf Horn und Huf. Dazu kommt eine passende Metall/Rauheit-Textur. Die Materialien
heißen `painted_*`; die Adapter (three.js, Bevy) lassen sie beim Biom-/Jahreszeitenwechsel unverändert.

### Stil-Details (ab 0.12)

- **Ambient Occlusion** wird pro Vertex gebacken und als `COLOR_0` gespeichert (Engines multiplizieren es automatisch). `LPK_NOAO=1` schaltet es ab.
- **Fell**: zottelige Tiere (Yak, Schaf, Bär, Eisbär) tragen ein Fell aus zwei versetzten Lagen facettierter Strähnen.
- **Fassaden-Baukasten** (`lpk/facade.py`): Mauerwerk mit Steinreihen, Ecksteine, Strebepfeiler, Schieferdächer, Rosette, Schallläden.
