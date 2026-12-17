// three.js adapter for lowpoly-kit. Needs `three` (and its GLTFLoader) as peer dependency.
//
//   import { loadKit } from './lowpoly-kit-three.js';
//   const kit = await loadKit('/lowpoly/');                     // folder with catalog.json
//   scene.add(await kit.spawn('pine_tall'));                    // Object3D, shadows on
//   scene.add(await kit.spawn('rock_large', { biome: 'desert' }));  // biome palette per instance
//   await kit.setColorway('winter');                            // season: recolors, shows snow / autumn leaves
//   kit.entry('pine_tall').collider                             // { shape: 'cylinder', radius, height }
//   scene.add(await kit.buildTerrain(mapText));                 // autotiled terrain with biomes (+ buildings)
//   kit.spawn('bld_wall_window_ground', { biome: 'stone' })      // building pieces take a style palette
//   scene.add(await kit.buildRooms(roomMapText));               // interiors and dungeons
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import * as SkeletonUtils from 'three/addons/utils/SkeletonUtils.js';
import { parseTerrain, resolveTerrain, parseBuildings, resolveBuildings, parseRooms, resolveRooms, buildingInterior, interiorComponents } from './lowpoly-kit-terrain.js';

export { parseTerrain, resolveTerrain, parseBuildings, resolveBuildings, parseRooms, resolveRooms, buildingInterior, interiorComponents };

const LIQUID_DEFAULT = { alpha: 0.72, roughness: 0.15, emissive: 0 };

export async function loadKit(base = './', { fetchGlb } = {}) {
  if (!base.endsWith('/')) base += '/';
  const catalog = await (await fetch(base + 'catalog.json')).json();
  const loader = new GLTFLoader();
  const textures = new THREE.TextureLoader();
  const byId = new Map(catalog.assets.map(a => [a.id, a]));
  const gltfCache = new Map();
  const texCache = new Map();
  const clones = new Map();          // `${material.uuid}|${biome}` -> material
  const managed = new Map();         // material -> { biome, liquid }
  let colorway = 'summer';

  const tex = url => {
    if (!texCache.has(url)) {
      texCache.set(url, textures.loadAsync(base + url).then(t => {
        t.flipY = false; // glTF UV convention
        t.colorSpace = THREE.SRGBColorSpace;
        t.magFilter = t.minFilter = THREE.NearestFilter;
        t.generateMipmaps = false;
        return t;
      }));
    }
    return texCache.get(url);
  };
  const paletteUrls = biome => {
    const b = biome && (catalog.biomes?.[biome] ?? catalog.styles?.[biome]);
    if (biome && !b) console.warn(`lowpoly-kit: unknown biome '${biome}'`);
    return b ? [b.palettes[colorway], b.emissive[colorway]]
      : [catalog.palette.colorways[colorway], catalog.palette.emissive[colorway]];
  };

  async function paint(mats) {
    await Promise.all([...mats].map(async m => {
      const { biome, liquid } = managed.get(m);
      const [mapUrl, emUrl] = paletteUrls(biome);
      const [map, em] = await Promise.all([tex(mapUrl), tex(emUrl)]);
      m.map = map;
      if (m.emissiveMap) m.emissiveMap = em;
      const seasons = catalog.palette.seasonal?.[m.name];      // season_snow, season_leaves
      if (seasons) m.visible = seasons.includes(colorway);
      if (liquid) {
        const l = catalog.biomes?.[biome]?.liquid ?? LIQUID_DEFAULT;
        m.opacity = l.alpha; m.transparent = l.alpha < 1; m.depthWrite = l.alpha >= 1;
        m.roughness = l.roughness;
        m.emissiveMap = l.emissive > 0 ? em : null;
        m.emissive.setScalar(l.emissive > 0 ? l.emissive : 0);
      }
      m.needsUpdate = true;
    }));
  }

  function materialFor(src, biome, liquid) {
    const key = `${src.uuid}|${biome ?? ''}`;
    if (!clones.has(key)) {
      const m = src.clone();
      clones.set(key, m);
      managed.set(m, { biome, liquid });
    }
    return clones.get(key);
  }

  async function gltf(entry) {
    if (!gltfCache.has(entry.id)) {
      const p = fetchGlb
        ? fetchGlb(entry).then(buf => loader.parseAsync(buf, base))
        : loader.loadAsync(base + entry.file);
      gltfCache.set(entry.id, p);
    }
    return gltfCache.get(entry.id);
  }

  const mixers = new Set();
  const ambient = new Set();
  let glow = 1, wind = 1;
  const kit = {
    catalog,
    entry: id => byId.get(id),
    ids: () => [...byId.keys()],
    biomes: () => Object.keys(catalog.biomes ?? {}),

    /** Clone of the asset as an Object3D. biome: palette for this instance; fringe: neighbor
     *  biome for transition tiles (material "palette_fringe"). */
    async spawn(id, { shadows = true, biome = null, fringe = null, animate = true } = {}) {
      const entry = byId.get(id);
      if (!entry) throw new Error(`lowpoly-kit: unknown asset '${id}'`);
      const g = await gltf(entry);
      const root = entry.rig?.joints?.length ? SkeletonUtils.clone(g.scene) : g.scene.clone(true);
      if (g.animations.length) { root.userData.clips = g.animations; }
      const mats = new Set();
      root.traverse(o => {
        if (!o.isMesh) return;
        if (o.isSkinnedMesh) o.frustumCulled = false;
        const name = o.material.name;
        o.castShadow = shadows && name !== 'water';
        o.receiveShadow = shadows;
        if (name.startsWith('painted_')) return;      // hero parts keep their own painted texture
        const b = name === 'palette_fringe' ? (fringe ?? biome) : biome;
        o.material = materialFor(o.material, b, name === 'water');
        mats.add(o.material);
      });
      root.userData.kit = entry;
      root.userData.biome = biome;
      await paint(mats);
      // ambient loops (wind, flames, water waves, sails) start on their own, at a random phase
      const auto = entry.rig?.autoplay;
      if (animate && auto) {
        const a = kit.play(root, auto, { fade: 0 });
        if (a) { a.time = Math.random() * a.getClip().duration; a.timeScale = wind; ambient.add(a); }
      }
      return root;
    },

    /** Play an animation clip (figures: idle, walk, run, attack, block, cast ...; props: ambient).
     *  Cross-fades from the current clip. Clips in entry.rig.once play once and hold their last pose.
     *  Call kit.update(dt) every frame. */
    play(obj, name, { fade = 0.2, speed = 1, once = false } = {}) {
      const clip = obj.userData.clips?.find(c => c.name === name);
      if (!clip) return null;
      if (!obj.userData.mixer) { obj.userData.mixer = new THREE.AnimationMixer(obj); mixers.add(obj.userData.mixer); }
      const action = obj.userData.mixer.clipAction(clip);
      action.reset(); action.timeScale = speed;
      if (once || obj.userData.kit?.rig?.once?.includes(name)) { action.setLoop(THREE.LoopOnce, 1); action.clampWhenFinished = true; }
      else action.setLoop(THREE.LoopRepeat, Infinity);
      const prev = obj.userData.action;
      action.play();
      if (prev && prev !== action) { if (fade > 0) prev.crossFadeTo(action, fade, false); else prev.stop(); }
      obj.userData.action = action;
      return action;
    },

    /** Advance all playing animations. */
    update(dt) { for (const m of mixers) m.update(dt); return mixers.size > 0; },

    /** Autotiled terrain (+ buildings after a '---' line) from map text. Returns a Group. */
    async buildTerrain(map, { shadows = true } = {}) {
      const grid = typeof map === 'string' ? parseTerrain(map) : map;
      const bgrid = typeof map === 'string' ? parseBuildings(map) : null;
      const group = new THREE.Group();
      const T = catalog.terrain.conventions;
      const tiles = resolveTerrain(grid, catalog);
      await Promise.all(tiles.map(async t => {
        const o = await kit.spawn(t.id, { shadows, biome: t.biome, fringe: t.fringe });
        o.position.set(t.cell[0] * T.tile_size, t.level * T.level_height, t.cell[1] * T.tile_size);
        o.rotation.y = t.rot * Math.PI / 2;
        o.userData.tile = t;
        group.add(o);
        if (t.prop) {
          const p = await kit.spawn(t.prop.id, { shadows, biome: t.biome });
          p.position.copy(o.position); p.rotation.y = t.prop.rot * Math.PI / 2;
          group.add(p);
        }
      }));
      await Promise.all(resolveBuildings(bgrid, grid, catalog).map(async p => {
        const o = await kit.spawn(p.id, { shadows, biome: p.style });
        o.position.set(...p.pos); o.rotation.y = p.rot * Math.PI / 2;
        o.userData.piece = p;
        group.add(o);
      }));
      return group;
    },

    /** Interior / dungeon from a room map. ceilings: also place ceiling tiles (off for top-down views). */
    async buildRooms(text, { shadows = true, ceilings = false } = {}) {
      const group = new THREE.Group();
      await Promise.all(resolveRooms(parseRooms(text), catalog).filter(p => ceilings || !p.id.endsWith('_ceiling')).map(async p => {
        const o = await kit.spawn(p.id, { shadows, biome: p.theme });
        o.position.set(...p.pos); o.rotation.y = p.rot * Math.PI / 2;
        o.userData.piece = p;
        group.add(o);
      }));
      return group;
    },

    get colorway() { return colorway; },
    async setColorway(name) {
      if (!catalog.palette.colorways[name]) throw new Error(`lowpoly-kit: unknown colorway '${name}'`);
      colorway = name;
      await paint(managed.keys());
      kit.setGlow(glow);
    },

    /** Brightness of everything that glows (fire, lamps, lava, magic): 1 = day, ~2.5 = night. */
    setGlow(k) {
      glow = k;
      for (const [m, { liquid }] of managed) if (m.emissiveMap && !liquid) { m.emissiveIntensity = k; }
    },

    /** Speed of the ambient loops (wind in plants, flames, waves, sails): 1 = calm, 2-3 = storm. */
    setWind(k) {
      wind = k;
      for (const a of ambient) a.timeScale = k;
    },
  };
  return kit;
}
