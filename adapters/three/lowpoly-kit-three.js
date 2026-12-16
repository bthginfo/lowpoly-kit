// three.js adapter for lowpoly-kit. Needs `three` (and its GLTFLoader) as peer dependency.
//
//   import { loadKit } from './lowpoly-kit-three.js';
//   const kit = await loadKit('/lowpoly/');            // folder with catalog.json
//   scene.add(await kit.spawn('pine_tall'));           // Object3D, shadows on
//   await kit.setColorway('winter');                   // recolors every spawned asset
//   kit.entry('pine_tall').collider                    // { shape: 'cylinder', radius, height }
//   scene.add(await kit.buildTerrain(mapText));        // autotiled terrain (see parseTerrain)
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { parseTerrain, resolveTerrain } from './lowpoly-kit-terrain.js';

export { parseTerrain, resolveTerrain };

export async function loadKit(base = './', { fetchGlb } = {}) {
  if (!base.endsWith('/')) base += '/';
  const catalog = await (await fetch(base + 'catalog.json')).json();
  const loader = new GLTFLoader();
  const textures = new THREE.TextureLoader();
  const byId = new Map(catalog.assets.map(a => [a.id, a]));
  const gltfCache = new Map();
  const texCache = new Map();
  const materials = new Set();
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

  async function paint(mats) {
    const map = await tex(catalog.palette.colorways[colorway]);
    const em = await tex(catalog.palette.emissive[colorway]);
    for (const m of mats) {
      m.map = map;
      if (m.emissiveMap) m.emissiveMap = em;
      m.needsUpdate = true;
    }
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

  return {
    catalog,
    entry: id => byId.get(id),
    ids: () => [...byId.keys()],

    /** Clone of the asset as an Object3D (materials shared per asset). */
    async spawn(id, { shadows = true } = {}) {
      const entry = byId.get(id);
      if (!entry) throw new Error(`lowpoly-kit: unknown asset '${id}'`);
      const root = (await gltf(entry)).scene.clone(true);
      const mats = [];
      root.traverse(o => {
        if (!o.isMesh) return;
        o.castShadow = o.receiveShadow = shadows;
        mats.push(o.material);
        materials.add(o.material);
      });
      root.userData.kit = entry;
      await paint(mats);
      return root;
    },

    /** Autotiled terrain from map text (see parseTerrain). Returns a Group. */
    async buildTerrain(map, { shadows = true } = {}) {
      const grid = typeof map === 'string' ? parseTerrain(map) : map;
      const group = new THREE.Group();
      const T = catalog.terrain.conventions;
      const tiles = resolveTerrain(grid, catalog);
      await Promise.all(tiles.map(async t => {
        const o = await this.spawn(t.id, { shadows });
        o.position.set(t.cell[0] * T.tile_size, t.level * T.level_height, t.cell[1] * T.tile_size);
        o.rotation.y = t.rot * Math.PI / 2;
        o.userData.tile = t;
        group.add(o);
        if (t.prop) {
          const p = await this.spawn(t.prop.id, { shadows });
          p.position.copy(o.position); p.rotation.y = t.prop.rot * Math.PI / 2;
          group.add(p);
        }
      }));
      return group;
    },

    get colorway() { return colorway; },
    async setColorway(name) {
      if (!catalog.palette.colorways[name]) throw new Error(`lowpoly-kit: unknown colorway '${name}'`);
      colorway = name;
      await paint(materials);
    },
  };
}
