// three.js adapter for lowpoly-kit. Needs `three` (and its GLTFLoader) as peer dependency.
//
//   import { loadKit } from './lowpoly-kit-three.js';
//   const kit = await loadKit('/lowpoly/');            // folder with catalog.json
//   scene.add(await kit.spawn('pine_tall'));           // Object3D, shadows on
//   await kit.setColorway('winter');                   // recolors every spawned asset
//   kit.entry('pine_tall').collider                    // { shape: 'cylinder', radius, height }
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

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

    get colorway() { return colorway; },
    async setColorway(name) {
      if (!catalog.palette.colorways[name]) throw new Error(`lowpoly-kit: unknown colorway '${name}'`);
      colorway = name;
      await paint(materials);
    },
  };
}
