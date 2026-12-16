// Terrain autotiling without any engine dependency (used by the three.js adapter, usable anywhere).
// ------------------------------------------------------------------ terrain ---
// Map text: one row per line, cells separated by spaces; each cell = level digit + kind:
//   .  ground   =  path   ~  water   b  water with bridge   ^  ramp   /  ramp with path
// optionally followed by a biome letter (catalog.biomes[*].letter, default meadow): 0.d 1=f 0~o
// Ramps rise towards their higher neighbor. Same rules as tools/terrain_map.py.
const DIRS = { N: [0, -1], E: [1, 0], S: [0, 1], W: [-1, 0] };
const ORDER = ['N', 'E', 'S', 'W'];
const OPP = { N: 'S', S: 'N', E: 'W', W: 'E' };
const NB8 = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]];
const RAMP_ROT = { N: 0, W: 1, S: 2, E: 3 };

// A map may continue with a line '---' and a building layer (see parseBuildings).
const terrainPart = text => text.split('\n---')[0];
const buildingPart = text => text.split('\n---')[1] ?? '';

export function parseTerrain(text) {
  return terrainPart(text).trim().split('\n').filter(l => l.trim())
    .map(l => l.trim().split(/\s+/).map(c => [Number(c[0]), c[1], c[2] || 'm']));
}

export function resolveTerrain(grid, catalog) {
  const H = grid.length, W = grid[0].length, auto = catalog.terrain.autotile, biomes = catalog.biomes;
  const byLetter = Object.fromEntries(Object.entries(biomes).map(([k, v]) => [v.letter, k]));
  const biomeOf = c => byLetter[c[2] || 'm'];
  const cell = (i, j) => (i >= 0 && i < W && j >= 0 && j < H) ? grid[j][i] : null;
  const nb = (i, j, d) => [i + DIRS[d][0], j + DIRS[d][1]];
  const rampDir = (i, j) => {
    const [L, k] = cell(i, j);
    let c = ORDER.filter(d => { const n = cell(...nb(i, j, d)); return n && n[0] === L + 1; });
    if (k === '/') { const p = c.filter(d => '=/'.includes(cell(...nb(i, j, d))[1])); if (p.length) c = p; }
    if (!c.length) throw new Error(`ramp at ${i},${j} has no higher neighbor`);
    return c[0];
  };
  const topToward = (i, j, d) => { const [L, k] = cell(i, j); return ('^/'.includes(k) && rampDir(i, j) === d) ? L + 1 : L; };
  const exposed = (i, j) => {
    const L = cell(i, j)[0]; let m = 0, drop = 0;
    ORDER.forEach((d, b) => {
      const [ni, nj] = nb(i, j, d); if (!cell(ni, nj)) return;
      const h = topToward(ni, nj, OPP[d]);
      if (h < L) { m |= 1 << b; drop = Math.max(drop, L - h); }
    });
    return [m, drop];
  };
  const bridgeAxis = (i, j) => {
    const e = cell(i + 1, j), w = cell(i - 1, j);
    return e && '=/'.includes(e[1]) && w && '=/'.includes(w[1]) ? 'EW' : 'NS';
  };
  const kinds = {};
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const k = grid[j][i][1];
    kinds[i + ',' + j] = '~b'.includes(k) ? 'water' : '^/'.includes(k) ? 'ramp'
      : exposed(i, j)[0] ? 'cliff' : k === '=' ? 'path' : 'ground';
  }
  const pathLink = (i, j, d) => {
    const L = grid[j][i][0], [ni, nj] = nb(i, j, d), n = cell(ni, nj);
    if (!n) return false;
    const nk = kinds[ni + ',' + nj];
    if (nk === 'path') return n[0] === L;
    if (nk === 'ramp' && n[1] === '/') {
      const rd = rampDir(ni, nj);
      if (n[0] === L && rd === d) return true;
      if (n[0] + 1 === L && rd === OPP[d]) return true;
    }
    if (n[1] === 'b' && n[0] === L) return (bridgeAxis(ni, nj) === 'EW') === 'EW'.includes(d);
    return false;
  };
  const fringe = (i, j) => {
    const L = grid[j][i][0], own = biomes[biomeOf(grid[j][i])].priority, cand = {};
    NB8.forEach(([dx, dz], b) => {
      const n = cell(i + dx, j + dz);
      if (!n || n[0] !== L || !['ground', 'path', 'cliff'].includes(kinds[(i + dx) + ',' + (j + dz)])) return;
      const nb = biomeOf(n);
      if (biomes[nb].priority > own) cand[nb] = (cand[nb] || 0) | (1 << b);
    });
    const keys = Object.keys(cand);
    if (!keys.length) return [null, 0];
    const best = keys.reduce((a, b) => biomes[b].priority > biomes[a].priority ? b : a);
    return [best, cand[best]];
  };
  const out = [];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const [L, k] = grid[j][i], kind = kinds[i + ',' + j];
    const p = { cell: [i, j], level: L, kind, biome: biomeOf(grid[j][i]) };
    if (kind === 'water') {
      let m = 0;
      NB8.forEach(([dx, dz], b) => { const n = cell(i + dx, j + dz); if (n && !'~b'.includes(n[1])) m |= 1 << b; });
      [p.id, p.rot] = auto.water.table[m];
      if (k === 'b') p.prop = { id: 'bridge', rot: bridgeAxis(i, j) === 'EW' ? 1 : 0 };
    } else if (kind === 'ramp') {
      const d = rampDir(i, j); p.id = k === '/' ? 'ramp_path' : 'ramp_grass'; p.rot = RAMP_ROT[d]; p.high = d;
    } else if (kind === 'cliff') {
      const [m, drop] = exposed(i, j);
      [p.id, p.rot] = auto['cliff' + Math.min(3, Math.max(1, drop))].table[m];
    } else if (kind === 'path') {
      const m = ORDER.reduce((a, d, b) => a | (pathLink(i, j, d) ? 1 << b : 0), 0);
      [p.id, p.rot] = auto.path.table[m];
    } else {
      const [fb, fm] = fringe(i, j);
      const [fid, fr] = fb ? auto.fringe.table[fm] : [null, 0];
      if (fid) { p.id = fid; p.rot = fr; p.fringe = fb; }
      else { p.id = 'ground_' + 'abc'[(i * 7 + j * 13) % 3]; p.rot = 0; }
    }
    out.push(p);
  }
  return out;
}


// ---------------------------------------------------------------- buildings ---
// Building layer: '.' none; building = storeys digit + style letter + modifiers (door sides NESW,
// x = ruined): 2t 1sS 3wNE 2tx. Free-standing wall = type (# castle, % castle ruin, + garden,
// ! palisade) + style letter + optional G (gate) / T (tower): #s #sG #sT +t !l.
const EDGE_ROT = { N: 0, W: 1, S: 2, E: 3 };
const FORT_TYPES = { '#': 'castle', '%': 'castle_ruin', '+': 'garden', '!': 'palisade' };

export function parseBuildings(text) {
  const t = buildingPart(text).trim();
  if (!t) return null;
  return t.split('\n').filter(l => l.trim()).map(l => l.trim().split(/\s+/).map(c => {
    if (c === '.') return null;
    if (FORT_TYPES[c[0]]) return ['f', FORT_TYPES[c[0]], c[1], c.slice(2)];
    return ['b', Number(c[0]), c[1], c.slice(2)];
  }));
}

const hash4 = (a, b, c, d) => (a * 7 + b * 13 + c * 5 + d * 11) % 10;

export function resolveBuildings(bgrid, tgrid, catalog) {
  if (!bgrid) return [];
  const styles = Object.fromEntries(Object.entries(catalog.styles).map(([k, v]) => [v.letter, k]));
  const famOf = Object.fromEntries(Object.entries(catalog.styles).map(([k, v]) => [k, v.family]));
  const profOf = Object.fromEntries(Object.entries(catalog.styles).map(([k, v]) => [k, v.roof || 'hip']));
  const conv = catalog.building.conventions, SH = conv.storey_height, TS = catalog.terrain.conventions.tile_size;
  const LH = catalog.terrain.conventions.level_height, roofTable = catalog.building.roof.table;
  const fortTables = catalog.building.fort.tables, roofY = conv.roof.y_offset;
  const H = bgrid.length, W = bgrid[0].length;
  const cell = (i, j) => (i >= 0 && i < W && j >= 0 && j < H) ? bgrid[j][i] : null;
  const bld = (i, j) => { const c = cell(i, j); return c && c[0] === 'b' ? c : null; };
  const intact = (i, j) => { const c = bld(i, j); return c && !c[3].includes('x') ? c[1] : 0; };
  const profile = (i, j) => { const c = bld(i, j); return c ? profOf[styles[c[2]]] : null; };
  const anyStoreys = (i, j) => { const c = bld(i, j); return c ? c[1] : 0; };
  const base = (i, j) => tgrid ? tgrid[j][i][0] * LH : 0;
  const pathAt = (i, j) => !!tgrid && i >= 0 && i < W && j >= 0 && j < H && '=/'.includes(tgrid[j][i][1]);
  const out = [], pillars = new Map();
  const add = (id, pos, rot, style, c) => out.push({ id, pos, rot, style, cell: c });
  const pkey = (x, z, k) => `${x},${z},${k}`;
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const c = cell(i, j);
    if (!c) continue;
    const y0 = base(i, j), cx = i * TS, cz = j * TS;
    if (c[0] === 'f') {
      const [, ftype, st, mods] = c, style = styles[st];
      let m = 0;
      ORDER.forEach((d, b) => { if (cell(i + DIRS[d][0], j + DIRS[d][1])) m |= 1 << b; });
      let id, rot;
      if (mods.includes('T') && ftype === 'castle') [id, rot] = fortTables.castle_tower[m];
      else if (mods.includes('G') && ftype !== 'castle_ruin' && (m === 5 || m === 10)) [id, rot] = [`fort_${ftype}_gate`, m === 5 ? 0 : 1];
      else [id, rot] = fortTables[ftype][m];
      add(id, [cx, y0, cz], rot, style, [i, j]);
      continue;
    }
    const [, n, st, mods] = c, style = styles[st], fam = famOf[style];
    const doors = [...mods].filter(d => 'NESW'.includes(d));
    if (mods.includes('x')) {
      add('bld_floor_ruin', [cx, y0, cz], 0, style, [i, j]);
      ORDER.forEach((d, si) => {
        const [dx, dz] = DIRS[d];
        if (anyStoreys(i + dx, j + dz)) return;
        const h = hash4(i, j, si, 0);
        const v = (n >= 2 ? ['a', 'b', 'tall'] : ['a', 'b', 'c'])[h % 3];
        add(`bld_${fam}_ruin_${v}`, [cx + dx * TS / 2, y0, cz + dz * TS / 2], EDGE_ROT[d], style, [i, j]);
        const [tx, tz] = [-dz, dx];
        for (const sg of [-1, 1]) {
          const key = pkey(2 * i + dx + sg * tx, 2 * j + dz + sg * tz, -1);
          if (!pillars.has(key)) pillars.set(key, [style, y0, fam]);
        }
      });
      if ((i + j) % 2 === 0) add('roof_ruin_' + ((i * 3 + j) % 4 < 2 ? 'a' : 'b'), [cx, y0, cz], (i + 2 * j) % 4, style, [i, j]);
      if ((i * 3 + j) % 3 === 0) add('rubble_large', [cx + 0.2, y0, cz - 0.1], (i + j) % 4, style, [i, j]);
      continue;
    }
    for (let k = 0; k < n; k++) {
      add(k === 0 ? 'bld_floor_ground' : 'bld_floor_upper', [cx, y0 + k * SH, cz], 0, style, [i, j]);
      ORDER.forEach((d, si) => {
        const [dx, dz] = DIRS[d];
        if (intact(i + dx, j + dz) > k) return;
        const h = hash4(i, j, si, k), facing = pathAt(i + dx, j + dz);
        let kind;
        if (k === 0) {
          if (doors.includes(d)) kind = (i * 3 + j) % 4 === 0 ? 'door_double' : 'door';
          else if (facing && h < 4) kind = 'shop';
          else if (h < 2) kind = 'plain';
          else if (h < 7) kind = 'window';
          else kind = 'window2';
        } else {
          if (facing && h < 3) kind = 'balcony';
          else if (h < 2) kind = 'plain';
          else if (h < 7) kind = 'window';
          else kind = 'window2';
        }
        add(`bld_${fam}_wall_${kind}_${k === 0 ? 'ground' : 'upper'}`, [cx + dx * TS / 2, y0 + k * SH, cz + dz * TS / 2], EDGE_ROT[d], style, [i, j]);
        const [tx, tz] = [-dz, dx];
        for (const sg of [-1, 1]) {
          const key = pkey(2 * i + dx + sg * tx, 2 * j + dz + sg * tz, k);
          if (!pillars.has(key)) pillars.set(key, [style, y0, fam]);
        }
      });
    }
    let m = 0;
    const prof = profOf[style];
    const same = (a, b) => intact(a, b) >= n && profile(a, b) === prof;
    NB8.forEach(([dx, dz], bit) => { if (same(i + dx, j + dz)) m |= 1 << bit; });
    let [rid, rr] = roofTable[m];
    if (prof !== 'hip') rid = `roof_${prof}_${rid.slice(5)}`;
    add(rid, [cx, y0 + n * SH + roofY, cz], rr, style, [i, j]);
    ORDER.forEach((d, si) => {
      const [dx, dz] = DIRS[d], [tx, tz] = [-dz, dx];
      if (prof === 'hip' && !same(i + dx, j + dz) && same(i + tx, j + tz) && same(i - tx, j - tz)
          && same(i - dx, j - dz) && (i * 5 + j * 3 + si) % 3 === 0)
        add('dormer', [cx + dx * TS / 2, y0 + n * SH + roofY, cz + dz * TS / 2], EDGE_ROT[d], style, [i, j]);
    });
  }
  const keys = [...pillars.keys()].map(k => k.split(',').map(Number))
    .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  for (const [vx, vz, k] of keys) {
    const [style, y0, fam] = pillars.get(pkey(vx, vz, k));
    const c = [Math.floor(vx / 2), Math.floor(vz / 2)];
    if (k < 0) {
      if (pillars.has(pkey(vx, vz, 0))) continue;
      out.push({ id: `bld_${fam}_ruin_pillar`, pos: [vx * TS / 2, y0, vz * TS / 2], rot: 0, style, cell: c });
      continue;
    }
    const top = pillars.has(pkey(vx, vz, k + 1)) ? '' : '_top';
    out.push({ id: `bld_${fam}_pillar_${k === 0 ? 'ground' : 'upper'}${top}`, pos: [vx * TS / 2, y0 + k * SH, vz * TS / 2], rot: 0, style, cell: c });
  }
  return out;
}

// ------------------------------------------------------------------- rooms
// Room maps (interiors, dungeons): header lines 'theme <name>' / 'room <letter> <name>', then
// '---' and a grid: '#' solid, a room letter (upper case = door cell) + optional feature
// ('>' stairs down, '<' stairs up, '~' water channel, '!' trap).
const ROOM_FEATURES = { '>': 'stairs_down', '<': 'stairs_up', '~': 'floor_water', '!': 'floor_trap' };
const FLOOR_VARIANT = ['a', 'a', 'a', 'b', 'a', 'c', 'a', 'b', 'a', 'a'];
const isAlpha = c => /[a-zA-Z]/.test(c);

export function parseRooms(text) {
  const chunks = [[]];
  for (const ln of text.split('\n')) {
    if (ln.trim() === '---') chunks.push([]); else chunks[chunks.length - 1].push(ln);
  }
  const head = chunks.length > 1 ? chunks[0] : [], bodies = chunks.length > 1 ? chunks.slice(1) : chunks;
  let def = 'crypt'; const themes = {};
  for (const ln of head) {
    const w = ln.trim().split(/\s+/);
    if (w.length === 2 && w[0] === 'theme') def = w[1];
    else if (w.length === 3 && w[0] === 'room') themes[w[1]] = w[2];
  }
  const levels = bodies.map(body => body.filter(l => l.trim()).map(l => l.trim().split(/\s+/).map(t => {
    const c = t[0];
    if (!isAlpha(c)) return null;
    const rest = t.slice(1);
    const feat = [...rest].find(ch => ROOM_FEATURES[ch]) ?? '';
    const sides = ORDER.filter(d => rest.includes(d)).join('');
    return [c.toLowerCase(), c !== c.toLowerCase(), feat, sides];
  })));
  return [def, themes, levels];
}

export function resolveRooms([def, themes, levels], catalog) {
  const TS = catalog.terrain.conventions.tile_size, SH = 3;
  const at = (k, i, j) => {
    const g = levels[k];
    return (g && j >= 0 && j < g.length && i >= 0 && i < g[j].length) ? g[j][i] : null;
  };
  const solidFirst = (k, i, j) => ORDER.find(d => !at(k, i + DIRS[d][0], j + DIRS[d][1]));
  const out = [];
  levels.forEach((grid, k) => {
    const y = k * SH, cell = (i, j) => at(k, i, j);
    const doors = new Set(), key = (i, j, d) => `${i},${j},${d}`;
    for (let j = 0; j < grid.length; j++) for (let i = 0; i < grid[j].length; i++) {
      const c = cell(i, j);
      if (!c) continue;
      const sides = [...c[3]];
      if (c[1]) {
        let other = ORDER.filter(d => { const n = cell(i + DIRS[d][0], j + DIRS[d][1]); return n && n[0] !== c[0]; });
        if (!other.length && !sides.length) other = ORDER.filter(d => !cell(i + DIRS[d][0], j + DIRS[d][1])).slice(0, 1);
        sides.push(...other);
      }
      for (const d of sides) { doors.add(key(i, j, d)); doors.add(key(i + DIRS[d][0], j + DIRS[d][1], OPP[d])); }
    }
    const pillars = new Map();
    for (let j = 0; j < grid.length; j++) for (let i = 0; i < grid[j].length; i++) {
      const c = cell(i, j);
      if (!c) continue;
      const th = themes[c[0]] ?? def, cx = i * TS, cz = j * TS, feat = ROOM_FEATURES[c[2]];
      const below = at(k - 1, i, j);
      let rot = 0, fid;
      if (below && below[2] === '<') { const sd = solidFirst(k - 1, i, j); fid = `room_${th}_floor_hole`; rot = sd ? EDGE_ROT[sd] : 0; }
      else if (feat === 'stairs_down' || feat === 'stairs_up') { const sd = solidFirst(k, i, j); rot = sd ? EDGE_ROT[sd] : 0; fid = `room_${th}_${feat}`; }
      else if (feat === 'floor_water') {
        const n = cell(i, j - 1), s = cell(i, j + 1);
        rot = ((n && n[2] === '~') || (s && s[2] === '~')) ? 0 : 1; fid = `room_${th}_floor_water`;
      } else if (feat === 'floor_trap') fid = `room_${th}_floor_trap`;
      else { fid = `room_${th}_floor_${FLOOR_VARIANT[hash4(i, j, k, 0)]}`; rot = (i * 3 + j * 5 + k) % 4; }
      out.push({ id: fid, pos: [cx, y, cz], rot, theme: th });
      if (!at(k + 1, i, j)) out.push({ id: `room_${th}_ceiling`, pos: [cx, y, cz], rot: 0, theme: th });
      ORDER.forEach((d, si) => {
        const [dx, dz] = DIRS[d], n = cell(i + dx, j + dz);
        if (n && n[0] === c[0]) return;
        if (n && n[0] < c[0]) return;
        let kind;
        if (doors.has(key(i, j, d))) kind = 'door';
        else { const h = hash4(i, j, si, 1 + k); kind = h < 6 ? 'plain' : h < 8 ? 'deco1' : 'deco2'; }
        out.push({ id: `room_${th}_wall_${kind}`, pos: [cx + dx * TS / 2, y, cz + dz * TS / 2], rot: EDGE_ROT[d], theme: th });
        const [tx, tz] = [-dz, dx];
        for (const sg of [-1, 1]) {
          const pk = `${2 * i + dx + sg * tx},${2 * j + dz + sg * tz}`;
          if (!pillars.has(pk)) pillars.set(pk, th);
        }
      });
    }
    const keys = [...pillars.keys()].map(q => q.split(',').map(Number)).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    for (const [vx, vz] of keys) {
      const th = pillars.get(`${vx},${vz}`);
      out.push({ id: `room_${th}_pillar`, pos: [vx * TS / 2, y, vz * TS / 2], rot: 0, theme: th });
    }
  });
  return out;
}

// ------------------------------------------------------- entering buildings
/** Room map text for the house containing building cell (i0, j0) of a town map: same footprint,
 *  one level per storey, the building's doors as exits, stairs to upper storeys.
 *  -> { text, offset: [di, dj] } (cell offset of the room map's column/row 0) or null. */
export function buildingInterior(bgrid, i0, j0, catalog) {
  const styles = Object.fromEntries(Object.entries(catalog.styles).map(([k, v]) => [v.letter, k]));
  const H = bgrid.length, W = bgrid[0].length;
  const bld = (i, j) => { const c = (i >= 0 && i < W && j >= 0 && j < H) ? bgrid[j][i] : null; return c && c[0] === 'b' && !c[3].includes('x') ? c : null; };
  const start = bld(i0, j0);
  if (!start) return null;
  const st = start[2], comp = new Set(), K = (i, j) => `${i},${j}`, todo = [[i0, j0]];
  while (todo.length) {
    const [i, j] = todo.pop();
    if (comp.has(K(i, j))) continue;
    comp.add(K(i, j));
    for (const d of ORDER) { const n = [i + DIRS[d][0], j + DIRS[d][1]], c = bld(...n); if (c && c[2] === st && !comp.has(K(...n))) todo.push(n); }
  }
  const cells0 = [...comp].map(q => q.split(',').map(Number));
  const ia = Math.min(...cells0.map(c => c[0])) - 1, ib = Math.max(...cells0.map(c => c[0])) + 1;
  const ja = Math.min(...cells0.map(c => c[1])) - 1, jb = Math.max(...cells0.map(c => c[1])) + 1;
  const theme = catalog.styles[styles[st]].interior ?? 'cozy';
  const top = Math.max(...cells0.map(([i, j]) => bld(i, j)[1]));
  const hasDoor = cells0.some(([i, j]) => ORDER.some(d => bld(i, j)[3].includes(d)));
  const rowMajor = (a, b) => a[1] - b[1] || a[0] - b[0];
  const first = [...cells0].sort(rowMajor)[0];
  const levels = []; let prev = null;
  for (let k = 0; k < top; k++) {
    const cells = new Set(cells0.filter(([i, j]) => bld(i, j)[1] > k).map(c => K(...c)));
    const up = cells0.filter(([i, j]) => bld(i, j)[1] > k + 1).sort(rowMajor);
    let stairs = null;
    if (up.length) {
      const solids = c => ORDER.filter(d => !cells.has(K(c[0] + DIRS[d][0], c[1] + DIRS[d][1]))).length;
      let cand = up.filter(c => !(prev && c[0] === prev[0] && c[1] === prev[1]) && !(k === 0 && ORDER.some(d => bld(...c)[3].includes(d))));
      const walled = cand.filter(c => solids(c) > 0);
      if (walled.length) cand = walled;
      for (const c of cand) if (!stairs || solids(c) > solids(stairs)) stairs = c;    // first best in row-major order
    }
    const rows = [];
    for (let j = ja; j <= jb; j++) {
      const row = [];
      for (let i = ia; i <= ib; i++) {
        if (!cells.has(K(i, j))) { row.push('#'); continue; }
        let tok = 'a';
        if (stairs && stairs[0] === i && stairs[1] === j) tok += '<';
        if (k === 0) {
          let sides = ORDER.filter(d => bld(i, j)[3].includes(d)).join('');
          if (!hasDoor && i === first[0] && j === first[1]) sides = ORDER.find(d => !cells.has(K(i + DIRS[d][0], j + DIRS[d][1])));
          tok += sides;
        }
        row.push(tok);
      }
      rows.push(row.join(' '));
    }
    levels.push(rows.join('\n'));
    prev = stairs;
  }
  return { text: `theme ${theme}\n` + levels.map(l => '---\n' + l + '\n').join(''), offset: [ia, ja] };
}

/** First cell (row-major) of every house (same-style component of intact building cells). */
export function interiorComponents(bgrid) {
  const H = bgrid.length, W = bgrid[0].length, seen = new Set(), firsts = [];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const c = bgrid[j][i];
    if (!c || c[0] !== 'b' || c[3].includes('x') || seen.has(`${i},${j}`)) continue;
    firsts.push([i, j]);
    const todo = [[i, j]];
    while (todo.length) {
      const [a, b] = todo.pop();
      if (seen.has(`${a},${b}`)) continue;
      seen.add(`${a},${b}`);
      for (const d of ORDER) {
        const n = [a + DIRS[d][0], b + DIRS[d][1]];
        if (n[0] < 0 || n[0] >= W || n[1] < 0 || n[1] >= H) continue;
        const cc = bgrid[n[1]][n[0]];
        if (cc && cc[0] === 'b' && !cc[3].includes('x') && cc[2] === c[2]) todo.push(n);
      }
    }
  }
  return firsts;
}
