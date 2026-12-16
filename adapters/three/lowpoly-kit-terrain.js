// Terrain autotiling without any engine dependency (used by the three.js adapter, usable anywhere).
// ------------------------------------------------------------------ terrain ---
// Map text: one row per line, cells separated by spaces; each cell = level digit + kind:
//   .  ground   =  path   ~  water   b  water with bridge   ^  ramp   /  ramp with path
// Ramps rise towards their higher neighbor. Same rules as tools/terrain_map.py.
const DIRS = { N: [0, -1], E: [1, 0], S: [0, 1], W: [-1, 0] };
const ORDER = ['N', 'E', 'S', 'W'];
const OPP = { N: 'S', S: 'N', E: 'W', W: 'E' };
const NB8 = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]];
const RAMP_ROT = { N: 0, W: 1, S: 2, E: 3 };

export function parseTerrain(text) {
  return text.trim().split('\n').filter(l => l.trim())
    .map(l => l.trim().split(/\s+/).map(c => [Number(c[0]), c[1]]));
}

export function resolveTerrain(grid, catalog) {
  const H = grid.length, W = grid[0].length, auto = catalog.terrain.autotile;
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
  const out = [];
  for (let j = 0; j < H; j++) for (let i = 0; i < W; i++) {
    const [L, k] = grid[j][i], kind = kinds[i + ',' + j], p = { cell: [i, j], level: L, kind };
    if (kind === 'water') {
      let m = 0;
      NB8.forEach(([dx, dz], b) => { const n = cell(i + dx, j + dz); if (n && !'~b'.includes(n[1])) m |= 1 << b; });
      [p.id, p.rot] = auto.water.table[m];
      if (k === 'b') p.prop = { id: 'bridge', rot: bridgeAxis(i, j) === 'EW' ? 1 : 0 };
    } else if (kind === 'ramp') {
      const d = rampDir(i, j); p.id = k === '/' ? 'ramp_path' : 'ramp_grass'; p.rot = RAMP_ROT[d]; p.high = d;
    } else if (kind === 'cliff') {
      const [m, drop] = exposed(i, j);
      [p.id, p.rot] = auto['cliff' + Math.min(2, Math.max(1, drop))].table[m];
    } else if (kind === 'path') {
      const m = ORDER.reduce((a, d, b) => a | (pathLink(i, j, d) ? 1 << b : 0), 0);
      [p.id, p.rot] = auto.path.table[m];
    } else {
      p.id = 'ground_' + 'abc'[(i * 7 + j * 13) % 3]; p.rot = 0;
    }
    out.push(p);
  }
  return out;
}
