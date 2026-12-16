// Prints the JS autotile result for a map as JSON lines (cross-check).
import fs from 'node:fs';
import { parseTerrain, resolveTerrain, parseBuildings, resolveBuildings, parseRooms, resolveRooms, buildingInterior, interiorComponents } from '../adapters/three/lowpoly-kit-terrain.js';
const [catalogPath, mapPath] = process.argv.slice(2);
const cat = JSON.parse(fs.readFileSync(catalogPath, 'utf8'));
const textAll = fs.readFileSync(mapPath, 'utf8');
if (/^\s*theme\s/.test(textAll)) {
  for (const p of resolveRooms(parseRooms(textAll), cat))
    console.log(JSON.stringify(['R', p.id, p.pos.map(v => Math.round(v * 1000) / 1000), p.rot, p.theme]));
} else {
for (const p of resolveTerrain(parseTerrain(fs.readFileSync(mapPath, 'utf8')), cat))
  console.log(JSON.stringify([p.cell, p.id, p.rot, p.biome, p.fringe ?? null, p.prop ?? null]));
const text = fs.readFileSync(mapPath, 'utf8');
for (const p of resolveBuildings(parseBuildings(text), parseTerrain(text), cat))
  console.log(JSON.stringify(['B', p.id, p.pos.map(v => Math.round(v * 1000) / 1000), p.rot, p.style]));
  const bg = parseBuildings(text);
  if (bg) for (const [i, j] of interiorComponents(bg)) {
    const r = buildingInterior(bg, i, j, cat);
    if (r) console.log(JSON.stringify(['I', i, j, r.text, r.offset[0], r.offset[1]]));
  }
}
