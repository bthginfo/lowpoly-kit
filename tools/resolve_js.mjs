// Prints the JS autotile result for a map as JSON lines (cross-check).
import fs from 'node:fs';
import { parseTerrain, resolveTerrain, parseBuildings, resolveBuildings } from '../adapters/three/lowpoly-kit-terrain.js';
const [catalogPath, mapPath] = process.argv.slice(2);
const cat = JSON.parse(fs.readFileSync(catalogPath, 'utf8'));
for (const p of resolveTerrain(parseTerrain(fs.readFileSync(mapPath, 'utf8')), cat))
  console.log(JSON.stringify([p.cell, p.id, p.rot, p.biome, p.fringe ?? null, p.prop ?? null]));
const text = fs.readFileSync(mapPath, 'utf8');
for (const p of resolveBuildings(parseBuildings(text), parseTerrain(text), cat))
  console.log(JSON.stringify(['B', p.id, p.pos.map(v => Math.round(v * 1000) / 1000), p.rot, p.style]));
