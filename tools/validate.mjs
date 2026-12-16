// Validates every GLB in a folder with the Khronos glTF validator. Exit 1 on any error/warning.
import fs from 'node:fs';
import path from 'node:path';
import validator from 'gltf-validator';

const dir = process.argv[2] ?? 'dist/models';
const files = fs.readdirSync(dir).filter(f => f.endsWith('.glb'));
let bad = 0;
for (const f of files) {
  const r = await validator.validateBytes(new Uint8Array(fs.readFileSync(path.join(dir, f))), {
    // Rigged figures: the skinned mesh sits under the identity root node that carries the asset's extras.
    severityOverrides: { NODE_SKINNED_MESH_NON_ROOT: 3 },
  });
  const { numErrors, numWarnings, messages } = r.issues;
  if (numErrors || numWarnings) {
    bad++;
    console.log(`✗ ${f}: ${numErrors} errors, ${numWarnings} warnings`);
    for (const m of messages.slice(0, 5)) console.log(`   ${m.code} ${m.pointer ?? ''} ${m.message}`);
  }
}
console.log(`${files.length} GLBs geprüft, ${bad} mit Problemen`);
process.exit(bad ? 1 : 0);
