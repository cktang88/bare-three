// Resolve a bare ESM specifier ("three/webgpu", "tsx/esm/api") from a project root to a file URL, honouring
// package.json "exports" with the "import" condition. Needed because require.resolve picks the CJS build of
// three (a second copy of the library) and import.meta.resolve(spec, parent) is still flagged in Node 22.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

function pick(target) {
  if (typeof target === 'string') return target;
  if (Array.isArray(target)) { for (const t of target) { const r = pick(t); if (r) return r; } return null; }
  if (target && typeof target === 'object') for (const k of ['import', 'module', 'node', 'default']) if (k in target) { const r = pick(target[k]); if (r) return r; }
  return null;
}

/** @returns {string|null} file:// URL, or null when the package is not installed under root. */
export function resolveFrom(root, spec) {
  const parts = spec.split('/');
  const name = spec.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0];
  const sub = '.' + spec.slice(name.length);
  for (let dir = path.resolve(root); ; dir = path.dirname(dir)) {
    const pkgDir = path.join(dir, 'node_modules', name), pj = path.join(pkgDir, 'package.json');
    if (fs.existsSync(pj)) {
      const pkg = JSON.parse(fs.readFileSync(pj, 'utf8'));
      let rel = null;
      if (pkg.exports) {
        const ex = typeof pkg.exports === 'string' || Array.isArray(pkg.exports) || !Object.keys(pkg.exports).some((k) => k.startsWith('.')) ? { '.': pkg.exports } : pkg.exports;
        if (ex[sub]) rel = pick(ex[sub]);
        else for (const [k, v] of Object.entries(ex)) if (k.endsWith('*') && sub.startsWith(k.slice(0, -1))) { rel = pick(v)?.replace('*', sub.slice(k.length - 1)); break; }
      } else rel = sub === '.' ? (pkg.module || pkg.main || 'index.js') : sub;
      return rel ? pathToFileURL(path.join(pkgDir, rel)).href : null;
    }
    if (path.dirname(dir) === dir) return null;
  }
}

/** three namespaces -> the file URL they were imported from, so addons (examples/jsm) load against the same copy. */
export const threeURLs = new WeakMap();
/** import(resolveFrom(root, spec) ?? spec) and remember where that three came from. */
export async function importThree(root, spec) {
  const url = resolveFrom(root, spec);
  const ns = await import(url ?? spec);
  threeURLs.set(ns, url ?? import.meta.resolve(spec));
  return ns;
}
