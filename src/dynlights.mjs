// three's DynamicLighting addon (examples/jsm/lighting/DynamicLighting.js, r184+) for scenes with many lights.
//
// By default three's WebGPU backend compiles every light into every lit shader, so a scene with ~100 point lights
// gets ~4x bigger shaders that take ~4x longer to compile (lavapipe: ~400 ms per pipeline). DynamicLighting puts
// point/spot/directional/hemisphere lights without shadows into uniform arrays read in a loop: the shader no longer
// depends on how many lights there are, so a light set that changes from view to view causes no recompiles.
//
// Upstream bug, fixed here: in r184-r186, DynamicLightsNode.setupLightsNode() builds its list from the scene's
// lights only and drops builder.context.materialLightings, which the base LightsNode.setupLightsNode() merges in:
// the material's environment (IBL from scene.environment or material.envMap), light map, AO map and GI. Any scene
// with an environment map renders without its image-based light (3d-fps tideway, r186: mean 35/255 darker).
// r187 rewrote the method to call super.setupLightsNode(), which keeps them. The subclass below adds them back
// only when they are missing, so it is a no-op on r187+. With it, r186 output matches three's default lighting:
// bit-identical on the tideway hall, rounding-level elsewhere (the loop sums lights in another float order).
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';

const loaded = new WeakMap(); // THREE namespace -> Promise<class | null>

/**
 * @param {object} THREE three/webgpu namespace
 * @param {string|undefined} threeURL the file URL that namespace was imported from (see resolve.mjs threeURLs)
 * @returns {Promise<Function|null>} a Lighting class taking DynamicLighting's options, or null if unavailable
 */
export function loadDynamicLighting(THREE, threeURL) {
  if (!loaded.has(THREE)) loaded.set(THREE, load(THREE, threeURL).catch((e) => { console.warn('[bare-three] DynamicLighting unavailable:', e.message); return null; }));
  return loaded.get(THREE);
}

async function load(THREE, threeURL) {
  if (!threeURL) return null;
  const url = new URL('../examples/jsm/lighting/DynamicLighting.js', threeURL);
  const nodeURL = new URL('../examples/jsm/tsl/lighting/DynamicLightsNode.js', threeURL);
  if (!fs.existsSync(fileURLToPath(url)) || !fs.existsSync(fileURLToPath(nodeURL))) return null;
  // the addon imports 'three/webgpu' from its own package: make sure that is the copy the scene uses
  const ns = await import(new URL('./three.webgpu.js', threeURL).href).catch(() => null);
  if (ns?.WebGPURenderer !== THREE.WebGPURenderer) return null;
  const [{ DynamicLighting }, { default: DynamicLightsNode }] = await Promise.all([import(url.href), import(nodeURL.href)]);
  if (!DynamicLighting || !DynamicLightsNode) return null;

  class FixedDynamicLightsNode extends DynamicLightsNode {
    setupLightsNode(builder) {
      const nodes = super.setupLightsNode(builder);
      const extra = (builder.context.materialLightings ?? []).filter((n) => !nodes.includes(n));
      return extra.length ? [...extra, ...nodes] : nodes;
    }
  }
  return class BareDynamicLighting extends DynamicLighting {
    createNode(lights = []) { return new FixedDynamicLightsNode(this.options).setLights(lights); }
  };
}

const MAX_PROP = { PointLight: 'maxPointLights', SpotLight: 'maxSpotLights', DirectionalLight: 'maxDirectionalLights', HemisphereLight: 'maxHemisphereLights' };
const batchable = (l) => MAX_PROP[l.constructor.name] && !l.castShadow && !(l.isSpotLight && (l.map || l.colorNode));

/** Visible lights the addon would batch, per type. */
export function countBatchable(scene) {
  const n = { PointLight: 0, SpotLight: 0, DirectionalLight: 0, HemisphereLight: 0, total: 0 };
  scene.traverseVisible((o) => { if (o.isLight && batchable(o)) { n[o.constructor.name]++; n.total++; } });
  return n;
}

/**
 * The array sizes are baked into the shader, so pick powers of two (stable across views) that hold every light.
 * A scene whose node was built with smaller arrays gets a new node (the addon would otherwise drop the excess).
 */
export function fitCapacity(lighting, scene, counts) {
  let grow = false;
  for (const [type, prop] of Object.entries(MAX_PROP)) {
    const need = counts[type];
    if (need > lighting.options[prop]) { lighting.options[prop] = Math.min(1024, 2 ** Math.ceil(Math.log2(need))); grow = true; }
  }
  if (grow) lighting._nodes?.delete?.(scene);
}
