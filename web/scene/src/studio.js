// The look of the drawings of the explanation: a light grey drone without outlines, very light
// rotor rings, and ghosts in one flat tint. Used by still.mjs and by the live view.
import * as THREE from "three";
import { buildDrone } from "./drone.js";

// The parts of buildDrone, by the colour they have there.
const SHADES = { 0x1b1f24: 0xaab1b9, 0x9aa3ad: 0xc6cbd1, 0x14171b: 0x848c96 };
const LIGHT = 0xe4e7ea;

// tint: the colour of a ghost; without it the light grey drone. rings: width of the rotor rings, m.
export function studioDrone(platform, { tint = null, rings = 0.0016, shadows = true } = {}) {
  const model = buildDrone(platform, { color: "#ffffff" });
  const set = (m, color, extra) => {
    m.color.set(color);
    Object.assign(m, extra);
    m.needsUpdate = true;
  };
  const thin = new THREE.TorusGeometry(platform === "hexarotor" ? 0.1428 : 0.0918, rings, 6, 160);
  model.group.traverse((o) => {
    const m = o.material;
    if (!m) return;
    if (m.isMeshStandardMaterial) {
      set(m, tint ?? SHADES[m.color.getHex()] ?? LIGHT, { roughness: 0.6, metalness: 0, transparent: false, opacity: 1, depthWrite: true });
    } else if (m.map) o.visible = false; // the blur disc: no fill
    else if (tint) o.visible = false; // the rings of a ghost would hide the drone
    else set(m, 0x8f98a3, { opacity: 0.4 }); // the rim: a very light ring
    o.castShadow = o.receiveShadow = !m.transparent && shadows;
    if (o.geometry?.type === "TorusGeometry") o.geometry = thin;
  });
  return { ...model, dispose: () => (model.dispose(), thin.dispose()) };
}

// A ghost seen through as a whole, not part over part: its depth first, then its colour once.
export function seeThrough(model, opacity) {
  const depth = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
  const solid = [];
  model.group.traverse((o) => o.isMesh && o.visible && solid.push(o));
  for (const o of solid) {
    const first = new THREE.Mesh(o.geometry, depth);
    first.renderOrder = 1;
    o.add(first);
    o.renderOrder = 2;
    o.castShadow = false;
    Object.assign(o.material, { transparent: true, opacity, depthWrite: false, depthFunc: THREE.LessEqualDepth });
    o.material.needsUpdate = true;
  }
  return { ...model, dispose: () => (model.dispose(), depth.dispose()) };
}

export function studioLights() {
  const sun = new THREE.DirectionalLight(0xffffff, 1.8);
  sun.position.set(1.2, -0.9, 2.6);
  return { sky: new THREE.HemisphereLight(0xffffff, 0x69727d, 1.9), sun };
}
