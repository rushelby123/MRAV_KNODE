// Drone models built from simple shapes. The real one is solid (carbon, metal, coloured props);
// a ghost has the same shape, translucent in its colour, with its edges drawn.
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { PROP_RADIUS, rotorLayout } from "./geometry.js";

const Z = new THREE.Vector3(0, 0, 1);

// Geometry placed in the body frame. Cylinders are turned so that their axis is z.
function place(geometry, position, rotation) {
  if (rotation) geometry.applyQuaternion(rotation);
  geometry.translate(...position);
  return geometry;
}
const cylinder = (rTop, rBottom, h, n = 16) => new THREE.CylinderGeometry(rTop, rBottom, h, n).rotateX(Math.PI / 2);
const yaw = (a) => new THREE.Quaternion().setFromAxisAngle(Z, a);

// Rotate about the arm axis by the tilt angle.
function rotorQuaternion(rotor) {
  const arm = new THREE.Vector3(Math.cos(rotor.angle), Math.sin(rotor.angle), 0);
  return new THREE.Quaternion().setFromAxisAngle(arm, rotor.tilt);
}

function frameParts(platform) {
  const hexa = platform === "hexarotor";
  const s = hexa ? 1 : 0.6;
  const parts = { carbon: [], metal: [], shell: [] };
  // Central plates, electronics dome, battery below.
  if (hexa) {
    parts.carbon.push(place(cylinder(0.12, 0.12, 0.012, 6), [0, 0, 0.022]));
    parts.carbon.push(place(cylinder(0.12, 0.12, 0.012, 6), [0, 0, -0.022]));
    parts.shell.push(place(cylinder(0.05, 0.085, 0.055, 24), [0, 0, 0.055]));
    parts.metal.push(place(new THREE.BoxGeometry(0.16, 0.07, 0.05), [0, 0, -0.056]));
  } else {
    parts.carbon.push(place(new THREE.BoxGeometry(0.12, 0.075, 0.016), [0, 0, 0]));
    const dome = new THREE.SphereGeometry(0.045, 20, 10, 0, 2 * Math.PI, 0, Math.PI / 2).rotateX(Math.PI / 2).scale(1.3, 0.9, 0.7);
    parts.shell.push(place(dome, [0, 0, 0.008]));
    parts.metal.push(place(new THREE.BoxGeometry(0.075, 0.04, 0.028), [0, 0, -0.022]));
  }
  for (const rotor of rotorLayout(platform)) {
    const turn = yaw(rotor.angle);
    const [x, y] = rotor.pos;
    const length = Math.hypot(x, y);
    parts.carbon.push(place(new THREE.CylinderGeometry(0.014 * s, 0.014 * s, length, 10).rotateZ(-Math.PI / 2), [x / 2, y / 2, 0], turn));
    // Motor, tilted about the arm together with its rotor.
    const tilt = rotorQuaternion(rotor);
    const offset = (d) => new THREE.Vector3(0, 0, d).applyQuaternion(tilt).add(new THREE.Vector3(...rotor.pos)).toArray();
    parts.metal.push(place(cylinder(0.03 * s, 0.03 * s, 0.045 * s), offset(-0.012 * s), tilt));
    parts.carbon.push(place(cylinder(0.008 * s, 0.008 * s, 0.035 * s, 8), offset(0.015 * s), tilt));
    parts.carbon.push(place(new THREE.BoxGeometry(0.05 * s, 0.04 * s, 0.03 * s), [x * 0.94, y * 0.94, 0.002], turn));
  }
  // Landing gear: two skids and four legs.
  const drop = hexa ? 0.17 : 0.07;
  const half = hexa ? 0.16 : 0.07;
  for (const side of [-1, 1]) {
    parts.carbon.push(place(new THREE.CylinderGeometry(0.01 * s, 0.01 * s, half * 2.3, 8).rotateZ(-Math.PI / 2), [0, side * half, -drop]));
    for (const end of [-1, 1]) {
      const top = new THREE.Vector3(end * half * 0.45, side * half * 0.35, -0.015);
      const foot = new THREE.Vector3(end * half * 0.75, side * half, -drop);
      const leg = foot.clone().sub(top);
      const q = new THREE.Quaternion().setFromUnitVectors(Z, leg.clone().normalize());
      parts.carbon.push(place(cylinder(0.008 * s, 0.008 * s, leg.length(), 8), top.add(foot).multiplyScalar(0.5).toArray(), q));
    }
  }
  // Front marker.
  parts.shell.push(place(new THREE.ConeGeometry(0.02 * s, 0.06 * s, 12).rotateZ(-Math.PI / 2), [hexa ? 0.13 : 0.075, 0, 0.022 * s]));
  return Object.fromEntries(Object.entries(parts).map(([k, list]) => [k, mergeGeometries(list)]));
}

function bladeGeometry(radius) {
  const shape = new THREE.Shape();
  shape.moveTo(0, -0.008);
  shape.quadraticCurveTo(radius * 0.45, -radius * 0.16, radius, -0.005);
  shape.quadraticCurveTo(radius * 0.5, radius * 0.06, 0, 0.008);
  const one = new THREE.ShapeGeometry(shape, 6);
  const two = one.clone().rotateZ(Math.PI);
  return mergeGeometries([one, two]);
}

// Blur disc: a soft smear that turns slowly with the rotor, and a brighter rim.
function blurTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  const sweep = ctx.createConicGradient(0, 64, 64);
  [0.25, 0.9, 0.25, 0.9, 0.25].forEach((a, i) => sweep.addColorStop(i / 4, `rgba(255,255,255,${a})`));
  ctx.fillStyle = sweep;
  ctx.beginPath();
  ctx.arc(64, 64, 62, 0, 2 * Math.PI);
  ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,1)";
  ctx.lineWidth = 3;
  ctx.stroke();
  return new THREE.CanvasTexture(canvas);
}

export function buildDrone(platform, drone) {
  const ghost = !!drone.ghost;
  const color = new THREE.Color(drone.color);
  const group = new THREE.Group();
  const owned = [];
  const own = (x) => (owned.push(x), x);

  const ghostMaterial = ghost && own(new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.22, depthWrite: false }));
  const edgeMaterial = ghost && own(new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 }));
  const solid = (params) => (ghost ? ghostMaterial : own(new THREE.MeshStandardMaterial(params)));
  const materials = {
    carbon: solid({ color: 0x1b1f24, roughness: 0.42, metalness: 0.45 }),
    metal: solid({ color: 0x9aa3ad, roughness: 0.3, metalness: 0.9 }),
    shell: solid({ color, roughness: 0.25, metalness: 0.15 }),
  };

  for (const [name, geometry] of Object.entries(frameParts(platform))) {
    const mesh = new THREE.Mesh(own(geometry), materials[name]);
    mesh.castShadow = mesh.receiveShadow = !ghost;
    if (ghost) {
      mesh.renderOrder = 2;
      mesh.add(new THREE.LineSegments(own(new THREE.EdgesGeometry(geometry, 30)), edgeMaterial));
    }
    group.add(mesh);
  }

  const radius = PROP_RADIUS[platform];
  const blade = own(bladeGeometry(radius));
  const disc = own(new THREE.CircleGeometry(radius * 1.03, 40));
  const ring = own(new THREE.TorusGeometry(radius * 1.02, ghost ? 0.0035 : 0.0022, 4, 48));
  const smear = own(blurTexture());
  const ringMaterial = own(new THREE.MeshBasicMaterial({ color, transparent: true, opacity: ghost ? 0.95 : 0.7, depthWrite: false }));
  const bladeMaterial = own(
    new THREE.MeshStandardMaterial({ color: ghost ? color : 0x14171b, side: THREE.DoubleSide, transparent: true, opacity: ghost ? 0.35 : 0.8, roughness: 0.5, depthWrite: !ghost }),
  );

  const rotors = rotorLayout(platform).map((rotor) => {
    const pivot = new THREE.Group();
    pivot.position.set(...rotor.pos);
    pivot.quaternion.copy(rotorQuaternion(rotor));
    const spinner = new THREE.Group();
    spinner.position.z = 0.032 * (platform === "hexarotor" ? 1 : 0.6);
    const blades = new THREE.Mesh(blade, bladeMaterial);
    blades.castShadow = !ghost;
    const discMaterial = own(
      new THREE.MeshBasicMaterial({ color: ghost ? color : 0x2a3038, map: smear, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }),
    );
    const blur = new THREE.Mesh(disc, discMaterial);
    const rim = new THREE.Mesh(ring, ringMaterial);
    blur.renderOrder = rim.renderOrder = blades.renderOrder = ghost ? 2 : 1;
    spinner.add(blades, blur, rim);
    pivot.add(spinner);
    group.add(pivot);
    return { blades, blur, discMaterial };
  });

  return {
    group,
    spin(angles, speeds) {
      rotors.forEach((rotor, i) => {
        const fast = Math.min(1, Math.abs(speeds[i] || 0) / 150);
        rotor.blades.rotation.z = angles[i] || 0;
        rotor.blur.rotation.z = (angles[i] || 0) * 0.07; // slow drift of the smear
        rotor.discMaterial.opacity = (ghost ? 0.14 : 0.42) * fast;
      });
    },
    dispose() {
      owned.forEach((x) => x.dispose());
    },
  };
}
