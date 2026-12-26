// Drone geometry in the body frame (x forward, y left, z up), used by both renderers.

export const ARM = { hexarotor: 0.39, quadrotor: 0.17 }; // m, centre to rotor
export const PROP_RADIUS = { hexarotor: 0.14, quadrotor: 0.09 };
const TILT = (20 * Math.PI) / 180;

export function rotorLayout(platform) {
  const hexa = platform === "hexarotor";
  const count = hexa ? 6 : 4;
  return Array.from({ length: count }, (_, i) => {
    const angle = hexa ? (i * Math.PI) / 3 : Math.PI / 4 + (i * Math.PI) / 2;
    const arm = ARM[platform];
    return {
      angle,
      pos: [arm * Math.cos(angle), arm * Math.sin(angle), 0.035],
      // Hexarotor: tilted about the arm axis, alternately, rotor i has sign (-1)^(i+1).
      tilt: hexa ? (i % 2 ? 1 : -1) * TILT : 0,
    };
  });
}

export function rotate(q, v) {
  const [w, x, y, z] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [
    v[0] + w * tx + y * tz - z * ty,
    v[1] + w * ty + z * tx - x * tz,
    v[2] + w * tz + x * ty - y * tx,
  ];
}
