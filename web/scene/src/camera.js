// Follow camera shared by the two renderers: a plain perspective projection in world axes.

export const FOV = 42; // vertical, degrees
const AZIMUTH = (207 * Math.PI) / 180; // from the target to the camera, around z
const ELEVATION = (17 * Math.PI) / 180;

const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => {
  const n = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
};

export class Camera {
  target = [0, 0, 1.5];
  zoom = 1; // smaller for a smaller drone

  follow(pos, dt, jump) {
    const k = jump ? 1 : 1 - Math.exp(-dt / 0.25);
    this.target = this.target.map((v, i) => v + k * (pos[i] - v));
  }

  // Distance so that the drone (about 1 m wide) is large in the panel, also when it is narrow.
  distance(aspect) {
    const half = Math.tan((FOV * Math.PI) / 360);
    return this.zoom * Math.max(2.3, 0.75 / (half * aspect));
  }

  // Eye and look-at point for one panel; the slow sway is the only camera movement.
  pose(panel, time) {
    const d = this.distance(panel.w / panel.h);
    const az = AZIMUTH + 0.07 * Math.sin(time * 0.5);
    const look = [this.target[0], this.target[1], this.target[2] - 0.08 * this.zoom];
    const eye = [
      look[0] + d * Math.cos(ELEVATION) * Math.cos(az),
      look[1] + d * Math.cos(ELEVATION) * Math.sin(az),
      look[2] + d * Math.sin(ELEVATION),
    ];
    return { eye, look };
  }

  // World point -> CSS pixels of the container (null behind the camera).
  projector(panel, time) {
    const { eye, look } = this.pose(panel, time);
    const forward = unit(sub(look, eye));
    const right = unit(cross(forward, [0, 0, 1]));
    const up = cross(right, forward);
    const f = panel.h / 2 / Math.tan((FOV * Math.PI) / 360);
    return (point) => {
      const rel = sub(point, eye);
      const depth = dot(rel, forward);
      if (depth < 0.05) return null;
      return {
        x: panel.x + panel.w / 2 + (f * dot(rel, right)) / depth,
        y: panel.y + panel.h / 2 - (f * dot(rel, up)) / depth,
        scale: f / depth, // pixels per metre at this depth
        depth,
      };
    };
  }
}
