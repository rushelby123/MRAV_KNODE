// Follow camera shared by the two renderers: a plain perspective projection in world axes.

export const FOV = 42; // vertical, degrees
const FOLLOW = 0.15; // s, time constant of the tracker
const MAX_OFF = 0.2; // m, largest offset of the drone from the point the camera looks at
const AZIMUTH = (207 * Math.PI) / 180; // from the target to the camera, around z
const ELEVATION = (22 * Math.PI) / 180;
const LOOK_BELOW = 0.5; // m, the drone sits above the middle, so that the ground under it shows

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
  sway = true; // slow movement of the viewpoint
  lookBelow = LOOK_BELOW;
  velocity = [0, 0, 0];

  // Critically damped alpha-beta tracker: it smooths the steps of the recorded samples and has no
  // lag at constant velocity. The clamp bounds the offset in the hardest accelerations.
  follow(pos, dt, jump) {
    if (jump || Math.hypot(...sub(pos, this.target)) > 1.5) {
      this.target = [...pos];
      this.velocity = [0, 0, 0];
      return;
    }
    if (dt <= 0) return;
    const theta = Math.exp(-dt / FOLLOW);
    const predicted = this.target.map((v, i) => v + this.velocity[i] * dt);
    const error = sub(pos, predicted);
    this.target = predicted.map((v, i) => v + (1 - theta * theta) * error[i]);
    this.velocity = this.velocity.map((v, i) => v + ((1 - theta) ** 2 / dt) * error[i]);
    const off = sub(pos, this.target);
    const distance = Math.hypot(...off);
    const limit = MAX_OFF * this.zoom;
    if (distance > limit) this.target = pos.map((p, i) => p - (off[i] * limit) / distance);
  }

  // Distance so that the drone (about 1 m wide) is large in the panel, also when it is narrow.
  distance(aspect) {
    const half = Math.tan((FOV * Math.PI) / 360);
    return this.zoom * Math.max(3.2, 0.75 / (half * aspect));
  }

  // Eye and look-at point for one panel; the slow sway is the only camera movement.
  pose(panel, time) {
    const d = this.distance(panel.w / panel.h);
    const az = AZIMUTH + (this.sway ? 0.07 * Math.sin(time * 0.5) : 0);
    const look = [this.target[0], this.target[1], this.target[2] - this.lookBelow * this.zoom];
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
