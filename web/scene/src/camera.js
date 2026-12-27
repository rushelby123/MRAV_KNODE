// Camera shared by the two renderers: a plain perspective projection in world axes. It follows the
// real drone, or stands still and keeps a set of points in view.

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
  framed = null; // {points, margin, nearest} of a still camera
  elevation = ELEVATION;
  azimuth = AZIMUTH;

  // Stand still where every point is in view, with `margin` metres around it, never nearer than
  // `nearest` metres. null: follow again.
  frame(points, margin = 0.6, nearest = 2.6) {
    this.framed = points && points.length ? { points, margin, nearest, poses: new Map() } : null;
  }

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
    const aspect = panel.w / panel.h;
    if (this.framed) return this.still(aspect);
    const d = this.distance(aspect);
    const back = this.back(this.azimuth + (this.sway ? 0.07 * Math.sin(time * 0.5) : 0));
    const look = [this.target[0], this.target[1], this.target[2] - this.lookBelow * this.zoom];
    return { eye: look.map((v, i) => v + d * back[i]), look };
  }

  // Unit vector from the point looked at to the eye.
  back(az) {
    const { elevation } = this;
    return [Math.cos(elevation) * Math.cos(az), Math.cos(elevation) * Math.sin(az), Math.sin(elevation)];
  }

  // The nearest pose that shows all the points of frame(), looking at the middle of them.
  still(aspect) {
    const { points, margin, nearest, poses } = this.framed;
    const found = poses.get(aspect);
    if (found) return found;
    const back = this.back(this.azimuth);
    const forward = back.map((v) => -v);
    const right = unit(cross(forward, [0, 0, 1]));
    const up = cross(right, forward);
    const half = Math.tan((FOV * Math.PI) / 360);
    const seen = points.map((p) => [dot(p, right), dot(p, up), dot(p, forward)]);
    // The middle of the picture depends on the distance, which depends on the middle: a few rounds.
    let look = [0, 1, 2].map((i) => (Math.min(...seen.map((s) => s[i])) + Math.max(...seen.map((s) => s[i]))) / 2);
    let d = 3;
    for (let round = 0; round < 12; round++) {
      d = Math.max(this.zoom * nearest, ...seen.map(([x, y, z]) => Math.max(Math.abs(x - look[0]) + margin, (Math.abs(y - look[1]) + margin) * aspect) / (half * aspect) - (z - look[2])));
      const on = seen.map(([x, y, z]) => [x - look[0], y - look[1]].map((v) => v / (d + z - look[2])));
      for (const i of [0, 1]) look[i] += (d * (Math.min(...on.map((o) => o[i])) + Math.max(...on.map((o) => o[i])))) / 2;
    }
    const at = [0, 1, 2].map((i) => look[0] * right[i] + look[1] * up[i] + look[2] * forward[i]);
    const pose = { look: at, eye: at.map((v, i) => v + d * back[i]) };
    poses.set(aspect, pose);
    return pose;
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
