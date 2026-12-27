// Three.js renderer: the drones and the trails, on the test field or, in the studio look of the
// explanation, alone on the background of the page.
import * as THREE from "three";
import { Line2 } from "three/examples/jsm/lines/Line2.js";
import { LineGeometry } from "three/examples/jsm/lines/LineGeometry.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { FOV } from "./camera.js";
import { buildDrone } from "./drone.js";
import { buildField, buildGroundMark, buildSky, SUN } from "./field.js";
import { seeThrough, studioDrone, studioLights } from "./studio.js";

// From best to cheapest. The automatic step-down moves down this list.
export const QUALITY = [
  { name: "high", ratio: 1.5, shadow: 2048 },
  { name: "medium", ratio: 1.0, shadow: 1024 },
  { name: "low", ratio: 0.75, shadow: 0 },
  { name: "minimum", ratio: 0.5, shadow: 0 },
];
const MIN_FPS = 33;

export class WebGLView {
  constructor(container, { quality, look, onGiveUp }) {
    this.studio = look === "studio";
    this.canvas = document.createElement("canvas");
    this.canvas.style.cssText = "position:absolute;left:0;top:0;width:100%;height:100%;display:block;z-index:1";
    // Ask for the context first: without WebGL, throw quietly and let the caller use the simple view.
    const attributes = { antialias: true, powerPreference: "high-performance", alpha: this.studio };
    const context = this.canvas.getContext("webgl2", attributes);
    if (!context) throw new Error("no WebGL 2 context");
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, context, ...attributes });
    container.append(this.canvas);
    this.onGiveUp = onGiveUp;
    this.onLost = (e) => {
      e.preventDefault();
      setTimeout(() => this.onGiveUp(), 0);
    };
    this.canvas.addEventListener("webglcontextlost", this.onLost);
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.scene = new THREE.Scene();
    if (this.studio) this.buildStudio();
    else this.buildOutdoors();
    this.scene.add(this.sun, this.sun.target);

    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 80);
    this.camera.up.set(0, 0, 1);

    this.drones = new Map();
    this.auto = quality === undefined;
    this.level = this.auto ? 0 : quality;
    this.frames = [];
    this.fps = null;
    this.settle = 1000; // ms
    this.size = { width: 1, height: 1, dpr: 1 };
    this.applyQuality();
  }

  // The background stays transparent: the page shows through.
  buildStudio() {
    this.renderer.setClearColor(0x000000, 0);
    const { sky, sun } = studioLights();
    this.scene.add(sky);
    this.sun = sun;
    this.towards = sun.position.clone().normalize().toArray();
    this.shadow(0.8, { bias: -0.0003, normalBias: 0.006, radius: 5 });
  }

  buildOutdoors() {
    const r = this.renderer;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 0.9;
    this.scene.fog = new THREE.Fog(0xcbd8e4, 16, 58);
    const sky = buildSky();
    const pmrem = new THREE.PMREMGenerator(r);
    const envScene = new THREE.Scene();
    envScene.add(sky.clone());
    this.environment = pmrem.fromScene(envScene, 0.02);
    pmrem.dispose();
    this.scene.environment = this.environment.texture;
    this.scene.environmentIntensity = 0.75;
    this.scene.add(sky, buildField(r.capabilities.getMaxAnisotropy()));
    this.sun = new THREE.DirectionalLight(0xfff0da, 2.6);
    this.towards = SUN;
    this.shadow(3.5, { bias: -0.0004, normalBias: 0.02, radius: 4 });
  }

  // Shadows of what is within `half` metres of the drone.
  shadow(half, options) {
    const s = this.sun.shadow;
    Object.assign(s.camera, { left: -half, bottom: -half, right: half, top: half, near: 1, far: 20 });
    Object.assign(s, options);
  }

  applyQuality() {
    const q = QUALITY[this.level];
    this.renderer.shadowMap.enabled = q.shadow > 0;
    this.sun.castShadow = q.shadow > 0;
    if (q.shadow) this.sun.shadow.mapSize.set(q.shadow, q.shadow);
    this.sun.shadow.map?.dispose();
    this.sun.shadow.map = null;
    this.scene.traverse((o) => {
      if (o.material) o.material.needsUpdate = true;
    });
    this.resize(this.size);
  }

  resize(size) {
    this.size = size;
    this.renderer.setPixelRatio(Math.min(size.dpr, QUALITY[this.level].ratio));
    this.renderer.setSize(size.width, size.height, false);
  }

  setDrones(drones, platform) {
    for (const d of this.drones.values()) this.remove(d);
    this.drones.clear();
    for (const [key, drone] of drones) {
      const model = !this.studio ? buildDrone(platform, drone)
        : drone.ghost ? seeThrough(studioDrone(platform, { tint: drone.color, shadows: false }), 0.34) : studioDrone(platform);
      const material = new LineMaterial({ color: drone.color, linewidth: drone.ghost ? 2.5 : 3.5, transparent: true, opacity: 0.85 });
      const trail = new Line2(new LineGeometry(), material);
      trail.frustumCulled = false;
      const mark = drone.ghost || this.studio ? null : buildGroundMark(drone.color);
      this.scene.add(model.group, trail);
      if (mark) this.scene.add(mark);
      this.drones.set(key, { model, trail, mark, points: null });
    }
  }

  remove({ model, trail, mark }) {
    this.scene.remove(model.group, trail);
    if (mark) {
      this.scene.remove(mark);
      mark.traverse((o) => {
        o.geometry?.dispose();
        o.material?.map?.dispose();
        o.material?.dispose();
      });
    }
    model.dispose();
    trail.geometry.dispose();
    trail.material.dispose();
  }

  // Frame rate over windows of at least one second, after one second of settling. Two slow windows
  // cost one quality level; a very slow one goes straight to the cheapest, then to the simple view.
  measure() {
    const now = performance.now();
    const last = this.last;
    this.last = now;
    if (last === undefined || now - last > 1000) return; // paused, hidden tab
    if (this.settle > 0) {
      this.settle -= now - last;
      return;
    }
    this.frames.push(now - last);
    const total = this.frames.reduce((a, b) => a + b, 0);
    if (total < 1000 || this.frames.length < 3) return;
    this.fps = (1000 * this.frames.length) / total;
    this.frames = [];
    const verySlow = this.fps < 15;
    this.slow = this.fps < MIN_FPS ? (this.slow || 0) + 1 : 0;
    if (!this.auto || !(verySlow || this.slow >= 2)) return;
    this.slow = 0;
    const cheapest = QUALITY.length - 1;
    if (this.level < cheapest) {
      this.level = verySlow ? cheapest : this.level + 1;
      this.settle = 1000;
      this.applyQuality();
    } else if (this.fps < 20) {
      // Later, not now: this renderer is in the middle of a frame.
      this.auto = false;
      setTimeout(() => this.onGiveUp(), 0);
    }
  }

  render(panels, follow, time) {
    this.measure();
    const { width, height } = this.size;
    const target = follow.target;
    const floor = this.studio ? target[2] : 0;
    this.sun.position.set(...this.towards.map((v, i) => [target[0], target[1], floor][i] + 8 * v));
    this.sun.target.position.set(target[0], target[1], floor);

    const r = this.renderer;
    r.setScissorTest(panels.length > 1);
    for (const panel of panels) {
      for (const d of this.drones.values()) {
        d.model.group.visible = d.trail.visible = false;
        if (d.mark) d.mark.visible = false;
      }
      for (const drone of panel.drones) {
        const d = this.drones.get(drone.key);
        const [w, x, y, z] = drone.state.quat;
        d.model.group.visible = true;
        d.model.group.position.set(...drone.state.pos);
        d.model.group.quaternion.set(x, y, z, w);
        d.model.spin(drone.angles, drone.state.rotors || []);
        if (d.mark) {
          d.mark.visible = true;
          d.mark.userData.place(drone.state.pos, 0.45 * follow.zoom);
        }
        if (drone.trail.length > 1) {
          if (d.points !== drone.trail) {
            d.points = drone.trail;
            d.trail.geometry.dispose();
            d.trail.geometry = new LineGeometry();
            d.trail.geometry.setPositions(drone.trail.flat());
          }
          d.trail.visible = true;
          d.trail.material.resolution.set(panel.w, panel.h);
        }
      }
      const { eye, look } = follow.pose(panel, time);
      this.camera.position.set(...eye);
      this.camera.lookAt(...look);
      this.camera.aspect = panel.w / panel.h;
      this.camera.updateProjectionMatrix();
      const bottom = height - panel.y - panel.h;
      r.setViewport(panel.x, bottom, panel.w, panel.h);
      r.setScissor(panel.x, bottom, panel.w, panel.h);
      r.render(this.scene, this.camera);
    }
  }

  info() {
    const gl = this.renderer.getContext();
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    return {
      mode: "webgl",
      quality: QUALITY[this.level].name,
      fps: this.fps,
      renderer: gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER),
      calls: this.renderer.info.render.calls,
      triangles: this.renderer.info.render.triangles,
    };
  }

  dispose() {
    this.canvas.removeEventListener("webglcontextlost", this.onLost);
    for (const d of this.drones.values()) this.remove(d);
    this.scene.traverse((o) => {
      o.geometry?.dispose();
      o.material?.map?.dispose();
      o.material?.dispose();
    });
    this.environment?.dispose();
    this.sun.shadow.map?.dispose();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.canvas.remove();
  }
}
