// window.LabScene, contract in docs/interfaces.md section 6. The scene only draws states it is
// given: no physics here. World axes: x forward, y left, z up, ground at z = 0.
import { Camera } from "./camera.js";
import { drawOverlay, GapMeter, panelsFor } from "./overlay.js";
import { drawSimple } from "./simple.js";
import { WebGLView } from "./webgl.js";

const DEFAULT_ROTORS = { hexarotor: 6, quadrotor: 4 };

function create(container, options = {}) {
  // wrenchScale: newtons per metre of arrow. ghostsWithWrench: see setGhostsWithWrench.
  // look: "field", or "studio" for a light grey drone on the background of the page, without the
  // field; overlay: false leaves labels and arrows to the page, which places them with project().
  const opts = { platform: "hexarotor", view: "overlay", simple: false, look: "field", overlay: true, gapLabels: false, wrenchScale: 5, ghostsWithWrench: false, gapPanel: true, wrenchPanel: true, cameraZoom: 1, cameraSway: true, cameraLookBelow: undefined, cameraAzimuth: undefined, cameraElevation: undefined, ...options };
  const drones = new Map();
  const wrenches = new Map();
  const camera = new Camera();
  camera.sway = !!opts.cameraSway;
  if (opts.cameraLookBelow !== undefined) camera.lookBelow = opts.cameraLookBelow;
  if (opts.cameraAzimuth !== undefined) camera.azimuth = opts.cameraAzimuth;
  if (opts.cameraElevation !== undefined) camera.elevation = opts.cameraElevation;
  const meter = new GapMeter();
  let webgl = null;
  let size = { width: 1, height: 1, dpr: 1 };
  let lastTime = null;
  let framing = null;
  let disposed = false;
  let projector = null;

  if (getComputedStyle(container).position === "static") container.style.position = "relative";
  const layer = (z) => {
    const c = document.createElement("canvas");
    c.style.cssText = `position:absolute;left:0;top:0;width:100%;height:100%;display:block;z-index:${z}`;
    return c;
  };
  const flat = layer(0); // background of the simple mode
  const overlay = layer(2); // labels, gap lines, wrench, gap meter (both modes)
  overlay.style.pointerEvents = "none";
  container.append(flat, overlay);

  const api = {
    mode: "simple",

    setDrones(list) {
      drones.clear();
      for (const d of list) {
        drones.set(d.key, {
          ghost: false, visible: true, trail: [], state: null,
          angles: new Array(DEFAULT_ROTORS[opts.platform]).fill(0), ...d,
        });
      }
      webgl?.setDrones(drones, opts.platform);
      meter.reset();
    },

    setState(key, state) {
      const d = drones.get(key);
      if (d) d.state = state;
    },

    setVisible(key, visible) {
      const d = drones.get(key);
      if (d) d.visible = !!visible;
    },

    setTrail(key, points) {
      const d = drones.get(key);
      if (d) d.trail = points || [];
    },

    setWrench(key, wrench) {
      if (wrench) wrenches.set(key, wrench);
      else wrenches.delete(key);
    },

    // While a wrench is drawn, the ghosts and their gap lines are hidden unless this is true.
    setGhostsWithWrench(show) {
      opts.ghostsWithWrench = !!show;
    },

    // The box "Distance from the real drone" and the box with the wrench values. Both are on by
    // default; a page that shows its own numbers can hide them.
    setGapPanel(show) {
      opts.gapPanel = !!show;
    },

    setWrenchPanel(show) {
      opts.wrenchPanel = !!show;
    },

    setView(view) {
      opts.view = view === "side" ? "side" : "overlay";
      meter.reset();
    },

    // Stand still where all these points are in view, with `margin` metres around them; null
    // follows the real drone again.
    frame(points, margin, nearest) {
      camera.frame(points, margin, nearest);
    },

    // Write the distance on the line from each ghost to the real drone.
    setGapLabels(show) {
      opts.gapLabels = !!show;
    },

    // World point -> CSS pixels of the container {x, y, scale: pixels per metre there}, as last
    // rendered. With one panel only.
    project(point) {
      return projector ? projector(point) : null;
    },

    setPlatform(name) {
      if (!(name in DEFAULT_ROTORS) || name === opts.platform) return;
      opts.platform = name;
      wrenches.clear();
      api.setDrones([...drones.values()].map(({ key, label, color, ghost }) => ({ key, label, color, ghost })));
    },

    setSimple(simple) {
      opts.simple = !!simple;
      start();
    },

    resize() {
      const width = Math.max(1, container.clientWidth);
      const height = Math.max(1, container.clientHeight);
      size = { width, height, dpr: Math.min(window.devicePixelRatio || 1, 2) };
      for (const c of [flat, overlay]) {
        c.width = Math.round(width * size.dpr);
        c.height = Math.round(height * size.dpr);
      }
      webgl?.resize(size);
    },

    render(time) {
      if (disposed) return;
      let dt = lastTime === null ? 0 : time - lastTime;
      const jump = lastTime === null || dt < 0 || dt > 0.5;
      if (jump) dt = 0;
      lastTime = time;

      const wrenchOn = wrenches.size > 0;
      let shown = [...drones.values()].filter((d) => d.visible && d.state);
      const real = shown.find((d) => !d.ghost) || shown[0];
      if (wrenchOn && !opts.ghostsWithWrench && opts.view === "overlay") shown = shown.filter((d) => !d.ghost);
      for (const d of shown) {
        (d.state.rotors || []).forEach((speed, i) => {
          // Alternate spin directions. The angle is only visual.
          d.angles[i] = ((d.angles[i] || 0) + (i % 2 ? -1 : 1) * speed * dt) % (2 * Math.PI);
        });
      }
      camera.zoom = (opts.platform === "quadrotor" ? 0.65 : 1) * opts.cameraZoom;
      if (real) camera.follow(real.state.pos, dt, jump);

      const panels = panelsFor(opts.view, shown, real, size);
      for (const p of panels) {
        p.project = camera.projector(p, time);
        p.tagHeight = 0.34 * camera.zoom; // m above the drone
      }

      projector = panels[0]?.project || null;

      if (webgl) webgl.render(panels, camera, time);
      else drawSimple(flat.getContext("2d"), panels, size, opts.platform, opts.look);
      if (opts.overlay) drawOverlay(overlay.getContext("2d"), { panels, real, drones, wrenches, meter, size, dt, scale: opts.wrenchScale, gapBox: opts.gapPanel, wrenchBox: opts.wrenchPanel, gapLabels: opts.gapLabels });

      // Where the real drone is on screen, as a fraction of its panel (for the checks).
      const panel = real && panels.find((p) => p.drones.includes(real));
      const at = panel && panel.project(real.state.pos);
      framing = at ? { x: (at.x - panel.x) / panel.w, y: (at.y - panel.y) / panel.h } : null;
    },

    dispose() {
      disposed = true;
      webgl?.dispose();
      webgl = null;
      flat.remove();
      overlay.remove();
    },

    // Extra, not in the contract: what the renderer is doing, for the checks and the page.
    info() {
      return { ...(webgl ? webgl.info() : { mode: "simple" }), real: framing };
    },
  };

  // Chooses the renderer. Falls back to the 2D canvas when WebGL is missing or lost.
  function start() {
    webgl?.dispose();
    webgl = null;
    if (!opts.simple) {
      try {
        webgl = new WebGLView(container, {
          quality: opts.quality, // undefined: automatic
          look: opts.look,
          onGiveUp: () => api.setSimple(true),
        });
        webgl.setDrones(drones, opts.platform);
      } catch (error) {
        console.warn("LabScene: WebGL not available, using the simple view.", error.message);
        webgl = null;
      }
    }
    api.mode = webgl ? "webgl" : "simple";
    flat.style.display = webgl ? "none" : "block";
    api.resize();
  }

  start();
  return api;
}

window.LabScene = { create };
