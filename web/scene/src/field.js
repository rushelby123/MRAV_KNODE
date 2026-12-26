// Outdoor test field, all procedural: no downloaded textures or skies.
import * as THREE from "three";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { CONES, CRATES, PAD_RADIUS, POLE } from "./layout.js";

export const SUN = new THREE.Vector3(-0.25, 0.3, 0.92).normalize().toArray();

// Small deterministic generator, so that every load gives the same field.
function random(seed) {
  return () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
}

export function buildSky() {
  const material = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    fog: false,
    uniforms: { sun: { value: new THREE.Vector3(...SUN) } },
    vertexShader: "varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }",
    fragmentShader: `
      uniform vec3 sun; varying vec3 d;
      void main(){
        vec3 n = normalize(d);
        vec3 c = mix(vec3(0.62,0.72,0.81), vec3(0.16,0.36,0.72), pow(max(n.z,0.0),0.6));
        c = mix(c, vec3(0.19,0.18,0.16), smoothstep(0.0,-0.15,n.z));
        float s = max(dot(n,sun),0.0);
        c += vec3(1.0,0.85,0.6) * (pow(s,600.0)*8.0 + pow(s,12.0)*0.25);
        gl_FragColor = vec4(c,1.0);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  });
  return new THREE.Mesh(new THREE.SphereGeometry(60, 32, 16), material);
}

function texture(size, draw, anisotropy, repeat) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  draw(canvas.getContext("2d"), size);
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = anisotropy;
  if (repeat) {
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    t.repeat.set(repeat, repeat);
  }
  return t;
}

function speckle(ctx, size, count, seed, light, dark) {
  const r = random(seed);
  for (let i = 0; i < count; i++) {
    ctx.fillStyle = r() < 0.5 ? light : dark;
    const s = 1 + r() * 2.5;
    ctx.fillRect(r() * size, r() * size, s, s);
  }
}

// One texture tile is 1 m x 1 m: the joint between tiles is the 1 m grid.
function concrete(ctx, n) {
  ctx.fillStyle = "#8f918c";
  ctx.fillRect(0, 0, n, n);
  const r = random(11);
  for (let i = 0; i < 25; i++) {
    const [x, y, s] = [r() * n, r() * n, 20 + r() * 60];
    const blot = ctx.createRadialGradient(x, y, 0, x, y, s);
    blot.addColorStop(0, r() < 0.5 ? "rgba(255,255,250,0.07)" : "rgba(20,25,20,0.07)");
    blot.addColorStop(1, "rgba(128,128,128,0)");
    ctx.fillStyle = blot;
    ctx.fillRect(0, 0, n, n);
  }
  speckle(ctx, n, 3500, 5, "rgba(255,255,255,0.16)", "rgba(0,0,0,0.16)");
  ctx.strokeStyle = "rgba(236,238,232,0.85)";
  ctx.lineWidth = n * 0.022;
  ctx.strokeRect(0, 0, n, n);
}

function grass(ctx, n) {
  ctx.fillStyle = "#5f7a3c";
  ctx.fillRect(0, 0, n, n);
  speckle(ctx, n, 9000, 3, "rgba(170,190,100,0.45)", "rgba(30,55,15,0.4)");
}

function padTexture(ctx, n) {
  const c = n / 2;
  ctx.fillStyle = "#2e3338";
  ctx.beginPath();
  ctx.arc(c, c, c - 2, 0, 2 * Math.PI);
  ctx.fill();
  ctx.strokeStyle = "#f2c230";
  ctx.lineWidth = n * 0.055;
  ctx.beginPath();
  ctx.arc(c, c, c * 0.84, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.fillStyle = "#f4f4ee";
  ctx.font = `700 ${n * 0.46}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("H", c, c * 1.04);
}

function planks(ctx, n) {
  const r = random(21);
  for (let i = 0; i < 5; i++) {
    ctx.fillStyle = `hsl(32, 45%, ${42 + r() * 10}%)`;
    ctx.fillRect(0, (i * n) / 5, n, n / 5 - 2);
  }
  speckle(ctx, n, 1200, 8, "rgba(255,230,190,0.2)", "rgba(60,35,10,0.3)");
  ctx.strokeStyle = "#6b4a24";
  ctx.lineWidth = n * 0.11;
  ctx.strokeRect(n * 0.055, n * 0.055, n * 0.89, n * 0.89);
  ctx.beginPath();
  ctx.moveTo(n * 0.1, n * 0.9);
  ctx.lineTo(n * 0.9, n * 0.1);
  ctx.stroke();
  ctx.fillStyle = "#f4ead8";
  ctx.font = `700 ${n * 0.13}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.fillText("1 m", n / 2, n * 0.36);
}

function textSprite(label) {
  const canvas = document.createElement("canvas");
  canvas.width = 128;
  canvas.height = 64;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "rgba(255,255,255,0.9)";
  ctx.beginPath();
  ctx.roundRect(4, 8, 120, 48, 10);
  ctx.fill();
  ctx.fillStyle = "#14181d";
  ctx.font = "700 36px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, 64, 34);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map }));
  sprite.scale.set(0.28, 0.14, 1);
  return sprite;
}

export function buildField(anisotropy) {
  const field = new THREE.Group();
  const standard = (params) => new THREE.MeshStandardMaterial(params);
  const add = (geometry, material, position, shadows = true) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...position);
    mesh.receiveShadow = true;
    mesh.castShadow = shadows;
    field.add(mesh);
    return mesh;
  };

  add(new THREE.PlaneGeometry(120, 120), standard({ map: texture(256, grass, anisotropy, 60), roughness: 1 }), [0, 0, -0.004], false);
  add(new THREE.PlaneGeometry(10, 10), standard({ map: texture(256, concrete, anisotropy, 10), roughness: 0.92 }), [0, 0, 0], false);
  add(new THREE.CircleGeometry(PAD_RADIUS, 48), standard({ map: texture(512, padTexture, anisotropy), roughness: 0.75, transparent: true }), [0, 0, 0.004], false);

  const wood = standard({ map: texture(256, planks, anisotropy), roughness: 0.8 });
  for (const [x, y] of CRATES) add(new THREE.BoxGeometry(1, 1, 1), wood, [x, y, 0.5]);

  const orange = standard({ color: 0xe2571c, roughness: 0.5 });
  const white = standard({ color: 0xf1f1ec, roughness: 0.45 });
  for (const [x, y] of CONES) {
    add(new THREE.ConeGeometry(0.14, 0.5, 20).rotateX(Math.PI / 2), orange, [x, y, 0.25]);
    add(new THREE.CylinderGeometry(0.068, 0.092, 0.09, 20, 1, true).rotateX(Math.PI / 2), white, [x, y, 0.22]);
    add(new THREE.BoxGeometry(0.32, 0.32, 0.025), orange, [x, y, 0.012]);
  }

  const red = standard({ color: 0xb8332a, roughness: 0.45 });
  for (let m = 0; m < 3; m++) {
    add(new THREE.CylinderGeometry(0.035, 0.035, 1, 16).rotateX(Math.PI / 2), m % 2 ? white : red, [...POLE, m + 0.5]);
    add(new THREE.CylinderGeometry(0.055, 0.055, 0.02, 16).rotateX(Math.PI / 2), white, [...POLE, m + 1]);
    const label = textSprite(`${m + 1} m`);
    label.position.set(POLE[0], POLE[1] - 0.22, m + 1);
    field.add(label);
  }

  // Far background: a fence and a tree line, so that motion has something to be seen against.
  const r = random(77);
  const crowns = [];
  const trunks = [];
  for (let i = 0; i < 150; i++) {
    const a = (i / 150) * 2 * Math.PI + r() * 0.04;
    const d = 26 + r() * 14;
    const h = 1.6 + r() * 2.4;
    const [x, y] = [d * Math.cos(a), d * Math.sin(a)];
    crowns.push(new THREE.IcosahedronGeometry(h * 0.33, 1).scale(1, 1, 1.35).translate(x, y, h * 0.72));
    trunks.push(new THREE.CylinderGeometry(0.08, 0.12, h * 0.5, 6).rotateX(Math.PI / 2).translate(x, y, h * 0.25));
  }
  add(mergeGeometries(crowns), standard({ color: 0x62804a, roughness: 1, flatShading: true }), [0, 0, 0], false);
  add(mergeGeometries(trunks), standard({ color: 0x74604c, roughness: 1 }), [0, 0, 0], false);
  const posts = [];
  for (let i = -8; i <= 8; i++) {
    for (const [x, y] of [[i, 8], [i, -8], [8, i], [-8, i]]) posts.push(new THREE.BoxGeometry(0.07, 0.07, 1).translate(x, y, 0.5));
  }
  for (const z of [0.55, 0.9]) {
    for (const side of [-8, 8]) {
      posts.push(new THREE.BoxGeometry(16, 0.03, 0.06).translate(0, side, z));
      posts.push(new THREE.BoxGeometry(0.03, 16, 0.06).translate(side, 0, z));
    }
  }
  add(mergeGeometries(posts), standard({ color: 0xc9cbc4, roughness: 0.7 }), [0, 0, 0], false);
  return field;
}
