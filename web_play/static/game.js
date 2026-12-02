// Browser client: lobby + input + Three.js renderer.
// The scene is a port of overcooked_ai_py/visualization/renderer_3d.py (same
// geometry, palette, camera and interpolation rules), so humans see the game
// the way the vision agents do.
import * as THREE from 'three';
import { OutlineEffect } from 'three/addons/effects/OutlineEffect.js';

THREE.ColorManagement.enabled = false;  // palette values are display values, as in the Python renderer

// ============================================================ palette / constants
const C = {
  sky: [0.55, 0.78, 0.92],
  grass: [0.47, 0.73, 0.33], grass2: [0.40, 0.65, 0.29],
  stone: [0.70, 0.64, 0.60], stone_dark: [0.55, 0.50, 0.48],
  tile_a: [0.97, 0.93, 0.83], tile_b: [0.90, 0.85, 0.74], grout: [0.62, 0.55, 0.50],
  cab: [0.27, 0.55, 0.68], cab_panel: [0.36, 0.66, 0.79], handle: [0.93, 0.93, 0.95],
  wood_top: [0.90, 0.63, 0.37], wood_edge: [0.66, 0.42, 0.24],
  steel: [0.42, 0.44, 0.49], burner: [0.16, 0.16, 0.19], flame: [1.0, 0.50, 0.12],
  pot: [0.70, 0.73, 0.78], pot_in: [0.12, 0.12, 0.15],
  onion: [0.94, 0.72, 0.34], onion_tip: [0.72, 0.50, 0.22],
  tomato: [0.92, 0.18, 0.14], leaf: [0.30, 0.66, 0.24],
  plate: [0.98, 0.98, 0.99], plate_rim: [0.62, 0.78, 0.94],
  crate: [0.78, 0.55, 0.30], crate_plank: [0.60, 0.40, 0.21],
  belt: [0.20, 0.21, 0.24], belt_line: [0.42, 0.43, 0.47], go: [0.32, 0.90, 0.45],
  arch: [0.95, 0.55, 0.20],
  skin: [1.0, 0.84, 0.70], blush: [1.0, 0.62, 0.60], hat: [1.0, 1.0, 1.0],
  eye: [0.10, 0.08, 0.10], shoe: [0.30, 0.22, 0.20], apron: [0.98, 0.97, 0.94],
  steam: [0.96, 0.96, 0.98],
  bar_frame: [1.0, 1.0, 1.0], bar_bg: [0.20, 0.20, 0.24], bar_fg: [0.99, 0.75, 0.22],
  trunk: [0.55, 0.36, 0.22], leaf_a: [0.30, 0.62, 0.30], leaf_b: [0.40, 0.72, 0.32],
  rock: [0.66, 0.66, 0.70],
  players: [[0.24, 0.50, 0.96], [0.95, 0.36, 0.34], [0.40, 0.80, 0.36], [0.75, 0.45, 0.92]],
};
const COUNTER_H = 0.82;
const PITCH = 60 * Math.PI / 180;
const FOV = 30;
const LAYOUT_NAMES = {
  cramped_room: 'Cramped Room', asymmetric_advantages: 'Asymmetric Advantages',
  coordination_ring: 'Coordination Ring', forced_coordination: 'Forced Coordination',
  counter_circuit_o_1order: 'Counter Circuit', soup_rush: 'Soup Rush',
};

const smooth = (a) => a * a * (3 - 2 * a);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const yawOf = ([dx, dy]) => Math.atan2(dx, dy);
const rgbCss = (c) => `rgb(${c.map((v) => Math.round(v * 255)).join(',')})`;

function soupColor(ings) {
  if (!ings || !ings.length) return [0.97, 0.68, 0.24];
  const k = ings.filter((i) => i === 'tomato').length / ings.length;
  const on = [0.98, 0.70, 0.24], to = [0.88, 0.24, 0.14];
  return on.map((v, i) => v * (1 - k) + to[i] * k);
}

function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ============================================================ three.js setup
const view = document.getElementById('view');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
view.appendChild(renderer.domElement);
const effect = new OutlineEffect(renderer, { defaultThickness: 0.0035, defaultColor: [0.09, 0.07, 0.08], defaultAlpha: 0.9 });

const scene = new THREE.Scene();
scene.background = new THREE.Color(...C.sky);
const camera = new THREE.PerspectiveCamera(FOV, 1, 0.5, 200);
// Python shader: base * (ambient * 0.58 + key * 0.66 * band). Three divides by PI in BRDF_Lambert.
scene.add(new THREE.HemisphereLight(new THREE.Color(0.72, 0.82, 1.0), new THREE.Color(0.62, 0.52, 0.50), 0.58 * Math.PI));
const sun = new THREE.DirectionalLight(new THREE.Color(1.0, 0.94, 0.84), 0.66 * Math.PI);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.02;
scene.add(sun, sun.target);
const LIGHT_DIR = new THREE.Vector3(-0.5, 1.0, 0.45).normalize();

// toon bands as in the Python shader: 0 (back), 0.55, 1.0
const GRADIENT = (() => {
  const t = new THREE.DataTexture(new Uint8Array([0, 0, 140, 255]), 4, 1, THREE.RedFormat);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
})();

const G = {
  box: new THREE.BoxGeometry(1, 1, 1),
  cyl: new THREE.CylinderGeometry(0.5, 0.5, 1, 20),
  cone: new THREE.CylinderGeometry(0, 0.5, 1, 20),
  bowl: new THREE.CylinderGeometry(0.5, 0.32, 1, 20),
  sphere: new THREE.SphereGeometry(0.5, 18, 12),
};

const matCache = new Map();
function mat(color, unlit = false, outline = true) {
  const key = `${color.join(',')}|${unlit}|${outline}`;
  let m = matCache.get(key);
  if (!m) {
    const c = new THREE.Color(color[0], color[1], color[2]);
    m = unlit ? new THREE.MeshBasicMaterial({ color: c }) : new THREE.MeshToonMaterial({ color: c, gradientMap: GRADIENT });
    if (unlit || !outline) m.userData.outlineParameters = { visible: false };
    matCache.set(key, m);
  }
  return m;
}

const _q = new THREE.Quaternion(), _e = new THREE.Euler(), _p = new THREE.Vector3(), _s = new THREE.Vector3();
function trs(t, s = 1, yaw = 0, pitch = 0, roll = 0) {  // T * Ry * Rx * Rz * S, as in renderer_3d._trs
  if (typeof s === 'number') s = [s, s, s];
  _e.set(pitch, yaw, roll, 'YXZ');
  _q.setFromEuler(_e);
  return new THREE.Matrix4().compose(_p.set(t[0], t[1], t[2]), _q, _s.set(s[0], s[1], s[2]));
}

// Static meshes: created once per kitchen.
function staticAdder(group) {
  return (mesh, m, color, unlit = false, outline = true) => {
    const o = new THREE.Mesh(G[mesh], mat(color, unlit, outline));
    o.matrixAutoUpdate = false;
    o.matrix.copy(m);
    o.castShadow = o.receiveShadow = !unlit;
    group.add(o);
  };
}

// Dynamic meshes: pooled and re-posed every frame.
class Pool {
  constructor(parent) { this.parent = parent; this.items = {}; this.used = {}; }
  begin() { for (const k in this.used) this.used[k] = 0; }
  add = (mesh, m, color, unlit = false) => {
    const arr = (this.items[mesh] ||= []);
    const i = this.used[mesh] || 0;
    let o = arr[i];
    if (!o) {
      o = new THREE.Mesh(G[mesh]);
      o.matrixAutoUpdate = false;
      this.parent.add(o);
      arr.push(o);
    }
    o.material = mat(color, unlit);
    o.castShadow = o.receiveShadow = !unlit;
    o.matrix.copy(m);
    o.matrixWorldNeedsUpdate = true;
    o.visible = true;
    this.used[mesh] = i + 1;
  };
  end() {
    for (const k in this.items) {
      const arr = this.items[k];
      for (let i = this.used[k] || 0; i < arr.length; i++) arr[i].visible = false;
    }
  }
}

// ============================================================ kitchen pieces (ports)
let terrain = null, W = 0, H = 0;
const terrainAt = (x, y) => (y >= 0 && y < H && x >= 0 && x < W ? terrain[y][x] : null);

function onion(A, x, y, z, s = 1, yaw = 0) {
  A('sphere', trs([x, y + 0.12 * s, z], [0.27 * s, 0.24 * s, 0.27 * s], yaw), C.onion);
  A('cone', trs([x, y + 0.27 * s, z], [0.09 * s, 0.1 * s, 0.09 * s], yaw), C.onion_tip);
}
function tomato(A, x, y, z, s = 1, yaw = 0) {
  A('sphere', trs([x, y + 0.11 * s, z], [0.28 * s, 0.22 * s, 0.28 * s], yaw), C.tomato);
  for (let k = 0; k < 3; k++) A('box', trs([x, y + 0.215 * s, z], [0.17 * s, 0.015 * s, 0.05 * s], yaw + k * Math.PI / 3), C.leaf);
  A('cyl', trs([x, y + 0.25 * s, z], [0.03 * s, 0.07 * s, 0.03 * s]), C.leaf);
}
const ingredient = (A, name, x, y, z, s = 1, yaw = 0) => (name === 'onion' ? onion : tomato)(A, x, y, z, s, yaw);
function plate(A, x, y, z, s = 1) {
  A('cyl', trs([x, y + 0.02 * s, z], [0.5 * s, 0.035 * s, 0.5 * s]), C.plate_rim);
  A('cyl', trs([x, y + 0.035 * s, z], [0.44 * s, 0.035 * s, 0.44 * s]), C.plate);
}
function item(A, obj, x, y, z) {
  if (obj.name === 'onion' || obj.name === 'tomato') ingredient(A, obj.name, x, y, z);
  else if (obj.name === 'dish') plate(A, x, y, z);
  else if (obj.name === 'soup') {
    plate(A, x, y, z);
    A('bowl', trs([x, y + 0.13, z], [0.38, 0.16, 0.38]), C.plate);
    A('cyl', trs([x, y + 0.2, z], [0.34, 0.02, 0.34]), soupColor(obj.ings));
    A('sphere', trs([x + 0.05, y + 0.215, z - 0.03], [0.07, 0.03, 0.07]), C.leaf);
  }
}

function counter(A, x, z, kind) {
  const top = COUNTER_H;
  A('box', trs([x, (top - 0.07) / 2, z], [0.96, top - 0.07, 0.96]), C.cab);
  for (const [dx, dz] of [[0, 1], [0, -1], [1, 0], [-1, 0]]) {
    if (terrainAt(x + dx, z + dz) !== ' ') continue;
    const yaw = Math.atan2(dx, dz);
    const c = [x + dx * 0.485, (top - 0.07) / 2, z + dz * 0.485];
    A('box', trs(c, [0.74, top - 0.26, 0.02], yaw), C.cab_panel);
    A('box', trs([c[0] + dx * 0.02, c[1] + 0.18, c[2] + dz * 0.02], [0.26, 0.045, 0.03], yaw), C.handle);
  }
  if (kind === 'P' || kind === 'S') {
    A('box', trs([x, top - 0.035, z], [1.02, 0.07, 1.02]), C.steel);
    if (kind === 'P') A('cyl', trs([x, top + 0.005, z], [0.74, 0.02, 0.74]), C.burner);
  } else {
    A('box', trs([x, top - 0.035, z], [1.03, 0.07, 1.03]), C.wood_top);
    A('box', trs([x, top - 0.08, z], [1.0, 0.025, 1.0]), C.wood_edge);
  }
}

function buildStatic(group) {
  const A = staticAdder(group);
  const rng = mulberry32(7);
  const uni = (a, b) => a + (b - a) * rng();
  const top = COUNTER_H, cx = (W - 1) / 2, cz = (H - 1) / 2;
  A('box', trs([cx, -0.45, cz], [W + 40, 0.1, H + 40]), C.grass, false, false);
  A('box', trs([cx, -0.2, cz], [W + 0.3, 0.42, H + 0.3]), C.stone);
  A('box', trs([cx, -0.385, cz], [W + 0.5, 0.08, H + 0.5]), C.stone_dark);
  for (let n = 0; n < 14 + 2 * (W + H); n++) {
    let px, pz;
    do { px = uni(-6, W + 5); pz = uni(-6, H + 4); } while (px > -1.3 && px < W + 0.3 && pz > -1.3 && pz < H + 0.3);
    const kind = rng();
    if (kind < 0.45) {
      const sc = uni(0.8, 1.3), col = rng() < 0.5 ? C.leaf_a : C.leaf_b;
      A('cyl', trs([px, -0.4 + 0.35 * sc, pz], [0.18 * sc, 0.7 * sc, 0.18 * sc]), C.trunk);
      A('sphere', trs([px, -0.4 + 1.05 * sc, pz], [0.95 * sc, 0.85 * sc, 0.95 * sc]), col);
      A('sphere', trs([px + 0.2 * sc, -0.4 + 1.4 * sc, pz - 0.1], 0.6 * sc), col);
    } else if (kind < 0.7) {
      const sc = uni(0.4, 0.7);
      A('sphere', trs([px, -0.4 + 0.2 * sc, pz], [sc, 0.7 * sc, sc]), C.leaf_b);
    } else if (kind < 0.85) {
      const sc = uni(0.25, 0.5);
      A('sphere', trs([px, -0.35, pz], [sc * 1.3, sc * 0.6, sc], uni(0, 3)), C.rock);
    } else {
      for (let k = 0; k < 3; k++) A('cone', trs([px + 0.08 * k, -0.33, pz + 0.05 * k], [0.08, 0.16, 0.08], 0, 0, 0.3 * (k - 1)), C.grass2);
    }
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const t = terrain[y][x];
      if (t === ' ') {
        A('box', trs([x, -0.01, y], [1.0, 0.02, 1.0]), C.grout);
        for (const i of [-0.25, 0.25]) for (const j of [-0.25, 0.25]) {
          const k = (2 * x + (i > 0) + 2 * y + (j > 0)) % 2;
          const jit = uni(-0.015, 0.015);
          A('box', trs([x + i, 0.005, y + j], [0.47, 0.02, 0.47]), (k ? C.tile_a : C.tile_b).map((v) => clamp(v + jit, 0, 1)));
        }
        continue;
      }
      counter(A, x, y, t);
      if (t === 'P') {
        A('cyl', trs([x, top + 0.2, y], [0.68, 0.36, 0.68]), C.pot);
        A('cyl', trs([x, top + 0.37, y], [0.74, 0.05, 0.74]), C.pot);
        A('cyl', trs([x, top + 0.397, y], [0.62, 0.006, 0.62]), C.pot_in);
        for (const sx of [-1, 1]) A('box', trs([x + sx * 0.41, top + 0.3, y], [0.14, 0.05, 0.16]), C.burner);
      } else if (t === 'O' || t === 'T') {
        A('box', trs([x, top + 0.15, y], [0.84, 0.3, 0.84]), C.crate);
        for (const f of [-1, 1]) for (const h of [0.07, 0.22]) {
          A('box', trs([x, top + h, y + f * 0.425], [0.86, 0.07, 0.02]), C.crate_plank);
          A('box', trs([x + f * 0.425, top + h, y], [0.02, 0.07, 0.86]), C.crate_plank);
        }
        const name = t === 'O' ? 'onion' : 'tomato';
        for (const [ox, oz, oy] of [[-0.2, -0.2, 0], [0.18, -0.18, 0], [-0.18, 0.18, 0], [0.2, 0.17, 0],
          [0.0, 0.0, 0.08], [0.0, -0.22, 0.02], [-0.03, 0.2, 0.03]]) {
          ingredient(A, name, x + ox, top + 0.24 + oy, y + oz, 0.95, uni(0, 6));
        }
      } else if (t === 'D') {
        for (let i = 0; i < 5; i++) plate(A, x + 0.01 * ((i % 2) * 2 - 1), top + i * 0.06, y);
      } else if (t === 'S') {
        A('box', trs([x, top + 0.004, y], [0.9, 0.006, 0.9]), C.belt);
        const yb = top + 0.016;
        A('box', trs([x, yb, y + 0.12], [0.12, 0.01, 0.36]), C.go, true);
        for (const sgn of [-1, 1]) A('box', trs([x + sgn * 0.09, yb, y - 0.1], [0.12, 0.01, 0.3], sgn * Math.PI / 4), C.go, true);
        for (const sx of [-0.46, 0.46]) A('box', trs([x + sx, top + 0.45, y - 0.42], [0.08, 0.9, 0.08]), C.arch);
        A('box', trs([x, top + 0.92, y - 0.42], [1.0, 0.12, 0.12]), C.arch);
      }
    }
  }
}

function card(center) {  // camera-facing frame (local x right, y up, +z towards camera)
  return new THREE.Matrix4().makeTranslation(center[0], center[1], center[2])
    .multiply(new THREE.Matrix4().makeRotationX(-PITCH));
}

function progressBar(A, x, z, progress) {
  const m = card([x, COUNTER_H + 0.95, z - 0.05]);
  const w = 0.7, h = 0.1;
  A('box', m.clone().multiply(trs([0, 0, 0], [w + 0.06, h + 0.06, 0.02])), C.bar_frame, true);
  A('box', m.clone().multiply(trs([0, 0, 0.01], [w, h, 0.02])), C.bar_bg, true);
  const fw = Math.max(w * clamp(progress, 0, 1), 1e-3);
  A('box', m.clone().multiply(trs([-w / 2 + fw / 2, 0, 0.02], [fw, h, 0.02])), C.bar_fg, true);
}

function pot(A, soup, x, z, t) {
  const top = COUNTER_H, ings = soup.ings || [], cooking = soup.state === 'cooking';
  if (cooking) {
    const flick = 0.85 + 0.15 * Math.sin(t * 23.0 + x * 3);
    for (let k = 0; k < 6; k++) {
      const ang = k * Math.PI / 3 + t * 0.5;
      A('cone', trs([x + 0.3 * Math.cos(ang), top + 0.08, z + 0.3 * Math.sin(ang)], [0.09, 0.14 * flick, 0.09]), C.flame, true);
    }
  }
  if (soup.state === 'idle') {
    const offs = [[-0.12, -0.06], [0.12, -0.05], [0.0, 0.12]];
    ings.slice(0, 3).forEach((ing, i) => ingredient(A, ing, x + offs[i][0], top + 0.27, z + offs[i][1], 0.75));
  } else if (ings.length) {
    const bub = cooking ? 0.01 * Math.sin(t * 9) : 0;
    A('cyl', trs([x, top + 0.405 + bub, z], [0.6, 0.02, 0.6]), soupColor(ings));
    if (cooking) progressBar(A, x, z, soup.progress || 0);
    for (let i = 0; i < 3; i++) {
      const ph = (t * 0.9 + i / 3) % 1.0;
      A('sphere', trs([x + 0.16 * Math.sin(6.28 * (i * 0.37 + ph * 0.3)), top + 0.5 + ph * 0.55, z - 0.05],
        0.16 * (1 - ph) + 0.04), C.steam);
    }
  }
}

const GOLD = [1.0, 0.78, 0.15];
function chef(A, idx, pos, yaw, held, phase, moving, isYou, time, crown = false) {
  const col = C.players[idx % C.players.length];
  const bob = moving ? Math.abs(Math.sin(phase * Math.PI)) * 0.05 : 0;
  const lean = moving ? 0.14 : 0;
  const root = trs([pos[0], bob, pos[1]], 1, yaw, lean);
  const P = (t, s, mesh, color, unlit = false) => A(mesh, root.clone().multiply(trs(t, s)), color, unlit);
  const step = moving ? Math.sin(phase * Math.PI * 2) * 0.12 : 0;
  P([-0.11, 0.05, step], [0.15, 0.1, 0.22], 'sphere', C.shoe);
  P([0.11, 0.05, -step], [0.15, 0.1, 0.22], 'sphere', C.shoe);
  P([0, 0.27, 0], [0.56, 0.34, 0.5], 'cyl', col);
  P([0, 0.45, 0], [0.56, 0.2, 0.5], 'sphere', col);
  P([0, 0.25, 0.245], [0.3, 0.3, 0.02], 'box', C.apron);
  P([0, 0.8, 0.0], [0.52, 0.48, 0.48], 'sphere', C.skin);
  for (const sx of [-0.09, 0.09]) {
    P([sx, 0.83, 0.225], [0.065, 0.1, 0.04], 'sphere', C.eye, true);
    P([sx * 1.75, 0.75, 0.2], [0.08, 0.045, 0.03], 'sphere', C.blush, true);
  }
  P([0, 1.03, -0.01], [0.36, 0.12, 0.36], 'cyl', C.hat);
  for (const [hx, hy, hs] of [[-0.1, 1.15, 0.24], [0.1, 1.15, 0.24], [0.0, 1.2, 0.28]]) P([hx, hy, -0.02], [hs, hs * 0.9, hs], 'sphere', C.hat);
  if (crown) {  // easter egg: let HIM cook
    P([0, 1.1, -0.01], [0.44, 0.08, 0.44], 'cyl', GOLD);
    for (let k = 0; k < 5; k++) {
      const a = k * 2 * Math.PI / 5;
      P([0.19 * Math.sin(a), 1.21, -0.01 + 0.19 * Math.cos(a)], [0.09, 0.16, 0.09], 'cone', GOLD);
    }
    P([0, 1.1, 0.215], [0.07, 0.07, 0.04], 'sphere', [0.9, 0.15, 0.2], true);
  }
  if (held) {
    for (const sx of [-0.17, 0.17]) P([sx, 0.42, 0.3], [0.12, 0.12, 0.12], 'sphere', C.skin);
    const w = new THREE.Vector3(0, 0.36, 0.4).applyMatrix4(root);
    item(A, held, w.x, w.y, w.z);
  } else {
    const swing = step * 0.6;
    P([-0.3, 0.33, swing], [0.12, 0.12, 0.12], 'sphere', C.skin);
    P([0.3, 0.33, -swing], [0.12, 0.12, 0.12], 'sphere', C.skin);
  }
  if (isYou) {  // UI-only marker for the local player (not in agent observations)
    A('cone', trs([pos[0], 1.68 + 0.06 * Math.sin(time * 4), pos[1]], [0.2, 0.22, 0.2], 0, 0, Math.PI), col, true);
  }
}

// ============================================================ world state
let kitchen = null;          // THREE.Group with static meshes
const dynGroup = new THREE.Group();
scene.add(dynGroup);
const pool = new Pool(dynGroup);
let potSet = new Set(), serveTiles = [];
let prev = null, cur = null, recvAt = 0, tickMs = 143;
let you = -1;
let fit = null, cam = null;
let homeFrac = 1;  // share of the screen width the kitchen is framed into (home screen: left part)
const viewAspect = () => camera.aspect * homeFrac;

function setKitchen(rows) {
  if (kitchen && terrain && rows.join('\n') === terrain.join('\n')) return;
  terrain = rows; H = rows.length; W = rows[0].length;
  if (kitchen) {
    scene.remove(kitchen);
  }
  kitchen = new THREE.Group();
  buildStatic(kitchen);
  scene.add(kitchen);
  potSet = new Set(); serveTiles = [];
  rows.forEach((r, y) => [...r].forEach((ch, x) => {
    if (ch === 'P') potSet.add(`${x},${y}`);
    if (ch === 'S') serveTiles.push([x, y]);
  }));
  computeFit();
  const half = Math.max(W, H) * 0.75 + 2.0;
  Object.assign(sun.shadow.camera, { left: -half, right: half, top: half, bottom: -half, near: 1, far: 50 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.target.position.copy(fit.target);
  sun.position.copy(fit.target).addScaledVector(LIGHT_DIR, 25);
  cam = null;
}

// ---------------------------------------------------------- follow camera (port of _follow_goal)
function computeFit() {
  const aspect = viewAspect();
  const t = Math.tan(FOV * Math.PI / 360);
  const dW = (W / 2 + 0.45) / (t * aspect);
  const dH = (H * Math.sin(PITCH) / 2 + 1.15) / t;
  fit = { dist: Math.max(dW, dH), target: new THREE.Vector3((W - 1) / 2, 0.4, (H - 1) / 2 + 0.15), t };
  camera.far = fit.dist * 3;
  camera.updateProjectionMatrix();
}

function followGoal(positions) {
  const { t } = fit, asp = viewAspect(), sp = Math.sin(PITCH), m = 1.8;
  const xs = positions.map((p) => p[0]), zs = positions.map((p) => p[1]);
  const spread = (a) => Math.max(...a) - Math.min(...a);
  const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
  const needW = (spread(xs) / 2 + m) / (t * asp);
  const needH = (spread(zs) * sp / 2 + m * 0.8) / t;
  const floorD = Math.max(0.6 * fit.dist, 7.0 / 2 / (t * asp), 5.5 * sp / 2 / t);
  const lo = Math.min(floorD, fit.dist);
  const dist = clamp(Math.max(needW, needH), lo, fit.dist);
  const hw = dist * t * asp, hh = dist * t / sp;
  const fx = fit.target.x, fz = fit.target.z;
  const cl = (v, a, b, half, centre) => (b - a <= 2 * half ? centre : clamp(v, a + half, b - half));
  let tx = cl(mean(xs), -1.0, W, hw, fx);
  let tz = cl(mean(zs) + 0.15, -1.8, H + 0.4, hh, fz);
  const k = (dist - lo) / Math.max(fit.dist - lo, 1e-6);
  tx += (fx - tx) * k * k; tz += (fz - tz) * k * k;
  return [tx, tz, dist];
}

function placeCamera(tx, tz, dist) {
  camera.position.set(tx, 0.4 + dist * Math.sin(PITCH), tz + dist * Math.cos(PITCH));
  camera.lookAt(tx, 0.4, tz);
}

// ============================================================ frame loop
let lastFrame = performance.now();
let uiTick = null;  // per-frame UI animation hook (floating leaderboards)
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - lastFrame) / 1000, 0.1);
  lastFrame = now;
  if (uiTick) uiTick(dt, now / 1000);
  if (!kitchen) { renderer.render(scene, camera); return; }
  const time = now / 1000;
  const t = time * (1000 / tickMs) * 0.25;  // same animation speed per game tick as the Python renderer
  pool.begin();
  let goal = [fit.target.x, fit.target.z, fit.dist];
  if (cur) {
    const alpha = clamp((now - recvAt) / tickMs, 0, 1);
    const a = smooth(alpha);
    const objs = (prev && alpha < 0.5 ? prev : cur).objects;
    for (const o of objs) {
      const [x, y] = o.pos;
      if (o.name === 'soup' && potSet.has(`${x},${y}`)) pot(pool.add, o, x, y, t);
      else item(pool.add, o, x, COUNTER_H, y);
    }
    const positions = [];
    cur.players.forEach((p, i) => {
      const q = prev ? prev.players[i] : p;
      const [x0, z0] = q.pos, [x1, z1] = p.pos;
      const moving = x0 !== x1 || z0 !== z1;
      const pos = [x0 + (x1 - x0) * a, z0 + (z1 - z0) * a];
      positions.push(pos);
      const y0 = yawOf(q.ori), y1 = yawOf(p.ori);
      const dyaw = ((y1 - y0 + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI;
      const yaw = y0 + dyaw * Math.min(1, a * 1.8);
      const held = (alpha < 0.5 ? q : p).held;
      chef(pool.add, i, pos, yaw, held, alpha, moving, i === markerIndex(), time, isHim(i));
    });
    if (inRoom) goal = followGoal(positions);  // home-screen replay keeps the whole kitchen in view
  }
  for (const [x, y] of serveTiles) {
    for (let k = 0; k < 4; k++) {
      const off = ((k / 4 + t * 0.6) % 1.0) - 0.5;
      pool.add('box', trs([x, COUNTER_H + 0.009, y + off * 0.86], [0.86, 0.006, 0.05]), C.belt_line);
    }
  }
  pool.end();
  if (!cam) cam = goal.slice();
  const k = 1 - Math.exp(-dt * 5);
  for (let i = 0; i < 3; i++) cam[i] += (goal[i] - cam[i]) * k;
  placeCamera(...cam);
  effect.render(scene, camera);
}

function resize() {
  renderer.setSize(window.innerWidth, window.innerHeight);
  camera.aspect = window.innerWidth / window.innerHeight;
  applyViewOffset();
}
// Shift the rendered image so the kitchen sits in the left `homeFrac` of the screen.
function setHomeFrac(frac) {
  homeFrac = frac;
  applyViewOffset();
  cam = null;
}
function applyViewOffset() {
  const w = window.innerWidth, h = window.innerHeight;
  if (homeFrac < 1) camera.setViewOffset(w, h, (0.5 - homeFrac / 2) * w, 0, w, h);
  else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  if (terrain) computeFit();
}
window.addEventListener('resize', resize);
resize();
requestAnimationFrame(frame);


// ============================================================ UI + networking
const $ = (id) => document.getElementById(id);
const ui = {
  menu: $('menu'), lobbyPanel: $('lobby'), home: $('home'), room: $('room'), board: $('board'), hud: $('hud'),
  end: $('end-wrap'), error: $('error'), tutorial: $('tutorial-wrap'), floaters: $('floaters'), replayTag: $('replay-tag'),
};
const MODE_NAMES = { coop: 'Co-op', solo: 'Pure solo', both: 'Control both', ai: 'With dumb AI' };
const SINGLE = ['solo', 'both', 'ai'];
const NO_PURE_SOLO = ['forced_coordination'];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const store = {
  get(k) { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch (e) { /* storage unavailable */ } },
};
for (const sel of [$('layout-create'), $('layout-room'), $('board-layout')]) {
  for (const [k, v] of Object.entries(LAYOUT_NAMES)) sel.add(new Option(v, k));
}
for (const [k, v] of Object.entries(MODE_NAMES)) $('board-mode').add(new Option(v, k));

const params = new URLSearchParams(location.search);
$('name').value = (params.get('name') || store.get('chef-name') || '').slice(0, 16);
if (params.get('room')) $('code').value = params.get('room').toUpperCase();

let playing = false, inRoom = false, roomMode = 'coop', activeChef = null, terrains = {}, demo = null, demoIdx = 0;
function markerIndex() { return roomMode === 'both' ? activeChef : (inRoom ? you : -1); }

// ---------------------------------------------------------- minimaps + custom dropdowns
const TILE_COLORS = { ' ': '#f4ecd8', X: '#e6a15e', P: '#8d929c', O: '#f0b857', T: '#e8473a', D: '#ffffff', S: '#52e673' };
function minimap(rows, cell = 5) {
  const c = document.createElement('canvas');
  c.className = 'minimap';
  c.width = rows[0].length * cell; c.height = rows.length * cell;
  const g = c.getContext('2d');
  rows.forEach((r, y) => [...r].forEach((ch, x) => { g.fillStyle = TILE_COLORS[ch] || '#e6a15e'; g.fillRect(x * cell, y * cell, cell, cell); }));
  return c;
}
const dropdowns = [];
function enhanceSelect(sel) {
  const dd = document.createElement('div');
  dd.className = 'dd';
  const btn = document.createElement('button');
  btn.type = 'button'; btn.className = 'dd-btn';
  btn.innerHTML = '<span class="dd-ico"></span><span class="dd-label"></span>';
  const list = document.createElement('div');
  list.className = 'dd-list'; list.setAttribute('role', 'listbox');
  dd.append(btn, list);
  sel.after(dd);
  sel.classList.add('dd-native');
  const close = () => dd.classList.remove('open');
  const api = { sel, close };
  function choose(i) {
    const changed = sel.selectedIndex !== i;
    sel.selectedIndex = i;
    close(); api.sync();
    if (changed) sel.dispatchEvent(new Event('change'));
  }
  function build() {
    list.innerHTML = '';
    [...sel.options].forEach((o, i) => {
      const el = document.createElement('div');
      el.className = `dd-opt${i === sel.selectedIndex ? ' sel' : ''}${o.disabled ? ' dis' : ''}`;
      if (sel.dataset.minimap && terrains[o.value]) el.appendChild(minimap(terrains[o.value]));
      const t = document.createElement('span');
      t.innerHTML = esc(o.text) + (o.dataset.note ? `<small>${esc(o.dataset.note)}</small>` : '');
      el.appendChild(t);
      el.onclick = (e) => { e.stopPropagation(); if (!o.disabled) choose(i); };
      list.appendChild(el);
    });
  }
  api.sync = () => {
    const o = sel.options[sel.selectedIndex];
    btn.querySelector('.dd-label').textContent = o ? o.text : '';
    const ico = btn.querySelector('.dd-ico');
    ico.innerHTML = '';
    if (sel.dataset.minimap && o && terrains[o.value]) ico.appendChild(minimap(terrains[o.value], 4));
    btn.disabled = sel.disabled;
    if (dd.classList.contains('open')) build();
  };
  btn.onclick = (e) => {
    e.stopPropagation();
    const was = dd.classList.contains('open');
    dropdowns.forEach((d) => d.close());
    if (!was) { build(); dd.classList.add('open'); }
  };
  btn.onkeydown = (e) => {
    if (e.key === 'Escape') { close(); return; }
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    const n = sel.options.length;
    let i = sel.selectedIndex;
    for (let k = 0; k < n; k++) {
      i = (i + (e.key === 'ArrowDown' ? 1 : -1) + n) % n;
      if (!sel.options[i].disabled) { choose(i); break; }
    }
  };
  dropdowns.push(api);
  api.sync();
  return api;
}
document.querySelectorAll('select').forEach(enhanceSelect);
document.addEventListener('click', () => dropdowns.forEach((d) => d.close()));
const syncDropdowns = () => dropdowns.forEach((d) => d.sync());

// ---------------------------------------------------------- solo style picker
let soloMode = SINGLE.includes(store.get('lhc-solo-mode')) ? store.get('lhc-solo-mode') : 'both';
function renderSoloPicker() {
  const noPure = NO_PURE_SOLO.includes($('layout-create').value);
  if (noPure && soloMode === 'solo') soloMode = 'both';
  for (const b of document.querySelectorAll('#solo-mode button')) {
    b.classList.toggle('on', b.dataset.mode === soloMode);
    b.setAttribute('aria-checked', String(b.dataset.mode === soloMode));
    b.disabled = b.dataset.mode === 'solo' && noPure;
    b.title = b.disabled ? 'This kitchen is split in two: one chef can never serve a soup.' : '';
  }
}
for (const b of document.querySelectorAll('#solo-mode button')) {
  b.onclick = () => { soloMode = b.dataset.mode; store.set('lhc-solo-mode', soloMode); renderSoloPicker(); };
}
renderSoloPicker();

let homeTab = params.get('room') ? 'friends' : (store.get('lhc-tab') === 'friends' ? 'friends' : 'solo');
function setTab(t) {
  homeTab = t;
  store.set('lhc-tab', t);
  for (const b of document.querySelectorAll('.tab')) {
    b.classList.toggle('on', b.dataset.tab === t);
    b.setAttribute('aria-selected', String(b.dataset.tab === t));
  }
  $('pane-solo').hidden = t !== 'solo';
  $('pane-friends').hidden = t !== 'friends';
}
for (const b of document.querySelectorAll('.tab')) b.onclick = () => setTab(b.dataset.tab);
setTab(homeTab);

// ---- easter eggs
let chefNames = [];
const himName = (n) => String(n || '').trim().toLowerCase() === 'him';
function isHim(i) { return inRoom && himName(chefNames[i]); }
function updateLogo() {
  $('logo').innerHTML = himName($('name').value) ? 'Let <span class="him">HIM</span> Cook' : 'Let Him Cook';
}
$('name').addEventListener('input', updateLogo);
updateLogo();
let toastTimer = null;
function toast(text, big = false) {
  const t = $('toast');
  t.textContent = text;
  t.className = big ? 'big' : '';
  t.hidden = false;
  void t.offsetWidth;  // restart the pop animation
  t.classList.add('pop');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 1800);
}
let lastScore = 0;

// ---------------------------------------------------------- networking
const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
const send = (msg) => { if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg)); };
ws.onopen = () => {
  send({ type: 'leaderboards' });
  send({ type: 'demo' });
  // Shared link (?room=CODE): join straight away if we already know the player's name.
  if (params.get('room') && $('name').value.trim()) $('join').click();
  else if (params.get('room')) $('name').focus();
};
setInterval(() => { if (!inRoom) send({ type: 'leaderboards' }); }, 20000);

function rememberName() { store.set('chef-name', $('name').value); return $('name').value; }
$('solo').onclick = () => send({ type: 'create', mode: soloMode, name: rememberName(), layout: $('layout-create').value });
$('create').onclick = () => send({ type: 'create', mode: 'coop', name: rememberName(), layout: $('layout-create').value });
$('join').onclick = () => send({ type: 'join', name: rememberName(), code: $('code').value });
$('code').addEventListener('keydown', (e) => { if (e.key === 'Enter') $('join').click(); });
$('layout-create').onchange = renderSoloPicker;
$('layout-room').onchange = () => { send({ type: 'layout', layout: $('layout-room').value }); showBoardFor($('layout-room').value, roomMode); };
$('board-layout').onchange = requestBoard;
$('board-mode').onchange = requestBoard;
$('start').onclick = () => send({ type: 'start' });
$('leave').onclick = () => { location.href = location.pathname; };
$('back').onclick = () => { ui.end.hidden = true; ui.menu.hidden = false; };

// ---------------------------------------------------------- home screen: replay on the left, menu on the right
function updateHomeLayout() {
  const home = !inRoom && !playing;
  document.body.classList.toggle('at-home', home);
  const wide = window.innerWidth > 900;
  let frac = 1;
  if (home && wide) frac = clamp((ui.lobbyPanel.getBoundingClientRect().left - 16) / window.innerWidth, 0.35, 0.8);
  if (Math.abs(frac - homeFrac) > 1e-3) setHomeFrac(frac);
  ui.replayTag.hidden = !(home && demo);
}
window.addEventListener('resize', () => requestAnimationFrame(updateHomeLayout));

function startDemo() {
  if (inRoom || !demo) return;
  setKitchen(demo.terrain);
  tickMs = demo.tick_ms;
  demoIdx = 0; prev = cur = null;
  $('replay-text').textContent = `Replay · ${LAYOUT_NAMES[demo.layout] || demo.layout} · ${Math.round(demo.score)} coins`;
  updateHomeLayout();
}
function stepDemo(now) {
  if (inRoom || !demo) return;
  if (cur && now - recvAt < tickMs) return;
  if (demoIdx >= demo.states.length) {          // hold the last frame, then loop
    if (now - recvAt < 2500) return;
    demoIdx = 0; cur = null;
  }
  prev = cur || demo.states[demoIdx];
  cur = demo.states[demoIdx++];
  recvAt = now;
}

// ---------------------------------------------------------- tutorial
function showTutorial() { ui.tutorial.hidden = false; $('tutorial-ok').focus(); }
$('howto-home').onclick = showTutorial;
$('howto-room').onclick = showTutorial;
$('tutorial-ok').onclick = () => { ui.tutorial.hidden = true; store.set('lhc-tutorial-seen', '1'); };
if (!store.get('lhc-tutorial-seen') && !params.has('notutorial')) showTutorial();

// ---------------------------------------------------------- leaderboards
function requestBoard() { send({ type: 'leaderboard', layout: $('board-layout').value, mode: $('board-mode').value }); }
function showBoardFor(layout, mode) {
  if (layout) $('board-layout').value = layout;
  if (mode) $('board-mode').value = mode;
  syncDropdowns();
  requestBoard();
}
function chefList(players) {
  return players.map((p, j) => `<span class="chef"><span class="dot" style="background:${rgbCss(C.players[j])}"></span>${
    esc(p.name)}${p.ai ? '<span class="ai">AI</span>' : ''}</span>`).join('');
}
function renderBoard(tbody, rows, highlight = -1) {
  if (!rows.length) {
    tbody.innerHTML = '<tr class="empty"><td colspan="4">No scores yet. Be the first!</td></tr>';
    return;
  }
  tbody.innerHTML = rows.map((r, i) => `<tr class="${i === highlight ? 'mine' : ''}"><td>${i + 1}</td><td><div class="chefs">${
    chefList(r.players)}</div></td><td class="num">${Math.round(r.score)}</td><td class="date">${esc(r.time.slice(5))}</td></tr>`).join('');
}

// floating cards: every kitchen, all four modes. They drift inside the free area left of the
// menu panel and below the replay tag, bounce off its edges and off each other, and shrink
// (or hide) when the area is too small for all of them to fit without overlapping.
const floaters = [];
const FLOAT_GAP = 14;      // min spacing between cards (also absorbs the small wobble rotation)
let floatScale = 1;
function renderFloaters(boards) {
  Object.keys(LAYOUT_NAMES).forEach((layout, i) => {
    let f = floaters[i];
    if (!f) {
      const el = document.createElement('div');
      el.className = 'float-card';
      el.style.transformOrigin = 'center center';
      ui.floaters.appendChild(el);
      const dir = () => (Math.random() < 0.5 ? -1 : 1);
      f = floaters[i] = { el, placed: false, vx: dir() * (24 + Math.random() * 24), vy: dir() * (18 + Math.random() * 20), phase: Math.random() * 6.3 };
    }
    const col = (mode) => {
      const rows = ((boards[layout] || {})[mode] || []).slice(0, 3);
      const items = rows.length
        ? rows.map((r, k) => `<li><span class="who">${k + 1}. ${r.players.filter((p) => !p.ai).map((p) => esc(p.name)).join(' &amp; ')}</span><span class="pts">${
          Math.round(r.score)}</span></li>`).join('')
        : '<li class="none">no scores yet</li>';
      return `<div><h4>${MODE_NAMES[mode]}</h4><ol>${items}</ol></div>`;
    };
    f.el.innerHTML = `<h3>${LAYOUT_NAMES[layout]}</h3><div class="cols">${col('coop')}${col('solo')}${col('both')}${col('ai')}</div>`;
  });
}
function floatArea() {
  const p = ui.lobbyPanel.getBoundingClientRect();
  const tag = ui.replayTag.hidden ? 0 : ui.replayTag.getBoundingClientRect().bottom;
  return { left: 8, top: tag + 10, right: p.left - 18, bottom: window.innerHeight - 8 };
}
const overlaps = (a, b) => a.x < b.x + b.w + FLOAT_GAP && b.x < a.x + a.w + FLOAT_GAP && a.y < b.y + b.h + FLOAT_GAP && b.y < a.y + a.h + FLOAT_GAP;
function placeFloaters(area) {
  // non-overlapping random start positions (cards are already sized with floatScale)
  for (const f of floaters) f.placed = false;
  for (const f of floaters) {
    for (let tries = 0; tries < 300 && !f.placed; tries++) {
      f.x = area.left + Math.random() * Math.max(0, area.right - area.left - f.w);
      f.y = area.top + Math.random() * Math.max(0, area.bottom - area.top - f.h);
      f.placed = floaters.every((g) => g === f || !g.placed || !overlaps(f, g));
    }
    f.placed = true;
  }
}
let floatAreaKey = '';
uiTick = (dt, time) => {
  stepDemo(performance.now());
  const home = document.body.classList.contains('at-home') && !ui.menu.hidden && floaters.length > 0;
  const area = floatArea();
  const aw = area.right - area.left, ah = area.bottom - area.top;
  if (!home || aw < 160 || ah < 160) { ui.floaters.hidden = true; return; }
  ui.floaters.hidden = false;
  // natural card size (unscaled), then the scale at which all cards fit in ~45% of the area
  const natW = floaters[0].el.offsetWidth, natH = Math.max(...floaters.map((f) => f.el.offsetHeight));
  const fitScale = Math.min(1, Math.sqrt((0.45 * aw * ah) / (floaters.length * (natW + FLOAT_GAP) * (natH + FLOAT_GAP))),
    aw / (natW + FLOAT_GAP), ah / (natH + FLOAT_GAP));
  if (fitScale < 0.5) { ui.floaters.hidden = true; return; }  // too small to read: hide rather than overlap
  floatScale = fitScale;
  for (const f of floaters) { f.w = f.el.offsetWidth * floatScale; f.h = f.el.offsetHeight * floatScale; }
  const key = `${Math.round(aw / 40)}x${Math.round(ah / 40)}`;
  if (key !== floatAreaKey || floaters.some((f) => !f.placed)) { floatAreaKey = key; placeFloaters(area); }
  for (const f of floaters) { f.x += f.vx * dt; f.y += f.vy * dt; }
  for (let pass = 0; pass < 3; pass++) {
    // card vs card: push apart along the shallower axis and bounce
    for (let i = 0; i < floaters.length; i++) {
      for (let j = i + 1; j < floaters.length; j++) {
        const a = floaters[i], b = floaters[j];
        if (!overlaps(a, b)) continue;
        const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x) + FLOAT_GAP;
        const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y) + FLOAT_GAP;
        if (ox < oy) {
          const s = a.x < b.x ? -1 : 1;
          a.x += s * ox / 2; b.x -= s * ox / 2;
          if ((b.vx - a.vx) * s > 0) [a.vx, b.vx] = [b.vx, a.vx];
        } else {
          const s = a.y < b.y ? -1 : 1;
          a.y += s * oy / 2; b.y -= s * oy / 2;
          if ((b.vy - a.vy) * s > 0) [a.vy, b.vy] = [b.vy, a.vy];
        }
      }
    }
    // walls: the free area's edges (menu panel on the right, replay tag on top)
    for (const f of floaters) {
      if (f.x < area.left) { f.x = area.left; f.vx = Math.abs(f.vx); }
      if (f.x > area.right - f.w) { f.x = area.right - f.w; f.vx = -Math.abs(f.vx); }
      if (f.y < area.top) { f.y = area.top; f.vy = Math.abs(f.vy); }
      if (f.y > area.bottom - f.h) { f.y = area.bottom - f.h; f.vy = -Math.abs(f.vy); }
    }
  }
  for (const f of floaters) {
    const rot = Math.sin(time * 0.9 + f.phase) * 2;
    // scale about the centre, so translate to the scaled box's top-left minus the unscaled offset
    const ox = (f.el.offsetWidth - f.w) / 2, oy = (f.el.offsetHeight - f.h) / 2;
    f.el.style.transform = `translate(${(f.x - ox).toFixed(1)}px, ${(f.y - oy).toFixed(1)}px) rotate(${rot.toFixed(2)}deg) scale(${floatScale.toFixed(3)})`;
  }
};

// ---------------------------------------------------------- HUD
function renderOrders(orders) {
  const box = $('orders');
  box.innerHTML = '';
  for (const ings of orders.slice(0, 4)) {
    const el = document.createElement('div');
    el.className = 'ticket';
    el.innerHTML = `<div class="head"><i style="background:${rgbCss(soupColor(ings))}"></i></div><div class="ings">${
      ings.map((i) => `<i style="background:${rgbCss(i === 'onion' ? C.onion : C.tomato)}"></i>`).join('')}</div>`;
    box.appendChild(el);
  }
}
// Soup Rush: live order queue (oldest on the left) with a draining time bar per ticket
const ticketEls = new Map();
function ticketHtml(ings) {
  return `<div class="head"><i style="background:${rgbCss(soupColor(ings))}"></i></div><div class="ings">${
    ings.map((i) => `<i style="background:${rgbCss(i === 'onion' ? C.onion : C.tomato)}"></i>`).join('')}</div>`;
}
function updateOrders(orders, events) {
  const box = $('orders');
  const live = new Set(orders.map((o) => o.id));
  const gone = new Map((events || []).filter((e) => e.id !== undefined).map((e) => [e.id, e.type]));
  for (const [id, el] of ticketEls) {
    if (live.has(id)) continue;
    ticketEls.delete(id);
    el.classList.add(gone.get(id) === 'expired' ? 'expired' : 'served');
    setTimeout(() => el.remove(), 450);
  }
  for (const o of orders) {
    let el = ticketEls.get(o.id);
    if (!el) {
      el = document.createElement('div');
      el.className = 'ticket timed enter';
      el.innerHTML = ticketHtml(o.recipe) + '<div class="tbar"><i></i></div>';
      box.appendChild(el);
      ticketEls.set(o.id, el);
      requestAnimationFrame(() => el.classList.remove('enter'));
    }
    const bar = el.querySelector('.tbar i');
    bar.style.transitionDuration = `${tickMs}ms`;
    bar.style.width = `${(o.left * 100).toFixed(1)}%`;
    el.classList.toggle('hurry', o.left < 0.25);
    bar.style.background = o.left > 0.5 ? '#52c46a' : o.left > 0.25 ? '#f5b83d' : '#ff5a4f';
  }
  for (const e of events || []) {
    if (e.type === 'served') popScore(`+20${e.tip ? `  +${e.tip} tip` : ''}`, e.tip ? 'tip' : 'ok');
    else if (e.type === 'expired') popScore('-10  order missed', 'bad');
    else if (e.type === 'wasted') popScore(e.penalty ? `-${e.penalty}  nobody ordered that!` : 'Nobody ordered that!', 'bad');
  }
}
function clearOrders() { ticketEls.clear(); $('orders').innerHTML = ''; }
function popScore(text, kind) {
  const el = document.createElement('div');
  el.className = `score-pop ${kind}`;
  el.textContent = text;
  $('hud').appendChild(el);
  setTimeout(() => el.remove(), 1500);
}
function setHud(score, timeLeft) {
  $('score-val').textContent = Math.round(score);
  const s = Math.max(0, Math.ceil(timeLeft));
  $('timer').textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  $('timer').classList.toggle('low', s <= 15);
}

// ---------------------------------------------------------- server messages
function renderRoom(msg) {
  const single = SINGLE.includes(msg.mode);
  $('mode-line').innerHTML = `<span class="tag">${MODE_NAMES[msg.mode]}</span>`;
  $('room-code').textContent = msg.code;
  $('code-line').querySelector('.muted').textContent = single ? '(friends can watch with this code)' : '(share this link or code)';
  const dot = (i) => `<span class="dot" style="background:${rgbCss(C.players[i])}"></span>`;
  const n = msg.slots[0] === null ? '<span class="muted">empty</span>' : esc(msg.slots[0]);
  const you0 = msg.you === 0 ? 'you' : '';
  if (msg.mode === 'solo') $('slots').innerHTML = `<li class="${you0}">${dot(0)}${n} <span class="muted">the only chef</span></li>`;
  else if (msg.mode === 'both') $('slots').innerHTML = `<li class="${you0}">${dot(0)}${dot(1)}${n} <span class="muted">drives both</span></li>`;
  else if (msg.mode === 'ai') $('slots').innerHTML = `<li class="${you0}">${dot(0)}${n}</li><li>${dot(1)}AI <span class="ai">AI</span> <span class="muted">doing its best</span></li>`;
  else {
    $('slots').innerHTML = msg.slots.map((s, i) => `<li class="${i === msg.you ? 'you' : ''}">${dot(i)}${
      s === null ? '<span class="muted">empty seat</span>' : esc(s)}</li>`).join('');
  }
  for (const o of $('layout-room').options) {
    o.disabled = msg.mode === 'solo' && (msg.no_pure_solo || NO_PURE_SOLO).includes(o.value);
    o.dataset.note = o.disabled ? 'needs two chefs' : '';
  }
  $('layout-room').value = msg.layout;
  $('layout-room').disabled = msg.status !== 'lobby' || msg.you < 0;
  $('spectators').textContent = msg.spectators ? `${msg.spectators} watching` : '';
  $('start').disabled = msg.status !== 'lobby' || msg.you < 0;
  $('start').textContent = msg.status === 'playing' ? 'Game in progress…' : (msg.you < 0 ? 'Watching' : 'Start');
  $('last').textContent = msg.last_score !== null ? `Last round: ${msg.last_score} coins` : '';
  syncDropdowns();
}

ws.onmessage = (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.type === 'room') {
    ui.error.textContent = '';
    const entering = !inRoom;
    inRoom = true;
    ui.home.hidden = true; ui.room.hidden = false; ui.board.hidden = false;
    you = msg.you;
    roomMode = msg.mode;
    history.replaceState(null, '', `?room=${msg.code}`);
    renderRoom(msg);
    if (entering || (msg.terrain && !playing && msg.terrain.join() !== (terrain || []).join())) {
      setKitchen(msg.terrain); prev = cur = null;
    }
    updateHomeLayout();
    if ($('board-layout').value !== msg.layout || $('board-mode').value !== msg.mode) showBoardFor(msg.layout, msg.mode);
  } else if (msg.type === 'start') {
    playing = true;
    chefNames = msg.names || [];
    lastScore = 0;
    $('timer').classList.remove('flash');
    roomMode = msg.mode;
    activeChef = null;
    tickMs = msg.tick_ms;
    setKitchen(msg.layout.terrain);
    clearOrders();
    if (!msg.timed_orders) renderOrders(msg.layout.orders);
    prev = cur = null;
    $('help').innerHTML = 'WASD / arrows: move &middot; Space: pick up / put down / cook / serve' +
      (msg.mode === 'both' ? ' &middot; Shift: switch chef' : '');
    ui.menu.hidden = true; ui.end.hidden = true; ui.tutorial.hidden = true; ui.hud.hidden = false;
    showTouch(true);
    updateHomeLayout();
  } else if (msg.type === 'state') {
    if (msg.orders) updateOrders(msg.orders, msg.events);
    prev = cur || msg.state;
    cur = msg.state;
    activeChef = msg.active;
    recvAt = performance.now();
    if (msg.score > lastScore && msg.time_left <= 1.0) {  // easter egg: served in the final second
      toast('CLUTCH!', true);
      $('timer').classList.add('flash');
    }
    lastScore = msg.score;
    setHud(msg.score, msg.time_left);
  } else if (msg.type === 'end') {
    playing = false;
    releaseAll();
    showTouch(false);
    $('end-score').textContent = Math.round(msg.score);
    $('end-title').textContent = msg.score === 0 ? 'Let him… not cook' : "Time's up!";  // easter egg
    $('end-chefs').innerHTML = `${LAYOUT_NAMES[msg.layout] || esc(msg.layout)} &middot; ${MODE_NAMES[msg.mode]} &middot; ${
      msg.players.map((p) => esc(p.name)).join(' &amp; ')}`;
    const top = msg.rank <= msg.board.length;
    $('end-rank').textContent = msg.rank === 1 ? 'New #1 for this kitchen!'
      : (top ? `#${msg.rank} on the top-10 board` : `Ranked #${msg.rank} (top 10 shown)`);
    $('end-rank').classList.toggle('top', top);
    renderBoard($('end-rows'), msg.board, top ? msg.rank - 1 : -1);
    showBoardFor(msg.layout, msg.mode);
    ui.hud.hidden = true; ui.end.hidden = false;
  } else if (msg.type === 'leaderboard') {
    if (msg.layout === $('board-layout').value && msg.mode === $('board-mode').value) renderBoard($('board-rows'), msg.rows);
  } else if (msg.type === 'leaderboards') {
    terrains = msg.terrains || terrains;
    renderFloaters(msg.boards);
    syncDropdowns();
  } else if (msg.type === 'demo') {
    demo = msg;
    startDemo();
  } else if (msg.type === 'error') {
    ui.error.textContent = msg.msg;
  }
};
ws.onclose = () => {
  ui.error.textContent = 'Disconnected from server. Refresh to reconnect.';
  ui.menu.hidden = false; ui.hud.hidden = true;
  showTouch(false);
};
requestAnimationFrame(updateHomeLayout);

// ---------------------------------------------------------- keyboard
const KEYMAP = {
  ArrowUp: 'up', KeyW: 'up', ArrowDown: 'down', KeyS: 'down', ArrowLeft: 'left', KeyA: 'left',
  ArrowRight: 'right', KeyD: 'right', Space: 'interact', KeyE: 'interact',
  ShiftLeft: 'swap', ShiftRight: 'swap', KeyQ: 'swap',
};
const down = new Set();
function releaseAll() { for (const a of down) send({ type: 'key', action: a, down: false }); down.clear(); }
window.addEventListener('keydown', (e) => {
  const a = KEYMAP[e.code];
  if (!playing || !a) return;
  e.preventDefault();
  if (e.repeat || down.has(a)) return;
  down.add(a);
  send({ type: 'key', action: a, down: true });
});
window.addEventListener('keyup', (e) => {
  const a = KEYMAP[e.code];
  if (!a || !down.has(a)) return;
  down.delete(a);
  send({ type: 'key', action: a, down: false });
});
window.addEventListener('blur', releaseAll);

// ---------------------------------------------------------- touch (phones)
// Left: a floating joystick that acts like WASD (strongest axis wins, like holding one key).
// Right: a big action button (= Space) and, in "Control both", a swap button (= Shift).
const isTouch = matchMedia('(pointer: coarse)').matches || navigator.maxTouchPoints > 0;
if (isTouch) document.body.classList.add('touch');
function press(a, on) {
  if (on) { if (!playing || down.has(a)) return; down.add(a); send({ type: 'key', action: a, down: true }); }
  else { if (!down.has(a)) return; down.delete(a); send({ type: 'key', action: a, down: false }); }
}
const stickEl = $('stick'), knobEl = $('knob'), zone = $('stick-zone');
let stickId = null, stickDir = null, stickHome = null;
function setStickDir(d) {
  if (d === stickDir) return;
  if (stickDir) press(stickDir, false);
  stickDir = d;
  if (d) press(d, true);
}
function resetStick() {
  stickId = null; setStickDir(null);
  stickEl.classList.remove('active');
  stickEl.style.left = stickEl.style.top = stickEl.style.bottom = '';
  knobEl.style.transform = '';
}
function stickMove(e) {
  const R = stickEl.offsetWidth / 2;
  let dx = e.clientX - stickHome.x, dy = e.clientY - stickHome.y;
  const len = Math.hypot(dx, dy), max = R * 0.75;
  if (len > max) { dx *= max / len; dy *= max / len; }
  knobEl.style.transform = `translate(${dx}px, ${dy}px)`;
  if (len < R * 0.3) return setStickDir(null);  // dead zone
  setStickDir(Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 'right' : 'left') : (dy > 0 ? 'down' : 'up'));
}
zone.addEventListener('pointerdown', (e) => {
  if (stickId !== null) return;
  e.preventDefault();
  stickId = e.pointerId;
  zone.setPointerCapture(e.pointerId);
  const R = stickEl.offsetWidth / 2, zr = zone.getBoundingClientRect();
  // the stick jumps to where the thumb lands, so you never have to aim for it
  const x = Math.min(Math.max(e.clientX, zr.left + R + 8), zr.right - R - 8);
  const y = Math.min(Math.max(e.clientY, zr.top + R + 8), zr.bottom - R - 8);
  stickEl.style.left = `${x - zr.left - R}px`; stickEl.style.top = `${y - zr.top - R}px`; stickEl.style.bottom = 'auto';
  stickEl.classList.add('active');
  stickHome = { x, y };
  stickMove(e);
});
zone.addEventListener('pointermove', (e) => { if (e.pointerId === stickId) stickMove(e); });
for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) {
  zone.addEventListener(ev, (e) => { if (e.pointerId === stickId) resetStick(); });
}
function holdButton(el, action) {
  const off = () => { el.classList.remove('on'); press(action, false); };
  el.addEventListener('pointerdown', (e) => {
    e.preventDefault(); el.setPointerCapture(e.pointerId);
    el.classList.add('on'); press(action, true);
    if (navigator.vibrate) navigator.vibrate(12);
  });
  for (const ev of ['pointerup', 'pointercancel', 'lostpointercapture']) el.addEventListener(ev, off);
  el.addEventListener('contextmenu', (e) => e.preventDefault());
}
holdButton($('t-act'), 'interact');
holdButton($('t-swap'), 'swap');
function showTouch(on) {
  if (!isTouch) return;
  $('touch').hidden = !on;
  $('t-swap').hidden = roomMode !== 'both';
  if (!on) resetStick();
}
if (isTouch) {
  document.querySelector('#tutorial .controls').innerHTML =
    '<div><b>Left thumb</b> <span class="muted">drag anywhere on the left to move / turn</span></div>' +
    '<div><b>&#9995; button</b> <span class="muted">pick up, put down, cook, serve</span></div>' +
    '<div><b>&#8644; button</b> <span class="muted">Control both: switch chef</span></div>';
  document.querySelectorAll('#tutorial kbd').forEach((k) => { if (k.textContent === 'Space') k.textContent = '✋'; });
}
if (isTouch) document.querySelector('#solo-mode [data-mode=both] span').textContent = 'You drive two chefs. ⇄ swaps.';
