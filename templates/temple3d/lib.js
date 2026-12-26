// temple3d/lib.js: small building kit for the Temple Mount reels (three.js, drawn frame by frame, no real time)
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
export { THREE, mergeGeometries };
export const C = 0.4572;                       // one cubit in metres (18 inches)
export const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
export const seg = (t, a, b) => clamp((t - a) / (b - a || 1e-6));
export const ease = u => u * u * (3 - 2 * u);
export const eout = u => 1 - Math.pow(1 - clamp(u), 3);
export const mix = (a, b, u) => a + (b - a) * u;
export const mix3 = (a, b, u) => a.map((v, i) => mix(v, b[i], u));
export function rng(seed) { let s = seed >>> 0; return () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const V = (x, y, z) => new THREE.Vector3(x, y, z);

// ---------------------------------------------------------------- textures (all drawn here)
function canvas(w, h, f) { const c = document.createElement('canvas'); c.width = w; c.height = h; f(c.getContext('2d'), w, h); return c; }
function tex(c, rep = true, srgb = true) { const t = new THREE.CanvasTexture(c); if (rep) t.wrapS = t.wrapT = THREE.RepeatWrapping; if (srgb) t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t; }
function speckle(g, w, h, n, a, r) { for (let i = 0; i < n; i++) { const v = r() < 0.5 ? 0 : 255; g.fillStyle = `rgba(${v},${v},${v},${a * r()})`; const s = 1 + r() * 5; g.fillRect(r() * w, r() * h, s, s * (0.4 + r())); } }
/** ashlar masonry, 12 m x 8 m per tile: courses with a drafted margin round every stone */
export function ashlar(base = [226, 208, 172], seed = 3, rows = 8, m = 0.1) {
  const r = rng(seed); const W = 1536, H = 1024, ch = H / rows;
  const col = canvas(W, H, (g) => {
    for (let j = 0; j < rows; j++) { let x = -r() * 200; while (x < W) { const bw = 150 + r() * 190; const k = 0.88 + r() * 0.18, w = r() * 14 - 7;
      const f = (q) => `rgb(${base.map((v, i) => clamp(v * k * q + (i == 0 ? w : i == 2 ? -w : 0), 0, 255) | 0)})`;
      g.fillStyle = f(0.6); g.fillRect(x, j * ch, bw, ch); g.fillStyle = f(1.02); g.fillRect(x + 3, j * ch + 3, bw - 6, ch - 6);
      g.fillStyle = f(0.86); g.fillRect(x + ch * m, j * ch + ch * m, bw - 2 * ch * m, ch * (1 - 2 * m)); g.fillStyle = f(0.97); g.fillRect(x + ch * m + 3, j * ch + ch * m + 4, bw - 2 * ch * m - 5, ch * (1 - 2 * m) - 7); x += bw; } }
    speckle(g, W, H, 9000, 0.10, r);
  }); return tex(col);
}
export const noiseTex = (base, amt = 26, seed = 5, n = 14000) => { const r = rng(seed); return tex(canvas(512, 512, (g, w, h) => { g.fillStyle = `rgb(${base})`; g.fillRect(0, 0, w, h); for (let i = 0; i < 160; i++) { const v = r() < .5 ? 0 : 255; const x = r() * w, y = r() * h, R = 20 + r() * 90; const G = g.createRadialGradient(x, y, 0, x, y, R); G.addColorStop(0, `rgba(${v},${v},${v},${amt / 900})`); G.addColorStop(1, `rgba(${v},${v},${v},0)`); g.fillStyle = G; g.fillRect(x - R, y - R, 2 * R, 2 * R); } speckle(g, w, h, n, amt / 255, r); })); };
export const paving = (base = [214, 197, 165], seed = 9) => { const r = rng(seed); return tex(canvas(1024, 1024, (g, w, h) => { const n = 8, s = w / n; for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const k = 0.86 + r() * 0.2; g.fillStyle = `rgb(${base.map(v => v * k * 0.7 | 0)})`; g.fillRect(i * s, j * s, s, s); g.fillStyle = `rgb(${base.map(v => clamp(v * k, 0, 255) | 0)})`; g.fillRect(i * s + 2, j * s + 2, s - 4, s - 4); } speckle(g, w, h, 7000, 0.09, r); })); };
/** cedar panels overlaid with gold: palm trees and open flowers in low relief (1 Kings 6:29) */
export function goldPanel(dark = false) { return tex(canvas(512, 1024, (g, w, h) => {
  const G = g.createLinearGradient(0, 0, w, h); G.addColorStop(0, dark ? '#8a5a1e' : '#c8902f'); G.addColorStop(.5, dark ? '#a06d25' : '#e2b04a'); G.addColorStop(1, dark ? '#7c4f1a' : '#b97f28'); g.fillStyle = G; g.fillRect(0, 0, w, h);
  g.strokeStyle = '#6e4312'; g.lineWidth = 10; g.strokeRect(14, 14, w - 28, h - 28); g.strokeStyle = '#f7d68a'; g.lineWidth = 3; g.strokeRect(26, 26, w - 52, h - 52);
  const palm = (cx, by, H) => { for (const [c, o] of [['#6b4111', 5], ['#f4cf7c', 0]]) { g.strokeStyle = c; g.lineCap = 'round'; g.lineWidth = 16; g.beginPath(); g.moveTo(cx + o, by + o); g.lineTo(cx + o, by - H + o); g.stroke(); g.lineWidth = 8; for (let i = -4; i <= 4; i++) { const a = -Math.PI / 2 + i * 0.36; g.beginPath(); g.moveTo(cx + o, by - H + o); g.quadraticCurveTo(cx + o + Math.cos(a) * 90, by - H + o + Math.sin(a) * 100, cx + o + Math.cos(a) * 170, by - H + o + Math.sin(a) * 90 + Math.abs(i) * 26); g.stroke(); } } };
  palm(w / 2, 480, 250); palm(w / 2, 950, 250);
  for (const y of [510, 60]) for (let i = 0; i < 5; i++) { const x = 70 + i * 93; for (let k = 0; k < 6; k++) { g.fillStyle = '#f4cf7c'; g.beginPath(); g.ellipse(x + Math.cos(k * 1.047) * 13, y + Math.sin(k * 1.047) * 13, 9, 9, 0, 0, 7); g.fill(); } g.fillStyle = '#6b4111'; g.beginPath(); g.arc(x, y, 6, 0, 7); g.fill(); }
})); }
export const planks = () => { const r = rng(21); return tex(canvas(512, 512, (g, w, h) => { for (let i = 0; i < 8; i++) { const k = .8 + r() * .3; g.fillStyle = `rgb(${126 * k | 0},${72 * k | 0},${38 * k | 0})`; g.fillRect(i * 64, 0, 62, h); g.fillStyle = '#2a1408'; g.fillRect(i * 64 + 62, 0, 2, h); for (let j = 0; j < 40; j++) { g.fillStyle = `rgba(40,15,5,${r() * .18})`; g.fillRect(i * 64 + r() * 60, 0, 1 + r() * 2, h); } } })); };
export const veilTex = () => { const r = rng(8); return tex(canvas(512, 1024, (g, w, h) => { const cs = ['#1f2c6b', '#472060', '#7d1a30', '#472060', '#1f2c6b'], q = g.createLinearGradient(0, 0, 0, h); cs.forEach((c, i) => q.addColorStop(i / 4, c)); g.fillStyle = q; g.fillRect(0, 0, w, h); g.strokeStyle = 'rgba(236,190,96,.5)'; for (let y = 0; y < h; y += 128) { g.lineWidth = 4; g.beginPath(); g.moveTo(0, y + 6); g.lineTo(w, y + 6); g.moveTo(0, y + 20); g.lineTo(w, y + 20); g.stroke(); g.lineWidth = 3; for (let x = 0; x < w; x += 64) { g.beginPath(); g.moveTo(x + 32, y + 40); g.lineTo(x + 52, y + 74); g.lineTo(x + 32, y + 108); g.lineTo(x + 12, y + 74); g.closePath(); g.stroke(); g.beginPath(); g.arc(x + 32, y + 74, 6, 0, 7); g.stroke(); } } for (let i = 0; i < 9000; i++) { g.fillStyle = `rgba(0,0,0,${r() * .16})`; g.fillRect(r() * w, r() * h, 2, 6); } })); };
export const softDot = (inner = 'rgba(255,255,255,1)', outer = 'rgba(255,255,255,0)') => tex(canvas(128, 128, (g) => { const G = g.createRadialGradient(64, 64, 0, 64, 64, 64); G.addColorStop(0, inner); G.addColorStop(.35, inner.replace(/,1\)$/, ',.55)')); G.addColorStop(1, outer); g.fillStyle = G; g.fillRect(0, 0, 128, 128); }), false);

// ---------------------------------------------------------------- geometry
/** box with texture coordinates in metres (tw x th metres per tile) */
export function box(w, h, d, x = 0, y = 0, z = 0, tw = 12, th = 8) {
  const g = new THREE.BoxGeometry(w, h, d); const p = g.attributes.position, n = g.attributes.normal, uv = g.attributes.uv; g.translate(x, y + h / 2, z);
  for (let i = 0; i < p.count; i++) { const X = p.getX(i), Y = p.getY(i), Z = p.getZ(i); if (Math.abs(n.getY(i)) > .5) uv.setXY(i, X / tw, Z / th); else if (Math.abs(n.getX(i)) > .5) uv.setXY(i, Z / tw, Y / th); else uv.setXY(i, X / tw, Y / th); }
  return g; }
export const mesh = (g, m, sh = true) => { const o = new THREE.Mesh(Array.isArray(g) ? mergeGeometries(g.map(q => q.index ? q.toNonIndexed() : q)) : g, m); o.castShadow = o.receiveShadow = sh; return o; };
export const cyl = (r0, r1, h, x, y, z, n = 32) => { const g = new THREE.CylinderGeometry(r1, r0, h, n); g.translate(x, y + h / 2, z); return g; };
/** thin bars along the 12 edges of boxes: a blueprint. b = [x0,y0,z0,x1,y1,z1] */
export function frameBars(b, th = 0.12) { const [x0, y0, z0, x1, y1, z1] = b; const o = []; const B = (a, c) => { const w = Math.abs(a[0] - c[0]) + th, h = Math.abs(a[1] - c[1]) + th, d = Math.abs(a[2] - c[2]) + th; const g = new THREE.BoxGeometry(w, h, d); g.translate((a[0] + c[0]) / 2, (a[1] + c[1]) / 2, (a[2] + c[2]) / 2); o.push(g); };
  for (const y of [y0, y1]) { B([x0, y, z0], [x1, y, z0]); B([x0, y, z1], [x1, y, z1]); B([x0, y, z0], [x0, y, z1]); B([x1, y, z0], [x1, y, z1]); }
  for (const x of [x0, x1]) for (const z of [z0, z1]) B([x, y0, z], [x, y1, z]); return o; }

/** masonry made of separate stones, so it can be built stone by stone or blown away as dust */
export class Stones {
  constructor(seed = 1, tint = [0.90, 0.80, 0.62], vary = 0.13) { this.b = []; this.r = rng(seed); this.tint = tint; this.vary = vary; }
  /** wall along x or z. holes = [[along0, along1, y0, y1]] in wall coordinates measured from its start */
  wall(x0, z0, x1, z1, y0, y1, th, bl, bh, holes = [], tag = 0) {
    const L = Math.hypot(x1 - x0, z1 - z0), ax = Math.abs(x1 - x0) > Math.abs(z1 - z0); const ux = (x1 - x0) / L, uz = (z1 - z0) / L; const n = Math.max(1, Math.round((y1 - y0) / bh)), h = (y1 - y0) / n;
    for (let j = 0; j < n; j++) { const cuts = [0]; let s = (j % 2 ? .5 : 1) * bl; while (s < L - bl * .3) { cuts.push(s); s += bl * (0.8 + this.r() * .4); } cuts.push(L); const y = y0 + j * h;
      for (const H of holes) if (y + h * .5 > H[2] && y + h * .5 < H[3]) for (const e of [H[0], H[1]]) if (e > 0 && e < L) cuts.push(e);
      cuts.sort((a, b) => a - b);
      for (let i = 0; i < cuts.length - 1; i++) { const a = cuts[i], b = cuts[i + 1]; if (b - a < .05) continue; const m = (a + b) / 2; if (holes.some(H => m > H[0] && m < H[1] && y + h * .5 > H[2] && y + h * .5 < H[3])) continue;
        this.add(x0 + ux * m, y + h / 2, z0 + uz * m, ax ? b - a : th, h, ax ? th : b - a, tag); } } return this; }
  add(x, y, z, w, h, d, tag = 0) { const k = 1 + (this.r() - .5) * 2 * this.vary, q = (this.r() - .5) * .05; this.b.push({ x, y, z, w, h, d, tag, k, q, r: this.r(), r2: this.r(), r3: this.r() }); return this; }
  build(mat, gap = 0.035) { this.gap = gap; const g = new THREE.BoxGeometry(1, 1, 1); const M = this.m = new THREE.InstancedMesh(g, mat, this.b.length); M.castShadow = M.receiveShadow = true; M.frustumCulled = false; const c = new THREE.Color();
    this.b.forEach((b, i) => { c.setRGB((this.tint[0] + b.q) * b.k, this.tint[1] * b.k, (this.tint[2] - b.q) * b.k); M.setColorAt(i, c); }); this.y0 = Math.min(...this.b.map(b => b.y)); this.y1 = Math.max(...this.b.map(b => b.y)); this.pose(() => null); return M; }
  /** f(block) -> null (in place) or {dx,dy,dz,s,rx,ry} */
  pose(f) { const o = new THREE.Object3D(); this.b.forEach((b, i) => { const p = f(b, i); const s = p ? p.s ?? 1 : 1; o.position.set(b.x + (p?.dx || 0), b.y + (p?.dy || 0), b.z + (p?.dz || 0)); o.rotation.set(p?.rx || 0, p?.ry || 0, 0); const j = 1 - (b.r3 * .012); o.scale.set(Math.max(1e-4, (b.w - this.gap) * s * (b.w < b.d ? j : 1)), Math.max(1e-4, (b.h - this.gap) * s), Math.max(1e-4, (b.d - this.gap) * s * (b.w < b.d ? 1 : j))); o.updateMatrix(); this.m.setMatrixAt(i, o.matrix); }); this.m.instanceMatrix.needsUpdate = true; this.m.computeBoundingSphere(); }
  /** u 0..1: stones fly in, course by course */
  rise(u, drop = 14) { this.pose(b => { const k = (b.y - this.y0) / (this.y1 - this.y0 + .01); const s = k * .72 + b.r * .12; const e = eout((u - s) / .16); return e >= 1 ? null : e <= 0 ? { s: 0 } : { dy: (1 - e) * drop, dx: (1 - e) * (b.r2 - .5) * drop, dz: (1 - e) * (b.r3 - .5) * drop, ry: (1 - e) * 2 * (b.r2 - .5), s: .35 + .65 * e }; }); }
  /** u 0..1: the whole thing goes to dust, carried by the wind along (wx, wz), top first */
  dust(u, wx = 1, wz = .35, far = 34) { this.pose(b => { const k = 1 - (b.y - this.y0) / (this.y1 - this.y0 + .01); const e = clamp((u * 1.5 - k * .35 - b.r * .25) / .9); if (e <= 0) return null; const q = e * e; return { dx: wx * q * far * (.5 + b.r2), dz: wz * q * far * (b.r3 * 2 - .6), dy: q * far * .28 * (b.r - .15), rx: e * 5 * b.r2, ry: e * 6 * (b.r3 - .5), s: Math.pow(1 - e, 1.3) }; }); }
}
/** little robed people. p = [[x, y, z, colorHex, scale]] */
export function people(p, mat) { const body = new THREE.CylinderGeometry(.17, .34, 1.45, 8); body.translate(0, .72, 0); const head = new THREE.SphereGeometry(.16, 8, 6); head.translate(0, 1.6, 0); const arms = new THREE.BoxGeometry(.3, .55, .62); arms.translate(0, 1.12, 0);
  const g = mergeGeometries([body, head, arms].map(q => q.toNonIndexed())); const m = new THREE.InstancedMesh(g, mat, p.length); const o = new THREE.Object3D(), c = new THREE.Color(); p.forEach((q, i) => { o.position.set(q[0], q[1], q[2]); o.rotation.y = i * 1.7; o.scale.setScalar(q[4] || 1); o.updateMatrix(); m.setMatrixAt(i, o.matrix); m.setColorAt(i, c.set(q[3])); }); m.castShadow = m.receiveShadow = true; m.frustumCulled = false; return m; }

// ---------------------------------------------------------------- sky, light, fire
export function sky() { const m = new THREE.ShaderMaterial({ side: THREE.BackSide, depthWrite: false, fog: false, uniforms: { top: { value: new THREE.Color() }, hor: { value: new THREE.Color() }, sun: { value: V(1, .3, .3) }, sc: { value: new THREE.Color() }, cl: { value: 1 } },
  vertexShader: 'varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.); }',
  fragmentShader: `varying vec3 d; uniform vec3 top,hor,sun,sc; uniform float cl;
   float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);} float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
   float fb(vec2 p){float a=.5,s=0.;for(int i=0;i<5;i++){s+=a*n(p);p=p*2.03+7.;a*=.5;}return s;}
   void main(){ vec3 v=normalize(d); float y=max(v.y,0.); vec3 c=mix(hor,top,pow(y,.42)); float s=max(dot(v,normalize(sun)),0.); c+=sc*(pow(s,6.)*.35+pow(s,60.)*.7+pow(s,900.)*3.);
    vec2 q=v.xz/(y+.12)*1.1; float k=smoothstep(.48,.82,fb(q*vec2(1.,2.2)))*smoothstep(.02,.22,y)*cl; c=mix(c,mix(hor*1.15,sc,.35)+.08,k*.6); gl_FragColor=vec4(c,1.); #include <colorspace_fragment>
   }`.replace('gl_FragColor=vec4(c,1.); #include <colorspace_fragment>', 'gl_FragColor=vec4(c,1.);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n') });
  const o = new THREE.Mesh(new THREE.SphereGeometry(4000, 32, 20), m); o.frustumCulled = false; return o; }
export class Fire { constructor(pts, scale = 5, seed = 4) { const r = rng(seed); this.g = new THREE.Group(); const f = softDot('rgba(255,255,255,1)'); this.s = [];
    pts.forEach((p) => { for (let i = 0; i < 9; i++) { const sm = i > 5; const m = new THREE.SpriteMaterial({ map: f, transparent: true, depthWrite: false, blending: sm ? THREE.NormalBlending : THREE.AdditiveBlending, color: sm ? '#17110e' : '#ff5a10', fog: false, toneMapped: false }); const s = new THREE.Sprite(m); this.g.add(s); this.s.push({ s, p, ph: r(), sp: .5 + r() * .7, a: r() * 6.3, sm, k: .7 + r() * .7 }); } }); this.scale = scale; }
  at(t, u) { const S = this.scale; for (const q of this.s) { const life = (t * q.sp * (q.sm ? .35 : 1.1) + q.ph) % 1; const h = life * S * (q.sm ? 5.5 : 2.2); const w = S * q.k * (q.sm ? .8 + life * 2.6 : 1.0 * (1 - life * .72)); q.s.position.set(q.p[0] + Math.sin(q.a + t * 2) * S * .22 + (q.sm ? life * S * 1.6 : 0), q.p[1] + h, q.p[2] + Math.cos(q.a + t * 1.7) * S * .22); q.s.scale.set(w, w * (q.sm ? 1 : 1.7), 1); q.s.material.opacity = u * (q.sm ? .42 * (1 - life) * Math.min(1, life * 5) : .5 * (1 - life)); if (!q.sm) q.s.material.color.setHSL(.02 + .06 * (1 - life), 1, .42); } } }
