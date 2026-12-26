import { THREE, clamp, seg, ease, eout, mix, mix3 } from './lib.js';
import * as F from './first.js';
import { st, look, shoot } from './stage.js';
export async function init() {
  const o = F.make(); F.inside(o); st.S.add(o.G); const P = F.DIM.P, HL = F.DIM.HL, HW = F.DIM.HW; const pl = [new THREE.PointLight('#ffb45a', 0, 60, 1.6), new THREE.PointLight('#ffa040', 0, 60, 1.6), new THREE.PointLight('#ffd08a', 0, 40, 1.5)]; st.S.add(...pl);
  let mode = null; const RB = 0.1;
  const reset = () => { for (const k of ['roof', 'side', 'doors', 'furn', 'people', 'hill', 'trees', 'base', 'inside']) o[k].visible = true; o.S.m.visible = true; o.grid.visible = o.bp.visible = o.cube.visible = o.cubeF.visible = o.court.visible = false; o.fire.g.visible = false; o.altar.g.visible = true; o.inside.visible = false; o.pil.forEach(p => { p.visible = true; p.position.y = P; p.scale.setScalar(1); }); pl.forEach(p => p.intensity = 0); o.roof.position.y = 0; o.priest.visible = false; o.line.opacity = o.lineB.opacity = 1; };
  const pose = (key, f) => { if (mode !== key) { f(); mode = key; } };
  const solid = () => pose('solid', () => o.S.pose(() => null));
  const orbit = (a, r, h, tg, fov) => shoot([tg[0] + Math.cos(a) * r, h, tg[2] + Math.sin(a) * r], tg, fov);
  const dustAt = (u) => { o.S.dust(u); mode = 'd'; const g = u < .32; o.roof.visible = o.side.visible = o.doors.visible = g; o.pil.forEach((p, i) => { const e = ease(seg(u, .35 + i * .1, .75 + i * .1)); p.scale.setScalar(Math.max(.001, 1 - e)); p.position.y = P + e * 4; }); };
  const lamps = (t) => { o.lamps.forEach((s, i) => { const k = 1 + .18 * Math.sin(t * 13 + i * 2.1) + .1 * Math.sin(t * 23 + i); s.scale.set(.42 * k, .62 * k, 1); }); };
  const shots = {
    // the whole temple at frame 0, gone to dust by the end of the sentence, its measures left in the air
    open(t, d, k, pt) { reset(); st.focus = [8, 6, 0]; st.ext = 58; look('gold'); const u = seg(t, k.gone, k.gone + 2.0); if (u <= 0) solid(); else dustAt(u); o.altar.at(t, .9);
      const b = ease(seg(t, k.yet - .1, k.yet + 1.1)); if (b > 0) { o.bp.visible = true; o.line.opacity = o.lineB.opacity = b; o.bp.scale.y = mix(.02, 1, b); o.bp.position.y = P * (1 - o.bp.scale.y); } else { o.bp.scale.y = 1; o.bp.position.y = 0; }
      const a = mix(.5, .34, ease(clamp(t / d))); orbit(a, mix(98, 92, t / d), mix(20, 34, ease(t / d)), [6, 9, 0], 38); },
    // the measures written in 1 Kings, then a basketball court under them
    plan(t, d, k, pt) { reset(); o.S.m.visible = o.roof.visible = o.side.visible = o.doors.visible = o.furn.visible = o.people.visible = o.hill.visible = o.trees.visible = false; o.altar.g.visible = false; o.pil.forEach(p => p.visible = false); o.base.visible = false; o.grid.visible = true; o.bp.visible = true; o.bp.scale.y = 1; o.bp.position.y = 0; st.focus = [0, 3, 0]; st.ext = 40; look('blue');
      const c = eout(seg(t, k.court, k.court + .7)); o.court.visible = c > 0; o.court.position.y = P + .05 + (1 - c) * 14; o.court.material.opacity = c; o.lineB.opacity = 1 - .8 * c;
      const e = ease(seg(t, 0, k.court)), f = ease(seg(t, k.court - .3, k.court + 1.2)); const a = mix(.34, .2, e) - f * .1; const h = mix(34, 62, f), r = mix(80, 42, f); shoot([Math.cos(a) * r + 2, h, Math.sin(a) * r], [mix(2, 7.5, f), mix(7, 2, f), 0], mix(38, 41, f));
      pt('L0', [-HL, P, HW]); pt('L1', [HL, P, HW]); pt('W0', [HL, P, HW]); pt('W1', [HL, P, -HW]); pt('H0', [HL, P, -HW]); pt('H1', [HL, P + 13.7, -HW]); },
    // stone by stone, then the two bronze pillars
    pillars(t, d, k, pt) { reset(); st.focus = [16, 7, 0]; st.ext = 34; look('gold'); const u = clamp(t / (k.up - .1 + .001)); o.S.rise(mix(.25, 1.06, clamp(t / Math.max(.6, k.up + .2)))); mode = 'r'; o.roof.visible = o.side.visible = o.doors.visible = t > k.up; o.altar.at(t, .6);
      o.pil.forEach((p, i) => { const e = eout(seg(t, k.pil + i * .3, k.pil + i * .3 + .7)); p.position.y = P - 13 * (1 - e); p.visible = e > 0; }); const e = ease(clamp(t / d)); shoot([mix(43, 36, e), mix(3.2, 4.6, e), mix(15, 8.5, e)], [20, mix(8.6, 9.4, e), 0], 46); pt('J', [o.pil[0].position.x, P + 6, 3.4]); pt('B', [o.pil[1].position.x, P + 6, -3.4]); },
    // through the doors, down the hall
    hall(t, d, k) { reset(); solid(); o.inside.visible = true; o.people.visible = false; o.doors.visible = false; st.focus = [0, 5, 0]; st.ext = 20; look('inner'); lamps(t); const f = 1 + .05 * Math.sin(t * 17); pl[0].position.set(8, P + 4, 0); pl[0].intensity = 42 * f; pl[1].position.set(-2, P + 4, 0); pl[1].intensity = 44 * f; pl[2].position.set(-9, P + 4.5, 0); pl[2].intensity = 26; const e = ease(clamp(t / d)); shoot([mix(14.5, 5.5, e), P + mix(2.1, 2.6, e), mix(.9, 0, e)], [-9, P + mix(5.4, 4.4, e), 0], 62); },
    // roof and near wall lift away: the cube
    cube(t, d, k, pt) { reset(); o.inside.visible = true; o.people.visible = false; st.focus = [0, 7, 0]; st.ext = 32; look('gold'); const e = ease(seg(t, 0, .9)); const near = new Set([1, 7, 5]); if (e < 1) { o.S.pose(b => near.has(b.tag) || b.y > P + 14.4 ? (e >= .98 ? { s: 0 } : { dy: e * 24 * (.7 + b.r * .6), dz: near.has(b.tag) ? e * 14 : 0, s: 1 - e * .7 }) : null); mode = 'c'; } else pose('cut', () => o.S.pose(b => near.has(b.tag) || b.y > P + 14.4 ? { s: 0 } : null)); o.roof.visible = false; o.side.visible = false; o.inside.children.forEach(m => { }); o.hideNear(true);
      const c = seg(t, k.cube, k.cube + .35); o.cube.visible = o.cubeF.visible = c > 0; o.cubeF.material.opacity = .26 * c * (1 + .25 * Math.sin(t * 5)); pl[0].position.set(-9, P + 5, 0); pl[0].intensity = 90; pl[1].position.set(4, P + 5, 0); pl[1].intensity = 60; const f = ease(clamp(t / d)); shoot([mix(-6, -18, f), mix(40, 27, f), mix(66, 50, f)], [mix(-3, -8.6, f), mix(5, 4, f), 0], mix(36, 27, f)); pt('A0', [-HL, P, HW]); pt('A1', [-HL + 9.14, P, HW]); pt('T1', [-HL + 9.14, P + 9.14, HW]); pt('T0', [-HL, P + 9.14, HW]); },
    // the Ark; then one man
    ark(t, d, k) { reset(); solid(); o.hideNear(false); o.inside.visible = true; o.people.visible = false; o.doors.visible = false; st.focus = [0, 5, 0]; st.ext = 20; look('inner', { hi: .5 }); lamps(t); const m = seg(t, k.man, d); pl[0].position.set(-9.3, P + 6.8, 0); pl[0].intensity = 62; pl[1].position.set(-5.4, P + 2.6, 1.5); pl[1].intensity = 26; pl[2].position.set(3, P + 4, 0); pl[2].intensity = 60;
      if (t < k.man) { const e = ease(clamp(t / k.man)); shoot([mix(-3.2, -5.6, e), P + mix(2.0, 1.75, e), mix(1.2, .5, e)], [-9.6, P + mix(2.6, 2.2, e), 0], 58); } else { o.priest.visible = true; const x = mix(-.9, -3.1, ease(m)); o.priest.position.set(x, P + .06 + .03 * Math.abs(Math.sin(t * 5)), 0); o.priest.rotation.y = Math.PI; shoot([mix(4.6, 3.6, m), P + 1.75, mix(1.5, 1.2, m)], [-9, P + 3.0, -.1], 46); } },
    // seven years, four centuries, fire
    burn(t, d, k) { reset(); o.hideNear(false); st.focus = [8, 6, 0]; st.ext = 58; const b = seg(t, k.fire - .15, k.fire + .55); const a = mix(.75, .4, t / d);
      if (t < k.fire - .15) { const s = t * 1.25; look('day', { sun: [Math.cos(s * 1.4 + .3) * .8, .34 + .3 * Math.abs(Math.sin(s * 1.4)), .55] }); o.S.rise(mix(.12, 1.08, seg(t, 0, k.stood))); mode = 'r'; const done = t > k.stood - .25; o.roof.visible = o.side.visible = o.doors.visible = done; o.pil.forEach(p => p.visible = done); o.altar.at(t, .8); }
      else { look('night'); solid(); o.fire.g.visible = true; o.altar.g.visible = false; o.people.visible = false; o.fire.at(t * 1.1, b); pl[0].position.set(20, 16, 14); pl[0].distance = 0; pl[0].decay = 1.4; pl[0].intensity = 95 * b * (1 + .22 * Math.sin(t * 19) + .12 * Math.sin(t * 31)); pl[1].position.set(-4, 26, 16); pl[1].distance = 0; pl[1].decay = 1.4; pl[1].intensity = 80 * b * (1 + .2 * Math.sin(t * 23 + 1)); }
      orbit(a, mix(100, 88, t / d), mix(26, 15, t / d), [5, 10, 0], 38); if (t < k.fire - .15) { pl[0].intensity = pl[1].intensity = 0; } },
    // the dust comes back together, into frame 0
    loop(t, d, k) { reset(); o.hideNear(false); st.focus = [8, 6, 0]; st.ext = 58; look('gold'); const u = 1 - eout(clamp(t / (d - .1))); if (u <= .001) solid(); else dustAt(u * .95); o.altar.at(t, .9); orbit(mix(.6, .5, clamp(t / d)), 98, 20, [6, 9, 0], 38); },
  };
  o.hideNear = (h) => o.inside.children.forEach(m => { if (m.userData.n === undefined) { m.geometry?.computeBoundingBox?.(); const bb = m.geometry?.boundingBox; m.userData.n = m.isMesh && bb ? (bb.min.z > HW - .2 || bb.min.y > P + 8.9 && bb.max.z > 4.4) : false; } m.visible = !(h && m.userData.n); });
  return { shots, o };
}
