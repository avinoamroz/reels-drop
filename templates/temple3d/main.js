import { clamp } from './lib.js';
import { R, S, cam, reel, proj, st } from './stage.js';
const mod = await import(`./shots_${reel}.js`); const api = await mod.init();
window.frame = (name, t, d, k) => { const pts = {}; st.shot = name; api.shots[name](t, d, k, (n, p) => { pts[n] = proj(p); }, clamp(t / d)); for (const n in pts) if (Array.isArray(pts[n]) && pts[n].length === 3 && typeof pts[n][0] !== 'number') pts[n] = proj(pts[n]); R.render(S, cam); return { img: R.domElement.toDataURL('image/jpeg', .93), pts }; };
window.ready = true;
