"""city_story: the history of one city in under a minute. Full-bleed real photos cut against a real street map of the city
(OpenStreetMap raster, templates/data/city_<name>/) whose buildings light up as the city grows. A big year sits in the title
zone and rolls from beat to beat, a counter card carries one number per beat, the end card shows the comment word of the
sister reel and the last line runs into the hook (circular). First pair: Tel Aviv and Jerusalem (26 Dec 2026).

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  city     "templates/data/city_tlv"
  scenes   [{at, ...}]   each scene lasts until the next one. Two kinds:
             photo: {photo, credit, kb: [cx0, cy0, z0, cx1, cy1, z1], dim, gray}
             map:   {map: [[lon, lat, width_m], [lon, lat, width_m]], light: [r0_m, r1_m], shapes, pins, line}
                    the camera eases from the first view to the second; light = buildings within r metres of `origin` glow
                    shapes: [{pts | ref, color, at, a, fill, label, label_at: [lon, lat]}]   pins: [{lon, lat, label, at, dx, dy}]
                    line: {pts, color, at, label}   drawn on from the first point to the last
  dry      true = stream beds are drawn as land, not as rivers (Jerusalem)
  origin   [lon, lat]   where the growth starts
  polys    {name: [[lon, lat], ...]}   shared outlines (shapes use "ref")
  dial     [{at, year, text, from}]   year = number or text ("586 BCE"); text = the short line under it
  count    [{at, until, from, value, prefix, suffix, sub}]
  cta      {at, word, sub}
Line fields: "say" (voice), "he" (small Hebrew line under the subtitle).
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
from common import _draw_subs
from photo_story import _load, _kb

HE_Y, SUB_Y = 1467, 1385


class CityMap:
    """street raster at 3 scales; recoloured to the navy brand look, plus a warm 'lit buildings' layer revealed by radius"""
    def __init__(s, path, origin, dry=False):
        p = os.path.join(REPO, path); m = json.load(open(f"{p}/meta.json"))
        s.S, s.Wl, s.N, s.E = m["bbox"]; s.mpp = m["mpp"]; s.mlat, s.mlon = m["m_lat"], m["m_lon"]
        g = cv2.imread(f"{p}/ground.png"); h = cv2.imread(f"{p}/height.png", cv2.IMREAD_UNCHANGED).astype(np.float32) / 10
        s.ph, s.pw = g.shape[:2]
        hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV); green = (hsv[..., 0] > 40) & (hsv[..., 0] < 80) & (hsv[..., 1] > 70)
        g[green] = (g[green] * 0.22 + np.array([58, 52, 22]) * 0.78).astype(np.uint8)
        if dry:                       # wadis are dry most of the year: no bright blue rivers
            blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 112) & (hsv[..., 2] > 130); g[blue] = (58, 52, 22)
        bld = h > 0.5; g[bld] = (98, 68, 46)
        lit = np.zeros_like(g); k = np.clip(0.55 + h / 60, 0.55, 1.0)[bld][:, None]
        lit[bld] = (np.array([92, 190, 255]) * k).astype(np.uint8)
        ox, oy = s.px(*origin)
        s.lv = []
        for f in (1, 2, 4):
            G = g if f == 1 else cv2.resize(g, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
            L = lit if f == 1 else cv2.resize(lit, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
            s.lv.append((f, G, L))
        s.origin = (ox, oy)
    def px(s, lon, lat): return (lon - s.Wl) * s.mlon / s.mpp, (s.N - lat) * s.mlat / s.mpp
    def view(s, v, cy=900):
        """(lon, lat, width_m) -> affine raster px -> screen px"""
        k = W * s.mpp / v[2]; x, y = s.px(v[0], v[1]); return np.array([[k, 0, W / 2 - k * x], [0, k, cy - k * y]], np.float64)
    def draw(s, M, r_m):
        k = M[0, 0]; f, G, L = next((l for l in s.lv[::-1] if k * l[0] <= 1.0), s.lv[0])
        A = M.copy(); A[:, :2] *= f
        out = cv2.warpAffine(G, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(46, 29, 18))
        if r_m > 0:
            l = cv2.warpAffine(L, A, (W, H), flags=cv2.INTER_LINEAR).astype(np.uint8)
            c = M @ np.array([s.origin[0], s.origin[1], 1]); R = r_m / s.mpp * k
            yy, xx = np.ogrid[0:H, 0:W]; d = np.sqrt((xx - c[0]) ** 2 + (yy - c[1]) ** 2)
            m = np.clip((R - d) / max(40.0, R * 0.12), 0, 1).astype(np.float32)[..., None]
            l = (l * m).astype(np.uint8)
            q = cv2.GaussianBlur(cv2.resize(l, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 5)
            out = cv2.add(cv2.max(out, l), cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR))
        return out


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S); CX = CXS()
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.1)); A = T.at
    CM_ = CityMap(D["city"], D["origin"], D.get("dry", False)) if D.get("city") else None
    SC = [dict(s_, t0=A(s_["at"])) for s_ in D["scenes"]]
    for k, s_ in enumerate(SC):
        s_["t1"] = SC[k + 1]["t0"] if k + 1 < len(SC) else T.END
        if s_.get("photo"): s_["im"] = _load(s_["photo"], s_.get("gray", False))
    DL = [dict(d, t0=A(d["at"])) for d in D.get("dial", [])]
    for k, d in enumerate(DL): d["t1"] = A(d["until"]) if d.get("until") else (DL[k + 1]["t0"] if k + 1 < len(DL) else T.END)
    CN = [dict(c, t0=A(c["at"]), t1=A(c["until"])) for c in D.get("count", [])]
    CTA = dict(D["cta"], t0=A(D["cta"]["at"]), t1=A(D["cta"].get("until"), T.END)) if D.get("cta") else None
    CH = sub_chunks(T, S.get("subs_replace")); hook_img = hook_make(S); HY = D.get("hook_y", 700)
    HE = [(l["t0"], T.L[k + 1]["t0"] if k + 1 < len(T.L) else T.END, S["lines"][k].get("he")) for k, l in enumerate(T.L)]
    y_ = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - y_ / 640, 0, 1) ** 1.1 * 0.8, np.clip((y_ - 1040) / 420, 0, 1) ** 1.1 * 0.62))[..., None]

    def lerp_view(a, b, u):
        return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, math.exp(math.log(a[2]) + (math.log(b[2]) - math.log(a[2])) * u))

    def scene(s_, t):
        """-> background uint8, and M for map scenes"""
        dur = max(0.5, s_["t1"] - s_["t0"]); u = min(1.0, max(0.0, (t - s_["t0"]) / dur))
        if s_.get("photo"):
            kb = s_.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.1]
            im = _kb(s_["im"], *[kb[j] + (kb[j + 3] - kb[j]) * u for j in range(3)])
            return np.clip(im * (1 - s_.get("dim", 0.12)) * VIG, 0, 255).astype(np.uint8), None
        v = s_["map"]; ue = ease(min(1.0, u * s_.get("cam_speed", 1.15))); M = CM_.view(lerp_view(v[0], v[-1], ue))
        l0, l1 = s_.get("light", [0, 0]); base = CM_.draw(M, l0 + (l1 - l0) * ease(min(1.0, u * 1.25)))
        return np.clip(base * (1 - s_.get("dim", 0.0)) * VIG, 0, 255).astype(np.uint8), M

    def overlay_map(cv, s_, M, t, al):
        def P(ll): x, y = CM_.px(*ll); q = M @ np.array([x, y, 1]); return float(q[0]), float(q[1])
        for sh in s_.get("shapes", []):
            t0 = A(sh.get("at"), s_["t0"]); a = al * seg(t, t0, t0 + 0.45)
            if a <= 0.01: continue
            pts = [P(p) for p in (D["polys"][sh["ref"]] if sh.get("ref") else sh["pts"])]; c = cv.c; col = sh.get("color", YEL)
            c.new_path(); c.move_to(*pts[0]); [c.line_to(*p) for p in pts[1:]]; c.close_path()
            cv.col(col, sh.get("fill", 0.3) * a); c.fill_preserve(); cv.col(col, a); c.set_line_width(sh.get("lw", 6)); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
            if sh.get("label"): tag(cv, sh["label"], *P(sh["label_at"]), a, col)
        ln = s_.get("line")
        if ln:
            t0 = A(ln.get("at"), s_["t0"]); u = seg(t, t0, t0 + 0.9)
            if u > 0.01:
                pts = [P(p) for p in ln["pts"]]; n = u * (len(pts) - 1); k = int(n); vis = pts[:k + 1]
                if k + 1 < len(pts): f = n - k; vis.append((pts[k][0] + (pts[k + 1][0] - pts[k][0]) * f, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * f))
                la = al * (1 - (seg(t, A(ln["off"]), A(ln["off"]) + 0.6) if ln.get("off") else 0))
                cv.line(vis, "#0B1730", 16, 0.7 * la); cv.line(vis, ln.get("color", "#2ECC71"), 9, la)
        for p in s_.get("pins", []):
            t0 = A(p.get("at"), s_["t0"]); a = al * seg(t, t0, t0 + 0.3) * (1 - (seg(t, A(p["until"]), A(p["until"]) + 0.3) if p.get("until") else 0))
            if a <= 0.01: continue
            x, y = P((p["lon"], p["lat"]))
            if not p.get("nodot"): cv.circ(x, y, 15 * WG.pop_s(t, t0), YEL, a, stroke="#0B1730", lw=4)
            tag(cv, p["label"], x + p.get("dx", 0), y + p.get("dy", -62), a, p.get("color", WHITE), p.get("size", 48))

    def tag(cv, txt, x, y, a, col=WHITE, sz=48):
        w = cv.tw(txt, sz) + 40; x = min(max(x, SAFE["x0"] + w / 2), SAFE["x1"] - w / 2)
        cv.rrect(x - w / 2, y - 37, w, 74, 18, "#0B1730", 0.86 * a)
        with LAY.role("map label"): cv.text(txt, x, y, sz, col, a, shadow=False)

    def frame(t):
        XF = 0.22; k = max(i for i, s_ in enumerate(SC) if t >= s_["t0"] or i == 0); s_ = SC[k]
        base, M = scene(s_, t); al = 1.0
        if k and t < s_["t0"] + XF:
            u = ease((t - s_["t0"]) / XF); prev, _ = scene(SC[k - 1], t); base = cv2.addWeighted(prev, 1 - u, base, u, 0); al = u
        if CTA: base = (base * (1 - 0.35 * win(t, CTA["t0"], CTA["t1"], 0.2, 0.2))).astype(np.uint8)
        cv = Canvas(base)
        if M is not None: overlay_map(cv, s_, M, t, al)
        for i, d in enumerate(DL):
            a = win(t, d["t0"], d["t1"], 0.2, 0.15)
            if a <= 0.01: continue
            with LAY.role("title"):
                y0 = d["year"]
                if isinstance(y0, int) and d.get("from") is not None: y0 = int(round(d["from"] + (y0 - d["from"]) * eout((t - d["t0"]) / 0.7)))
                cv.text(str(y0), CX, 335, 150, YEL, a, maxw=SAFE["w"])
                if d.get("text"): cv.text(d["text"], CX, 462, 66, WHITE, a, maxw=SAFE["w"])
        for c_ in CN:
            a = win(t, c_["t0"], c_["t1"], 0.2, 0.2)
            if a <= 0.01: continue
            v = WG.roll(t, c_["t0"], float(c_.get("from", 0)), float(c_["value"]), c_.get("roll", 0.9))
            cv.rrect(CX - 370, 985, 740, 240, 40, "#0B1730", 0.88 * a, stroke=YEL, lw=3, sa=a)
            with LAY.role("big number"):
                cv.text(WG.fmtn(v, 0, c_.get("prefix", ""), c_.get("suffix", "")), CX, 1075, 116, YEL, a, maxw=680)
                cv.text(c_["sub"], CX, 1173, 52, WHITE, a, maxw=680)
        if CTA:
            a = win(t, CTA["t0"], CTA["t1"], 0.2, 0.2)
            if a > 0.01:
                with LAY.role("cta"):
                    cv.text("Comment", CX, 640, 96, WHITE, a); p = 0.9 + 0.1 * WG.pop_s(t, CTA["t0"] + 0.1); w = min(850, cv.tw(CTA["word"], 124) + 110)
                    cv.rrect(CX - w / 2 * p, 800 - 100 * p, w * p, 200 * p, 54, YEL, a)
                    cv.text(CTA["word"], CX, 800, 124, NAVY0, a, maxw=w - 80, shadow=False)
                    cv.text(CTA["sub"], CX, 975, 60, WHITE, a, maxw=850)
        cr = s_.get("credit")
        if cr:
            ca = win(t, s_["t0"], s_["t1"], 0.2, 0.15) if k else 1 - seg(t, s_["t1"] - 0.15, s_["t1"])
            with LAY.role("photo credit"): cv.text(cr, CX, 1300, 36, "#C9D6EA", 0.9 * ca, bold=False, maxw=SAFE["w"])
        else:
            for x in S["sources"]:
                if not x.get("at"): continue
                a = win(t, A(x["at"]), A(x["until"]), 0.2, 0.2)
                if a > 0.01:
                    with LAY.role("source"): cv.text(x["label"] + (f", {x['year']}" if str(x["year"]) not in x["label"] else ""), CX, 1300, 36, "#C9D6EA", a, bold=False, maxw=SAFE["w"])
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, T.E(0) - 0.2, HY, 1.0)
        c2 = Canvas(out)
        with LAY.role("subtitle"):
            _draw_subs(c2, CH, t, SUB_Y, 56)
            for a0, a1, he in HE:
                if he and a0 - 0.05 <= t < a1 - 0.05:
                    p = he.split("|"); i = min(len(p) - 1, int((t - a0) / max(0.1, a1 - a0) * len(p))); im = hebrew_img(p[i], 44, (255, 210, 63))
                    sc = min(1.0, SAFE["w"] / im.shape[1]); c2.image(im, CX, HE_Y, sc, 1.0); lay_img(im, CX, HE_Y, sc, 1.0, p[i])
        return c2.out()

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(s_["t0"], "whoosh", -31) for s_ in SC[1:]] + [(c["t0"], "roll", c["t0"] + 0.8) for c in CN]
    if CTA: ev += [(CTA["t0"] + 0.1, "pop", -24)]
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True, crf=19)
    return dict(voice=J["voice"], mix=aud, line_times=[[round(l["t0"], 2), l["text"]] for l in T.L])
