"""size_story: short Instagram STORIES (10 to 15 s) about the size of Israel, at true scale. Builder (19 Dec 2026, Noam:
"stories about the size of Israel ... show how many other cities are that size"). Built on the israel_fits machinery
(Lambert azimuthal equal-area camera, true-size copies of Israel, flights), cut down and set up for stories:

  * safe layout always on (text inside x 60 to 920, y 250 to 1500), so the lower third (y 1500 to 1720) stays free of
    text for the poll / question sticker Noam adds himself (data.sticker_box draws nothing, it only reserves the area
    and the layout pass checks no text lands in it)
  * the counter panel sits in the title zone (y 250 to 520), the hook card too (it fades before the first counter)
  * plain windows: the world map fades out (city plates: Manhattan, Florida), only the named shapes stay
  * lines: true-length lines drawn on the map (the 15 km waist), growing from the first point, end ticks, a label
  * pins: dot + label for places (Jacksonville, Miami)
  * beats as in israel_fits, plus: "ll" (own tile centres, e.g. Israel dropped with its top on a city), "big" (a fixed
    text instead of the x N counter, e.g. "22,591 km²"), "sub"
Map rules: the whole land of Israel is drawn (Israel sky, Judea and Samaria (West Bank) and Gaza a slightly different
shade, the Green Line green). Copies dropped elsewhere are Israel at 22,072 km² (CBS: incl. Golan Heights and East
Jerusalem), the same outline as israel_fits. "Palestine" is never a country here.

Geo: templates/data/israel_fits_geo.json (Natural Earth 50m world, Israel shapes, targets with tiles) plus
templates/data/size_story_geo.json (data.geo_extra; MA, SVN from Natural Earth 50m; MANH = Manhattan island and NYC5 = the
other four boroughs from click_that_hood (NYC open data); LDN = Greater London boroughs).

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  cam0 [lon, lat, width_km, screen_y]; drift [d_width_frac, secs]; cams [{at, view, dur, bump}]  (as israel_fits)
  plain     [[at, until], ...]   world land fades out (and back in after)
  highlight [{target, at, until, fill, line, fa, lw}]   any target's outline (fill/line colours optional)
  beats     [{target, at, until, n, value, dec, name, sub, big, hero, hero_gap, hero_at, fill, fly, clip, ll}]
  lines     [{at, until, pts: [[lon, lat], ...], grow: 0.8, col, lw, label, lab: [lon, lat], dx, dy, size}]
  pins      [{at, until, lon, lat, text, dx, dy, size, col}]
  tags      [{at, until, lon, lat, text, size, col, dx, dy}]
  home_on   [[at, until]]   windows where the home map of Israel is drawn (default: always)
  panels    [{at, until, name, big, sub}]   the same panel as the counter, with a fixed big text
  hook_y    hook card centre (default 385);  counter_y (default 395)
"""
import os, sys, math, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
import common as CM
from israel_fits import fwd, inv, slerp, ang, R

GEOF = os.path.join(TPL, "data", "israel_fits_geo.json")
LAND, LAND_B, OCEAN0, OCEAN1 = "#1D4579", "#3C70B0", "#07142E", "#0C1D40"
TGT_FILL, TGT_LINE = "#2A5E9C", "#8FD0F5"
ISR_FILL, TERR_FILL = SKY, "#2C7DB3"
COLS = dict(white=WHITE, yellow=YEL, sky=SKY, grey="#C9D6EA", green=GREEN)


def run(S):
    use_safe(S)                                                          # stories: always the safe layout (sticker area free)
    D = S["data"]; work = workdir(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.9)); A = T.at
    G = json.load(open(GEOF))
    ex = os.path.join(REPO, D.get("geo_extra", "templates/data/size_story_geo.json"))
    if os.path.exists(ex): G["targets"].update(json.load(open(ex))["targets"])
    TXY = np.array(G["tile_xy"], float); ICEN = tuple(G["israel_centroid"])

    def rings_ll(rs): return [np.array(r, float) for r in rs]
    WORLD = [r for rs in G["world"].values() for r in rings_ll(rs)]
    for i, r in enumerate(WORLD):
        if r[:, 1].min() < -60:
            keep = ~((r[:, 1] < -89.5) | ((np.abs(r[:, 0]) > 179.9) & (r[:, 1] < -60)))
            WORLD[i] = r[keep]
    LAKES = [r for rs in G["lakes"].values() for r in rings_ll(rs)]
    HOME_I = rings_ll(G["isr49"]) + rings_ll(G["golan"]); HOME_T = rings_ll(G["wb"]) + rings_ll(G["gaza"])

    # ---------------------------------------------------------------- camera (as israel_fits)
    def cam(v): return np.array([float(v[0]), float(v[1]), math.log(float(v[2])), float(v[3]) if len(v) > 3 else 900.0])
    K0 = cam(D["cam0"]); dr = D.get("drift", [0.10, 1.5])
    keys = []; prev = K0.copy(); prev[2] += math.log(1 - dr[0])
    for c in D.get("cams", []):
        k = cam(c["view"]); t0 = A(c["at"]); d = float(c.get("dur", 1.2))
        bump = c.get("bump"); bump = (0.9 * min(1.0, ang(prev[:2], k[:2]) / 50.0)) if bump is None else float(bump)
        keys.append((t0, d, k, bump)); prev = k

    def cam_at(t):
        cur = K0.copy(); cur[2] = K0[2] + math.log(1 - dr[0] * ease(min(1.0, t / dr[1])))
        for t0, d, k, bump in keys:
            if t < t0: break
            u = ease((t - t0) / d); a0 = cur.copy()
            lon0, lat0 = a0[0], a0[1]; dl = ((k[0] - lon0 + 540) % 360) - 180
            cur = np.array([lon0 + dl * u, lat0 + (k[1] - lat0) * u, a0[2] + (k[2] - a0[2]) * u + bump * math.sin(math.pi * u), a0[3] + (k[3] - a0[3]) * u])
            if u < 1: return cur
            cur = k.copy()
        return cur

    def project(st):
        lon0, lat0, lw, sy = st; s = W / math.exp(lw)
        def P(ll):
            x, y, cc = fwd(ll[:, 0], ll[:, 1], lon0, lat0)
            return np.c_[540 + x * s, sy - y * s], cc
        return P, s

    def path(cv, pts):
        c = cv.c; c.move_to(*pts[0])
        for p in pts[1:]: c.line_to(p[0], p[1])
        c.close_path()

    def visible(pts, cc):
        if cc.max() < -0.2: return False
        return not (pts[:, 0].max() < -50 or pts[:, 0].min() > W + 50 or pts[:, 1].max() < -50 or pts[:, 1].min() > H + 50)

    def draw_rings(cv, rs, P, fill, fa, stroke=None, sa=0.0, lw=1.2):
        c = cv.c; c.new_path(); any_ = False
        for r in rs:
            if len(r) < 3: continue
            pts, cc = P(r)
            if visible(pts, cc): path(cv, pts); any_ = True
        if not any_: return
        c.set_fill_rule(cairo.FILL_RULE_WINDING)
        if fill: cv.col(fill, fa); c.fill_preserve() if stroke else c.fill()
        if stroke: cv.col(stroke, sa); c.set_line_width(lw); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
        c.new_path()

    def graticule(cv, P, s, a=1.0):
        c = cv.c; c.new_path()
        for lon in range(-180, 180, 10):
            ll = np.c_[np.full(61, lon), np.linspace(-85, 85, 61)]; pts, cc = P(ll); ok = cc > 0.05
            first = True
            for p, o in zip(pts, ok):
                if not o: first = True; continue
                (c.move_to if first else c.line_to)(p[0], p[1]); first = False
        for lat in range(-80, 81, 10):
            ll = np.c_[np.linspace(-180, 180, 121), np.full(121, lat)]; pts, cc = P(ll); ok = cc > 0.05
            first = True
            for p, o in zip(pts, ok):
                if not o: first = True; continue
                (c.move_to if first else c.line_to)(p[0], p[1]); first = False
        cv.col(SKY, 0.09 * a); c.set_line_width(1.2); c.stroke(); c.new_path()

    # ---------------------------------------------------------------- beats (true-size copies of Israel)
    def tile_ll(lon, lat): return inv(TXY[:, 0], TXY[:, 1], lon, lat)
    BEATS = []
    for b in D.get("beats", []):
        tg = G["targets"][b["target"]]
        cen = b.get("ll") or tg["tiles"][:int(b.get("n", len(tg["tiles"])))]
        n = len(cen); t0 = A(b["at"]); hero = min(n, int(b.get("hero", 3))); hg = float(b.get("hero_gap", 0.4)); fill = float(b.get("fill", 1.2))
        times = [A(x) for x in b["hero_at"]][:hero] if b.get("hero_at") else [t0 + i * hg for i in range(hero)]
        rest = n - hero; ts = (times[-1] + 0.25) if b.get("hero_at") else t0 + hero * hg
        for j in range(rest):
            u = (j + 1) / rest; times.append(ts + fill * (u ** 0.55))
        tiles = [np.c_[tile_ll(lo, la)] for lo, la in cen]
        fly = [A(x) for x in b["fly"]] if b.get("fly") else None
        if fly and not b.get("hero_at"): times[0] = fly[1]; times[1:] = [max(x, fly[1] + 0.35 + i * 0.01) for i, x in enumerate(times[1:])]
        if fly: fly[1] = times[0]
        BEATS.append(dict(b, cen=cen, n=n, times=times, tiles=tiles, t0=t0, t1=A(b.get("until"), T.END - 0.5), fly=fly,
                          rings=rings_ll(tg["rings"]), tfull=max(times), c0=A(b.get("counter_at"), t0 - 0.3), stack=np.concatenate(tiles), lens=[len(x) for x in tiles]))
    HLT = [dict(h, t0=A(h["at"]), t1=A(h.get("until"), T.END + 1), rings=rings_ll(G["targets"][h["target"]]["rings"])) for h in D.get("highlight", [])]
    TAGS = [dict(g, t0=A(g["at"]), t1=A(g.get("until"), T.END + 1)) for g in D.get("tags", [])]
    PINS = [dict(g, t0=A(g["at"]), t1=A(g.get("until"), T.END + 1)) for g in D.get("pins", [])]
    LINES = [dict(l, t0=A(l["at"]), t1=A(l.get("until"), T.END + 1), P=np.array(l["pts"], float)) for l in D.get("lines", [])]
    PLAIN = [(A(w_[0]), A(w_[1])) for w_ in D.get("plain", [])]
    HOMEON = [(A(w_[0]), A(w_[1])) for w_ in D.get("home_on", [])]
    DIM = [(A(d_["at"]), A(d_.get("until"), T.END + 1)) for d_ in D.get("dim", [])]
    if S.get("end"): DIM.append((A(S["end"].get("at"), T.S(len(T.L) - 1)), A(S["end"].get("until"), T.END + 1)))
    CH = sub_chunks(T, S.get("subs_replace")); hook_img = hook_make(S, size=D.get("hook_size", 104)); HY = D.get("hook_y", 385)
    CY = D.get("counter_y", 395)
    PANELS = [dict(p_, t0=A(p_["at"]), t1=A(p_.get("until"), T.END + 1)) for p_ in D.get("panels", [])]

    y_ = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - y_ / 620, 0, 1) ** 1.6 * 0.5, np.clip((y_ - 1300) / 620, 0, 1) ** 1.2 * 0.45))[..., None]
    OCEAN = (np.array(rgb(OCEAN0)[::-1]) * 255 * (1 - y_[..., None] / H) + np.array(rgb(OCEAN1)[::-1]) * 255 * (y_[..., None] / H)).astype(np.float32)
    OCEAN = np.broadcast_to(OCEAN, (H, W, 3)).copy()

    def tile_path(cv, pts, cx, cy, sc):
        c = cv.c; q = (pts - [cx, cy]) * sc + [cx, cy]; c.move_to(*q[0])
        for p in q[1:]: c.line_to(p[0], p[1])
        c.close_path()

    def draw_beat(cv, b, t, P, s):
        ba = win(t, min(b["t0"], b["fly"][0] if b["fly"] else 1e9) - 0.5, b["t1"], 0.35, 0.3)
        if ba <= 0.01: return
        draw_rings(cv, b["rings"], P, TGT_FILL, 0.95 * ba, TGT_LINE, 0.95 * ba, max(2.0, min(4.0, s * 8)))
        pts_all, cc = P(b["stack"]); lw = max(1.4, min(3.0, s * 5.0)); c = cv.c
        clip = b.get("clip", b["n"] > 2)
        if clip:
            c.save(); c.new_path()
            for r in b["rings"]:
                pr, ccr = P(r)
                if visible(pr, ccr): path(cv, pr)
            c.clip()
        i0 = 0
        for k, (L, tk) in enumerate(zip(b["lens"], b["times"])):
            pts = pts_all[i0:i0 + L]; i0 += L
            if t < tk - 0.22 or (b["fly"] and k == 0 and t < tk): continue
            hero = k < int(b.get("hero", 3))
            u = (t - (tk - 0.22)) / 0.22
            sc = 1 + (0.45 if hero else 0.3) * (1 - eout(min(1, u))); al = min(1, u * 1.6) * ba
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean() - (70 * (1 - eout(min(1, u))) if hero else 0)
            c.new_path(); tile_path(cv, pts + [0, cy - pts[:, 1].mean()], cx, cy, sc)
            cv.col(ISR_FILL, float(b.get("tile_alpha", 0.86)) * al); c.fill_preserve(); cv.col("#FFFFFF", 0.95 * al)
            c.set_line_width(lw); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
        if clip: c.restore()
        if b["fly"] and b["fly"][0] <= t < b["times"][0]:
            u = ease((t - b["fly"][0]) / max(0.1, b["times"][0] - b["fly"][0]))
            lo, la = slerp(ICEN, tuple(b["cen"][0]), u); ll = np.c_[tile_ll(lo, la)]; pts, _ = P(ll)
            lift = math.sin(math.pi * u) * 26
            c.new_path(); tile_path(cv, pts, pts[:, 0].mean(), pts[:, 1].mean(), 1.0 + 0.06 * math.sin(math.pi * u))
            cv.col("#000000", 0.35 * ba); c.save(); c.translate(lift * 0.5, lift); c.fill(); c.restore()
            c.new_path(); tile_path(cv, pts - [0, lift], pts[:, 0].mean(), pts[:, 1].mean() - lift, 1.0 + 0.06 * math.sin(math.pi * u))
            cv.col(ISR_FILL, 0.95 * ba); c.fill_preserve(); cv.col("#FFFFFF", ba); c.set_line_width(max(1.4, lw)); c.stroke()

    def draw_counter(cv, b, t):
        """counter panel in the title zone (y 250 to 520): name, x N (or a fixed big text), sub"""
        a = win(t, b["c0"], b["t1"], 0.3, 0.3)
        if a <= 0.01: return
        cx = CXS()
        if b.get("big"):
            txt = b["big"]; pulse = 1.0
        else:
            landed = sum(1 for x in b["times"] if x <= t); final = b.get("value", b["n"]); dec = int(b.get("dec", 0))
            if t >= b["tfull"] + 0.2:
                v = WG.roll(t, b["tfull"] + 0.2, landed, final, 0.45) if abs(final - landed) > 1e-6 else final
                txt = "x " + WG.fmtn(v, dec)
            else: txt = "x " + (f"{landed:,}" if landed else "0")
            pulse = 1 + 0.05 * (1 - eout(min(1, (t - max([x for x in b["times"] if x <= t] or [-9])) / 0.18)))
        draw_panel(cv, b.get("name", ""), txt, b.get("sub", "true-size Israels"), a, pulse)

    def draw_panel(cv, name, txt, sub, a, pulse=1.0):
        cx = CXS()
        cv.rrect(60, CY - 140, 860, 280, 40, "#0B1A3C", 0.80 * a, stroke=SKY, lw=2.5, sa=0.5 * a)
        with LAY.role("counter"):
            cv.text(name, cx, CY - 92, 56, WHITE, a, maxw=800)
            c = cv.c; c.save(); c.translate(cx, CY + 8); c.scale(pulse, pulse); c.translate(-cx, -(CY + 8))
            cv.text(txt, cx, CY + 8, 116, YEL, a, maxw=800); c.restore()
            if sub: cv.text(sub, cx, CY + 98, 40, "#C9D6EA", a, bold=False, maxw=800)

    def draw_line(cv, l, t, P, s):
        a = win(t, l["t0"] - 0.05, l["t1"], 0.2, 0.3)
        if a <= 0.01: return
        pts, _ = P(l["P"]); g = float(l.get("grow", 0.8)); u = ease(min(1.0, max(0.0, (t - l["t0"]) / g)))
        seglen = np.hypot(*np.diff(pts, axis=0).T); tot = seglen.sum(); want = tot * u; out = [pts[0]]; acc = 0.0
        for p0, p1, sl in zip(pts[:-1], pts[1:], seglen):
            if acc + sl >= want: out.append(p0 + (p1 - p0) * ((want - acc) / max(sl, 1e-9))); break
            out.append(p1); acc += sl
        col = COLS.get(l.get("col", "yellow"), l.get("col", YEL)); lw = float(l.get("lw", 9))
        cv.line([tuple(p) for p in out], "#000000", lw + 8, 0.35 * a)
        cv.line([tuple(p) for p in out], col, lw, a)
        for p, d in ((pts[0], pts[1] - pts[0]), (out[-1], pts[-1] - pts[-2])):          # end ticks
            nrm = np.array([-d[1], d[0]]) / (np.hypot(*d) + 1e-9) * (lw * 2.6)
            if p is out[-1] and u < 0.999: continue
            cv.line([tuple(p - nrm), tuple(p + nrm)], col, lw * 0.8, a)
        if l.get("label") and u > 0.6:
            la = a * seg(t, l["t0"] + g * 0.6, l["t0"] + g + 0.2)
            q = P(np.array([l.get("lab", l["pts"][len(l["pts"]) // 2])], float))[0][0]
            with LAY.role("map label"):
                WG.tag(cv, l["label"], q[0] + float(l.get("dx", 0)), q[1] + float(l.get("dy", -70)), int(l.get("size", 60)), col, la)

    def frame(t):
        st = cam_at(t); P, s = project(st)
        cv = Canvas(OCEAN)
        wa = 1 - max([win(t, a - 0.5, b, 0.5, 0.5) for a, b in PLAIN] or [0])
        graticule(cv, P, s, 0.5 + 0.5 * wa)
        if wa > 0.01:
            draw_rings(cv, WORLD, P, LAND, wa, LAND_B, 0.55 * wa, max(0.8, min(1.6, s * 3)))
            draw_rings(cv, LAKES, P, OCEAN1, wa, LAND_B, 0.4 * wa, 1.0)
        for h in HLT:
            ha = 1.0 if h["t0"] <= 0.01 and t < h["t1"] - 0.3 else win(t, h["t0"], h["t1"], 0.35, 0.4)
            if ha > 0.01: draw_rings(cv, h["rings"], P, h.get("fill", TGT_FILL), float(h.get("fa", 0.95)) * ha, h.get("line", TGT_LINE), 0.95 * ha, float(h.get("lw", max(2.0, min(4.0, s * 8)))))
        ho = 1.0 if not HOMEON else max((1.0 if (a <= 0.01 and t < b - 0.4) else win(t, a, b, 0.4, 0.4)) for a, b in HOMEON)
        if ho > 0.01:
            draw_rings(cv, HOME_T, P, TERR_FILL, ho, GREEN, 0.95 * ho, max(2.0, min(5.0, s * 6)))
            draw_rings(cv, HOME_I, P, ISR_FILL, ho, "#FFFFFF", 0.95 * ho, max(1.5, min(4.0, s * 5)))
        for b in BEATS: draw_beat(cv, b, t, P, s)
        for l in LINES: draw_line(cv, l, t, P, s)
        for p in PINS:
            pa = win(t, p["t0"], p["t1"], 0.25, 0.3)
            if pa > 0.01:
                q = P(np.array([[p["lon"], p["lat"]]]))[0][0]
                cv.circ(q[0], q[1], 13, COLS.get(p.get("col", "yellow"), YEL), pa, stroke="#FFFFFF", lw=4)
                with LAY.role("map label"):
                    WG.tag(cv, p["text"], q[0] + float(p.get("dx", 0)), q[1] + float(p.get("dy", -62)), int(p.get("size", 52)), WHITE, pa)
        for g in TAGS:
            ga = win(t, g["t0"] - 0.1, g["t1"], 0.3, 0.3)
            if ga > 0.01:
                q = P(np.array([[g["lon"], g["lat"]]]))[0][0]
                with LAY.role("map label"):
                    WG.tag(cv, g["text"], q[0] + float(g.get("dx", 0)), q[1] + float(g.get("dy", 0)), int(g.get("size", 48)), COLS.get(g.get("col", "white"), WHITE), ga)
        base = cv.out().astype(np.float32) * VIG
        dm = max([win(t, a - 0.3, b, 0.4, 0.4) for a, b in DIM] or [0])
        if dm > 0: base *= (1 - 0.45 * dm)
        cv = Canvas(base)
        for b in BEATS:
            if not b.get("no_counter"): draw_counter(cv, b, t)
        for p_ in PANELS:
            pa = win(t, p_["t0"], p_["t1"], 0.3, 0.3)
            if pa > 0.01: draw_panel(cv, p_.get("name", ""), p_["big"], p_.get("sub", ""), pa, 1 + 0.05 * (1 - eout(min(1, max(0, t - p_["t0"]) / 0.25))))
        draw_sources(cv, S, T, t); draw_end(cv, S, T, t)
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, A(D.get("hook_until"), T.E(0)), y=HY)
        cv2_ = Canvas(out); draw_subs(cv2_, CH, t)
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    ev = []
    for b in BEATS:
        for tk in b["times"][:int(b.get("hero", 3))]: ev.append((tk, "thud", -20)); ev.append((tk, "pop", -26))
        if b["n"] > 3: ev.append((b["times"][3], "roll", b["tfull"]))
        if not b.get("big"): ev.append((b["tfull"] + 0.25, "ding", -26))
        if b["fly"]: ev.append((b["fly"][0], "whoosh", -24))
    for t0, d, k, bump in keys:
        if bump > 0.3: ev.append((t0, "whoosh", -30))
    for l in LINES: ev.append((l["t0"], "whoosh", -32))
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=T.END, mix=aud, story=True)
