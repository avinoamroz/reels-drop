"""people_stock: "if peoples were stocks". ONE shared trading-screen chart where one line per people (group) draws left to
right over a long time span (BCE years are negative numbers), green where the group grows and red where it shrinks, with
a soft glow in the group's own colour under its line, a ticker label at each line head ("[dot] JEW 350k") with a small
dot in the group's colour LEFT of the ticker (peoples, not countries: no flags), a big year counter ("586 BCE"), tick
sounds while drawing. The window follows the line heads (span set per beat) and the y axis rescales to what is on screen,
like a trading app; a final view can zoom out to the whole history. Frame 0 is the map of the land (whole land of Israel
gold, West Bank and Gaza a darker gold, Green Line green) with the hook over it; the chart takes over by about 1.5 s.
Real photos between beats (full bleed, Ken Burns, credit line), end card, subtitles; the map + hook come back at the end
so the loop into frame 0 is seamless.

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  file     repo path to a JSON {"series": [{"ticker": "JEW", "name": "Jews", "col": "#3B82F6", "hl": false,
           "pts": [[year, value], ...]}]}  (linear between points; 0 = not present; no line where both ends are 0)
  map      {view: [lon, lat, k, sy], zoom: 1.06, until: anchor, back: anchor}   frame 0 map; `back` = map returns
  keys     [[year, anchor], ...]   the line head is at `year` at that time (repeat a year = hold)
  views    [{at, span} | {at, x0, x1}]   window: span years trailing the head (head at about 86 %), or fixed x0..x1;
           changes ease over `dur` (default 0.9 s)
  ymin     smallest y axis max (default 50000);  ylag (s, default 0.35) how fast the y axis follows
  chart    {"x0": 120, "x1": 790, "y0": 560, "y1": 1320}
  year_y   year counter centre y (default 470);  title_y 300;  src_y 1488;  subs_y 1612;  credit_y 1712;  hook_y 330
  photos   [{file, at, until, credit, kb: [cx0, cy0, z0, cx1, cy1, z1], dim}]
  marks    [{at, until, text, year, ticker, dy, col}]  callout pinned to a line point (col: yellow | red | green)
optional (pop_stock_4000, 11 Dec; specs without these keys render exactly as before):
  spec "theme": "light"   white ground (#FBFBF8), ink text, dark gold highlights, light map, white pills (band layout)
  pts value null          a gap: no reliable figure, no line drawn, no head label (e.g. Late Bronze Age Canaan)
  marks: "v" (pin at a value instead of the line), "dot": false, col "grey"
  band.labels             [{text, lon, lat, size, dx, dy, align}] names on the band map while it shows
optional (world_faiths_stock; specs without these keys render exactly as before):
  map      {"none": true, "back": anchor}   no map: frame 0 is the moving chart with the hook over it; `back` = hook returns
  log      {"lo": 1000, "hi": 1e10, "note": "Log scale: each line is 10x", "note_y": 520}   log y axis, fixed range
  year_x / year_align / year_size   year counter position (defaults 1040 / "r" / 96)
  pie      {"cx", "cy", "r", "ri", "lx", "ly", "row": 74, "hl": "JEW", "big": 64, "at": anchor}   live donut of each series'
           share of the sum of all series at the head year (series order, clockwise from 12 o'clock), the `hl` slice
           pulled out with a white edge and its % big in the hole; legend rows (dot LEFT of ticker, %) at lx, ly
"""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *

UP, DOWN, FLAT = "#2BD67B", "#F0524F", "#9FB0C8"
GRID = "#22324F"; AXIS = "#8FA3C0"
SCREEN = np.array([34, 20, 10], np.float32)        # BGR near-black navy trading screen
# spec "theme": "light" (Noam 11 Dec, pop_stock_4000: "make it a white background"). Default stays the dark screen.
# Every text colour below is at least 4.5:1 on the ground (#FBFBF8): ink 15.4, navy 12.2, gold 5.3, axis 6.6, up 4.9, down 5.4.
LT = dict(bg="#FBFBF8", bg2="#EEF2F6", ink="#14213D", navy="#163261", gold="#8A6100", axis="#4A5B78", grid="#DFE5EE",
          up="#0A7F48", down="#C62828", flat="#5B6B85", pill="#FFFFFF", pill_line="#C9D3E0", band_line="#CFD8E3",
          ocean="D3E4F1", land="ECEEE8", land_b="A9B6C6")


def bgr(h): h = h.lstrip("#"); return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], np.float32)


def halo_text(cv, txt, cx, cy, sz, fill, halo, a=1.0, lw=8, align="c"):
    """text with an outline (map labels): fill colour over a `halo` stroke, readable on any map"""
    if a <= 0.01 or not txt: return
    c = cv.c; cv.face(True); c.set_font_size(sz); e = c.text_extents(txt)
    x = cx - e.x_advance / 2 if align == "c" else (cx if align == "l" else cx - e.x_advance); y = cy + sz * 0.35
    c.new_path(); c.move_to(x, y); c.text_path(txt); cv.col(halo, a); c.set_line_width(lw); c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.stroke_preserve(); cv.col(fill, a); c.fill(); c.new_path()
    MINSZ[0] = min(MINSZ[0], sz); USED.append((txt, sz))


def lt_title(cv, txt, y, a=1.0, sz=80, col=None, hl=None, maxw=980):
    """light theme WG.title: *word* in dark gold, ink text, no drop shadow; wraps to 2 lines"""
    if a <= 0.01: return
    col = col or LT["ink"]; hl = hl or LT["gold"]
    words = txt.split(); lines = [[]]
    for w in words:
        test = " ".join(x.replace("*", "") for x in lines[-1] + [w])
        if lines[-1] and cv.tw(test, sz) > maxw: lines.append([w])
        else: lines[-1].append(w)
    if len(lines) > 2: sz = int(sz * 0.86); return lt_title(cv, txt, y, a, sz, col, hl, maxw) if sz > 60 else None
    lh = sz * 1.18; y0 = y - lh * (len(lines) - 1) / 2
    for li, ln in enumerate(lines):
        parts = []; on_ = False
        for w in ln:
            on = w.startswith("*"); off = w.rstrip(".,!?:;").endswith("*")
            parts.append((w.replace("*", "") + " ", hl if (on or on_) else col)); on_ = (on_ or on) and not off
        parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
        s_ = sz
        while sum(cv.tw(p, s_) for p, _ in parts) > maxw and s_ > 36: s_ -= 2
        x = 540 - sum(cv.tw(p, s_) for p, _ in parts) / 2
        for p, c_ in parts: cv.text(p, x, y0 + li * lh, s_, c_, a, align="l", maxw=2000, shadow=False); x += cv.tw(p, s_)


def fmt_v(v):
    v = max(0.0, float(v))
    if v >= 1e9: return f"{v / 1e9:.2f}B"
    if v >= 1e6: return f"{v / 1e6:.2f}M"
    if v >= 1e4: return f"{v / 1e3:.0f}k"
    if v >= 1e3: return f"{v / 1e3:.1f}k".replace(".0k", "k")
    return f"{v:.0f}"


def fmt_axis(v):
    if v == 0: return "0"
    if v >= 1e9: return f"{v / 1e9:g}B"
    if v >= 1e6: return f"{v / 1e6:g}M"
    return f"{v / 1e3:g}k"


def fmt_year(y):
    y = int(round(y))
    if y <= 0: return f"{1 - y if y == 0 else -y} BCE"
    if y < 1000: return f"{y} CE"
    return str(y)


def tick_label(y):
    y = int(round(y))
    if y < 0: return f"{-y} BCE"
    if y == 0: return "1 CE"
    if y < 1000: return f"{y} CE"
    return str(y)


def nice_step(span, n=4.0):
    raw = span / n; m = 10 ** math.floor(math.log10(max(raw, 1e-9)))
    for k in (1, 2, 2.5, 5, 10):
        if k * m >= raw: return k * m
    return 10 * m


def sub_chunks_merged(T, repl=None):
    """like common.sub_chunks, but the subs_replace phrases are merged into one word BEFORE the 6 word chunking, so a
    number never splits across two subtitles ("nineteen | thirty-nine"). Used when data.subs_merge is true."""
    import re as _re
    repl = repl or {}
    class _T: pass
    T2 = _T(); T2.L = []
    for l in T.L:
        ws = [dict(w) for w in l["words"]]; out = []; i = 0
        while i < len(ws):
            hit = None
            for a, b in repl.items():
                n = len(a.split())
                if i + n <= len(ws):
                    joined = " ".join(x["w"] for x in ws[i:i + n])
                    if joined.startswith(a) and _re.fullmatch(r"[.,?!:;]*", joined[len(a):]):
                        hit = (n, b + joined[len(a):]); break
            if hit:
                n, txt = hit; out.append(dict(w=txt, t0=ws[i]["t0"], t1=ws[i + n - 1]["t1"])); i += n
            else: out.append(ws[i]); i += 1
        T2.L.append(dict(l, words=out))
    return sub_chunks(T2, None)


def run(S):
    D = S["data"]; work = workdir(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    DT = json.load(open(os.path.join(REPO, D["file"]), encoding="utf-8"))
    SER = []
    for s in DT["series"]:
        P = np.array([[x, np.nan if v is None else v] for x, v in s["pts"]], float)
        SER.append(dict(s, X=P[:, 0], V=P[:, 1], gap=bool(np.isnan(P[:, 1]).any())))
    C = dict(dict(x0=120, x1=790, y0=560, y1=1320), **D.get("chart", {}))
    YMIN = float(D.get("ymin", 50000))
    LOG = D.get("log")
    if LOG: LLO, LHI = math.log10(float(LOG.get("lo", 1e3))), math.log10(float(LOG.get("hi", 1e10)))
    def ypix(v, ym):
        if LOG: return C["y1"] - (math.log10(max(float(v), 10 ** LLO)) - LLO) / (LHI - LLO) * (C["y1"] - C["y0"])
        return C["y1"] - v / ym * (C["y1"] - C["y0"])
    NOMAP = bool(D.get("map", {}).get("none"))

    LIGHT = S.get("theme") == "light"
    UP_, DOWN_, FLAT_ = (LT["up"], LT["down"], LT["flat"]) if LIGHT else (UP, DOWN, FLAT)
    GRID_, AXIS_ = (LT["grid"], LT["axis"]) if LIGHT else (GRID, AXIS)
    INK = LT["ink"] if LIGHT else WHITE; YC = LT["gold"] if LIGHT else YEL

    def val(s, yr):
        """value at a year; NaN inside a gap (a null point in the data: no reliable figure, no line drawn)"""
        X, V = s["X"], s["V"]
        if yr < X[0] or yr > X[-1] + 1e-6: return 0.0 if yr < X[0] else float(V[-1])
        if s.get("gap"):
            j = int(np.searchsorted(X, yr))
            if j < len(X) and abs(X[j] - yr) < 1e-6: return float(V[j])
        return float(np.interp(yr, X, V))

    # ------------------------------------------------------------- head year over time
    KY = [(float(k[0]), A(k[1])) for k in D["keys"]]
    def head(t):
        if t <= KY[0][1]: return KY[0][0]
        for (y0, t0), (y1, t1) in zip(KY, KY[1:]):
            if t <= t1:
                u = min(1, max(0, (t - t0) / max(1e-3, t1 - t0))); return y0 + (y1 - y0) * u
        return KY[-1][0]

    # ------------------------------------------------------------- window (x) and y scale, precomputed on a time grid
    VW = [dict(v, t0=A(v["at"])) for v in D["views"]]
    YR0 = min(float(s["X"][0]) for s in SER)
    def view_of(v, hy):
        if "span" in v:
            sp = float(v["span"]); x1 = max(YR0 + sp, hy + sp * 0.16); return x1 - sp, x1
        return float(v["x0"]), float(v["x1"])
    def window(t):
        hy = head(t); cur = None; prev = None
        for v in VW:
            if t >= v["t0"]: prev, cur = cur, v
        if cur is None: cur = VW[0]
        a, b = view_of(cur, hy)
        if prev is not None:
            u = ease((t - cur["t0"]) / float(cur.get("dur", 0.9)))
            if u < 1:
                pa, pb = view_of(prev, hy); a = pa + (a - pa) * u; b = pb + (b - pb) * u
        return a, b
    DTG = 1 / 30; NG = int((T.END + 1) / DTG) + 2
    TG = np.arange(NG) * DTG
    WX = np.array([window(t) for t in TG])
    def vis_max(t, x0, x1):
        hy = head(t); hi = min(hy, x1); m = 0.0
        if hi <= x0: return YMIN
        xs = np.linspace(x0, hi, 60)
        for s in SER:
            ks = [x for x in s["X"] if x0 <= x <= hi]
            vs_ = [val(s, x) for x in list(xs) + ks]; vs_ = [v for v in vs_ if v == v]
            if vs_: m = max(m, max(vs_))
        return max(YMIN, m)
    YT = np.array([vis_max(t, a, b) for t, (a, b) in zip(TG, WX)])
    lag = float(D.get("ylag", 0.35)); YS = YT.copy()
    k = 1 - math.exp(-DTG / max(1e-3, lag))
    for i in range(1, NG):
        YS[i] = YS[i - 1] + (YT[i] - YS[i - 1]) * k if YT[i] < YS[i - 1] else YS[i - 1] + (YT[i] - YS[i - 1]) * min(1, 2.2 * k)
    def at_grid(t):
        i = min(NG - 1, max(0, int(round(t / DTG)))); return WX[i][0], WX[i][1], YS[i] * 1.16

    # ------------------------------------------------------------- map (frame 0 + loop)
    MP = D.get("map", {})
    MAP_T1 = A(MP.get("until"), 1.2); MAP_BACK = A(MP.get("back"), T.END + 5)
    lon, lat, kk, sy = MP.get("view", [35.05, 31.55, 330, 1090])
    yy = np.arange(H, dtype=np.float32)[:, None]
    if not NOMAP:
        MR = MapR(); cosf = math.cos(math.radians(lat))
        if LIGHT:                        # light map: pale sea and land, Israel gold, territories darker gold, Green Line green
            import map_tear as mt_
            MR.OCEAN, MR.LAND, MR.LAND_B = mt_.hexc(LT["ocean"]), mt_.hexc(LT["land"]), mt_.hexc(LT["land_b"])
        mimg, MM = MR.render(MR.view(lon, lat, kk, cosf, sy), H); mimg = mimg.astype(np.float32)
        fade = np.clip(1 - yy / 620, 0, 1) ** 1.6 * 0.55
        if LIGHT: mimg = mimg * (1 - fade[..., None]) + bgr(LT["bg"])[None, None] * fade[..., None]   # lighter behind the hook
        else: mimg = mimg * (1 - fade)[..., None]
    else: MAP_T1 = -1.0
    ZM = float(MP.get("zoom", 1.06))
    LABS = [dict(l_, xy=geo2px(MM, l_["lon"], l_["lat"])) for l_ in MP.get("labels", [])] if not NOMAP else []
    def map_at(z):
        Mz = cv2.getRotationMatrix2D((540, sy), 0, z)
        img = cv2.warpAffine(mimg, Mz, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        if LABS:
            cv = Canvas(img)
            for l_ in LABS:
                x, y = l_["xy"]; x = 540 + (x - 540) * z; y = sy + (y - sy) * z
                if LIGHT: halo_text(cv, l_["text"], x + l_.get("dx", 0), y + l_.get("dy", 0), l_.get("size", 44), l_.get("col", LT["ink"]), "#FFFFFF", 1.0, 9)
                else: WG.tag(cv, l_["text"], x + l_.get("dx", 0), y + l_.get("dy", 0), l_.get("size", 44), l_.get("col", WHITE), 1.0)
            img = cv.out()
        return img.astype(np.float32)

    # ------------------------------------------------------------- photos
    from photo_story import _load, _kb
    PH = [dict(p, t0=A(p["at"]), t1=A(p.get("until"), T.END), im=_load(p["file"], p.get("gray", False))) for p in D.get("photos", [])]
    VIG = (1 - np.maximum(np.clip(1 - yy / 560, 0, 1) ** 1.5 * 0.62, np.clip((yy - 1150) / 770, 0, 1) ** 1.1 * 0.7))[..., None]
    NAVYC = np.array([97, 50, 22], np.float32)
    def ph_alpha(p, t): return win(t, p["t0"] - 0.25, p["t1"] + 0.25, 0.3, 0.3)
    def ph_layer(p, t):
        kb = p.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]
        u = ease((t - p["t0"]) / max(0.5, p["t1"] - p["t0"]))
        img = _kb(p["im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
        dim = p.get("dim", 0.25)
        return img * (1 - dim) * VIG + NAVYC * dim * 0.35

    MK = [dict(m, t0=A(m["at"]), t1=A(m.get("until"), T.END - 0.6)) for m in D.get("marks", [])]
    cards = screen_cards(S, T); CH = (sub_chunks_merged if D.get("subs_merge") else sub_chunks)(T, S.get("subs_replace"))
    if LIGHT:
        hook_img = HK.make(S["_hook"], col=(0x14, 0x21, 0x3D), gold=(0x8A, 0x61, 0x00))
        bg = bgr(LT["bg"])[None, None] + (bgr(LT["bg2"]) - bgr(LT["bg"]))[None, None] * np.clip(yy[..., None] / H, 0, 1)
    else:
        hook_img = HK.make(S["_hook"])
        bg = SCREEN[None, None] + (NAVYC - SCREEN)[None, None] * 0.35 * np.clip(yy[..., None] / H, 0, 1)
    HY = D.get("hook_y", 330); HALO = "light" if LIGHT else "dark"
    bg = np.broadcast_to(bg, (H, W, 3)).astype(np.float32)

    # light theme overlays (titles, sources, end card, subtitles); the dark theme keeps the shared common.py ones
    def l_screen(cv, cards_, t, y, sz):
        for txt, t0, t1, yy_, ss in cards_:
            a = win(t, t0 - 0.1, t1, 0.3, 0.3)
            if a > 0.01: lt_title(cv, txt.replace("|", " "), yy_ or y, a, ss or sz)
    def l_sources(cv, t, y):
        for s in S["sources"]:
            t0 = T.at(s.get("at"), T.S(min(1, len(T.L) - 1))); t1 = T.at(s.get("until"), T.END - 0.6)
            a = win(t, t0, t1, 0.3, 0.3)
            if a <= 0.01: continue
            txt = f"{s['label']}, {s['year']}" if s.get("year") and str(s["year"]) not in s["label"] else s["label"]
            yy_ = s.get("y", y)
            if cv.tw(txt, 38, False) <= 960: cv.text(txt, 540, yy_, 38, AXIS_, a, bold=False, maxw=960, shadow=False, minsz=36); continue
            w_ = txt.split(); best = None
            for k_ in range(1, len(w_)):
                l1, l2 = " ".join(w_[:k_]), " ".join(w_[k_:]); m_ = max(cv.tw(l1, 38, False), cv.tw(l2, 38, False))
                if best is None or m_ < best[0]: best = (m_, l1, l2)
            cv.text(best[1], 540, yy_ - 24, 38, AXIS_, a, bold=False, maxw=960, shadow=False, minsz=36)
            cv.text(best[2], 540, yy_ + 24, 38, AXIS_, a, bold=False, maxw=960, shadow=False, minsz=36)
    def l_end(cv, t):
        E = S.get("end") or {}
        if not E: return
        t0 = T.at(E.get("at"), T.S(len(T.L) - 2) if len(T.L) > 1 else T.END - 3); t1 = T.at(E.get("until"), T.END - 0.5)
        a = win(t, t0 - 0.1, t1, 0.35, 0.3)
        if a <= 0.01: return
        y = E.get("y", 1010)
        cv.rrect(64, y - 222, 960, 460, 34, "#14213D", 0.10 * a)                     # soft shadow
        cv.rrect(60, y - 230, 960, 460, 34, LT["pill"], 0.96 * a, stroke=LT["pill_line"], lw=2.5, sa=a)
        if E.get("balance"): lt_title(cv, E["balance"], y - 90, a, 66)
        if E.get("cta"):
            ca = a * seg(t, t0 + 0.6, t0 + 1.0)
            tw = min(cv.tw(E["cta"].replace("*", ""), 60) + 90, 940)
            cv.rrect(540 - tw / 2, y + 60, tw, 120, 60, LT["navy"], ca)                # navy pill: white text, yellow word (8.7:1)
            WG.title(cv, E["cta"], y + 120, ca, 60)
    def l_subs(cv, t, y, sz=56):
        for txt, a0, b0 in CH:
            if a0 - 0.05 <= t <= b0:
                if re.search(r"[֐-׿]", txt): return draw_subs(cv, [[txt, a0, b0]], t, y, sz)
                al = min(1, (t - (a0 - 0.05)) / 0.1) * min(1, (b0 - t) / 0.1 + 1e-4)
                w = min(1000, cv.tw(txt, sz) + 56)
                cv.rrect(540 - w / 2 + 3, y - 44, w, 96, 28, "#14213D", 0.10 * al)
                cv.rrect(540 - w / 2, y - 48, w, 96, 28, LT["pill"], 0.97 * al, stroke=LT["navy"], lw=2.5, sa=0.55 * al)
                cv.text(txt, 540, y, sz, LT["ink"], al, maxw=960, shadow=False)
                return
    END_AT = A((S.get("end") or {}).get("at"), T.END - 3) if S.get("end") else None

    def draw_chart(cv, t, ca):
        if ca <= 0.01: return
        x0, x1, ym = at_grid(t); hy = head(t)
        X = lambda yr: C["x0"] + (yr - x0) / (x1 - x0) * (C["x1"] - C["x0"])
        Yp = lambda v: ypix(v, ym)
        c = cv.c; c.save(); c.rectangle(0, C["y0"] - 60, W, C["y1"] - C["y0"] + 140); c.clip()
        if LOG:
            for e in range(int(math.ceil(LLO)), int(math.floor(LHI)) + 1):
                y = Yp(10 ** e); cv.line([(C["x0"], y), (C["x1"] + 30, y)], GRID_, 2, ca)
                cv.text(fmt_axis(10 ** e), C["x0"] - 14, y, 36, AXIS_, ca, bold=False, align="r", shadow=False)
        else:
            st = nice_step(ym / 1.16, 3.2); v = 0.0
            while v <= ym * 1.001:
                y = Yp(v); cv.line([(C["x0"], y), (C["x1"] + 30, y)], GRID_, 2, ca)
                cv.text(fmt_axis(v), C["x0"] - 14, y, 36, AXIS_, ca, bold=False, align="r", shadow=False)
                v += st
        xs = nice_step(x1 - x0, 3.6); g = math.ceil(x0 / xs) * xs
        while g <= x1:
            x = X(g); cv.line([(x, C["y0"] - 10), (x, C["y1"])], GRID_, 1.5, 0.7 * ca)
            if C["x0"] + 30 < x < C["x1"] + 20: cv.text(tick_label(g), x, C["y1"] + 40, 36, AXIS_, ca, bold=False, shadow=False)
            g += xs
        c.restore()
        c.save(); c.rectangle(C["x0"] - 4, C["y0"] - 60, C["x1"] + 260 - C["x0"], C["y1"] - C["y0"] + 70); c.clip()
        heads = []
        for s in sorted(SER, key=lambda s: bool(s.get("hl"))):
            hi = min(hy, x1 + (x1 - x0) * 0.02)
            ks = [x for x in s["X"] if x0 - (x1 - x0) * 0.05 < x < hi]
            lo = max(x0 - (x1 - x0) * 0.05, float(s["X"][0]))
            if hi <= lo: continue
            xs_ = sorted(set([lo, hi] + ks + (list(np.linspace(lo, hi, 90)) if LOG else []))); pts = [(x, val(s, x)) for x in xs_]
            glow = []
            for (ya, va), (yb, vb) in zip(pts, pts[1:]):
                if va != va or vb != vb: continue          # a gap (null point): no line
                if va <= 0 and vb <= 0: continue
                col = UP_ if vb > va + 1e-9 else (DOWN_ if vb < va - 1e-9 else FLAT_)
                seg_ = [(X(ya), Yp(va)), (X(yb), Yp(vb))]
                cv.line(seg_, s["col"], 18, 0.36 * ca)
                glow.append((seg_, col))
            for seg_, col in glow: cv.line(seg_, col, 7, ca)
            hv = val(s, hy)
            if hy < float(s["X"][0]) or hv != hv: continue
            # trend at the head: compare with a little earlier
            dv = hv - val(s, hy - max(1.0, (x1 - x0) * 0.01))
            col = UP_ if dv > 1e-6 else (DOWN_ if dv < -1e-6 else FLAT_)
            zero_since = None
            if hv <= 0:
                nz = [x for x, v in zip(s["X"], s["V"]) if v > 0 and x <= hy]
                if not nz: continue
                zero_since = max(x for x, v in zip(s["X"], s["V"]) if x <= hy and v <= 0)
            la = ca if zero_since is None else ca * max(0.0, 1 - (hy - zero_since) / max(1.0, (x1 - x0) * 0.08))
            if la <= 0.01: continue
            hx, hyp = X(hy), Yp(hv)
            cv.circ(hx, hyp, 9, INK, la)
            heads.append(dict(s=s, x=hx, y=hyp, v=hv, col=col, a=la))
        c.restore()
        heads.sort(key=lambda h: h["y"]); gap = D.get("head_gap", 54); ys = [h["y"] for h in heads]
        if D.get("head_layout") == "stack_up":      # each label at its own line's height; only push UP where two would overlap
            for k_ in range(len(ys) - 2, -1, -1):
                ys[k_] = min(ys[k_], ys[k_ + 1] - gap)
            if ys: ys[0] = max(ys[0], C["y0"] - D.get("head_top_pad", 20))       # never above the chart top (year label lives there)
            for k_ in range(1, len(ys)): ys[k_] = max(ys[k_], ys[k_ - 1] + gap)
        for _ in range(0 if D.get("head_layout") == "stack_up" else 120):
            for k_ in range(1, len(ys)):
                if ys[k_] - ys[k_ - 1] < gap:
                    d = (gap - (ys[k_] - ys[k_ - 1])) / 2; ys[k_ - 1] -= d; ys[k_] += d
            ys = [min(max(y, C["y0"] - 20), C["y1"] + 10) for y in ys]
        la_ = seg(t, A(D["labels_from"]), A(D["labels_from"]) + 0.3) if D.get("labels_from") is not None else 1.0
        for h, ly in zip(heads, ys):
            h["a"] *= la_
            if h["a"] <= 0.01: continue
            sz = D.get("head_size", 46); tk = h["s"]["ticker"]; vt = fmt_v(h["v"])
            arrow = "▲" if h["col"] == UP_ else ("▼" if h["col"] == DOWN_ else "")
            dot = sz * 0.62; gap_ = sz * 0.3
            wt = cv.tw(tk + " ", sz); wv = cv.tw(vt + (" " + arrow if arrow else ""), sz)
            lx = min(h["x"] + 34, 1066 - dot - gap_ - wt - wv)
            if abs(ly - h["y"]) > 8 or lx > h["x"] + 30: cv.line([(h["x"] + 12, h["y"]), (lx - 6, ly)], h["s"]["col"], 2, 0.5 * h["a"])
            if LIGHT: cv.rrect(lx - 8, ly - sz * 0.62, dot + gap_ + wt + wv + 18, sz * 1.24, 14, LT["pill"], 0.92 * h["a"], stroke=LT["pill_line"], lw=2, sa=h["a"])
            else: cv.rrect(lx - 8, ly - sz * 0.62, dot + gap_ + wt + wv + 18, sz * 1.24, 14, "#0B1322", 0.72 * h["a"])
            cv.circ(lx + dot / 2, ly, dot / 2, h["s"]["col"], h["a"], stroke=WHITE, lw=2)          # group marker LEFT of the ticker
            cv.text(tk + " ", lx + dot + gap_, ly, sz, INK, h["a"], align="l", shadow=False)
            cv.text(vt + (" " + arrow if arrow else ""), lx + dot + gap_ + wt, ly, sz, h["col"], h["a"], align="l", shadow=False)
        ya = ca if NOMAP else ca * seg(t, T.E(0) - 0.1, T.E(0) + 0.3)
        if ya > 0.01: cv.text(fmt_year(hy), D.get("year_x", 1040), D.get("year_y", 470), D.get("year_size", 96), YC, ya,
                              align=D.get("year_align", "r"), shadow=not LIGHT)
        if LOG and LOG.get("note"):
            cv.text(LOG["note"], C["x0"] - 120, LOG.get("note_y", C["y0"] - 40), 36, AXIS_, ca, bold=False, align="l", shadow=False)
        if PIE: draw_pie(cv, t, ca * (1 if PIE.get("at") is None else seg(t, A(PIE["at"]), A(PIE["at"]) + 0.4)), hy)

    PIE = D.get("pie")
    def draw_pie(cv, t, a, hy):
        if a <= 0.01: return
        P = PIE; cx, cy, r, ri = P["cx"], P["cy"], P["r"], P["ri"]
        vals = [(s, max(0.0, val(s, hy))) for s in SER]; tot = sum(v for _, v in vals) or 1.0
        c = cv.c; hl = P.get("hl"); hls = None
        if P.get("start_deg") == "center":       # centre the highlighted slice on 3 o'clock (next to the legend)
            ang = -math.pi * sum(v for s_, v in vals if s_["ticker"] == hl) / tot
        else: ang = math.radians(P.get("start_deg", -90))
        cv.circ(cx, cy, r + 6, "#0B1322", 0.6 * a)
        for s, v in vals:
            sw = 2 * math.pi * v / tot
            if sw <= 0: continue
            off = P.get("pull", 16) if s["ticker"] == hl else 0
            mx, my = math.cos(ang + sw / 2) * off, math.sin(ang + sw / 2) * off
            c.new_path(); c.arc(cx + mx, cy + my, r + (8 if s["ticker"] == hl else 0), ang, ang + sw)
            c.arc_negative(cx + mx, cy + my, ri, ang + sw, ang); c.close_path()
            cv.col(s["col"], a); c.fill_preserve()
            cv.col("#0B1322", a); c.set_line_width(3); c.stroke(); c.new_path()
            if s["ticker"] == hl: hls = (ang, sw, mx, my, s)
            ang += sw
        if hls:                                  # thin slice: white edge + pointer so the eye finds it (true angle, no skew)
            a0, sw, mx, my, s = hls; am = a0 + sw / 2
            c.new_path(); c.arc(cx + mx, cy + my, r + 8, a0, a0 + max(sw, 1e-4)); c.arc_negative(cx + mx, cy + my, ri, a0 + max(sw, 1e-4), a0); c.close_path()
            cv.col(WHITE, a); c.set_line_width(4); c.stroke(); c.new_path()
            ux, uy = math.cos(am), math.sin(am); px, py = cx + mx + ux * (r + 16), cy + my + uy * (r + 16)
            bx_, by_ = px + ux * 28, py + uy * 28
            c.new_path(); c.move_to(px, py); c.line_to(bx_ - uy * 16, by_ + ux * 16); c.line_to(bx_ + uy * 16, by_ - ux * 16); c.close_path()
            cv.col(YEL, a); c.fill(); c.new_path()
            sh = 100 * dict((x["ticker"], v) for x, v in vals)[hl] / tot
            cv.text(pct(sh), cx, cy - 8, P.get("big", 64), YEL, a, shadow=True, maxw=2 * ri - 10)
            cv.text(s.get("name", hl), cx, cy + 44, 36, WHITE, a, bold=False, shadow=False, maxw=2 * ri - 10)
        lx, ly, row = P["lx"], P["ly"], P.get("row", 74)
        for k_, (s, v) in enumerate(vals):
            y = ly + k_ * row; big = s["ticker"] == hl; sz = 56 if big else 50; dot = sz * 0.62
            cv.circ(lx + dot / 2, y, dot / 2, s["col"], a, stroke=WHITE, lw=2)
            cv.text(s["ticker"], lx + dot + 16, y, sz, WHITE, a, align="l", shadow=False)
            cv.text(pct(100 * v / tot) if v > 0 else "0%", P.get("lx2", lx + 470), y, sz, YEL, a, align="r", shadow=False)
            nm = s.get("name", "")
            if nm: cv.text(nm, lx + dot + 16 + cv.tw(s["ticker"] + "  ", sz), y + 2, 36, AXIS, a, bold=False, align="l", shadow=False)

    def pct(x):
        if x <= 0: return "0%"
        if x < 0.1: return "<0.1%"
        if x < 1: return f"{x:.1f}%"
        return f"{x:.0f}%"

    BAND = D.get("band")
    if BAND:
        bx0, bx1, by0, by1 = BAND.get("x0", 24), BAND.get("x1", 1056), BAND["y0"], BAND["y1"]
        bw, bh = bx1 - bx0, by1 - by0; bcy = (by0 + by1) / 2
        bk = float(BAND.get("map_k", kk * 0.36))
        if NOMAP: BMAP = np.broadcast_to(NAVYC[None, None] * 0.6, (by1 - by0, bx1 - bx0, 3)).astype(np.float32).copy()
        else:
            bmap, BMM = MR.render(MR.view(lon, lat, bk, cosf, bcy + BAND.get("map_dy", 0)), H)
            BMAP = bmap.astype(np.float32)[by0:by1, bx0:bx1].copy()
        # band.labels [{text, lon, lat, size, dx, dy}]: names on the band map, shown whenever the map shows (no photo over it)
        BLABS = [dict(l_, xy=geo2px(BMM, l_["lon"], l_["lat"])) for l_ in BAND.get("labels", [])] if not NOMAP else []
        msk = np.zeros((bh, bw), np.uint8); r = int(BAND.get("r", 30))
        cv2.rectangle(msk, (r, 0), (bw - r, bh), 255, -1); cv2.rectangle(msk, (0, r), (bw, bh - r), 255, -1)
        for cx_, cy_ in ((r, r), (bw - r, r), (r, bh - r), (bw - r, bh - r)): cv2.circle(msk, (cx_, cy_), r, 255, -1)
        BM = (msk.astype(np.float32) / 255)[..., None]
        byy = np.arange(bh, dtype=np.float32)[:, None]
        BVIG = (1 - np.clip((byy - bh * 0.62) / (bh * 0.38), 0, 1) ** 1.3 * 0.55)[..., None]
        def band_kb(im, cx, cy, z):
            h_, w_ = im.shape[:2]; s_ = max(bw / w_, bh / h_) * max(1.0, z)
            cw, ch = bw / s_, bh / s_
            x0_ = min(max(cx * w_ - cw / 2, 0), w_ - cw); y0_ = min(max(cy * h_ - ch / 2, 0), h_ - ch)
            M_ = np.array([[s_, 0, -x0_ * s_], [0, s_, -y0_ * s_]], np.float32)
            return cv2.warpAffine(im, M_, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        def band_img(t):
            img = BMAP * (1.0 if LIGHT else 0.85)
            if LIGHT: img = img / np.maximum(BVIG, 1e-3)      # light theme: no dark vignette on the map, only on photos
            for p in PH:
                a_ = win(t, p["t0"] - 0.15, p["t1"] + 0.15, 0.3, 0.3)
                if a_ <= 0.001: continue
                kb = p.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]
                u = ease((t - p["t0"]) / max(0.5, p["t1"] - p["t0"]))
                ph = band_kb(p["im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
                img = img * (1 - a_) + ph * (1 - 0.6 * p.get("dim", 0.25)) * a_
            return img * BVIG

    def frame_band(t):
        ma = 1 - seg(t, MAP_T1 - 0.2, MAP_T1 + 0.2)
        if ma >= 0.999: base = map_at(1 + (ZM - 1) * eout(t / max(0.5, MAP_T1)))
        else:
            base = bg.copy()
            reg = base[by0:by1, bx0:bx1]; base[by0:by1, bx0:bx1] = reg * (1 - BM) + band_img(t) * BM
            if ma > 0.001: base = base * (1 - ma) + map_at(ZM) * ma
        cv = Canvas(base)
        if ma < 0.999: cv.rrect(bx0, by0, bw, bh, int(BAND.get("r", 30)), None, 1 - ma, stroke=LT["band_line"] if LIGHT else "#2A3B5C", lw=3, sa=1 - ma)
        if BLABS and ma < 0.999:
            pa_ = 1.0
            for p in PH: pa_ *= 1 - win(t, p["t0"] - 0.15, p["t1"] + 0.15, 0.3, 0.3)
            la = (1 - ma) * pa_ * (1 - seg(t, MAP_BACK - 0.3, MAP_BACK + 0.1))      # names step aside when the hook returns
            la *= seg(t, T.E(0) + 0.15, T.E(0) + 0.55)                                # and come in once the opening hook has gone
            if la > 0.01:
                cv.c.save(); cv.c.rectangle(bx0, by0, bw, bh); cv.c.clip()
                for l_ in BLABS:
                    x, y = l_["xy"]; x += l_.get("dx", 0); y += l_.get("dy", 0); sz_ = l_.get("size", 40)
                    if LIGHT: halo_text(cv, l_["text"], x, y, sz_, l_.get("col", LT["ink"]), "#FFFFFF", la, 8, l_.get("align", "c"))
                    else: halo_text(cv, l_["text"], x, y, sz_, l_.get("col", WHITE), "#0B1322", la, 7, l_.get("align", "c"))
                cv.c.restore()
        draw_chart(cv, t, 1 - ma)
        for mk in MK:
            a = win(t, mk["t0"], mk["t1"], 0.25, 0.25) * (1 - ma)
            if a <= 0.01: continue
            x0, x1, ym = at_grid(t)
            s = next(x for x in SER if x["ticker"] == mk["ticker"])
            px = C["x0"] + (mk["year"] - x0) / (x1 - x0) * (C["x1"] - C["x0"])
            py = ypix(mk["v"] if "v" in mk else val(s, mk["year"]), ym)          # mark "v": pin at a value (e.g. inside a gap)
            ly = py + mk.get("dy", -130)
            col = {"red": DOWN_, "green": UP_, "yellow": YC, "grey": FLAT_}.get(mk.get("col", "yellow"), YC)
            tw = cv.tw(mk["text"], 46) + 40; lx = min(max(px + mk.get("dx", 0), tw / 2 + 16), W - 16 - tw / 2)
            if mk.get("dot", True):
                cv.line([(lx, ly + (34 if ly < py else -34)), (px, py + (-16 if ly < py else 16))], col, 4, a)
                cv.circ(px, py, 15, None, a, stroke=col, lw=4)
            if LIGHT:
                cv.rrect(lx - tw / 2, ly - 34, tw, 68, 18, LT["pill"], 0.96 * a, stroke=col, lw=3, sa=a)
                cv.text(mk["text"], lx, ly, 46, LT["ink"], a, maxw=1040, shadow=False)
            else:
                cv.rrect(lx - tw / 2, ly - 34, tw, 68, 18, "#0B1730", 0.92 * a, stroke=col, lw=3, sa=a)
                cv.text(mk["text"], lx, ly, 46, WHITE, a, maxw=1040)
        for k_, p in enumerate(PH):
            a_ = win(t, p["t0"] - 0.15, p["t1"] + 0.15, 0.3, 0.3)
            for q in PH[k_ + 1:]: a_ *= 1 - win(t, q["t0"] - 0.15, q["t1"] + 0.15, 0.3, 0.3)
            if a_ > 0.01 and p.get("credit"):
                txt = "Photo: " + p["credit"]; tw = min(bw - 30, cv.tw(txt, 36, bold=False) + 30)
                cv.rrect(540 - tw / 2, by1 - 62, tw, 50, 14, "#0B1322", 0.7 * a_)
                cv.text(txt, 540, by1 - 37, 36, "#E6EEF8", a_, bold=False, maxw=bw - 40, minsz=36, shadow=False)
        if LIGHT:
            l_screen(cv, [c_ for c_ in cards if c_[1] > T.E(0) - 0.05], t, D.get("title_y", 300), 72)
            l_sources(cv, t, D.get("src_y", 1488))
            if t < MAP_BACK: l_end(cv, t)
        else:
            draw_screen(cv, [c_ for c_ in cards if c_[1] > T.E(0) - 0.05], t, D.get("title_y", 300), 72)
            draw_sources(cv, S, T, t, D.get("src_y", 1488))
            if t < MAP_BACK: draw_end(cv, S, T, t)
        out = cv.out().astype(np.float32)
        out = paste_hook(out, hook_img, t, T.E(0), HY, 1.0, halo=HALO)
        if t >= MAP_BACK: out = HK.paste(out, hook_img, 540, D.get("hook_end_y", bcy), 1.0, seg(t, MAP_BACK, MAP_BACK + 0.4), halo=HALO)
        c2 = Canvas(out)
        if LIGHT: l_subs(c2, t, D.get("subs_y", 1612))
        else: draw_subs(c2, CH, t, D.get("subs_y", 1612))
        return np.clip(c2.out(), 0, 255).astype(np.uint8)

    def frame(t):
        if BAND: return frame_band(t)
        ma = max(1 - seg(t, MAP_T1 - 0.2, MAP_T1 + 0.2), seg(t, MAP_BACK, MAP_BACK + 0.4))
        if t < MAP_BACK: z = 1 + (ZM - 1) * eout(t / max(0.5, MAP_T1))
        else: z = ZM - (ZM - 1) * eout((t - MAP_BACK) / max(0.5, T.END - MAP_BACK))
        base = bg.copy(); pa = 0.0
        for p in PH:
            a_ = ph_alpha(p, t)
            if a_ > 0.001: base = base * (1 - a_) + ph_layer(p, t) * a_; pa = 1 - (1 - pa) * (1 - a_)
        if ma > 0.001: base = base * (1 - ma) + map_at(z) * ma
        endo = (seg(t, END_AT - 0.1, END_AT + 0.3) * (1 - seg(t, MAP_BACK - 0.2, MAP_BACK + 0.2))) if END_AT else 0.0
        cv = Canvas(base)
        ca = (1 - pa) * (1 - ma) * (1 - 0.8 * endo)
        draw_chart(cv, t, ca)
        for mk in MK:
            a = win(t, mk["t0"], mk["t1"], 0.25, 0.25) * (1 - pa) * (1 - ma)
            if a <= 0.01: continue
            x0, x1, ym = at_grid(t)
            s = next(x for x in SER if x["ticker"] == mk["ticker"])
            px = C["x0"] + (mk["year"] - x0) / (x1 - x0) * (C["x1"] - C["x0"]); py = ypix(val(s, mk["year"]), ym)
            ly = py + mk.get("dy", -130); col = {"red": DOWN, "green": UP, "yellow": YEL}.get(mk.get("col", "yellow"), YEL)
            tw = cv.tw(mk["text"], 46) + 40; lx = min(max(px + mk.get("dx", 0), tw / 2 + 16), W - 16 - tw / 2)
            cv.line([(lx, ly + (34 if ly < py else -34)), (px, py + (-16 if ly < py else 16))], col, 4, a)
            cv.circ(px, py, 15, None, a, stroke=col, lw=4)
            cv.rrect(lx - tw / 2, ly - 34, tw, 68, 18, "#0B1730", 0.92 * a, stroke=col, lw=3, sa=a)
            cv.text(mk["text"], lx, ly, 46, WHITE, a, maxw=1040)
        for k_, p in enumerate(PH):
            a_ = ph_alpha(p, t)
            for q in PH[k_ + 1:]: a_ *= 1 - ph_alpha(q, t)
            if a_ > 0.01 and p.get("credit"):
                cv.text("Photo: " + p["credit"], 540, D.get("credit_y", 1712), 36, "#C9D6EA", 0.85 * a_, bold=False, maxw=1040, minsz=36)
        draw_screen(cv, [c_ for c_ in cards if c_[1] > T.E(0) - 0.05], t, D.get("title_y", 300), 72)
        if t < MAP_BACK - 0.1: draw_sources(cv, S, T, t, D.get("src_y", 1488))
        if t < MAP_BACK: draw_end(cv, S, T, t)
        out = cv.out().astype(np.float32)
        out = paste_hook(out, hook_img, t, T.E(0) if t < MAP_BACK else T.END + 5, HY, 1.0)
        if t >= MAP_BACK: out = HK.paste(out, hook_img, 540, HY, 1.0, seg(t, MAP_BACK, MAP_BACK + 0.4))
        c2 = Canvas(out); draw_subs(c2, CH, t, D.get("subs_y", 1612)); return np.clip(c2.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = ([] if NOMAP else [(MAP_T1, "whoosh", -28)]) + [(MAP_BACK, "whoosh", -30)] + [(p["t0"], "whoosh", -32) for p in PH if p["t0"] > 0.01]
    for (y0, t0), (y1, t1) in zip(KY, KY[1:]):
        if y1 > y0 + 0.01 and t1 > t0 + 0.2:
            for tt in np.arange(t0, t1, 0.16): ev.append((float(tt), "tick", -32))
    ev += [(m["t0"], "buzz" if m.get("col") == "red" else "ding", -28) for m in MK]
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud, photos=[dict(file=p["file"], credit=p.get("credit")) for p in PH])
