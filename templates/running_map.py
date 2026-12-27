"""running_map: the "3,000 years. Who lived here?" running-figure format in the v2 holo look (17 Dec 2026).

A holo map (core/holo.py) where dots fill in over time (1 dot = N units), a big running year counter, a glass panel with
a running total that ticks with the year (one or two numbers) and optional live bars whose numbers tick with the year
(sorted best first, glide when the order changes, "NO DATA" pills where a series has no value), short event captions per
era in the title line, fact chips, DEBUNK / IDEA and follow cards, and a circular ending (the hook card and the full
final map come back, so the loop into frame 0 is seamless: frame 0 shows the finished map under the hook, then the
dots reset and grow from the first year).

Screen (safe layout, every text inside x 60 to 920, y 250 to 1500):
  brand strip y 276 | event caption (title) y 345 | year counter y 452 | map + dots 540 to panel top |
  glass panel (total + bars) panel_y .. 1258 | source y 1290 | subtitles 1320 to 1440 | Hebrew line y 1472

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  brand      {topic: "TREES", year: 2026}
  cam0       [lon, lat, width_deg, screen_y]      frame 0 map (drifts in by 1.5 s); cams [{at, view, dur}]
  clock      {steps: [{at, year}], y: 452, size: 104, era: false, label: ""}   the year that drives every series
  series     {key: {label, flag, color, hl, pts: [[year, value | null], ...]}}  linear between points; null = no data
  total      [{series, label, dec, prefix, suffix, scale, unit, at, until}]  one or two ticking numbers in the panel
             (scale: divide before printing, unit: text after the number, e.g. "M")
  dots       {series, per, color, r, seed, key_text: "1 DOT = 1 MILLION TREES", fade: 0.35,
              clusters: [{lon, lat, w, from, to, spread}]}   dots = value / per; dot k goes to a cluster open at the
             year the k-th dot is reached (from <= year < to), weighted by w; spread in degrees (default 0.12);
             when the value falls, the newest dots fade out (tourists in war years)
  bars       [{at, until, title, series: [keys], sort: true, dec, suffix, vmax, scale}]   live bars in the panel
  panel      {y: 1010, hide: [[at, until]]}       glass panel top (bars need more room: 760 or so)
  lit        [{at, until, codes: [ISO3], flags: {ISO3: "TR"}}]  countries lit (cyan) or lifted with a flag (ISR + "IL")
  labels     [{at, until, text, lon, lat, dx, dy, size}]       place names (>= 40 px)
  facts      [{at, until, src, text, y}]           fact chip (tracked mono source + one or two lines, *x* yellow)
  cards      [{at, until, kind: "debunk" | "idea" | "follow"}]   one keyword per card, never both
  loop_at    anchor: the hook card and the finished map come back (circular ending)
  hook_full  true (default): frame 0 and the loop show the finished map (all dots, last year, final totals)
  lines[i].he   small Hebrew line under the subtitles while line i is spoken
  lines[i].screen  the event caption for that era (one line, *word* in sky)
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import holo as HO

GOLD = "#FFC94D"; GLASS = "#071430"; EDGE = "#9FD8F0"; DOTC = "#3DDC84"
PX0, PX1, PY1 = 60, 920, 1258


def _rich(cv, txt, cx, cy, sz, a, hl=SKY, maxw=860):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:;").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    s_ = sz
    while sum(cv.tw(p, s_) for p, _ in parts) > maxw and s_ > 40: s_ -= 2
    cv.rich(parts, cx, cy, s_, a, maxw)


def _place(cv, txt, x, y, sz, a):
    if a <= 0.01: return
    c = cv.c; cv.face(True); c.set_font_size(sz); e = c.text_extents(txt)
    x0 = x - e.x_advance / 2; y0 = y + sz * 0.35
    c.new_path(); c.move_to(x0, y0); c.text_path(txt); cv.col("#020814", 0.85 * a); c.set_line_width(7); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
    cv.text(txt, x, y, sz, WHITE, a, shadow=False, maxw=2000, minsz=40)


def interp(pts, yr):
    """value at year yr (linear); None where either neighbour is null or outside the range"""
    if not pts or yr < pts[0][0] - 1e-6: return None
    for k in range(len(pts) - 1):
        (y0, v0), (y1, v1) = pts[k], pts[k + 1]
        if y0 <= yr <= y1:
            if v0 is None or v1 is None:
                if v1 is not None and abs(y1 - yr) < 1e-6: return v1
                if v0 is not None and abs(yr - y0) < 1e-6: return v0
                return None
            return v0 + (v1 - v0) * (yr - y0) / max(1e-9, y1 - y0)
    return pts[-1][1]


def run(S):
    import cairo as _c; globals()["cairo"] = _c
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at; END = T.END
    R = HO.Holo()
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None
    FULL = D.get("hook_full", True)
    HOOK_END = T.E(0) + 0.25

    # ---------------------------------------------------------------- camera
    def camv(lon, lat, wd, sy=760.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return np.array([lon, lat, math.log(W / (wd * cosf)), cosf, sy], float)
    K0 = camv(*D["cam0"]); K0b = K0.copy(); K0b[2] += 0.10
    keys = [(0.0, 1.6, K0b)] + [(A(c["at"]), float(c.get("dur", 1.2)), camv(*c["view"])) for c in D.get("cams", [])]
    if LOOP is not None: keys.append((LOOP - 0.4, 0.9, K0))
    keys.sort(key=lambda x: x[0])

    def cam_at(t):
        cur = keys[0][2]
        for i, (t0, d, k) in enumerate(keys):
            if t < t0: break
            prev = keys[i - 1][2] if i else K0; u = ease((t - t0) / d); cur = prev + (k - prev) * u
            if u < 1: return cur
        return cur

    # ---------------------------------------------------------------- clock (drives every series)
    CL = D.get("clock", {}); CST = [(A(s_["at"]), float(s_["year"])) for s_ in CL.get("steps", [])]
    Y_FIRST, Y_LAST = CST[0][1], CST[-1][1]

    def year_at(t):
        if FULL and (t < HOOK_END or (LOOP is not None and t >= LOOP - 0.2)): return Y_LAST
        yr = CST[0][1]
        for k in range(len(CST)):
            if t >= CST[k][0]:
                yr = CST[k][1] if k + 1 >= len(CST) else CST[k][1] + (CST[k + 1][1] - CST[k][1]) * min(1.0, (t - CST[k][0]) / max(1e-3, CST[k + 1][0] - CST[k][0]))
        return yr

    def ytxt(yr):
        yi = int(math.floor(yr + 1e-6))
        if CL.get("era") and yi < 0: return f"{-yi} BCE"
        return str(yi)

    SER = D.get("series", {})
    for k_, s_ in SER.items(): s_["pts"] = [(float(p[0]), None if p[1] is None else float(p[1])) for p in s_["pts"]]
    def val(key, yr): return interp(SER[key]["pts"], yr)

    # ---------------------------------------------------------------- dots: precomputed positions
    DT = D.get("dots")
    DOTS = []
    if DT:
        rng = np.random.default_rng(int(DT.get("seed", 7)))
        pts = SER[DT["series"]]["pts"]; per = float(DT["per"])
        vmax = max(v for _, v in pts if v is not None); n = int(round(vmax / per))
        CLU = DT["clusters"]
        def year_for(v):              # first year the series reaches v
            for k in range(len(pts) - 1):
                (y0, v0), (y1, v1) = pts[k], pts[k + 1]
                if v0 is not None and v1 is not None and v1 > v0 and v0 <= v <= v1: return y0 + (y1 - y0) * (v - v0) / (v1 - v0)
            return pts[-1][0]
        for k in range(n):
            yk = year_for((k + 0.5) * per)
            open_ = [c for c in CLU if c.get("from", -1e9) <= yk < c.get("to", 1e9)] or CLU
            w = np.array([float(c.get("w", 1.0)) for c in open_]); c = open_[int(rng.choice(len(open_), p=w / w.sum()))]
            sp = float(c.get("spread", 0.12)); r_ = sp * math.sqrt(rng.random()); th = rng.random() * 2 * math.pi
            DOTS.append((c["lon"] + r_ * math.cos(th) / max(0.6, math.cos(math.radians(c["lat"]))), c["lat"] + r_ * math.sin(th) * 0.9))
    DCOL = DT.get("color", DOTC) if DT else DOTC

    # ---------------------------------------------------------------- the rest
    TOT = [dict(x, t0=A(x.get("at"), HOOK_END), t1=A(x.get("until"), LOOP if LOOP else END)) for x in D.get("total", [])]
    BARS = [dict(b, t0=A(b["at"]), t1=A(b.get("until"), LOOP if LOOP else END)) for b in D.get("bars", [])]
    PN = D.get("panel", {}); PY0 = int(PN.get("y", 1010))
    HIDE = [(A(a), A(b)) for a, b in PN.get("hide", [])]
    LIT = [dict(l, t0=A(l["at"]), t1=A(l.get("until"), END)) for l in D.get("lit", [])]
    LABS = [dict(l, t0=A(l["at"]), t1=A(l.get("until"), END - 0.6)) for l in D.get("labels", [])]
    FACTS = [dict(f, t0=A(f["at"]), t1=A(f.get("until"), END - 0.6)) for f in D.get("facts", [])]
    CARDS = [dict(c, t0=A(c["at"]), t1=A(c.get("until"), END - 0.6)) for c in D.get("cards", [])]
    BRAND = "ISRAEL FACTS · NOAM ROZ · {} {}".format(D.get("brand", {}).get("topic", "FACTS").upper(), D.get("brand", {}).get("year", 2026))
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    hook_img = hook_make(S, size=D.get("hook_size", 116)); HY = D.get("hook_y", 760)
    cards = screen_cards(S, T)
    CH = sub_chunks(T, S.get("subs_replace"))
    HE = []
    for i, L in enumerate([L for L in S["lines"] if L.get("say", "").strip()]):
        if L.get("he"): HE.append((L["he"], T.S(i) - 0.05, T.E(i) + 0.25))
    for k in range(len(HE) - 1): HE[k] = (HE[k][0], HE[k][1], min(HE[k][2], HE[k + 1][1] - 0.02))
    HEIMG = {}
    gw, gh = PX1 - PX0, PY1 - PY0; rr = 34
    GM = np.ones((gh, gw), np.float32); yy, xx = np.mgrid[0:gh, 0:gw]
    for cx_, cy_ in ((rr, rr), (gw - rr - 1, rr), (rr, gh - rr - 1), (gw - rr - 1, gh - rr - 1)):
        q = ((np.abs(xx - cx_) <= rr) & (np.abs(yy - cy_) <= rr) & ((xx < rr) | (xx >= gw - rr)) & ((yy < rr) | (yy >= gh - rr)))
        GM[q] = np.clip(rr + 0.5 - np.hypot(xx - cx_, yy - cy_), 0, 1)[q]
    yv = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - yv / 560, 0, 1) ** 1.5 * 0.62, np.clip((yv - 1250) / 670, 0, 1) ** 1.2 * 0.55))[..., None]
    RANK = {}                               # bar group -> {key: smoothed rank}

    def fmt(v, dec=0, prefix="", suffix="", scale=1.0):
        return WG.fmtn(v / scale, dec, prefix, suffix)

    def frame(t):
        yr = year_at(t)
        lit, lift, flags = {}, {}, {}; isr = 0.0
        for l in LIT:
            on = win(t, l["t0"] - 0.1, l["t1"], 0.35, 0.35)
            if on <= 0.01: continue
            for c in l.get("codes", []):
                f = (l.get("flags") or {}).get(c)
                if c == "ISR" and f: isr = max(isr, on)
                elif f: lift[c] = max(lift.get(c, 0), on); flags[c] = f
                else: lit[c] = max(lit.get(c, 0), on)
        cm = cam_at(t)
        img, M = R.render(R.MR.view(cm[0], cm[1], math.exp(cm[2]), cm[3], cm[4]), H, t, lit, lift, flags, isr)
        base = img.astype(np.float32) * VIG * 0.95
        geo = lambda lon, lat: geo2px(M, lon, lat)
        # ------------------------------------------------ dots (drawn into the map layer, glow under them)
        if DOTS:
            v = val(DT["series"], yr) or 0.0; nf = v / float(DT["per"])
            dl = np.zeros((H, W), np.float32); fade = float(DT.get("fade", 0.6)); r_ = float(DT.get("r", 5.0))
            pts_ = []
            for k, (lo, la) in enumerate(DOTS):
                a_ = min(1.0, max(0.0, (nf - k) / max(0.05, fade)))
                if a_ <= 0.01: break
                x, y = geo(lo, la); pts_.append((x, y, a_))
            if pts_:
                cvd = Canvas(np.zeros((H, W, 3), np.float32))
                for x, y, a_ in pts_: cvd.circ(x, y, r_ * 2.6, DCOL, 0.16 * a_)
                glow = cv2.GaussianBlur(cvd.out().astype(np.float32), (0, 0), 9)
                base = base + glow * 1.1
                cvd2 = Canvas(base)
                for x, y, a_ in pts_:
                    s_ = 0.4 + 0.6 * a_
                    cvd2.circ(x, y, r_ * s_, DCOL, 0.95 * a_, stroke="#E9FFF2", lw=1.2)
                base = cvd2.out().astype(np.float32)
        hide = max([win(t, a, b, 0.35, 0.35) for a, b in HIDE] or [0.0])
        fact_on = max([win(t, f["t0"] - 0.1, f["t1"], 0.3, 0.3) for f in FACTS] or [0.0])
        card_on = max([win(t, c["t0"] - 0.1, c["t1"], 0.3, 0.3) for c in CARDS] or [0.0])
        hook_on = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        content = max([win(t, x["t0"] - 0.1, x["t1"], 0.3, 0.3) for x in TOT + BARS] or [0.0])
        pa = (1.0 - hide) * (1 - card_on) * (1 - hook_on) * (1 - fact_on) * content
        if pa > 0.01:
            reg = base[PY0:PY1, PX0:PX1]; bl = cv2.GaussianBlur(reg, (0, 0), 14) * 0.5
            m = GM[..., None] * pa; base[PY0:PY1, PX0:PX1] = reg * (1 - m) + bl * m
        if card_on > 0.01: base *= (1 - 0.55 * card_on)
        cv = Canvas(base)
        # ------------------------------------------------ place labels
        la_ = (1 - card_on) * (1 - hook_on)
        for l in LABS:
            a_ = win(t, l["t0"] - 0.1, l["t1"], 0.35, 0.3) * la_
            if a_ <= 0.01: continue
            x, y = geo(l["lon"], l["lat"]); x += l.get("dx", 0); y += l.get("dy", 0); sz = max(40, l.get("size", 42))
            hw = cv.tw(l["text"], sz) / 2 + 6; x = min(max(x, SAFE["x0"] + hw), SAFE["x1"] - hw)
            if not (560 + sz <= y <= PY0 - 80 - sz * 0.6): continue
            with LAY.role("map label"): _place(cv, l["text"], x, y, sz, a_)
        if DOTS and DT.get("key_text"):
            ka = (1 - hook_on) * (1 - card_on) * (1 - fact_on) * seg(t, HOOK_END, HOOK_END + 0.4)
            if ka > 0.01:
                with LAY.role("dot key"):
                    w_ = HO.mono_w(cv, DT["key_text"], 36, 2.0) + 70; ky = PY0 - 44
                    cv.rrect(CX - w_ / 2, ky - 28, w_, 56, 28, "#06122B", 0.8 * ka, stroke=DCOL, lw=2, sa=0.8 * ka)
                    cv.circ(CX - w_ / 2 + 30, ky, 9, DCOL, ka)
                    HO.mono(cv, DT["key_text"], CX + 14, ky, 36, "#E9FFF2", ka, 2.0, maxw=w_ - 60)
        # ------------------------------------------------ panel: totals and live bars
        if pa > 0.01:
            cv.rrect(PX0, PY0, PX1 - PX0, PY1 - PY0, 34, GLASS, 0.62 * pa, stroke=EDGE, lw=2, sa=0.38 * pa)
            cv.line([(PX0 + 40, PY0 + 1.5), (PX1 - 40, PY0 + 1.5)], "#FFFFFF", 1.5, 0.25 * pa)
            tots = [x for x in TOT if win(t, x["t0"] - 0.1, x["t1"], 0.3, 0.3) > 0.01]
            n = len(tots)
            for j, x in enumerate(tots):
                xa = win(t, x["t0"] - 0.1, x["t1"], 0.3, 0.3) * pa
                cx = PX0 + (PX1 - PX0) * (j + 0.5) / max(1, n); cw = (PX1 - PX0) / max(1, n) - 40
                v = val(x["series"], yr)
                with LAY.role("total label"): HO.mono(cv, x["label"], cx, PY0 + 52, 36, EDGE, xa, 2.0, maxw=cw)
                txt = "NO DATA" if v is None else fmt(v, x.get("dec", 0), x.get("prefix", ""), x.get("suffix", ""), float(x.get("scale", 1)))
                with LAY.role("total"): cv.text(txt, cx, PY0 + 140, x.get("size", 104 if n == 1 else 84), YEL, xa, maxw=cw, minsz=48)
            for b in BARS:
                ba = win(t, b["t0"] - 0.1, b["t1"], 0.35, 0.35) * pa
                if ba <= 0.01: continue
                top = PY0 + (200 if tots else 30)
                if b.get("title"):
                    with LAY.role("bars title"): HO.mono(cv, b["title"], CX, top + 18, 36, EDGE, ba, 2.0, maxw=800)
                    top += 58
                keys_ = b["series"]; vals = {k: val(k, yr) for k in keys_}
                dq_ = int(b.get("dec", 0))                          # ties at the shown precision keep the spec order (no flicker)
                skey = lambda vv, k: (-(round(vv[k] / float(b.get("scale", 1)), dq_) if vv[k] is not None else -1e18), keys_.index(k))
                order = sorted(keys_, key=lambda k: skey(vals, k)) if b.get("sort", True) else list(keys_)
                rk = {k: 0.0 for k in keys_}; NS = 8                # glide: the rank averaged over the last 0.55 s (pure in t)
                for q in range(NS):
                    yq = year_at(t - 0.55 * q / (NS - 1)); vq = {k: val(k, yq) for k in keys_}
                    oq = sorted(keys_, key=lambda k: skey(vq, k)) if b.get("sort", True) else list(keys_)
                    for i, k in enumerate(oq): rk[k] += i / NS
                rowh = min(72, (PY1 - 24 - top) / max(1, len(keys_)))
                vm = b.get("vmax") or max([v for v in vals.values() if v is not None] + [1e-9])
                lab_w = 300; bx0 = PX0 + 30 + lab_w; bw_max = PX1 - 40 - bx0 - 150
                for k in keys_:
                    s_ = SER[k]; y = top + rowh * (rk[k] + 0.5); v = vals[k]; hl = s_.get("hl")
                    dmin = min([abs(rk[k] - rk[j]) for j in keys_ if j != k] or [9.0])   # rows crossing: text fades so it never overlaps
                    ta = ba * min(1.0, max(0.0, (dmin - 0.5) / 0.3))
                    if hl: cv.rrect(PX0 + 12, y - rowh / 2 + 4, PX1 - PX0 - 24, rowh - 8, 14, GOLD, 0.12 * ba, stroke=GOLD, lw=2, sa=0.7 * ba)
                    if s_.get("flag"): WG.flag(cv, s_["flag"], PX0 + 52, y, min(52, rowh * 0.75), ta)
                    with LAY.role("bar label"): cv.text(s_["label"], PX0 + 90, y, min(44, rowh * 0.62), GOLD if hl else WHITE, ta, align="l", maxw=lab_w - 70, minsz=36, shadow=False)
                    if v is None:
                        with LAY.role("bar value"):
                            bw = cv.tw("NO DATA", 36, False) + 26
                            cv.rrect(bx0, y - 22, bw, 44, 10, "#3A4A66", ta)
                            cv.text("NO DATA", bx0 + bw / 2, y, 36, "#D5DEEC", ta, bold=False, shadow=False, maxw=bw, minsz=36)
                        continue
                    lo = float(b.get("vmin", 0)); w = bw_max * max(0.01, (v - lo) / max(1e-9, vm - lo))
                    cv.rrect(bx0, y - rowh * 0.3, max(8, w), rowh * 0.6, 10, s_.get("color", GOLD if hl else SKY), 0.95 * ba)
                    with LAY.role("bar value"):
                        cv.text(fmt(v, b.get("dec", 0), "", b.get("suffix", ""), float(b.get("scale", 1))), bx0 + max(8, w) + 14, y, min(46, rowh * 0.64), YEL if hl else WHITE, ta, align="l", maxw=150, minsz=36, shadow=False)
        # ------------------------------------------------ fact chips
        for f in FACTS:
            fa = win(t, f["t0"] - 0.1, f["t1"], 0.3, 0.3)
            if fa <= 0.01: continue
            y0 = f.get("y", PY0 + 10); h = PY1 - 10 - y0 if f.get("fill") else 250
            sc = 0.94 + 0.06 * eout(seg(t, f["t0"] - 0.1, f["t0"] + 0.25, lambda u: u))
            c = cv.c; c.save(); c.translate(CX, y0 + h / 2); c.scale(sc, sc); c.translate(-CX, -(y0 + h / 2))
            cv.rrect(PX0, y0, PX1 - PX0, h, 26, "#06122B", 0.93 * fa, stroke=GOLD, lw=2.5, sa=0.9 * fa)
            tx0 = PX0 + 34; tw_ = PX1 - 30 - tx0
            if f.get("src"):
                with LAY.role("fact source"): HO.mono(cv, f["src"], tx0, y0 + 46, 36, HO.CYAN_HEX, fa, 1.5, align="l", maxw=tw_)
            words = f["text"].split(); lines = [[]]; fs = f.get("size", 54)
            for w_ in words:
                if lines[-1] and cv.tw(" ".join(x.replace("*", "") for x in lines[-1] + [w_]), fs) > tw_: lines.append([w_])
                else: lines[-1].append(w_)
            with LAY.role("fact"):
                with LAY.group():
                    for k, ln in enumerate(lines[:3]):
                        parts, on_ = [], False
                        for w_ in ln:
                            st_ = w_.startswith("*"); en = w_.rstrip(".,!?:;").endswith("*")
                            parts.append((w_.replace("*", "") + " ", YEL if (st_ or on_) else WHITE)); on_ = (on_ or st_) and not en
                        x = tx0
                        for p_, col in parts: cv.text(p_.strip(), x, y0 + 112 + k * (fs + 8), fs, col, fa, align="l", maxw=2000); x += cv.tw(p_, fs)
            c.restore()
        # ------------------------------------------------ end cards
        for cd in CARDS:
            ca = win(t, cd["t0"] - 0.1, cd["t1"], 0.3, 0.3)
            if ca <= 0.01: continue
            sc = max(0.05, back(seg(t, cd["t0"] - 0.1, cd["t0"] + 0.3, lambda u: u))) if t < cd["t0"] + 0.3 else 1.0
            c = cv.c; y = 930; c.save(); c.translate(CX, y); c.scale(sc, sc); c.translate(-CX, -y)
            with LAY.role("end card"):
                if cd["kind"] in ("debunk", "idea"):
                    # ONE keyword only (Noam, 17 Dec 2026: never DEBUNK and IDEA together)
                    q_, kw_ = ("Heard a claim about Israel?", "DEBUNK") if cd["kind"] == "debunk" else ("What should I check next?", "IDEA")
                    cv.rrect(PX0, 700, PX1 - PX0, 420, 36, "#06122B", 0.94 * ca, stroke=GOLD, lw=3, sa=0.9 * ca)
                    cv.text(q_, CX, 790, 56, WHITE, ca, maxw=800)
                    cv.text("Comment", CX, 880, 50, "#C9D6EA", ca, bold=False, maxw=800)
                    cv.text(kw_, CX, 990, 130, YEL, ca, maxw=800)
                else:
                    cv.rrect(PX0 + 40, 780, PX1 - PX0 - 80, 300, 36, "#06122B", 0.94 * ca, stroke=SKY, lw=3, sa=0.9 * ca)
                    cv.text("Like Israel facts?", CX, 860, 62, WHITE, ca, maxw=740)
                    _rich(cv, "Follow *@noamroz__*", CX, 960, 66, ca, hl=YEL, maxw=740)
                    cv.circ(CX, 1150, 42, SKY, ca)
                    cv.line([(CX - 18, 1143), (CX, 1161), (CX + 18, 1143)], "#FFFFFF", 8, ca)
            c.restore()
        # ------------------------------------------------ brand strip, event caption, year counter
        with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#9FD8F0", 1.0, 2.0, cols=BRAND_COLS, maxw=SAFE["w"])
        for txt, t0, t1, _y, _s in cards:
            xa = win(t, t0 - 0.1, t1, 0.3, 0.3) * (1 - hook_on)
            if xa > 0.01:
                with LAY.role("title"): _rich(cv, txt.replace("|", " "), CX, 345, D.get("title_size", 62), xa)
        ya = (1 - hook_on) * (1 - card_on)
        if ya > 0.01 and CST:
            with LAY.role("year"):
                if CL.get("label"): HO.mono(cv, CL["label"], CX, CL.get("y", 452) - 74, 36, EDGE, ya, 2.0)
                cv.text(ytxt(yr), CX, CL.get("y", 452), CL.get("size", 104), YEL, ya, maxw=700, shadow=False)
        draw_sources(cv, S, T, t)
        out = cv.out().astype(np.float32)
        if hook_on > 0.01:
            pop = 0.94 + 0.06 * eout(t / 0.2) if t < 1 else 1.0
            lay_img(hook_img, CX, HY, pop, hook_on, "hook", role="hook"); out = HK.paste(out, hook_img, CX, HY, pop, hook_on)
        cv2_ = Canvas(out)
        _subs(cv2_, t)
        with LAY.role("hebrew"):
            for txt, a0, a1 in HE:
                if a0 <= t <= a1 and not SUB2[0] and t >= T.E(0) + 0.3 and (LOOP is None or t < LOOP - 0.1):
                    al = min(1, (t - a0) / 0.12, (a1 - t) / 0.12 + 1e-4); sz = 38; im = HEIMG.get(txt)
                    if im is None:
                        im = hebrew_img(txt, sz, (200, 214, 234))
                        while im.shape[1] > SAFE["w"] - 20 and sz > 36: sz -= 1; im = hebrew_img(txt, sz, (200, 214, 234))
                        HEIMG[txt] = im
                    cv2_.image(im, CX, 1472, 1.0, al); lay_img(im, CX, 1472, 1.0, al, txt); break
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    SUB2 = [False]

    def _subs(cv, t):
        SUB2[0] = False
        if t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1): return      # the hook card says it already
        with LAY.role("subtitle"):
            for txt, a, b in CH:
                if a - 0.05 <= t <= b:
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 56
                    while cv.tw(txt, sz) > 800 and sz > 46: sz -= 2
                    ws = txt.split(); lines = [txt]; yc, lh = 1378, 64
                    if cv.tw(txt, sz) > 800 and len(ws) > 1:      # two lines: lower band, the Hebrew line steps aside
                        sz = 48; lh = 54; yc = 1403; SUB2[0] = True
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = (40 if len(lines) == 1 else 28) + lh * len(lines)
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.78 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * lh, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    # ---------------------------------------------------------------- sound: soft ticks while the year runs
    ev = []
    for k in range(len(CST) - 1):
        a_, b_ = CST[k][0], CST[k + 1][0]
        if CST[k + 1][1] != CST[k][1] and b_ > a_: ev += [(tt_, "tick", -36) for tt_ in np.arange(a_, b_, 0.3)]
    ev += [(f["t0"], "pop", -26) for f in FACTS] + [(c["t0"], "pop", -26) for c in CARDS] + [(b["t0"] - 0.2, "whoosh", -30) for b in BARS]
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
