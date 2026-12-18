"""capital_timeline: "how long has it been the capital?" (18 Dec 2026, jerusalem_capital_timeline).

One glass panel over the holo map (same look as scorecard_panel). Inside it a horizontal time axis from `span[0]`
(1000 BCE) to today. The hero row (Jerusalem) draws first, segment by segment, with a glowing playhead:
  free    solid sky: the city was the capital of a self-ruled state
  empire  dim sky: a centre under foreign empires (not its own capital)
  gap     grey, hatched: no capital of its own (labelled by a callout)
  mark    amber block on top of a gap (e.g. the Crusader kingdom 1099 to 1187)
One callout at a time under the hero bar (tracked mono caps, the year part in yellow) with a leader line to the bar.
Then the other rows pop in underneath (flag, name, "since" year in yellow, a short muted bar from that year to today),
sorted oldest first, and the map behind the glass flies out and lights each country. A total card (big yellow number +
a small comparison of bars) and a question card close it; the hook and the opening map come back for the loop.

Safe layout: brand strip y 276, hook / title 300 to 500, panel 540 to 1260 (axis labels 580, hero bar 680, callout 762,
rows 842 to 1210), source 1290, subtitles 1378, small Hebrew line 1472. Text inside x 60 to 920. Max 2 text layers: the
panel content dims under a card.

data keys (anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  brand     {topic, year}                         "ISRAEL FACTS · NOAM ROZ · <TOPIC> <YEAR>"
  span      [-1000, 2026]                         axis (year < 0 = BCE)
  axis      [{year, text, align}]                 axis labels (mono 36), align l / c / r
  cam0      [lon, lat, width_deg]                 frame-0 map view; world [lon, lat, width_deg] for the rows part
  pin       {lon, lat, text}                      the hero city on the frame-0 map (dot + 44 px label)
  panel_at  anchor the panel comes in (default 0.7 s)
  hero      {name, flag, segs: [{y0, y1, kind, at, until}], marks: [{y0, y1, at}],
             callouts: [{at, until, year, text, hl}]}   hl: the part of `text` drawn in yellow
  rows      [{name, flag, code, year, at}]        code = ISO3 lit on the map when the row pops
  world_at  anchor the camera flies out to `world`
  titles    [{at, until, text}]                   title line (y 360, *word* in sky)
  total     {at, until, kicker, value, unit, sub, bars_at, bars: [{label, value, hl}]}
  question  {at, until, text}
  loop_at   anchor: panel out, hook and the opening map back (circular ending)
lines[i].he  small Hebrew line under the subtitles while line i is spoken
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import common as CM
import holo as HO

GOLD = "#FFC94D"; GLASS = "#071430"; EDGE = "#9FD8F0"; AMBER = "#F2A93B"; MUTED = "#8094B8"; GAPC = "#55617A"
PX0, PX1, PY0, PY1 = 60, 920, 540, 1260
AX0, AX1 = 392, 896                      # time axis
AXIS_Y = 582
BIG_Y, BIG_H, SMALL_Y, SMALL_H = 790, 76, 680, 40   # hero row: story phase / rows phase
YEAR_Y = 1120
ROW0, ROWH = 846, 45
NAME_X, FLAG_X = 128, 98


def _rich(cv, txt, cx, cy, sz, a, hl=SKY, maxw=860):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:;").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    cv.rich(parts, cx, cy, sz, a, maxw)


def _place(cv, txt, x, y, sz, a):
    if a <= 0.01: return
    c = cv.c; cv.face(True); c.set_font_size(sz); e = c.text_extents(txt)
    x0 = x - e.x_advance / 2; y0 = y + sz * 0.35
    c.new_path(); c.move_to(x0, y0); c.text_path(txt); cv.col("#020814", 0.85 * a); c.set_line_width(7); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
    cv.text(txt, x, y, sz, WHITE, a, shadow=False, maxw=2000, minsz=40)


def run(S):
    import cairo as _c; globals()["cairo"] = _c
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.9)); A = T.at
    R = HO.Holo(); END = T.END
    Y0, Y1 = D.get("span", [-1000, 2026])

    def xof(y): return AX0 + (float(y) - Y0) / (Y1 - Y0) * (AX1 - AX0)

    # ---------------------------------------------------------------- camera
    def camv(lon, lat, wd, sy=600.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return np.array([lon, lat, math.log(W / (wd * cosf)), cosf, sy], float)
    K0 = camv(*D["cam0"]); K0b = K0.copy(); K0b[2] -= 0.18                 # slow pull-out from frame 0 (motion by 1.5 s)
    KW = camv(*D["world"], 640.0) if D.get("world") else K0b
    WA = A(D.get("world_at"), END) if D.get("world") else END
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None
    keys = [(0.0, 6.0, K0b), (WA - 0.3, 1.6, KW)]
    if LOOP is not None: keys.append((LOOP - 0.2, 0.9, K0))

    def cam_at(t):
        cur = K0
        for i, (t0, d, k) in enumerate(keys):
            if t < t0: break
            prev = keys[i - 1][2] if i else K0; u = ease((t - t0) / d) if i else eout((t - t0) / d); cur = prev + (k - prev) * u
            if u < 1: return cur
        return cur

    # ---------------------------------------------------------------- data
    HERO = D["hero"]
    SEGS = [dict(s, t0=A(s["at"]), t1=A(s.get("until"), A(s["at"]) + 1.0)) for s in HERO["segs"]]
    MARKS = [dict(m, t0=A(m["at"])) for m in HERO.get("marks", [])]
    CALLS = [dict(c, t0=A(c["at"])) for c in HERO.get("callouts", [])]
    for k, c in enumerate(CALLS): c["t1"] = A(c.get("until"), CALLS[k + 1]["t0"] if k + 1 < len(CALLS) else (A(D.get("world_at"), END)))
    ROWS = [dict(r, t=A(r["at"])) for r in D.get("rows", [])]
    PANEL_AT = A(D.get("panel_at"), 0.7)
    TITLES = [dict(x, t0=A(x["at"]), t1=A(x.get("until"), LOOP if LOOP else END)) for x in D.get("titles", [])]
    TOT = D.get("total") or {}
    if TOT: TOT = dict(TOT, t0=A(TOT["at"]), t1=A(TOT.get("until"), LOOP or END), tb=A(TOT.get("bars_at"), END))
    Q = D.get("question") or {}
    if Q: Q = dict(Q, t0=A(Q["at"]), t1=A(Q.get("until"), LOOP or END))
    BRAND = "ISRAEL FACTS · NOAM ROZ · {} {}".format(D.get("brand", {}).get("topic", "FACTS").upper(), D.get("brand", {}).get("year", 2026))
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    hook_img = hook_make(S, size=D.get("hook_size", 96)); HY = D.get("hook_y", 400)
    CH = sub_chunks(T, S.get("subs_replace"))
    HE = []
    for i, L in enumerate([L for L in S["lines"] if L.get("say", "").strip()]):
        if L.get("he"): HE.append((L["he"], T.S(i) - 0.05, T.E(i) + 0.25))
    for k in range(len(HE) - 1): HE[k] = (HE[k][0], HE[k][1], min(HE[k][2], HE[k + 1][1] - 0.02))
    HEIMG = {}
    PIN = D.get("pin")

    # glass mask
    gw, gh = PX1 - PX0, PY1 - PY0; rr = 34
    GM = np.ones((gh, gw), np.float32); yy, xx = np.mgrid[0:gh, 0:gw]
    for cx_, cy_ in ((rr, rr), (gw - rr - 1, rr), (rr, gh - rr - 1), (gw - rr - 1, gh - rr - 1)):
        q = ((np.abs(xx - cx_) <= rr) & (np.abs(yy - cy_) <= rr) & ((xx < rr) | (xx >= gw - rr)) & ((yy < rr) | (yy >= gh - rr)))
        GM[q] = np.clip(rr + 0.5 - np.hypot(xx - cx_, yy - cy_), 0, 1)[q]
    yv = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - yv / 520, 0, 1) ** 1.6 * 0.5, np.clip((yv - 1250) / 670, 0, 1) ** 1.2 * 0.55))[..., None]

    def seg_end(s, t):
        """how far segment s has drawn at time t (year), or None before it starts"""
        if t < s["t0"]: return None
        u = ease(seg(t, s["t0"], s["t1"], lambda v: v))
        return s["y0"] + (s["y1"] - s["y0"]) * u

    def playhead(t):
        cur = None
        for s in SEGS:
            e = seg_end(s, t)
            if e is not None: cur = e
        return cur

    def frame(t):
        # ------------------------------------------------ map
        lit = {}
        for r in ROWS:
            if r.get("code") and t >= r["t"] - 0.1: lit[r["code"]] = seg(t, r["t"] - 0.1, r["t"] + 0.4) * (1 - (seg(t, LOOP - 0.3, LOOP) if LOOP else 0))
        v = cam_at(t)
        img, M = R.render(R.MR.view(v[0], v[1], math.exp(v[2]), v[3], v[4]), H, t, lit, {}, {}, 0.0)
        base = img.astype(np.float32) * VIG * 0.92
        pa = seg(t, PANEL_AT, PANEL_AT + 0.5) * (1 - (seg(t, LOOP - 0.35, LOOP + 0.05) if LOOP is not None else 0.0))
        if pa > 0.01:
            reg = base[PY0:PY1, PX0:PX1]; bl = cv2.GaussianBlur(reg, (0, 0), 14) * 0.5
            m = GM[..., None] * pa; base[PY0:PY1, PX0:PX1] = reg * (1 - m) + bl * m
        cv = Canvas(base)
        # ------------------------------------------------ hero city pin (frame 0 and the loop)
        if PIN:
            pina = (1 - seg(t, PANEL_AT, PANEL_AT + 0.35)) if t < PANEL_AT + 0.5 else (seg(t, LOOP, LOOP + 0.4) if LOOP is not None else 0.0)
            if pina > 0.01:
                px, py = geo2px(M, PIN["lon"], PIN["lat"])
                r_ = 10 + 4 * math.sin(t * 5)
                cv.circ(px, py, r_ + 12, YEL, 0.18 * pina); cv.circ(px, py, r_, YEL, pina)
                with LAY.role("map label"): _place(cv, PIN["text"], min(max(px, SAFE["x0"] + 160), SAFE["x1"] - 160), py + 70, 44, pina)
        # ------------------------------------------------ cards dim the panel content
        ta = win(t, TOT["t0"] - 0.1, TOT["t1"], 0.3, 0.3) if TOT else 0.0
        qa = win(t, Q["t0"] - 0.1, Q["t1"], 0.3, 0.3) if Q else 0.0
        dimw = max(win(t, TOT["t0"] - 0.5, TOT["t1"] + 0.35, 0.3, 0.3) if TOT else 0.0, win(t, Q["t0"] - 0.5, Q["t1"] + 0.35, 0.3, 0.3) if Q else 0.0)
        ca = pa * (1 - dimw)                       # panel content is gone before a card's text comes in (no overlap)
        if pa > 0.01:
            cv.rrect(PX0, PY0, PX1 - PX0, PY1 - PY0, 34, GLASS, 0.62 * pa, stroke=EDGE, lw=2, sa=0.38 * pa)
            cv.line([(PX0 + 40, PY0 + 1.5), (PX1 - 40, PY0 + 1.5)], "#FFFFFF", 1.5, 0.25 * pa)
        if ca > 0.01:
            # axis + gridlines
            for ax in D.get("axis", []):
                x = xof(ax["year"]); cv.line([(x, AXIS_Y + 30), (x, PY1 - 22)], "#FFFFFF", 1.2, 0.10 * ca)
                al = ax.get("align", "c")
                with LAY.role("axis"): HO.mono(cv, ax["text"], x, AXIS_Y, 36, "#9FB4D6", ca, 1.5, align=al)
            # hero row: big in the middle of the panel while it is the story, then up and thin for the rows
            hu = ease(seg(t, WA - 0.5, WA + 0.3, lambda v_: v_)) if ROWS else 0.0
            HERO_Y = BIG_Y + (SMALL_Y - BIG_Y) * hu; HERO_H = BIG_H + (SMALL_H - BIG_H) * hu; CALL_Y = HERO_Y + 84 + (BIG_H - HERO_H) * 0.5
            hf = seg(t, PANEL_AT + 0.2, PANEL_AT + 0.6)
            ha = ca * hf
            if ha > 0.01:
                cv.rrect(PX0 + 14, HERO_Y - HERO_H / 2 - 14, PX1 - PX0 - 28, HERO_H + 28, 14, SKY, 0.08 * ha)
                WG.flag(cv, HERO.get("flag", "IL"), FLAG_X, HERO_Y, 40, ha)
                with LAY.role("row label"): cv.text(HERO["name"], NAME_X, HERO_Y, 46, SKY, ha, align="l", maxw=AX0 - NAME_X - 16, minsz=38)
                cv.rrect(AX0, HERO_Y - HERO_H / 2, AX1 - AX0, HERO_H, 8, "#FFFFFF", 0.05 * ha)
            c = cv.c
            for s in SEGS:
                e = seg_end(s, t)
                if e is None or ha <= 0.01: continue
                x0, x1 = xof(s["y0"]), xof(e)
                if x1 - x0 < 0.5: continue
                if s["kind"] == "free":
                    cv.rrect(x0, HERO_Y - HERO_H / 2, max(2, x1 - x0), HERO_H, min(6, (x1 - x0) / 2), SKY, ha)
                elif s["kind"] == "empire":
                    cv.rrect(x0, HERO_Y - HERO_H / 2 + 6, max(2, x1 - x0), HERO_H - 12, 4, SKY, 0.38 * ha)
                else:                                     # gap: grey, hatched
                    cv.rrect(x0, HERO_Y - HERO_H / 2 + 8, max(2, x1 - x0), HERO_H - 16, 3, GAPC, 0.55 * ha)
                    c.save(); c.rectangle(x0, HERO_Y - HERO_H / 2 + 8, x1 - x0, HERO_H - 16); c.clip()
                    xs = x0 - HERO_H
                    while xs < x1:
                        cv.line([(xs, HERO_Y + HERO_H / 2), (xs + HERO_H, HERO_Y - HERO_H / 2)], "#B9C4D8", 1.6, 0.45 * ha); xs += 9
                    c.restore()
            for m in MARKS:
                if t < m["t0"] or ha <= 0.01: continue
                u = WG.pop_s(t, m["t0"]); x0, x1 = xof(m["y0"]), xof(m["y1"]); xm = (x0 + x1) / 2; w_ = max(8, x1 - x0) * max(0.05, u)
                cv.rrect(xm - w_ / 2, HERO_Y - HERO_H / 2 - 2, w_, HERO_H + 4, 3, AMBER, ha)
            ph = playhead(t)
            if ph is not None and ha > 0.01 and t < (SEGS[-1]["t1"] + 0.6):
                x = xof(ph); pa_ = ha * (1 - seg(t, SEGS[-1]["t1"], SEGS[-1]["t1"] + 0.6))
                cv.line([(x, HERO_Y - HERO_H / 2 - 14), (x, HERO_Y + HERO_H / 2 + 14)], YEL, 3, pa_); cv.circ(x, HERO_Y - HERO_H / 2 - 16, 6, YEL, pa_)
            # big rolling year under the callout while the hero bar draws
            ph = playhead(t)
            ya_ = ha * (1 - hu) * (seg(t, SEGS[0]["t0"] - 0.2, SEGS[0]["t0"] + 0.2) if SEGS else 0)
            if ph is not None and ya_ > 0.01:
                yr = int(math.floor(ph + 1e-6)); yr = 1 if yr == 0 else yr; ytxt = f"{-yr} BCE" if yr < 0 else (f"{yr} CE" if yr < 1000 else ("TODAY" if yr >= Y1 else str(yr)))
                with LAY.role("year counter"): cv.text(ytxt, CX, YEAR_Y, 120, YEL, ya_, maxw=760)
            # callout (one at a time) under the hero bar, leader line to its year
            for cl in CALLS:
                cla = win(t, cl["t0"] - 0.05, cl["t1"], 0.25, 0.25) * ha
                if cla <= 0.01: continue
                txt = cl["text"]; sz = 36; trk = 1.5
                wtxt = HO.mono_w(cv, txt, sz, trk)
                bx = xof(cl["year"]); cx_ = min(max(bx, SAFE["x0"] + 20 + wtxt / 2), SAFE["x1"] - 16 - wtxt / 2)
                cv.line([(bx, HERO_Y + HERO_H / 2 + 4), (bx, CALL_Y - 26)], YEL, 2, 0.8 * cla); cv.circ(bx, HERO_Y + HERO_H / 2 + 4, 4, YEL, cla)
                cv.rrect(cx_ - wtxt / 2 - 14, CALL_Y - 24, wtxt + 28, 48, 10, "#06122B", 0.9 * cla, stroke=YEL, lw=1.5, sa=0.6 * cla)
                cols = {}
                hl = cl.get("hl")
                if hl and hl in txt:
                    i0 = txt.index(hl); cols = {i: YEL for i in range(i0, i0 + len(hl))}
                with LAY.role("callout"): HO.mono(cv, txt, cx_, CALL_Y, sz, WHITE, cla, trk, cols=cols, maxw=SAFE["w"] - 40)
            # other rows
            if ROWS and t >= ROWS[0]["t"] - 0.4:
                da = ca * seg(t, ROWS[0]["t"] - 0.4, ROWS[0]["t"])
                cv.line([(PX0 + 30, ROW0 - 40), (PX1 - 30, ROW0 - 40)], EDGE, 1.2, 0.35 * da)
            for j, r in enumerate(ROWS):
                if t < r["t"] - 0.1: continue
                y = ROW0 + j * ROWH; ra = ca * seg(t, r["t"] - 0.1, r["t"] + 0.25)
                hl = TOT and r.get("hl_total") and t >= TOT["tb"]
                if j % 2 == 0: cv.rrect(PX0 + 14, y - ROWH / 2 + 3, PX1 - PX0 - 28, ROWH - 6, 10, "#FFFFFF", 0.03 * ra)
                WG.flag(cv, r["flag"], FLAG_X, y, 34, ra)
                with LAY.role("row label"): cv.text(r["name"], NAME_X, y, 40, WHITE, ra, align="l", maxw=330, minsz=36)
                x0 = xof(r["year"]); u = seg(t, r["t"], r["t"] + 0.5)
                cv.rrect(x0, y - 13, max(2, (AX1 - x0) * u), 26, 5, MUTED, ra)
                with LAY.role("row year"): cv.text(str(r.get("since", r["year"])), x0 - 14, y, 40, YEL, ra, align="r", maxw=200, minsz=36)
        # ------------------------------------------------ total card
        if ta > 0.01:
            sc = 0.94 + 0.06 * eout(seg(t, TOT["t0"] - 0.1, TOT["t0"] + 0.25, lambda u: u))
            c = cv.c; yc = 900; c.save(); c.translate(CX, yc); c.scale(sc, sc); c.translate(-CX, -yc)
            cv.rrect(PX0 + 10, 590, PX1 - PX0 - 20, 640, 34, "#06122B", 0.95 * ta, stroke=GOLD, lw=3, sa=0.9 * ta)
            with LAY.role("card kicker"): HO.mono(cv, TOT.get("kicker", ""), CX, 650, 36, HO.CYAN_HEX, ta, 2.0, maxw=760)
            v_ = WG.roll(t, TOT["t0"], 0.0, float(TOT["value"]), 1.2)
            with LAY.role("card number"): cv.text(f"{TOT.get('prefix', '')}{int(round(v_))} {TOT.get('unit', '')}".strip(), CX, 760, 130, YEL, ta, maxw=760)
            with LAY.role("card sub"): cv.text(TOT.get("sub", ""), CX, 862, 50, WHITE, ta, maxw=760, minsz=40)
            ba = ta * seg(t, TOT["tb"] - 0.1, TOT["tb"] + 0.3)
            if ba > 0.01:
                bars = TOT.get("bars", []); vmax = max(b["value"] for b in bars)
                for k, b in enumerate(bars):
                    y = 960 + k * 78; bt = TOT["tb"] + 0.15 * k; u = seg(t, bt, bt + 0.6)
                    col = SKY if b.get("hl") else MUTED
                    if b.get("flag"): WG.flag(cv, b["flag"], PX0 + 52, y, 36, ba)
                    with LAY.role("card bar label"): cv.text(b["label"], PX0 + 82, y, 42, SKY if b.get("hl") else WHITE, ba, align="l", maxw=250, minsz=36)
                    bw = 380 * b["value"] / vmax * u
                    cv.rrect(PX0 + 340, y - 20, max(2, bw), 40, 8, col, ba)
                    with LAY.role("card bar value"): cv.text(str(b.get("text", b["value"])), PX0 + 340 + max(2, bw) + 14, y, 42, YEL, ba * seg(t, bt + 0.3, bt + 0.6), align="l", maxw=120, minsz=36)
            c.restore()
        # ------------------------------------------------ question card
        if qa > 0.01:
            sc = max(0.05, back(seg(t, Q["t0"] - 0.1, Q["t0"] + 0.3, lambda u: u))) if t < Q["t0"] + 0.3 else 1.0
            c = cv.c; yc = 900; c.save(); c.translate(CX, yc); c.scale(sc, sc); c.translate(-CX, -yc)
            cv.rrect(PX0 + 10, 720, PX1 - PX0 - 20, 360, 34, "#06122B", 0.95 * qa, stroke=GOLD, lw=3, sa=0.9 * qa)
            parts = Q["text"].split("|")
            with LAY.role("question"):
                with LAY.group():
                    for k, p_ in enumerate(parts): _rich(cv, p_, CX, 860 + (k - (len(parts) - 1) / 2) * 92 + 0, 76, qa, hl=YEL, maxw=760)
            with LAY.role("question sub"): cv.text(Q.get("sub", ""), CX, 1010, 44, "#C9D6EA", qa, bold=False, maxw=760)
            c.restore()
        # ------------------------------------------------ brand strip + titles
        hook_on = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        ba_ = 1 - hook_on
        if ba_ > 0.01:
            with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#9FD8F0", ba_, 1.0, cols=BRAND_COLS, maxw=SAFE["w"] - 40)
        for x in TITLES:
            xa = win(t, x["t0"], x["t1"], 0.3, 0.3) * ba_
            if xa > 0.01:
                with LAY.role("title"): _rich(cv, x["text"], CX, 372, 62, xa)
        draw_sources(cv, S, T, t)
        out = cv.out().astype(np.float32)
        if hook_on > 0.01:
            pop = 0.94 + 0.06 * eout(t / 0.2) if t < 1 else 1.0
            lay_img(hook_img, CX, HY, pop, hook_on, "hook", role="hook"); out = HK.paste(out, hook_img, CX, HY, pop, hook_on)
        cv2_ = Canvas(out)
        _subs(cv2_, t)
        with LAY.role("hebrew"):
            for txt, a0, a1 in HE:
                if a0 <= t <= a1 and not (t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1)):
                    al = min(1, (t - a0) / 0.12, (a1 - t) / 0.12 + 1e-4); sz = 38; im = HEIMG.get(txt)
                    if im is None:
                        im = hebrew_img(txt, sz, (200, 214, 234))
                        while im.shape[1] > SAFE["w"] - 20 and sz > 36: sz -= 1; im = hebrew_img(txt, sz, (200, 214, 234))
                        HEIMG[txt] = im
                    sc_ = min(1.0, (SAFE["w"] - 40) / im.shape[1]); cv2_.image(im, CX, 1472, sc_, al); lay_img(im, CX, 1472, sc_, al, txt); break
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    def _subs(cv, t):
        if t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1): return      # the hook card says it already
        with LAY.role("subtitle"):
            for txt, a, b in CH:
                if a - 0.05 <= t <= b:
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 56
                    ws = txt.split(); lines = [txt]
                    while cv.tw(txt, sz) > 800 and sz > 46: sz -= 2          # one line where it fits (the source label sits just above)
                    if cv.tw(txt, sz) > 800 and len(ws) > 1:
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = 40 + 64 * len(lines); yc = 1378
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.78 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * 64, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    # ---------------------------------------------------------------- sound
    ev = [(PANEL_AT, "whoosh", -30)]
    ev += [(s["t0"], "tick", -32) for s in SEGS] + [(m["t0"], "pop", -26) for m in MARKS] + [(r["t"], "tick", -30) for r in ROWS]
    if D.get("world"): ev.append((WA - 0.3, "whoosh", -32))
    if TOT: ev += [(TOT["t0"], "pop", -24), (TOT["tb"], "tick", -30)]
    if Q: ev.append((Q["t0"], "pop", -26))
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
