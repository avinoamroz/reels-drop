"""tower_race (20 Dec 2026, built for tallest_towers_speed; Noam: "the highest buildings in the world ... how fast they've
been built, floors per day ... the top 10"): a skyline of drawn towers that rise, then re-sort by another measure.

One skyline in the main visual zone. Each tower is a drawn silhouette (shape presets below, no photos), sorted leader left,
its flag under the base line and its value on top. Frame 0: the towers start rising one by one under the hook (a small
crane rides each top while it grows). `modes` morph the whole skyline to another measure: heights rescale, towers glide
to their new rank, values switch (they dim while towers pass each other). `spots` light towers (gold / sky). `chips` are
small mono glass labels. `mini` is a side scene: the chart fades out and a modular tower stacks block by block with DAY
and FLOORS counters (the 57 floors in 19 days story). `big` is a rolling number card over the dimmed chart. The last mode
should bring the first measure back so the last 0.5 s dissolves into frame 0 (circular ending).

Screen (safe layout, all text inside x 60 to 920, y 250 to 1500):
  title (screen cards) y 360 | unit label y 492 | towers: tops from y 600, base y 1210 | flags y 1244 | source y 1290 |
  subtitles y 1405

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  towers   [{key, name, flag: "AE", shape: burj|merdeka|shanghai|clock|pingan|lotte|owtc|gz|tianjin|citic|box,
             vals: {mode: value}}]
  modes    [{at, key, dur, unit, dec, top}]   the first entry is the start mode (its at is ignored); `top` = the value that
           fills the full height (default: the largest value of that mode); unit = the mono line above the chart
  rise     {at, until, each, from}   towers grow from `from` (fraction, default 0) in ascending order of the first mode, the last one done at `until`
  spots    [{at, until, keys: [..], col: "gold" | "sky"}]
  chips    [{at, until, text, x, y}]
  mini     {at, until, build: [a, b], floors, days, split: [a, b], x, w}   modular tower scene
  big      [{at, until, y, dec, steps: [{at, from, value, sub}]}]   number card, the number rolls at each step
  race     {clock: [[anchor, month], ...], label: "MONTH", y, size}   live construction race (mode key "race", first mode):
           every tower climbs at vals.fpm floors per month to vals.fl floors, height = vals.h * built / fl, live rank by
           current height (glides), crane while building, chequered flag when finished, crown + gold on the leader,
           value = floors built (green when finished), the clock line in yellow
  hook_y   default 390; hook_scale default 0.9; title_y default 360; unit_y default 492
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import holo as HO

GOLD = "#FFC94D"; GLASS = "#173E6E"; GLASS_HI = "#2D6FB0"; EDGE = "#9FD8F0"; STEEL = "#5C7EA6"

# silhouette profiles: (height fraction, half width fraction of the base) from the ground up; spire = thin needle tip
SHAPES = {
    "burj":     [(0, 1.0), (0.22, 0.86), (0.40, 0.66), (0.55, 0.48), (0.66, 0.33), (0.74, 0.20), (0.80, 0.11), (1.0, 0.02)],
    "merdeka":  [(0, 1.0), (0.62, 0.78), (0.74, 0.46), (0.80, 0.20), (1.0, 0.02)],
    "shanghai": [(0, 1.0), (0.45, 0.84), (0.85, 0.66), (0.97, 0.60), (1.0, 0.50)],
    "clock":    [(0, 1.0), (0.52, 1.0), (0.53, 0.70), (0.76, 0.70), (0.77, 0.42), (0.86, 0.26), (1.0, 0.03)],
    "pingan":   [(0, 1.0), (0.84, 0.74), (0.88, 0.56), (0.90, 0.26), (1.0, 0.03)],
    "lotte":    [(0, 1.0), (0.55, 0.78), (0.88, 0.44), (1.0, 0.16)],
    "owtc":     [(0, 1.0), (0.74, 0.62), (0.75, 0.30), (0.78, 0.10), (1.0, 0.02)],
    "gz":       [(0, 1.0), (0.42, 0.92), (0.80, 0.80), (0.86, 0.66), (0.93, 0.62), (1.0, 0.50)],
    "tianjin":  [(0, 1.0), (0.30, 0.94), (0.70, 0.70), (0.92, 0.48), (1.0, 0.36)],
    "citic":    [(0, 1.0), (0.30, 0.84), (0.55, 0.78), (0.85, 0.90), (1.0, 0.94)],
    "box":      [(0, 1.0), (1.0, 1.0)],
}


def _poly(cv, cx, base, h, hw, prof):
    c = cv.c; c.new_path()
    pts = [(cx - hw * w, base - h * f) for f, w in prof] + [(cx + hw * w, base - h * f) for f, w in reversed(prof)]
    c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    c.close_path(); return pts


def tower(cv, cx, base, h, hw, shape, a=1.0, hl=None, crane=0.0):
    if h < 1 or a <= 0.01: return
    prof = SHAPES.get(shape, SHAPES["box"]); c = cv.c
    fill = {"gold": "#8A6A12", "sky": GLASS_HI}.get(hl, GLASS); edge = {"gold": GOLD, "sky": "#BFE9FF"}.get(hl, EDGE)
    if hl:     # glow
        _poly(cv, cx, base, h, hw, prof); cv.col(edge, 0.18 * a); c.set_line_width(16); c.set_line_join(1); c.stroke()
    _poly(cv, cx, base, h, hw, prof); cv.col(fill, 0.96 * a); c.fill_preserve(); cv.col(edge, (0.95 if hl else 0.75) * a)
    c.set_line_width(3.5 if hl else 2.0); c.stroke()
    # window rows inside the silhouette (clipped), a light stripe down the left face
    c.save(); _poly(cv, cx, base, h, hw, prof); c.clip()
    cv.col("#FFFFFF", 0.10 * a); c.rectangle(cx - hw, base - h, hw * 0.55, h); c.fill()
    step = 11.0
    yy = base - 8
    cv.col(YEL if hl == "gold" else "#CFE8FF", (0.30 if hl else 0.16) * a)
    while yy > base - h + 4:
        c.rectangle(cx - hw, yy, 2 * hw, 1.6); yy -= step
    c.fill(); c.restore()
    if shape == "clock" and h > 60:          # clock face
        cy_ = base - h * 0.70; r = max(3, hw * 0.42); cv.circ(cx, cy_, r, "#FFF4C2", 0.9 * a)
        cv.line([(cx, cy_), (cx, cy_ - r * 0.7)], "#3A2C00", 1.6, a); cv.line([(cx, cy_), (cx + r * 0.5, cy_)], "#3A2C00", 1.6, a)
    if crane > 0.01:                           # tower crane riding the top while it grows
        top = base - h * 0.86 if prof[-1][1] < 0.2 else base - h
        mx = cx + hw * 0.25; ca = crane * a
        cv.line([(mx, top + 4), (mx, top - 34)], YEL, 3, ca)
        cv.line([(mx - 30, top - 30), (mx + 42, top - 30)], YEL, 3, ca)
        cv.line([(mx + 34, top - 30), (mx + 34, top - 12)], YEL, 1.5, ca)
        cv.rrect(mx + 29, top - 14, 10, 7, 1, YEL, ca)


def run(S):
    D = S["data"]; work = workdir(S); SF = use_safe(S); CX = CXS()
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at; END = T.END
    TW = D["towers"]; n = len(TW)
    MO = [dict(m, t0=(A(m["at"]) if k else -1e9), d=float(m.get("dur", 1.6))) for k, m in enumerate(D["modes"])]
    for m in MO:
        if m["key"] == "race":
            m["vals"] = np.array([float(tw_["vals"]["h"]) for tw_ in TW]); m["top"] = float(m.get("top") or m["vals"].max())
            m["rank"] = np.arange(n, dtype=float); continue
        vals = [tw_["vals"].get(m["key"]) for tw_ in TW]
        m["vals"] = np.array([np.nan if v is None else float(v) for v in vals])
        m["top"] = float(m.get("top") or np.nanmax(m["vals"]))
        order = np.argsort(-np.nan_to_num(m["vals"], nan=-1e18), kind="stable"); r = np.empty(n); r[order] = np.arange(n); m["rank"] = r
    x0, x1 = D.get("x0", 70), D.get("x1", 910); pitch = (x1 - x0) / n; BASE = D.get("base", 1210); HMAX = BASE - D.get("top_y", 600)
    HW = D.get("half_w", min(30, pitch * 0.36))
    RI = D.get("rise") or {}; G0 = float(RI.get("from", 0.0)); r0, r1, each = A(RI.get("at"), 0.0), A(RI.get("until"), 6.0), float(RI.get("each", 1.3))
    asc = np.argsort(MO[0]["vals"], kind="stable"); rstart = np.empty(n)
    for j, i in enumerate(asc): rstart[i] = r0 + j * max(0.0, (r1 - each - r0)) / max(1, n - 1)
    SP = [dict(s, t0=A(s["at"]), t1=A(s.get("until"), END)) for s in D.get("spots", [])]
    CHP = [dict(c, t0=A(c["at"]), t1=A(c.get("until"), END)) for c in D.get("chips", [])]
    MI = D.get("mini"); BIG = [dict(g, t0=A(g["at"]), t1=A(g.get("until"), END), st=[dict(s, t=A(s["at"])) for s in g["steps"]]) for g in D.get("big", [])]
    if MI:
        MI = dict(MI, t0=A(MI["at"]), t1=A(MI["until"]), b0=A(MI["build"][0]), b1=A(MI["build"][1]),
                  s0=A((MI.get("split") or [0, 0])[0]), s1=A((MI.get("split") or [0, 0])[1]))
    cards = screen_cards(S, T); CH = sub_chunks(T, S.get("subs_replace")); hook_img = hook_make(S); HY = zy(D, "hook_y", 300, 390)
    TY, UY = D.get("title_y", 360), D.get("unit_y", 492); keyi = {tw_["key"]: i for i, tw_ in enumerate(TW)}

    RC = D.get("race") or {}
    RCK = [(A(a), float(mv)) for a, mv in RC.get("clock", [])]
    FL = np.array([float(tw_["vals"].get("fl", 1)) for tw_ in TW]); FPM = np.array([float(tw_["vals"].get("fpm", 1)) for tw_ in TW])
    HM = np.array([float(tw_["vals"]["h"]) for tw_ in TW])

    def month(t):
        if not RCK: return 0.0
        return float(np.interp(t, [a for a, _ in RCK], [v for _, v in RCK]))

    def race_at(t):
        """-> built floors, height fraction of top, rank (live, by current height, leader left)"""
        mo = month(t); built = np.minimum(FL, FPM * mo); hm = HM * built / FL
        def rk(tt):
            b_ = np.minimum(FL, FPM * month(tt)); h_ = HM * b_ / FL + 1e-6 * HM * FPM / FL
            o = np.argsort(-h_, kind="stable"); r = np.empty(n); r[o] = np.arange(n); return r
        r = np.mean([rk(t - d_) for d_ in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)], axis=0)
        return built, hm, r

    def mode_at(m, t):
        """(vals for height, top, rank, labels) of a mode at time t"""
        if m["key"] == "race":
            built, hm, r = race_at(t); return hm, m["top"], r, np.floor(built + 1e-6)
        return m["vals"], m["top"], m["rank"], m["vals"]

    def state(t):
        """-> per tower (x, h_px, value, mode for the label, label alpha factor), unit text + alpha"""
        k = max(i for i, m in enumerate(MO) if t >= m["t0"])
        cur = MO[k]; prev = MO[k - 1] if k else cur
        r_ = min(1.0, max(0.0, (t - cur["t0"]) / cur["d"])) if k else 1.0; u = ease(r_)
        xs, hs, vs, lm, la = [], [], [], [], []
        pv, pt, pr, pl = mode_at(prev, t); cvv, ct, cr, cl = mode_at(cur, t)
        for i in range(n):
            xa = x0 + pitch * (pr[i] + 0.5); xb = x0 + pitch * (cr[i] + 0.5)
            ha = HMAX * np.nan_to_num(pv[i]) / pt; hb = HMAX * np.nan_to_num(cvv[i]) / ct
            xs.append(xa + (xb - xa) * u); hs.append(ha + (hb - ha) * u)
            vs.append(cl[i] if u >= 0.5 else pl[i]); lm.append(cur if u >= 0.5 else prev)
            la.append(1.0 if r_ >= 1 or not k else (max(0.0, 1 - r_ / 0.08) if r_ < 0.5 else max(0.0, (r_ - 0.92) / 0.08)))
        ua = 1.0 if (not k or u >= 1) else abs(2 * u - 1)
        return xs, hs, vs, lm, la, (cur if u >= 0.5 else prev), ua

    def frame(t):
        base = bars_moving_bg(t)
        mini_a = win(t, MI["t0"], MI["t1"], 0.45, 0.45) if MI else 0.0
        big_a = max([win(t, g["t0"] - 0.1, g["t1"], 0.35, 0.35) for g in BIG] + [0.0])
        cv = Canvas(base)
        ca = (1 - mini_a) * (1 - 0.82 * big_a)              # chart alpha: out for the mini scene, dimmed under a card
        xs, hs, vs, lm, la, um, ua = state(t)
        if ca > 0.01:
            cv.line([(x0 - 10, BASE + 2), (x1 + 10, BASE + 2)], EDGE, 2, 0.55 * ca)
            for i in range(n):
                g = G0 + (1 - G0) * (eout((t - rstart[i]) / each) if t >= rstart[i] else 0.0)
                if g <= 0.001: continue
                hl = None
                for s in SP:
                    if s["t0"] <= t <= s["t1"] and TW[i]["key"] in s["keys"]: hl = s.get("col", "gold")
                racing = um["key"] == "race" and ua >= 0.99
                if racing:
                    bf = min(FL[i], FPM[i] * month(t)); done = bf >= FL[i] - 1e-6
                    lead = i == int(np.argmax(HM * np.minimum(FL, FPM * month(t)) / FL)) and month(t) > 0.5
                    if lead and not hl: hl = "gold"
                    if not done: tower(cv, xs[i], BASE, HMAX * HM[i] / MO[0]["top"], HW, TW[i]["shape"], 0.16 * ca)   # ghost of the finished tower
                    tower(cv, xs[i], BASE, max(2.0, hs[i]), HW, TW[i]["shape"], ca, hl, crane=0.0 if done else 1.0)
                    WG.flag(cv, TW[i]["flag"], xs[i], BASE + 34, 46, ca)
                    tp = BASE - max(2.0, hs[i])
                    if done:       # finish flag: chequered pennant on a pole at the top
                        px_ = xs[i] + 4; cv.line([(px_, tp - 4), (px_, tp - 92)], WHITE, 2.5, ca)
                        for qy in range(3):
                            for qx in range(4):
                                cv.c.rectangle(px_ + qx * 7, tp - 92 + qy * 7, 7, 7); cv.col("#FFFFFF" if (qx + qy) % 2 == 0 else "#101010", ca); cv.c.fill()
                    if lead:       # leader crown
                        cy_ = tp - (110 if done else 72); cxx = xs[i]
                        cv.c.new_path(); cv.c.move_to(cxx - 20, cy_ + 10); cv.c.line_to(cxx - 20, cy_ - 8); cv.c.line_to(cxx - 10, cy_ + 2)
                        cv.c.line_to(cxx, cy_ - 14); cv.c.line_to(cxx + 10, cy_ + 2); cv.c.line_to(cxx + 20, cy_ - 8); cv.c.line_to(cxx + 20, cy_ + 10)
                        cv.c.close_path(); cv.col(YEL, ca); cv.c.fill()
                    with LAY.role("value"):
                        pa = max(0.0, 1 - 6 * abs((xs[i] - x0) / pitch - 0.5 - round((xs[i] - x0) / pitch - 0.5)))   # fades while passing another tower
                        cv.text(f"{int(math.floor(bf + 1e-6))}", xs[i], tp - 30, 40, GREEN if done else (YEL if lead else WHITE), ca * pa, maxw=pitch + 4, minsz=36)
                    continue
                tower(cv, xs[i], BASE, hs[i] * g, HW, TW[i]["shape"], ca, hl, crane=(seg(t, rstart[i] - 0.2, rstart[i]) * (1 - seg(t, rstart[i] + each * 0.85, rstart[i] + each))) if rstart[i] - 0.2 <= t <= rstart[i] + each else 0.0)
                WG.flag(cv, TW[i]["flag"], xs[i], BASE + 34, 46, ca * min(1, g * 3))
                if not np.isnan(vs[i]) and t >= rstart[i] + each * 0.5:
                    m_ = lm[i]; v = vs[i] * (g if t < rstart[i] + each else 1.0)
                    txt = WG.fmtn(v, m_.get("dec", 0))
                    with LAY.role("value"):
                        cv.text(txt, xs[i], BASE - hs[i] * g - 30, 40, YEL if hl == "gold" else WHITE, ca * la[i] * min(1, g * 2),
                                maxw=pitch + 4, minsz=36)
            if um["key"] == "race" and RCK:
                with LAY.role("clock"):
                    cv.text(f"{RC.get('label', 'MONTH')} {int(math.floor(month(t) + 1e-6))}", CX, RC.get("y", 590), RC.get("size", 76), YEL, ca * ua * max(0.0, 1 - 2.5 * mini_a), maxw=700)
            with LAY.role("unit"):
                HO.mono(cv, um.get("unit", ""), CX, UY, 38, "#9FD8F0", ca * ua * seg(t, T.E(0) + 0.45, T.E(0) + 0.8), track=2.5)
        for c in CHP:
            a_ = win(t, c["t0"], c["t1"], 0.3, 0.3) * (1 - mini_a) * (1 - big_a)
            if a_ > 0.01:
                with LAY.role("chip"): HO.chip(cv, c["text"], c.get("x", 600), c.get("y", 650), 38, a_, maxw=560)
        if mini_a > 0.01:
            M = MI; mx = M.get("x", CX); mw = M.get("w", 220); fl = int(M.get("floors", 57)); days = float(M.get("days", 19))
            mh = (BASE - M.get("top_y", 735)) / fl; prog = min(1.0, max(0.0, (t - M["b0"]) / max(0.1, M["b1"] - M["b0"])))
            shown = prog * fl; split = win(t, M["s0"], M["s1"], 0.4, 0.4) if M["s1"] > M["s0"] else 0.0
            cv.line([(mx - mw, BASE + 2), (mx + mw, BASE + 2)], EDGE, 2, 0.6 * mini_a)
            for k in range(fl):
                f_ = shown - k
                if f_ <= 0: break
                drop = (1 - eout(min(1.0, f_ * 1.6))) * 60
                off = (k % 2 * 2 - 1) * 26 * split * (0.4 + 0.6 * ((k * 37) % 7) / 6)
                yb = BASE - (k + 1) * mh - drop; newest = f_ < 1.0
                cv.rrect(mx - mw / 2 + off, yb + 1, mw, mh - 2, 2, YEL if newest else (GLASS_HI if k % 2 else GLASS), mini_a,
                         stroke=EDGE, lw=1.2, sa=0.7 * mini_a)
                if mh > 6 and not newest:
                    for wx in np.linspace(mx - mw / 2 + 14, mx + mw / 2 - 14, 9):
                        cv.c.rectangle(wx + off - 3, yb + mh * 0.35, 6, max(1.5, mh * 0.3))
                    cv.col("#CFE8FF", 0.35 * mini_a); cv.c.fill()
            # crane over the stack while it builds
            if prog < 1:
                topy = BASE - shown * mh; ka = mini_a
                cv.line([(mx + mw / 2 + 30, BASE), (mx + mw / 2 + 30, topy - 70)], YEL, 4, ka)
                cv.line([(mx - mw / 2 - 20, topy - 66), (mx + mw / 2 + 80, topy - 66)], YEL, 4, ka)
                cv.line([(mx + 10, topy - 66), (mx + 10, topy - 30)], YEL, 1.5, ka)
            d_ = 1 + (days - 1) * prog if prog > 0 else 1; f_n = fl * prog
            with LAY.role("counter"):
                HO.mono(cv, "DAY", 270, 552, 38, "#9FD8F0", mini_a, track=3)
                HO.mono(cv, "FLOORS", 710, 552, 38, "#9FD8F0", mini_a, track=3)
                cv.text(f"{int(math.floor(d_ + 1e-6))}", 270, 630, 112, YEL, mini_a, maxw=300)
                cv.text(f"{int(math.floor(f_n + 1e-6))}", 710, 630, 112, YEL, mini_a, maxw=300)
        for g in BIG:
            ga = win(t, g["t0"] - 0.1, g["t1"], 0.35, 0.35)
            if ga <= 0.01: continue
            y = g.get("y", 880); cv.rrect(100, y - 190, 780, 380, 40, "#0B1730", 0.97 * ga, stroke=YEL, lw=3, sa=ga)
            st = [s for s in g["st"] if t >= s["t"] - 0.05] or g["st"][:1]; s = st[-1]
            v = WG.roll(t, s["t"], float(s.get("from", s["value"])), float(s["value"]), s.get("roll", 1.0))
            with LAY.role("big number"):
                cv.text(WG.fmtn(v, g.get("dec", 0)), CX, y - 50, 190, YEL, ga, maxw=700)
                cv.text(s.get("sub", ""), CX, y + 110, 54, WHITE, ga, maxw=720)
        draw_screen(cv, cards, t, TY, 72)
        draw_sources(cv, S, T, t, 1290)
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, T.E(0), HY, float(D.get("hook_scale", 0.9)))
        c2 = Canvas(out); draw_subs(c2, CH, t, 1405); return np.clip(c2.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(0.0, "whoosh", -28)]
    ev += [(m["t0"], "whoosh", -24) for m in MO[1:]]
    ev += [(float(rstart[i]) + each * 0.9, "thud", -30) for i in range(n)]
    ev += [(s["t0"], "pop", -24) for s in SP]
    ev += [(g["t0"], "pop", -22) for g in BIG] + [(s["t"], "ding", -28) for g in BIG for s in g["st"][1:]]
    if MI: ev += [(MI["t0"], "whoosh", -26), (MI["b0"], "roll", MI["b1"]), (MI["b1"], "ding", -26)]
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud)
