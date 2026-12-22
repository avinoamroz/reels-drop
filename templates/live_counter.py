"""live_counter: the "running figures" format (17 Dec 2026) on the v2 holo map. One clock drives everything: a big
running year, a running total that ticks with it, live bars whose numbers tick with the year, dots that fill in on the
map as the years pass (1 dot = N units, or 1 dot = one place founded), routes that light up, Israel's land colour that
changes with a series (a dry map turning blue), a skyline that grows, short era captions. Brand strip, one title line,
source label, subtitles, fact chips, DEBUNK / IDEA and follow end cards, and a loop back to the hook (circular ending).

Screen (safe layout, all text inside x 60 to 920, y 250 to 1500):
  brand strip y 276 | title y 350 | caption chip y 440 | map + panel 480 to 1262 | source y 1290 | subtitles y 1378
  Default "side" layout: the map's focus on the left (Israel is tall and narrow), a glass panel on the right
  (x 500 to 920): YEAR + the year, the running total, live bars. Every position can be set in the spec.

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"; most items take "year" instead of
"at": the moment the clock shows that year):
  brand     {topic: "HOMES", year: 2026}
  title     {text, at, until}   titles [{at, until, text}]   (*word* sky)
  cam0      [lon, lat, width_deg, sy, sx]     map view at frame 0 (sx: screen x of lon/lat, default 540)
  cams      [{at | year, view: [lon, lat, wd, sy, sx], dur}]
  clock     {steps: [{at, year}], x, y, size, label}   the year, linear between steps
  series    {name: [[year, value], ...]}      linear between points (0 before the first point unless "hold0")
  total     {series, label, x, y, size, lsize, fmt: "int" | "k" | "M" | "M1", prefix, suffix, at, until}
  totals    [total, ...]  one total per beat, each in its own at/until window (22 Dec 2026), extra keys: col (number colour),
            maxw, delta: true (green "+445%" / red "-63%" with a triangle under the number, change since the series' first
            point or since delta_from: year), delta_dec, delta_size. compare rows also take color (bar), tcol (value
            colour); bars are clamped at vmax; compare val_w
  bars      {x0, x1, y0, rowh, at, until, title, vmax, rows: [{label, series | value, color, hl, fmt, at, year, vmax}]}
            value ticks with the clock (series) or counts up at its `at` (value)
  dots      {unit, unit_y, items: [{year | at, lon, lat, n, r, col, label, ldx, ldy, lsize, ls}]}
            n dots sunflower packed (n=1: one glowing dot); label shows for `ls` s (default 2.2)
  rain      {series, per, unit, unit_y, r, col, spread, points: [[lon, lat, weight, spread_deg], ...], seed}
  rains     [rain, ...]   several rain layers (e.g. one per region, each its own series and colour); legend from the first
            floor(series(year) / per) dots, scattered around the weighted points (deterministic)
  routes    {from: [lon, lat], col, inbound (draw from each origin into `from`), teaser: [a, b] (all flash in under the hook), items: [{year | at, to: [lon, lat], bend, label, ls}]}   arcs that draw on, then glow
  land      {series, from: "#8C6B3E", to: "#2E86C1"}   whole land of Israel colour from `from` (0) to `to` (1)
  skyline   {x0, x1, base, at, until, items: [{year, h, w}]}   towers rise as their year passes
  captions  [{at | year, until, text}]        tracked mono chip at y 440 (one at a time)
  facts     [{at, until, src, text, y}]       fact chip (mono source line + one line, *x* yellow)
  compare   [{at, until, title, box: [x0, y0, x1, y1], rows: [{label, flag, value, txt, hl}], vmax}]   static bar card
  panel     [x0, y0, x1, y1] glass panel (default 500, 480, 920, 1262); panel_hide [[at, until], ...]
  photos    [{at | year, until, src, credit, box: [x0, y0, x1, y1]}]   real photo card (repo path, credited, slow zoom);
            credit line inside the card bottom (36 px). Default box: the map area left of the panel
  cards     [{at, until, kind: "debunk" | "share" | "ask" (+q, core/end_cta.py) | "idea" | "follow"}]
  loop_at   anchor: the data fades, the clock resets, the hook comes back (circular ending)
  hook_y    hook card centre (default 760)
Map style: holo (always). Map rules: whole land of Israel, Judea and Samaria (West Bank) and Gaza a slightly different
shade, Green Line green, labels >= 40 px. Never "Palestine" as a country.
"""
import os, sys, math, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import common as CM
import holo as HO
import end_cta as EC
import map_tear as mt

GOLD = "#FFC94D"; GLASS = "#071430"; EDGE = "#9FD8F0"


def _hex(h): h = h.lstrip("#"); return np.array([int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)], np.float32)


def _rich(cv, txt, cx, cy, sz, a, hl=SKY, maxw=860):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:;").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    cv.rich(parts, cx, cy, sz, a, maxw)


def _place(cv, txt, x, y, sz, a, col=WHITE):
    """map place name: white, dark outline"""
    if a <= 0.01: return
    c = cv.c; cv.face(True); c.set_font_size(sz); e = c.text_extents(txt)
    x0 = x - e.x_advance / 2; y0 = y + sz * 0.35
    c.new_path(); c.move_to(x0, y0); c.text_path(txt); cv.col("#020814", 0.85 * a); c.set_line_width(7); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
    cv.text(txt, x, y, sz, col, a, shadow=False, maxw=2000, minsz=40)


def fmtv(v, fmt="int", prefix="", suffix="", dec=None):
    if fmt == "auto": fmt = "M" if v >= 1e6 else "k"
    if fmt == "M": s = f"{v / 1e6:.2f}M"
    elif fmt == "M1": s = f"{v / 1e6:.1f}M"
    elif fmt == "k": s = f"{v / 1e3:,.0f}K"
    elif fmt == "dec": s = f"{v:,.{dec if dec is not None else 1}f}"
    elif fmt == "pct": s = f"{v:.0f}%"
    else: s = f"{v:,.0f}"
    return f"{prefix}{s}{suffix}"


def run(S):
    import cairo as _c; globals()["cairo"] = _c
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at
    R = HO.Holo(); END = T.END
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None

    # ---------------------------------------------------------------- clock (time <-> year)
    CLK = D["clock"]; CST = [(A(s_["at"]), float(s_["year"])) for s_ in CLK["steps"]]
    Y0 = CST[0][1]

    def CY(t):
        if LOOP is not None and t >= LOOP: return Y0
        yr = CST[0][1]
        for k_ in range(len(CST)):
            if t >= CST[k_][0]:
                yr = CST[k_][1] if k_ + 1 >= len(CST) else CST[k_][1] + (CST[k_ + 1][1] - CST[k_][1]) * min(1.0, (t - CST[k_][0]) / max(1e-3, CST[k_ + 1][0] - CST[k_][0]))
        return yr

    def TY(y):
        if y <= CST[0][1]: return CST[0][0]
        for k_ in range(len(CST) - 1):
            (a0, y0), (a1, y1) = CST[k_], CST[k_ + 1]
            if y0 <= y <= y1 and y1 > y0: return a0 + (a1 - a0) * (y - y0) / (y1 - y0)
        return CST[-1][0]

    def AT(it, key="at", default=0.0):
        if it.get("year") is not None and key == "at": return TY(float(it["year"]))
        return A(it.get(key), default)

    SER = {k: sorted([(float(p[0]), float(p[1])) for p in v]) for k, v in D.get("series", {}).items()}

    def sv(name, yr):
        pts = SER[name]
        if yr <= pts[0][0]: return pts[0][1] if D.get("hold0") else (pts[0][1] if yr >= pts[0][0] else 0.0)
        for (x0, v0), (x1, v1) in zip(pts, pts[1:]):
            if x0 <= yr <= x1: return v0 + (v1 - v0) * (yr - x0) / max(1e-9, x1 - x0)
        return pts[-1][1]

    # ---------------------------------------------------------------- camera
    def camv(lon, lat, wd, sy=760.0, sx=540.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return np.array([lon, lat, math.log(W / (wd * cosf)), cosf, sy, sx], float)
    K0 = camv(*D["cam0"]); K0b = K0.copy(); K0b[2] += 0.10
    keys = [(0.0, 1.5, K0b)]
    for c_ in D.get("cams", []): keys.append((AT(c_), float(c_.get("dur", 1.2)), camv(*c_["view"])))
    if LOOP is not None: keys.append((LOOP - 0.3, 0.9, K0))
    keys.sort(key=lambda x: x[0])

    def cam_at(t):
        cur = keys[0][2]
        for i, (t0, d, k) in enumerate(keys):
            if t < t0: break
            prev = keys[i - 1][2] if i else K0; u = ease((t - t0) / d); cur = prev + (k - prev) * u
            if u < 1: return cur
        return cur

    def view(c): return mt.View((c[0], c[1]), (c[5], c[4]), math.exp(c[2]), 0.0, c[3])

    # ---------------------------------------------------------------- items
    PX = D.get("panel", [500, 480, 920, 1262]); PX0, PY0, PX1, PY1 = PX
    PCX = (PX0 + PX1) / 2; PW = PX1 - PX0
    HIDE = [(A(a), A(b)) for a, b in D.get("panel_hide", [])]
    DOTS = D.get("dots") or {}
    DIT = [dict(d, t0=AT(d)) for d in DOTS.get("items", [])]
    def _rain_pts(RN):
        rng = random.Random(RN.get("seed", 7)); pts = RN["points"]; wsum = sum(p[2] for p in pts)
        nmax = int(max(v for _, v in SER[RN["series"]]) / RN["per"]) + 2; out = []
        for k in range(nmax):
            u = rng.random() * wsum; acc = 0
            for p in pts:
                acc += p[2]
                if u <= acc: break
            sp = p[3] if len(p) > 3 else RN.get("spread", 0.08)
            ang = rng.random() * 2 * math.pi; rr = sp * math.sqrt(rng.random())
            out.append((p[0] + rr * math.cos(ang) / max(0.6, math.cos(math.radians(p[1]))), p[1] + rr * math.sin(ang)))
        return out
    RAINS = ([D["rain"]] if D.get("rain") else []) + list(D.get("rains", []))   # rains: several dot series (one per region)
    RAIN = RAINS[0] if RAINS else None
    for RN in RAINS: RN["_pts"] = _rain_pts(RN)
    ROUT = D.get("routes") or {}
    RIT = [dict(r, t0=AT(r)) for r in ROUT.get("items", [])]
    LAND = D.get("land")
    SKY_ = D.get("skyline")
    CAPS = []
    for k, c_ in enumerate(D.get("captions", [])):
        CAPS.append(dict(c_, t0=AT(c_)))
    for k, c_ in enumerate(CAPS):
        c_["t1"] = A(c_["until"]) if c_.get("until") is not None else (CAPS[k + 1]["t0"] - 0.05 if k + 1 < len(CAPS) else (LOOP or END) - 0.3)
    FACTS = [dict(f, t0=A(f["at"]), t1=A(f.get("until"), END - 0.6)) for f in D.get("facts", [])]
    CMP = [dict(c_, t0=A(c_["at"]), t1=A(c_.get("until"), END - 0.6)) for c_ in D.get("compare", [])]
    for c_ in CMP:
        for k, r in enumerate(c_["rows"]): r["_at"] = A(r["at"]) if r.get("at") is not None else c_["t0"] + 0.3 + 0.15 * k
    CARDS = [dict(c, t0=A(c["at"]), t1=A(c.get("until"), END - 0.6)) for c in D.get("cards", [])]
    PHOTOS = []
    for ph in D.get("photos", []):
        ph = dict(ph, t0=AT(ph)); ph["t1"] = A(ph.get("until"), END - 0.6)
        pth = os.path.join(REPO, ph["src"])
        if not os.path.exists(pth):
            import subprocess as _sp; _sp.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + ph["src"]], check=False, capture_output=True)
        im = cv2.imread(pth, cv2.IMREAD_COLOR)
        if im is None: raise SystemExit(f"live_counter: cannot read {ph['src']}")
        bx0, by0, bx1, by1 = ph.get("box", [60, 560, 480, 1120]); bw_, bh_ = int(bx1 - bx0), int(by1 - by0)
        fx_, fy_ = ph.get("focus", [0.5, 0.5]); h_, w_ = im.shape[:2]; ar = bw_ / bh_
        if w_ / h_ > ar: cw = int(h_ * ar); x_ = int(min(max(0, fx_ * w_ - cw / 2), w_ - cw)); im = im[:, x_:x_ + cw]
        else: ch_ = int(w_ / ar); y_ = int(min(max(0, fy_ * h_ - ch_ / 2), h_ - ch_)); im = im[y_:y_ + ch_]
        im = cv2.resize(im, (int(bw_ * 1.12), int(bh_ * 1.12)), interpolation=cv2.INTER_AREA)
        ph["_im"] = im; ph["_box"] = (bx0, by0, bx1, by1); PHOTOS.append(ph)
    TI = D.get("title") or {}; TT0 = A(TI.get("at"), T.E(0) + 0.2); TT1 = A(TI.get("until"), LOOP if LOOP else END)
    TITLES = [dict(x, t0=A(x["at"]), t1=A(x.get("until"), LOOP if LOOP else END)) for x in D.get("titles", [])]
    BRAND = "ISRAEL FACTS · NOAM ROZ · {} {}".format(D.get("brand", {}).get("topic", "FACTS").upper(), D.get("brand", {}).get("year", 2026))
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    hook_img = hook_make(S, size=D.get("hook_size", 116)); HY = D.get("hook_y", 760)
    CH = sub_chunks(T, S.get("subs_replace"))
    T_IN = T.E(0) + 0.25
    TOT = D.get("total"); BARS = D.get("bars")
    if TOT: TOT = dict(TOT, t0=A(TOT.get("at"), T_IN), t1=A(TOT.get("until"), END))
    TOTL = ([TOT] if TOT else []) + [dict(x, t0=A(x.get("at"), T_IN), t1=A(x.get("until"), END)) for x in D.get("totals", [])]
    if BARS:
        BARS = dict(BARS, t0=A(BARS.get("at"), T_IN), t1=A(BARS.get("until"), END))
        for r in BARS["rows"]: r["_at"] = AT(r, "at", BARS["t0"]) if (r.get("at") is not None or r.get("year") is not None) else BARS["t0"]
    T_IN = T.E(0) + 0.25                    # panel content comes in after the hook line (no text under the hook card)
    CLA = dict(t0=A(CLK.get("at"), T_IN), t1=A(CLK.get("until"), END))

    # glass mask
    gw, gh = int(PX1 - PX0), int(PY1 - PY0); rr = 30
    GM = np.ones((gh, gw), np.float32); yy, xx = np.mgrid[0:gh, 0:gw]
    for cx_, cy_ in ((rr, rr), (gw - rr - 1, rr), (rr, gh - rr - 1), (gw - rr - 1, gh - rr - 1)):
        q = ((np.abs(xx - cx_) <= rr) & (np.abs(yy - cy_) <= rr) & ((xx < rr) | (xx >= gw - rr)) & ((yy < rr) | (yy >= gh - rr)))
        GM[q] = np.clip(rr + 0.5 - np.hypot(xx - cx_, yy - cy_), 0, 1)[q]
    yv = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - yv / 520, 0, 1) ** 1.6 * 0.5, np.clip((yv - 1270) / 650, 0, 1) ** 1.2 * 0.6))[..., None]
    ISR0, TER0 = HO.ISR_FILL.copy(), HO.TERR_FILL.copy()

    def loopf(t):
        """1 normally; 0 around the loop (the data layers fade before the hook comes back)"""
        if LOOP is None: return 1.0
        return 1.0 - seg(t, LOOP - 0.45, LOOP - 0.05)

    def frame(t):
        lf = loopf(t); yr = CY(t)
        # ------------------------------------------------ land colour
        if LAND:
            u = max(0.0, min(1.0, sv(LAND["series"], yr))) * lf
            c0, c1 = _hex(LAND.get("from", "#8C6B3E")), _hex(LAND.get("to", "#2E86C1"))
            HO.ISR_FILL = c0 * (1 - u) + c1 * u; HO.TERR_FILL = HO.ISR_FILL * 0.72
        cm_ = cam_at(t)
        img, M = R.render(view(cm_), H, t)
        HO.ISR_FILL, HO.TERR_FILL = ISR0, TER0
        base = img.astype(np.float32) * VIG * 0.95
        hide = max([win(t, a, b, 0.35, 0.35) for a, b in HIDE] or [0.0]); pa = 1.0 - hide
        cmp_a = max([win(t, c_["t0"] - 0.1, c_["t1"], 0.35, 0.35) for c_ in CMP] or [0.0])
        card_a = max([win(t, c_["t0"] - 0.1, c_["t1"], 0.3, 0.3) for c_ in CARDS] or [0.0])
        mapdim = max(cmp_a, card_a)
        if mapdim > 0: base *= (1 - 0.7 * mapdim)
        if pa > 0.01:
            reg = base[PY0:PY1, PX0:PX1]; bl = cv2.GaussianBlur(reg, (0, 0), 14) * 0.5
            m = GM[..., None] * pa; base[PY0:PY1, PX0:PX1] = reg * (1 - m) + bl * m
        cv = Canvas(base); geo = lambda lon, lat: geo2px(M, lon, lat)
        la = lf * (1 - mapdim)             # map layers
        # ------------------------------------------------ skyline
        if SKY_ and la > 0.01:
            sa = win(t, A(SKY_.get("at"), 0.0), A(SKY_.get("until"), END), 0.4, 0.4) * la
            if sa > 0.01:
                items = SKY_["items"]; x0, x1, base_y = SKY_["x0"], SKY_["x1"], SKY_["base"]; n = len(items)
                cv.line([(x0, base_y), (x1, base_y)], HO.CYAN_HEX, 2, 0.6 * sa)
                for k, b in enumerate(items):
                    t0 = TY(float(b["year"])); u = eout((t - t0) / 1.2) if t >= t0 else 0.0
                    if u <= 0.001: continue
                    bw = b.get("w", 34); bx = x0 + (x1 - x0) * (k + 0.5) / n - bw / 2; bh = b["h"] * u
                    cv.rrect(bx, base_y - bh, bw, bh, 3, "#0E2A52", 0.92 * sa, stroke=HO.CYAN_HEX, lw=1.5, sa=0.8 * sa)
                    for wy in range(int(base_y - bh + 10), int(base_y - 6), 14):
                        for wx in (bx + bw * 0.3, bx + bw * 0.7):
                            cv.c.rectangle(wx - 2.5, wy, 5, 6)
                    cv.col(YEL, 0.55 * sa); cv.c.fill()
        # ------------------------------------------------ routes
        if RIT and la > 0.01:
            fx0, fy0 = geo(*ROUT["from"]); col = ROUT.get("col", HO.CYAN_HEX)
            TZ = ROUT.get("teaser")         # [a, b]: every route flashes in fast under the hook, then fades (replayed in order later)
            tz_a = win(t, A(TZ[0]), A(TZ[1]), 0.05, 0.45) if TZ else 0.0
            for k_r, r in enumerate(RIT):
                if tz_a > 0.01 and t < r["t0"]:
                    a0_ = A(TZ[0]) + 0.08 * k_r; u = eout((t - a0_) / 0.5) if t >= a0_ else 0.0
                    if u <= 0.001: continue
                    tx, ty = geo(*r["to"])
                    fx, fy, tx, ty = (tx, ty, fx0, fy0) if ROUT.get("inbound") else (fx0, fy0, tx, ty)
                    mx, my = (fx + tx) / 2, (fy + ty) / 2; dx, dy = tx - fx, ty - fy; L = math.hypot(dx, dy) or 1; bend = r.get("bend", 0.25)
                    cx_, cy_ = mx - dy / L * L * bend * (1 if dx >= 0 else -1), my + dx / L * L * bend * (-1 if dx >= 0 else 1)
                    cy_ = min(cy_, my - L * bend * 0.6)
                    pts = [((1 - q) ** 2 * fx + 2 * (1 - q) * q * cx_ + q ** 2 * tx, (1 - q) ** 2 * fy + 2 * (1 - q) * q * cy_ + q ** 2 * ty) for q in (j / 40 * u for j in range(41))]
                    cv.line(pts, col, 7, 0.3 * tz_a * la); cv.line(pts, col, 2.5, 0.95 * tz_a * la)
                    continue
                if t < r["t0"]: continue
                u = eout((t - r["t0"]) / float(r.get("draw", 0.7)))
                tx, ty = geo(*r["to"]); bend = r.get("bend", 0.25)
                if ROUT.get("inbound"): fx, fy, tx, ty = tx, ty, fx0, fy0     # drawn from the origin into Israel
                else: fx, fy = fx0, fy0
                mx, my = (fx + tx) / 2, (fy + ty) / 2; dx, dy = tx - fx, ty - fy; L = math.hypot(dx, dy) or 1
                cx_, cy_ = mx - dy / L * L * bend * (1 if dx >= 0 else -1), my + dx / L * L * bend * (-1 if dx >= 0 else 1)
                cy_ = min(cy_, my - L * bend * 0.6)
                pts = []
                for k in range(41):
                    s_ = k / 40 * u; pts.append(((1 - s_) ** 2 * fx + 2 * (1 - s_) * s_ * cx_ + s_ ** 2 * tx, (1 - s_) ** 2 * fy + 2 * (1 - s_) * s_ * cy_ + s_ ** 2 * ty))
                fresh = 1 - seg(t, r["t0"] + 1.2, r["t0"] + 2.4)
                cv.line(pts, col, 7, (0.18 + 0.2 * fresh) * la); cv.line(pts, col, 2.5, (0.55 + 0.45 * fresh) * la)
                if u > 0.98: cv.circ(tx, ty, 6 + 4 * fresh, YEL if fresh > 0.2 else col, la)
                if r.get("label"):
                    lab_a = la * win(t, r["t0"] + 0.4, r["t0"] + float(r.get("ls", 2.0)), 0.25, 0.35)
                    ox_, oy_ = (fx, fy) if ROUT.get("inbound") else (tx, ty)
                    lx, ly = ox_ + r.get("ldx", 0), oy_ + r.get("ldy", -48)
                    if 540 + 30 <= ly <= 1260 - 30:
                        hw = cv.tw(r["label"], 40) / 2 + 8; lx = min(max(lx, SAFE["x0"] + hw), D.get("label_x1", SAFE["x1"]) - hw)
                        with LAY.role("map label"): _place(cv, r["label"], lx, ly, 40, lab_a)
            cv.circ(fx0, fy0, 9, GOLD, la); cv.circ(fx0, fy0, 16, None, 0, stroke=GOLD, lw=2.5)
        # ------------------------------------------------ rain dots
        for RN in (RAINS if la > 0.01 else []):
            n = int(sv(RN["series"], yr) / RN["per"]); r_ = RN.get("r", 3.2); RP_ = RN["_pts"]
            if RN.get("teaser"):            # [a, b]: the map fills to the final count under the hook, then drops back
                ra_, rb_ = A(RN["teaser"][0]), A(RN["teaser"][1])
                if ra_ <= t < rb_ + 0.4:
                    nmx = int(max(v for _, v in SER[RN["series"]]) / RN["per"])
                    u_ = eout(min(1.0, (t - ra_) / max(0.3, (rb_ - ra_) * 0.7))) * (1 - seg(t, rb_ - 0.1, rb_ + 0.4))
                    n = max(n, int(nmx * u_))
            c = cv.c; c.new_path()
            for k in range(min(n, len(RP_))):
                x, y = geo(*RP_[k]); c.new_sub_path(); c.arc(x, y, r_, 0, 2 * math.pi)
            cv.col(RN.get("col", YEL), 0.9 * la); c.fill()
        # ------------------------------------------------ dot items
        for d in DIT:
            if t < d["t0"] or la <= 0.01: continue
            x, y = geo(d["lon"], d["lat"]); n = int(d.get("n", 1)); col = d.get("col", YEL)
            u = min(1.0, (t - d["t0"]) / float(DOTS.get("fill", 0.6)))
            if n <= 1:
                fresh = 1 - seg(t, d["t0"] + 0.6, d["t0"] + 1.6); r0 = d.get("r", 8)
                if fresh > 0.01: cv.circ(x, y, r0 + 18 * (1 - fresh) + 4, None, 0, stroke=col, lw=2.5); cv.c.new_path()
                cv.circ(x, y, r0 * (0.4 + 0.6 * back(u)), col, la, stroke="#FFFFFF", lw=1.5)
            else:
                k_n = int(round(n * u)); r0, st = float(d.get("r", 3.0)), float(d.get("step", 5.0)); c = cv.c; c.new_path()
                for k in range(k_n):
                    rr_ = st * math.sqrt(k + 0.5); th = k * 2.39996323
                    c.new_sub_path(); c.arc(x + rr_ * math.cos(th), y + rr_ * math.sin(th), r0, 0, 2 * math.pi)
                cv.col(col, 0.95 * la); c.fill()
            if d.get("label"):
                lab_a = la * win(t, d["t0"] + 0.15, d["t0"] + float(d.get("ls", 2.2)), 0.2, 0.35)
                if lab_a > 0.01:
                    lx, ly = x + d.get("ldx", 0), y + d.get("ldy", -46); sz = d.get("lsize", 40)
                    hw = cv.tw(d["label"], sz) / 2 + 8; xmax = D.get("label_x1", SAFE["x1"])
                    lx = min(max(lx, SAFE["x0"] + hw), xmax - hw)
                    if 540 + sz * 0.8 <= ly <= 1260 - sz * 0.8:
                        with LAY.role("map label"): _place(cv, d["label"], lx, ly, sz, lab_a, col=d.get("lcol", WHITE))
        # ------------------------------------------------ static map labels
        for l in D.get("labels", []):
            l0, l1 = A(l.get("at"), 0.0), A(l.get("until"), END)
            lab_a = la * win(t, l0, l1, 0.35, 0.3)
            if lab_a > 0.01:
                x, y = geo(l["lon"], l["lat"]); sz = l.get("size", 40)
                with LAY.role("map label"): _place(cv, l["text"], x + l.get("dx", 0), y + l.get("dy", 0), sz, lab_a, col=l.get("col", "#C9D6EA"))
        # ------------------------------------------------ real photos
        for ph in PHOTOS:
            pa_ = win(t, ph["t0"] - 0.1, ph["t1"], 0.35, 0.35) * lf
            if pa_ <= 0.01: continue
            bx0, by0, bx1, by1 = ph["_box"]; bw_, bh_ = bx1 - bx0, by1 - by0; im = ph["_im"]
            z = 1.0 + 0.10 * min(1.0, max(0.0, (t - ph["t0"]) / max(0.5, ph["t1"] - ph["t0"])))
            zi = cv2.resize(im, None, fx=z / 1.12, fy=z / 1.12, interpolation=cv2.INTER_LINEAR)
            oy, ox = (zi.shape[0] - int(bh_)) // 2, (zi.shape[1] - int(bw_)) // 2; crop = zi[oy:oy + int(bh_), ox:ox + int(bw_)]
            rgba = np.dstack([crop[..., ::-1], np.full(crop.shape[:2], 255, np.uint8)])
            c = cv.c; c.save(); cv.rrect(bx0, by0, bw_, bh_, 26, None, 0); c.new_sub_path()
            r_ = 26; c.arc(bx1 - r_, by0 + r_, r_, -math.pi / 2, 0); c.arc(bx1 - r_, by1 - r_, r_, 0, math.pi / 2)
            c.arc(bx0 + r_, by1 - r_, r_, math.pi / 2, math.pi); c.arc(bx0 + r_, by0 + r_, r_, math.pi, 1.5 * math.pi); c.close_path(); c.clip()
            cv.image(rgba, bx0 + bw_ / 2, by0 + bh_ / 2, 1.0, pa_)
            c.rectangle(bx0, by1 - 70, bw_, 70); cv.col("#020814", 0.72 * pa_); c.fill()
            c.restore()
            cv.rrect(bx0, by0, bw_, bh_, 26, None, 0, stroke=EDGE, lw=2, sa=0.6 * pa_)
            if ph.get("credit"):
                with LAY.role("photo credit"): cv.text("Photo: " + ph["credit"], bx0 + 22, by1 - 35, 36, "#C9D6EA", pa_, bold=False, align="l", shadow=False, maxw=bw_ - 44, minsz=36)
        # ------------------------------------------------ the panel
        pv = pa * (1 - cmp_a) * (1 - card_a)
        pc = pv * lf                        # panel content (the glass stays, its numbers fade before the loop)
        if pv > 0.01:
            cv.rrect(PX0, PY0, PW, PY1 - PY0, 30, GLASS, 0.62 * pv, stroke=EDGE, lw=2, sa=0.38 * pv)
            # year clock
            ka = pc * win(t, CLA["t0"] - 0.1, CLA["t1"], 0.3, 0.3)
            if ka > 0.01:
                yi = int(math.floor(yr + 1e-6)); ky = CLK.get("y", PY0 + 120); kx = CLK.get("x", PCX)
                with LAY.role("clock"):
                    if CLK.get("label", "YEAR"): HO.mono(cv, CLK.get("label", "YEAR"), kx, ky - CLK.get("size", 120) * 0.62 - 8, 36, "#9FD8F0", ka, 3, maxw=PW - 40)
                    cv.text(str(yi), kx, ky, CLK.get("size", 120), YEL, ka, maxw=PW - 40)
            # running total (+ optional "totals": one per beat, each in its own at/until window)
            for TT in TOTL:
                ta = pc * win(t, TT["t0"] - 0.1, TT["t1"], 0.3, 0.3)
                if ta > 0.01:
                    v = sv(TT["series"], yr); ty = TT.get("y", PY0 + 330); tx = TT.get("x", PCX); tmw = TT.get("maxw", PW - 40)
                    with LAY.role("total"):
                        with LAY.group():
                            for k, ln in enumerate(TT.get("label", "").split("|")):
                                HO.mono(cv, ln, tx, ty - TT.get("size", 96) * 0.62 - 12 - (len(TT.get("label", "").split("|")) - 1 - k) * 42, 36, "#9FD8F0", ta, 2, maxw=tmw)
                        cv.text(fmtv(v, TT.get("fmt", "int"), TT.get("prefix", ""), TT.get("suffix", ""), TT.get("dec")), tx, ty, TT.get("size", 96), TT.get("col", WHITE), ta, maxw=tmw, minsz=48)
                    if TT.get("delta"):         # change since the series' first point (or since delta_from): green up, red down
                        b_ = sv(TT["series"], float(TT["delta_from"])) if TT.get("delta_from") is not None else SER[TT["series"]][0][1]
                        d_ = (v / b_ - 1) * 100 if b_ else 0.0; dd = TT.get("delta_dec", 0)
                        if abs(d_) >= 0.5 * 10 ** -dd:
                            up_ = d_ >= 0; dc = "#22C55E" if up_ else "#EF4444"; dsz = TT.get("delta_size", 56)
                            dtx = ("+" if up_ else "-") + f"{abs(d_):,.{dd}f}%"; dy_ = ty + TT.get("size", 96) * 0.5 + dsz * 0.75
                            s_ = dsz * 0.3; wtx = cv.tw(dtx, dsz); x_ = tx - (wtx + s_ * 3) / 2
                            c = cv.c; c.new_path()
                            if up_: c.move_to(x_, dy_ + s_ * 0.8); c.line_to(x_ + 2 * s_, dy_ + s_ * 0.8); c.line_to(x_ + s_, dy_ - s_ * 0.9)
                            else: c.move_to(x_, dy_ - s_ * 0.8); c.line_to(x_ + 2 * s_, dy_ - s_ * 0.8); c.line_to(x_ + s_, dy_ + s_ * 0.9)
                            c.close_path(); cv.col(dc, ta); c.fill()
                            with LAY.role("total delta"): cv.text(dtx, x_ + s_ * 3, dy_, dsz, dc, ta, align="l", maxw=tmw, minsz=40)
            # live bars
            if BARS:
                ba = pc * win(t, BARS["t0"] - 0.1, BARS["t1"], 0.35, 0.3)
                if ba > 0.01:
                    x0, x1 = BARS.get("x0", PX0 + 30), BARS.get("x1", PX1 - 30); y0 = BARS.get("y0", PY0 + 480); rh = BARS.get("rowh", 92)
                    if BARS.get("title"):
                        with LAY.role("bars title"): HO.mono(cv, BARS["title"], (x0 + x1) / 2, y0 - 62, 36, "#9FD8F0", ba, 2, maxw=x1 - x0)
                    vals = []
                    for r in BARS["rows"]:
                        if r.get("series"): vals.append(sv(r["series"], yr) if t >= r["_at"] else 0.0)
                        else: vals.append(float(r["value"]) * eout((t - r["_at"]) / 0.9) if t >= r["_at"] else 0.0)
                    vmax = BARS.get("vmax") or max([max((sv(r["series"], y_) for y_ in np.linspace(Y0, CST[-1][1], 60)), default=1) if r.get("series") else float(r["value"]) for r in BARS["rows"]] + [1e-9])
                    for k, (r, v) in enumerate(zip(BARS["rows"], vals)):
                        y = y0 + k * rh; ra = ba * seg(t, r["_at"] - 0.15, r["_at"] + 0.2)
                        if ra <= 0.01: continue
                        colr = GOLD if r.get("hl") else r.get("color", SKY)
                        if BARS.get("style") == "inline":       # one line per row: label | bar | value
                            lw_ = BARS.get("lab_w", 110); vw_ = BARS.get("val_w", 120); fs = BARS.get("fs", 38)
                            act = r.get("series") and v > 0 and v < sv(r["series"], 1e9) - 1e-6
                            with LAY.role("bar label"): cv.text(r["label"], x0, y, fs, GOLD if (r.get("hl") or act) else WHITE, ra, align="l", maxw=lw_, minsz=36)
                            gx0, gx1 = x0 + lw_ + 10, x1 - vw_ - 10
                            cv.rrect(gx0, y - 11, gx1 - gx0, 22, 11, "#FFFFFF", 0.06 * ra)
                            bw = (gx1 - gx0) * max(0.0, min(1.0, v / float(r.get("vmax") or vmax)))
                            if bw > 1: cv.rrect(gx0, y - 11, max(22, bw), 22, 11, GOLD if act else colr, 0.95 * ra)
                            if v > 0:
                                with LAY.role("bar value"):
                                    cv.text(fmtv(v, r.get("fmt", BARS.get("fmt", "int")), r.get("prefix", ""), r.get("suffix", ""), r.get("dec")), x1, y, fs, YEL, ra, align="r", maxw=vw_, minsz=36)
                            continue
                        with LAY.role("bar label"):
                            with LAY.group():
                                if r.get("flag"): WG.flag(cv, r["flag"], x0 + 22, y - 20, 40, ra)
                                cv.text(r["label"], x0 + (52 if r.get("flag") else 0), y - 20, 40, GOLD if r.get("hl") else WHITE, ra, align="l", maxw=(x1 - x0) * 0.62, minsz=36)
                        bw = (x1 - x0 - 10) * max(0.0, min(1.0, v / vmax))
                        cv.rrect(x0, y + 12, x1 - x0, 26, 13, "#FFFFFF", 0.06 * ra)
                        if bw > 1: cv.rrect(x0, y + 12, max(26, bw), 26, 13, colr, 0.95 * ra)
                        with LAY.role("bar value"):
                            cv.text(fmtv(v, r.get("fmt", BARS.get("fmt", "int")), r.get("prefix", ""), r.get("suffix", ""), r.get("dec")), x1, y - 20, 40, YEL, ra, align="r", maxw=(x1 - x0) * 0.36, minsz=36)
            # legend (1 dot = ...)
            unit = (DOTS.get("unit") if DIT else None) or (RAIN.get("unit") if RAIN else None)
            if unit:
                uy = (DOTS.get("unit_y") if DIT else None) or (RAIN.get("unit_y") if RAIN else None) or PY1 - 40
                ua = pc * seg(t, T_IN - 0.1, T_IN + 0.3)
                with LAY.role("legend"):
                    cv.circ(PX0 + 32, uy, 9, (RAIN or {}).get("col", YEL) if RAIN else DOTS.get("col", YEL), ua)
                    cv.text(unit, PX0 + 50, uy, 36, "#C9D6EA", ua, bold=False, align="l", shadow=False, maxw=PW - 66, minsz=36)
        # ------------------------------------------------ compare cards
        for c_ in CMP:
            ca = win(t, c_["t0"] - 0.1, c_["t1"], 0.35, 0.35)
            if ca <= 0.01: continue
            bx0, by0, bx1, by1 = c_.get("box", [60, 560, 920, 1250])
            cv.rrect(bx0, by0, bx1 - bx0, by1 - by0, 30, "#06122B", 0.95 * ca, stroke=EDGE, lw=2, sa=0.5 * ca)
            if c_.get("title"):
                with LAY.role("chart title"): _rich(cv, c_["title"], (bx0 + bx1) / 2, by0 + 60, 48, ca, hl=YEL, maxw=bx1 - bx0 - 50)
            rows = c_["rows"]; n = len(rows); top = by0 + (130 if c_.get("title") else 60); rh = min(110, (by1 - 40 - top) / max(1, n))
            vmax = c_.get("vmax") or max(float(r["value"]) for r in rows)
            for k, r in enumerate(rows):
                y = top + rh * (k + 0.5); ra = ca * seg(t, r["_at"] - 0.1, r["_at"] + 0.2)
                if ra <= 0.01: continue
                hl = r.get("hl")
                if hl: cv.rrect(bx0 + 14, y - rh / 2 + 6, bx1 - bx0 - 28, rh - 12, 16, GOLD, 0.12 * ra, stroke=GOLD, lw=2, sa=0.8 * ra)
                lx = bx0 + 34
                if r.get("flag"): WG.flag(cv, r["flag"], lx + 26, y, 52, ra); lx += 66
                with LAY.role("compare label"): cv.text(r["label"], lx, y, 44, GOLD if hl else WHITE, ra, align="l", maxw=c_.get("lab_w", 300) - (66 if r.get("flag") else 0), minsz=36)
                gx0 = bx0 + c_.get("lab_w", 300) + 60; gx1 = bx1 - (c_["val_w"] + 50 if c_.get("val_w") else 150); v = float(r["value"]) * eout((t - r["_at"]) / 0.9)
                if r.get("nodata"):
                    with LAY.role("compare value"):
                        cv.rrect(gx0, y - 22, 160, 44, 10, "#3A4A66", ra); cv.text("NO DATA", gx0 + 80, y, 36, "#D5DEEC", ra, bold=False, shadow=False, maxw=150, minsz=36)
                    continue
                cv.rrect(gx0, y - 16, max(16, (gx1 - gx0) * min(1.0, v / vmax)), 32, 16, r.get("color") or (GOLD if hl else SKY), 0.95 * ra)
                with LAY.role("compare value"):
                    cv.text(r.get("txt") or fmtv(v, r.get("fmt", "int")), bx1 - 30, y, 44, r.get("tcol", YEL), ra, align="r", maxw=c_.get("val_w", 140), minsz=36)
        # ------------------------------------------------ fact chips
        for f in FACTS:
            fa = win(t, f["t0"] - 0.1, f["t1"], 0.3, 0.3)
            if fa <= 0.01: continue
            y0 = f.get("y", 560); h = 200
            cv.rrect(60, y0, 860, h, 26, "#06122B", 0.94 * fa, stroke=GOLD, lw=2.5, sa=0.9 * fa)
            if f.get("src"):
                with LAY.role("fact source"): HO.mono(cv, f["src"], 92, y0 + 46, 36, HO.CYAN_HEX, fa, 1.5, align="l", maxw=800)
            words = f["text"].split(); lines = [[]]
            for w_ in words:
                if lines[-1] and cv.tw(" ".join(x.replace("*", "") for x in lines[-1] + [w_]), 50) > 790: lines.append([w_])
                else: lines[-1].append(w_)
            with LAY.role("fact"):
                with LAY.group():
                    for k, ln in enumerate(lines[:2]):
                        parts, on_ = [], False
                        for w_ in ln:
                            st_ = w_.startswith("*"); en = w_.rstrip(".,!?:;").endswith("*")
                            parts.append((w_.replace("*", "") + " ", YEL if (st_ or on_) else WHITE)); on_ = (on_ or st_) and not en
                        x = 92
                        for p_, col in parts: cv.text(p_.strip(), x, y0 + 108 + k * 56, 50, col, fa, align="l", maxw=2000); x += cv.tw(p_, 50)
        # ------------------------------------------------ end cards
        for cd in CARDS:
            ca = win(t, cd["t0"] - 0.1, cd["t1"], 0.3, 0.3)
            if ca <= 0.01: continue
            sc = max(0.05, back(seg(t, cd["t0"] - 0.1, cd["t0"] + 0.3, lambda u: u))) if t < cd["t0"] + 0.3 else 1.0
            c = cv.c; y = 930; c.save(); c.translate(CX, y); c.scale(sc, sc); c.translate(-CX, -y)
            with LAY.role("end card"):
                if cd["kind"] in EC.KINDS: EC.draw(cv, cd, ca, 60, 860, CX)
                elif cd["kind"] in ("debunk", "idea"):
                    # ONE keyword only (Noam, 17 Dec 2026: never DEBUNK and IDEA together)
                    q_, kw_ = ("Heard a claim about Israel?", "DEBUNK") if cd["kind"] == "debunk" else ("What should I check next?", "IDEA")
                    cv.rrect(60, 700, 860, 460, 36, "#06122B", 0.94 * ca, stroke=GOLD, lw=3, sa=0.9 * ca)
                    cv.text(cd.get("q", q_), CX, 790, 58, WHITE, ca, maxw=800)
                    cv.text("Comment", CX, 880, 52, "#C9D6EA", ca, bold=False, maxw=800)
                    cv.text(kw_, CX, 1010, 130, YEL, ca, maxw=800)
                else:
                    cv.rrect(100, 780, 780, 300, 36, "#06122B", 0.94 * ca, stroke=SKY, lw=3, sa=0.9 * ca)
                    cv.text("Like Israel facts?", CX, 860, 62, WHITE, ca, maxw=740)
                    _rich(cv, "Follow *@noamroz__*", CX, 960, 66, ca, hl=YEL, maxw=740)
                    cv.circ(CX, 1150, 42, SKY, ca)
                    cv.line([(CX - 18, 1143), (CX, 1161), (CX + 18, 1143)], "#FFFFFF", 8, ca)
            c.restore()
        # ------------------------------------------------ brand, title, caption chip
        with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#9FD8F0", 1.0, 2.0, cols=BRAND_COLS, maxw=SAFE["w"])
        tov = max([win(t, x["t0"], x["t1"], 0.3, 0.3) for x in TITLES] or [0.0])
        ta = win(t, TT0, TT1, 0.35, 0.3) * (1 - tov)
        if ta > 0.01:
            with LAY.role("title"): _rich(cv, TI.get("text", ""), CX, 350, 62, ta)
        for x in TITLES:
            xa = win(t, x["t0"], x["t1"], 0.3, 0.3)
            if xa > 0.01:
                with LAY.role("title"): _rich(cv, x["text"], CX, 350, 62, xa)
        for c_ in CAPS:
            ca = win(t, c_["t0"] - 0.05, c_["t1"], 0.25, 0.25) * (1 - card_a)
            if ca > 0.01:
                with LAY.role("caption"): HO.chip(cv, c_["text"].upper(), CX, 440, 38, ca, col=WHITE, border=GOLD, maxw=800)
        draw_sources(cv, S, T, t)
        out = cv.out().astype(np.float32)
        ha = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        if ha > 0.01:
            pop = 0.94 + 0.06 * eout(t / 0.2) if t < 1 else 1.0
            lay_img(hook_img, CX, HY, pop, ha, "hook", role="hook"); out = HK.paste(out, hook_img, CX, HY, pop, ha)
        cv2_ = Canvas(out)
        _subs(cv2_, t)
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    def _subs(cv, t):
        if t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1): return
        with LAY.role("subtitle"):
            for txt, a, b in CH:
                if a - 0.05 <= t <= b:
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 56
                    ws = txt.split(); lines = [txt]
                    if cv.tw(txt, sz) > 780 and len(ws) > 1:
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = 40 + 64 * len(lines); yc = 1390
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.8 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * 64, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    # ---------------------------------------------------------------- sound
    ev = []
    for k in range(len(CST) - 1):
        (a0, y0), (a1, y1) = CST[k], CST[k + 1]
        if y1 > y0 and a1 > a0:
            n = int((a1 - a0) / 0.16)
            ev += [(a0 + j * 0.16, "tick", -36) for j in range(n)]
    ev += [(d["t0"], "pop", -30) for d in DIT if d.get("label")]
    ev += [(r["t0"], "whoosh", -34) for r in RIT[:12]]
    ev += [(c_["t0"], "pop", -28) for c_ in CAPS] + [(f["t0"], "pop", -26) for f in FACTS] + [(c_["t0"], "whoosh", -30) for c_ in CMP]
    ev += [(c["t0"], "pop", -26) for c in CARDS] + [(p["t0"], "whoosh", -32) for p in PHOTOS]
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
