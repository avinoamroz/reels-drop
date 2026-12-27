"""scorecard_panel: one persistent glass scorecard panel over a holo map (16 Dec 2026, design study of a competitor's
"freedom check" reels: one frame of reference that fills in, a map camera that flies to each country, few text layers).

The viewer never loses orientation: the panel sits in the same place for the whole reel. Rows appear one by one, then the
countries are scored a few columns at a time (each cell pops on its own beat, the score counts up), and the last step
highlights one column in gold among its neighbours. Behind the panel the holo map (core/holo.py) flies to the countries
being scored, lifts them, fills them with their flag and pins a "TURKEY 4/7" chip on them. Fact chips (source + one line,
optional real photo) carry the payoffs. Brand strip "ISRAEL FACTS · NOAM ROZ · <TOPIC> 2026" at the top, one title line,
subtitles in their own band with a small Hebrew line under them.

Screen (safe layout, all text inside x 60 to 920, y 250 to 1500):
  brand strip y 276 | title y 350 | map focus + chips 420 to 680 | panel 690 to 1268 | source y 1290 |
  subtitles 1320 to 1440 | Hebrew line y 1472

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  brand        {topic: "FREEDOM", year: 2026}                 -> "ISRAEL FACTS · NOAM ROZ · FREEDOM 2026"
  title        {text: "Where are Muslims *most free?*", at, until}   *word* in sky
  cam0         [lon, lat, width_deg, screen_y]                 the map at frame 0 (it drifts in by 1.5 s)
  hook_lit     [ISO3 ...]                                      countries that light up one by one under the hook
  rows         [{label, at}]                                   max 8; label max about 18 characters
  countries    {ISO3: {name, flag: "TR", short: "TUR", cells: ["Y" | "N" | "P" | null | {"v": "N", "badge": "DEATH"}]}}
               Y = tick (1 point), N = cross, P = amber partly (no point), null = "NO DATA" pill
  steps        [{at, cols: [ISO3 ...], fill: {ISO3: anchor}, hl: ISO3, mystery: ISO3, cam: [lon, lat, wd, sy],
                 cam_codes: [ISO3 ...], chips: [ISO3 ...], until}]   columns show from `at` to the next step (or until);
               each column fills at its own `fill` anchor (cells pop 0.07 s apart); `hl` = gold column; `mystery` shows
               "?" until it fills; the camera fits `cam_codes` (default: cols) unless `cam` is given
  cams         [{at, view: [lon, lat, wd, sy], dur}]           extra camera moves (close-up, loop back)
  facts        [{at, until, src, text, photo, credit, y}]      fact chip: tracked mono source line + one line (*x* yellow),
               optional real photo thumbnail (repo path) with its credit
  labels       [{at, until, text, lon, lat, dx, dy, lead}]     place names on the map (>= 40 px, white with dark outline);
               lead: true draws a thin line from the label to the point
  panel_hide   [[at, until], ...]                              the panel fades out (map close-ups, end cards)
  cards        [{at, until, kind: "debunk" | "idea" | "follow"}]        end cards: DEBUNK / IDEA ask, follow line with the sky cue
  loop_at      anchor: the hook card and the empty panel come back (circular ending)
  legend       "Amber = partly, no point"                      small line in the panel header (default)
  lines[i].he  small Hebrew line under the subtitles while line i is spoken
Tale-of-the-tape mode (16 Dec 2026, david_goliath_since): numbers instead of ticks.
  cells may be {"txt": "2,800", "col": "G" | "R" | "W" | "S" | "Y", "at": anchor, "sz": 64} (text cell; "at" = its own pop time,
               also allowed on {"v": "N", "at": ...} marks)
  steps[].rows ["Tanks", {"label": "Troops", "at": anchor}]   per-step row labels (the panel relabels for each step)
  steps[].lit  [code ...]   countries lit and lifted on the map (default: chips); a pseudo column lights its members
  steps[].chip_text {code: "5 STATES"}                        chip text instead of "NAME score/rows"
  countries[X] pseudo column (a coalition): {name, flags: ["EG", "JO"], map: ["EGY", "JOR"], mapflags: {"EGY": "EG"},
               anchor: [lon, lat]}  header shows all flags; chips point at anchor
  titles       [{at, until, text}]                             title lines that replace `title` while they show
  score: false (no SCORE line, no x/n), legend: "" (none), row0 / rowh / label_sz / cell_sz: panel row geometry
Two column board mode (18 Dec 2026, who_counts_soldiers): rows are places, columns are measures.
  countries[X] {name, flags: [] (no flag: the head name sits at head_y, default 757), col: "S"|"Y"|"G"|"W"|hex, cells}
  head_sz      column head size (default 38)
  cells        {"hide": true, "at": anchor} draws nothing (the row is covered by a span)
  rows[i].glow [[at, until], [at, until, "G"]]   the row glows sky (or gold) in that window
  spans        [{row, at, until, txt, col, sz, pill: "R"|"N"|"Y"|"G"}]   one text across all columns of a row
  map_lit      [{at, until, codes: [ISO3 ...], flags: {ISO3: "UA"}}]     countries lit (flags: lifted with their flag;
               "ISR" with any flag lifts the whole land of Israel with its flag) in that window
  cards        kind "text": {lines: ["Send this to the", "*next person* who asks."]}   a plain end card (*x* yellow)
Map style: holo (always). Map rules: whole land of Israel, Judea and Samaria (West Bank) and Gaza a slightly different
shade, Green Line green, labels >= 40 px. Never "Palestine" as a country.
"""
import os, sys, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import common as CM
import holo as HO

AMBER = "#F2A93B"; GOLD = "#FFC94D"; GLASS = "#071430"; EDGE = "#9FD8F0"
PX0, PX1, PY0, PY1 = 60, 920, 690, 1268          # the panel
LABW = 360                                        # row label column (x 60 to 420)
HEAD_FLAG_Y, HEAD_NAME_Y = 730, 784
ROW0, ROWH = 837, 56
CHIP_Y = 640


def _anchor_list(T, xs): return [(T.at(a), T.at(b)) for a, b in xs]


def _pull(path):
    p = os.path.join(REPO, path)
    if not os.path.exists(p):
        subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + path], check=False, capture_output=True)
    return p


def _rich(cv, txt, cx, cy, sz, a, hl=SKY, maxw=860):
    """one line, *word* in hl colour"""
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:;").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    cv.rich(parts, cx, cy, sz, a, maxw)


def _place(cv, txt, x, y, sz, a):
    """map place name: white, dark outline (stroke) under it"""
    if a <= 0.01: return
    c = cv.c; cv.face(True); c.set_font_size(sz); e = c.text_extents(txt)
    x0 = x - e.x_advance / 2; y0 = y + sz * 0.35
    c.new_path(); c.move_to(x0, y0); c.text_path(txt); cv.col("#020814", 0.85 * a); c.set_line_width(7); c.set_line_join(cairo.LINE_JOIN_ROUND); c.stroke()
    cv.text(txt, x, y, sz, WHITE, a, shadow=False, maxw=2000, minsz=40)


def run(S):
    import cairo as _c; globals()["cairo"] = _c
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    ROW0, ROWH = D.get("row0", 837), D.get("rowh", 56); LSZ, CSZ = D.get("label_sz", 42), D.get("cell_sz", 50)
    SCORE_ON = D.get("score", True)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at
    R = HO.Holo()
    END = T.END

    # ---------------------------------------------------------------- camera
    def camv(lon, lat, wd, sy=560.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return np.array([lon, lat, math.log(W / (wd * cosf)), cosf, sy], float)
    def fit(codes, sy=548.0):
        bb = [R.bbox(c) for c in codes]
        x0, y0, x1, y1 = min(b[0] for b in bb), min(b[1] for b in bb), max(b[2] for b in bb), max(b[3] for b in bb)
        lon, lat = (x0 + x1) / 2, (y0 + y1) / 2; cosf = max(0.6, math.cos(math.radians(min(62, abs(lat)))))
        k = min(820 / max(0.5, (x1 - x0) * cosf * 1.12), 300 / max(0.5, (y1 - y0) * 1.1))
        return camv(lon, lat, W / (k * cosf), sy)
    K0 = camv(*D["cam0"]); K0b = K0.copy(); K0b[2] += 0.12            # frame 0 drifts in by 1.5 s
    keys = [(0.0, 1.6, K0b)]

    # ---------------------------------------------------------------- steps
    CO = D["countries"]; ROWS = [dict(r, t=A(r["at"]), _glow=[(A(g[0]), A(g[1]), g[2] if len(g) > 2 else "S") for g in r.get("glow", [])])
                                 for r in D.get("rows", [])]; NR = len(ROWS)
    SPANS = [dict(x, t0=A(x["at"]), t1=A(x.get("until"), A(D.get("loop_at"), END))) for x in D.get("spans", [])]
    LITW = [dict(x, t0=A(x["at"]), t1=A(x.get("until"), END)) for x in D.get("map_lit", [])]
    STEPS = []
    raw = D.get("steps", [])
    for k, st in enumerate(raw):
        t0 = A(st["at"]); t1 = A(st["until"]) if st.get("until") else (A(raw[k + 1]["at"]) if k + 1 < len(raw) else A(D.get("loop_at"), END))
        fill = {c: A(st.get("fill", {}).get(c, st["at"])) for c in st["cols"]}
        srows = [r if isinstance(r, dict) else dict(label=r) for r in st.get("rows", [])]
        for j, r in enumerate(srows): r["t"] = A(r["at"]) if r.get("at") else t0 + 0.08 * j
        STEPS.append(dict(st, t0=t0, t1=t1, fillt=fill, _rows=srows))
        keys.append((t0 - 0.25, 1.1, camv(*st["cam"]) if st.get("cam") else fit(st.get("cam_codes") or st["cols"])))
    for c_ in D.get("cams", []): keys.append((A(c_["at"]), float(c_.get("dur", 1.2)), camv(*c_["view"])))
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None
    if LOOP is not None: keys.append((LOOP - 0.3, 0.9, K0))
    keys.sort(key=lambda x: x[0])

    def cam_at(t):
        cur = keys[0][2]
        for i, (t0, d, k) in enumerate(keys):
            if t < t0: break
            prev = keys[i - 1][2] if i else K0; u = ease((t - t0) / d); cur = prev + (k - prev) * u
            if u < 1: return cur
        return cur

    def nrows(st): return len(st["_rows"]) if st.get("_rows") else NR

    def cellv(st, code, j):
        cs = st.get("cells", {}).get(code) or CO[code]["cells"]
        return cs[j] if j < len(cs) else None

    def cell(code, j, st=None):
        v = cellv(st, code, j) if st is not None else CO[code]["cells"][j]
        if isinstance(v, dict): return v.get("v"), v.get("badge")
        return v, None

    def pop_t(st, code, j):
        v = cellv(st, code, j)
        if isinstance(v, dict) and v.get("at") is not None: return A(v["at"])
        return st["fillt"][code] + 0.07 * j

    def score(st, code, t):
        return sum(1 for j in range(nrows(st)) if cell(code, j, st)[0] == "Y" and t >= pop_t(st, code, j) + 0.1)

    def members(c): return CO[c]["map"] if c in CO and CO[c].get("map") else [c]

    def mflag(c, m): return (CO.get(c, {}).get("mapflags") or {}).get(m) or CO.get(m, {}).get("flag")

    def cen(c): return tuple(CO[c]["anchor"]) if c in CO and CO[c].get("anchor") else R.centroid(c)

    FACTS = []
    for f in D.get("facts", []):
        f = dict(f, t0=A(f["at"]), t1=A(f.get("until"), END - 0.6))
        if f.get("photo"):
            im = cv2.imread(_pull(f["photo"]), cv2.IMREAD_COLOR)
            if im is None: raise SystemExit(f"scorecard_panel: cannot read {f['photo']}")
            h, w = im.shape[:2]; s_ = min(h, w); im = im[(h - s_) // 2:(h + s_) // 2, (w - s_) // 2:(w + s_) // 2]
            f["_im"] = cv2.resize(im, (160, 160), interpolation=cv2.INTER_AREA)
        FACTS.append(f)
    LABS = [dict(l, t0=A(l["at"]), t1=A(l.get("until"), END - 0.6)) for l in D.get("labels", [])]
    HIDE = _anchor_list(T, D.get("panel_hide", []))
    CARDS = [dict(c, t0=A(c["at"]), t1=A(c.get("until"), END - 0.6)) for c in D.get("cards", [])]
    TI = D.get("title") or {}; TT0 = A(TI.get("at"), T.E(0) + 0.2); TT1 = A(TI.get("until"), LOOP if LOOP else END)
    TITLES = [dict(x, t0=A(x["at"]), t1=A(x.get("until"), LOOP if LOOP else END)) for x in D.get("titles", [])]
    ANY_SROWS = any(st["_rows"] for st in STEPS)
    BRAND = "ISRAEL FACTS · NOAM ROZ · {} {}".format(D.get("brand", {}).get("topic", "FACTS").upper(), D.get("brand", {}).get("year", 2026))
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    HOOK_LIT = D.get("hook_lit", [])
    hook_img = hook_make(S, size=D.get("hook_size", 116)); HY = D.get("hook_y", 980)
    CH = sub_chunks(T, S.get("subs_replace"))
    HE = []
    for i, L in enumerate([L for L in S["lines"] if L.get("say", "").strip()]):
        if L.get("he"): HE.append((L["he"], T.S(i) - 0.05, T.E(i) + 0.25))
    for k in range(len(HE) - 1): HE[k] = (HE[k][0], HE[k][1], min(HE[k][2], HE[k + 1][1] - 0.02))
    LEG = D.get("legend", "Amber = no point"); HEIMG = {}
    RCOL = {"G": GOLD, "R": "#FF6B5E", "W": WHITE, "S": SKY, "Y": YEL}

    # glass mask (rounded rect)
    gw, gh = PX1 - PX0, PY1 - PY0; rr = 34
    GM = np.ones((gh, gw), np.float32); yy, xx = np.mgrid[0:gh, 0:gw]
    for cx_, cy_ in ((rr, rr), (gw - rr - 1, rr), (rr, gh - rr - 1), (gw - rr - 1, gh - rr - 1)):
        q = ((np.abs(xx - cx_) <= rr) & (np.abs(yy - cy_) <= rr) & ((xx < rr) | (xx >= gw - rr)) & ((yy < rr) | (yy >= gh - rr)))
        GM[q] = np.clip(rr + 0.5 - np.hypot(xx - cx_, yy - cy_), 0, 1)[q]
    yv = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - yv / 520, 0, 1) ** 1.6 * 0.5, np.clip((yv - 1250) / 670, 0, 1) ** 1.2 * 0.55))[..., None]

    def colx(n, j): return PX0 + LABW + (PX1 - PX0 - LABW) * (j + 0.5) / n

    def frame(t):
        # ------------------------------------------------ which step, map state
        lit, lift, flags = {}, {}, {}; isr = 0.0
        if t < 2.0 and HOOK_LIT:
            for k, c in enumerate(HOOK_LIT): lit[c] = seg(t, 0.1 + 0.08 * k, 0.4 + 0.08 * k) * (1 - seg(t, 1.6, 2.0))
        if LOOP is not None and t >= LOOP - 0.3:
            for k, c in enumerate(HOOK_LIT): lit[c] = seg(t, LOOP - 0.3 + 0.05 * k, LOOP + 0.05 * k)
        for st in STEPS:
            on = win(t, st["t0"] - 0.2, st["t1"], 0.3, 0.3)
            if on <= 0.01: continue
            for c in st.get("lit", st.get("chips", st["cols"])):          # only the countries this step is about are lit and lifted
                ft = st["fillt"].get(c, st["t0"])
                for m in members(c):
                    lit[m] = max(lit.get(m, 0), on)
                    u = seg(t, ft, ft + 0.6) * on
                    if m == "ISR": isr = max(isr, u)
                    elif mflag(c, m): lift[m] = max(lift.get(m, 0), u); flags[m] = mflag(c, m)
        for lw_ in LITW:
            on = win(t, lw_["t0"] - 0.2, lw_["t1"], 0.4, 0.4)
            if on <= 0.01: continue
            for c in lw_["codes"]:
                fc = (lw_.get("flags") or {}).get(c)
                if c == "ISR":
                    if fc: isr = max(isr, on)
                    continue
                lit[c] = max(lit.get(c, 0), on)
                if fc: lift[c] = max(lift.get(c, 0), on); flags[c] = fc
        img, M = R.render(R.MR.view(*(lambda v: (v[0], v[1], math.exp(v[2]), v[3], v[4]))(cam_at(t))), H, t, lit, lift, flags, isr)
        base = img.astype(np.float32) * VIG * 0.92
        hide = max([win(t, a, b, 0.35, 0.35) for a, b in HIDE] or [0.0])
        pa = 1.0 - hide
        # ------------------------------------------------ glass panel (blur behind it)
        if pa > 0.01:
            reg = base[PY0:PY1, PX0:PX1]
            bl = cv2.GaussianBlur(reg, (0, 0), 14) * 0.55
            m = GM[..., None] * pa
            base[PY0:PY1, PX0:PX1] = reg * (1 - m) + bl * m
        cv = Canvas(base); geo = lambda lon, lat: geo2px(M, lon, lat)
        fact_a = max([win(t, f["t0"] - 0.1, f["t1"], 0.3, 0.3) for f in FACTS if f.get("y", 540) < 700] or [0.0])
        # ------------------------------------------------ map labels (close-ups)
        for l in LABS:
            la = win(t, l["t0"] - 0.1, l["t1"], 0.35, 0.3)
            if la <= 0.01: continue
            px, py = geo(l["lon"], l["lat"]); x, y = px + l.get("dx", 0), py + l.get("dy", 0)
            hw = max(cv.tw(p_, l.get("size", 42)) for p_ in l["text"].split("|")) / 2 + 6     # keep it inside the usable box
            x = min(max(x, SAFE["x0"] + hw), SAFE["x1"] - hw)
            if l.get("lead"): cv.line([(x, y + (24 if py > y else -24)), (px, py)], "#E8F7FF", 2.5, 0.8 * la); cv.circ(px, py, 6, "#E8F7FF", la)
            with LAY.role("map label"):
                parts = l["text"].split("|")
                with LAY.group():
                    for k, p_ in enumerate(parts): _place(cv, p_, x, y + (k - (len(parts) - 1) / 2) * l.get("size", 42) * 1.15, l.get("size", 42), la)
        # ------------------------------------------------ country chips on the map
        for st in STEPS:
            on = win(t, st["t0"] - 0.1, st["t1"], 0.3, 0.25) * (1 - fact_a) * pa
            if on <= 0.01: continue
            codes = st.get("chips", st["cols"]); n = len(codes)
            for k, c in enumerate(codes):
                ft = st["fillt"].get(c, st["t0"])
                ca = on * seg(t, ft + 0.2, ft + 0.5)
                if c == st.get("mystery"): ca = on * seg(t, ft + 0.5, ft + 0.8)
                if ca <= 0.01: continue
                x = PX0 + (PX1 - PX0) * (k + 0.5) / n
                gx, gy = geo(*cen(c))
                gold = c == st.get("hl")
                if gy < CHIP_Y - 40:
                    cv.line([(x, CHIP_Y - 32), (gx, gy)], GOLD if gold else HO.CYAN_HEX, 2.5, 0.75 * ca); cv.circ(gx, gy, 6, GOLD if gold else HO.CYAN_HEX, ca)
                ctxt = (st.get("chip_text") or {}).get(c)
                if ctxt is None: ctxt = f"{CO[c]['name'].upper()} {score(st, c, t)}/{nrows(st)}" if SCORE_ON else CO[c]["name"].upper()
                with LAY.role("map chip"):
                    HO.chip(cv, ctxt, x, CHIP_Y, 38, ca, col=GOLD if gold else WHITE, border=GOLD if gold else HO.CYAN_HEX, maxw=(PX1 - PX0) / n - 52)
        # ------------------------------------------------ the panel
        if pa > 0.01:
            cv.rrect(PX0, PY0, PX1 - PX0, PY1 - PY0, 34, GLASS, 0.62 * pa, stroke=EDGE, lw=2, sa=0.38 * pa)
            cv.line([(PX0 + 40, PY0 + 1.5), (PX1 - 40, PY0 + 1.5)], "#FFFFFF", 1.5, 0.25 * pa)
            ra0 = min([r["t"] for r in ROWS] or [0])
            if t >= ra0 - 0.2:
                la_ = pa * seg(t, ra0 - 0.2, ra0 + 0.2) * (1 - (seg(t, LOOP - 0.4, LOOP) if LOOP is not None else 0.0))
                if LEG: cv.circ(PX0 + 40, HEAD_NAME_Y, 11, AMBER, la_)
                if LEG:
                  with LAY.role("legend"): cv.text(LEG, PX0 + 60, HEAD_NAME_Y, 36, "#C9D6EA", la_, bold=False, align="l", shadow=False, maxw=LABW - 70, minsz=36)
            for j, r in enumerate([] if ANY_SROWS else ROWS):
                y = ROW0 + j * ROWH; a_ = pa * seg(t, r["t"] - 0.1, r["t"] + 0.25) * (1 - (seg(t, LOOP - 0.4, LOOP) if LOOP is not None else 0.0))
                if a_ <= 0.01: continue
                if j % 2 == 0: cv.rrect(PX0 + 14, y - ROWH / 2 + 3, PX1 - PX0 - 28, ROWH - 6, 12, "#FFFFFF", 0.035 * a_)
                act = win(t, r["t"] - 0.1, r["t"] + 1.1, 0.15, 0.4) if t < (STEPS[0]["t0"] if STEPS else END) else 0.0
                if act > 0.01: cv.rrect(PX0 + 14, y - ROWH / 2 + 3, PX1 - PX0 - 28, ROWH - 6, 12, SKY, 0.22 * act * pa)
                for g0, g1, gc in r["_glow"]:
                    ga = win(t, g0 - 0.1, g1, 0.2, 0.3) * a_
                    if ga > 0.01:
                        gcol = GOLD if gc == "G" else SKY
                        cv.rrect(PX0 + 14, y - ROWH / 2 + 3, PX1 - PX0 - 28, ROWH - 6, 12, gcol, (0.16 if gc == "G" else 0.24) * ga,
                                 stroke=gcol if gc == "G" else None, lw=2.5, sa=0.9 * ga)
                cv.rrect(PX0 + 22, y - 18, 5, 36, 2.5, GOLD if any(win(t, g0 - 0.1, g1, 0.2, 0.3) > 0.5 and gc == "G" for g0, g1, gc in r["_glow"]) else SKY, a_)
                with LAY.role("row label"): cv.text(r["label"], PX0 + 40, y, LSZ, WHITE, a_, align="l", maxw=LABW - 60, minsz=36)
            for st in (STEPS if ANY_SROWS else []):
                on = win(t, st["t0"], st["t1"], 0.3, 0.25) * pa
                if on <= 0.01: continue
                for j, r in enumerate(st["_rows"]):
                    y = ROW0 + j * ROWH; a_ = on * seg(t, r["t"] - 0.1, r["t"] + 0.25)
                    if a_ <= 0.01: continue
                    if j % 2 == 0: cv.rrect(PX0 + 14, y - ROWH / 2 + 3, PX1 - PX0 - 28, ROWH - 6, 12, "#FFFFFF", 0.035 * a_)
                    act = win(t, r["t"] - 0.1, r["t"] + 1.3, 0.15, 0.4)
                    if act > 0.01: cv.rrect(PX0 + 14, y - ROWH / 2 + 3, PX1 - PX0 - 28, ROWH - 6, 12, SKY, 0.2 * act * a_)
                    cv.rrect(PX0 + 22, y - 18, 5, 36, 2.5, SKY, a_)
                    with LAY.role("row label"): cv.text(r["label"], PX0 + 40, y, LSZ, WHITE, a_, align="l", maxw=LABW - 60, minsz=36)
            if t >= ra0 and SCORE_ON:
                ya = ROW0 + NR * ROWH - ROWH / 2 + 4
                sa_ = pa * seg(t, (STEPS[0]["t0"] if STEPS else END) - 0.3, (STEPS[0]["t0"] if STEPS else END)) * (1 - (seg(t, LOOP - 0.4, LOOP) if LOOP is not None else 0.0))
                cv.line([(PX0 + 22, ya), (PX1 - 22, ya)], GOLD, 1.5, 0.6 * sa_)
                with LAY.role("score label"): HO.mono(cv, "SCORE", PX0 + 40, ya + 30, 38, GOLD, sa_, 3, align="l")
            for st in STEPS:
                on = win(t, st["t0"], st["t1"], 0.3, 0.25) * pa
                if on <= 0.01: continue
                n = len(st["cols"]); cw = (PX1 - PX0 - LABW) / n
                for k, c in enumerate(st["cols"]):
                    x = colx(n, k); gold = c == st.get("hl"); myst = c == st.get("mystery") and t < st["fillt"][c]
                    act = gold or (n <= 3 and t >= st["fillt"][c] - 0.15)
                    if gold: cv.rrect(x - cw / 2 + 6, PY0 + 12, cw - 12, PY1 - PY0 - 24, 22, GOLD, 0.12 * on, stroke=GOLD, lw=3, sa=0.9 * on)
                    elif act: cv.rrect(x - cw / 2 + 8, PY0 + 12, cw - 16, PY1 - PY0 - 24, 22, None, 0, stroke=SKY, lw=2.5, sa=0.7 * on)
                    fl = CO[c]["flags"] if CO[c].get("flags") is not None else [CO[c]["flag"]]
                    if fl:
                        fs = min(54, (cw - 18) / (len(fl) * 1.32))
                        for q, fcode in enumerate(fl): WG.flag(cv, fcode, x + (q - (len(fl) - 1) / 2) * fs * 1.32, HEAD_FLAG_Y, fs, on)
                    hy_ = HEAD_NAME_Y if fl else D.get("head_y", (HEAD_FLAG_Y + HEAD_NAME_Y) / 2)
                    hc_ = GOLD if gold else (RCOL.get(CO[c].get("col"), CO[c].get("col")) or WHITE)
                    with LAY.role("column head"):
                        if n <= 3: cv.text(CO[c]["name"], x, hy_, D.get("head_sz", 38), hc_, on, maxw=cw - 16, minsz=36)
                        else: HO.mono(cv, CO[c].get("short", c), x, HEAD_NAME_Y, 36, GOLD if gold else WHITE, on, 2, maxw=cw - 12)
                    NRs = nrows(st)
                    if myst:
                        with LAY.role("mystery"): cv.text("?", x, ROW0 + (NRs - 1) * ROWH / 2, 150, GOLD, on * (0.75 + 0.25 * math.sin(t * 6)), maxw=cw)
                    for j in range(NRs):
                        tp = pop_t(st, c, j)
                        if t < tp: continue
                        y = ROW0 + j * ROWH; ca = on * seg(t, tp, tp + 0.12); s_ = WG.pop_s(t, tp)
                        raw_ = cellv(st, c, j); v, badge = cell(c, j, st)
                        if isinstance(raw_, dict) and raw_.get("hide"): continue
                        if isinstance(raw_, dict) and raw_.get("txt"):
                            with LAY.role("cell"):
                                sz_ = raw_.get("sz", CSZ) * (0.85 + 0.15 * min(1.0, s_))
                                cv.text(raw_["txt"], x, y, sz_, RCOL.get(raw_.get("col", "W"), WHITE), ca, maxw=cw - 18, minsz=36)
                        elif badge:
                            with LAY.role("badge"):
                                bw = cv.tw(badge, 36) + 26
                                cv.rrect(x - bw / 2, y - 22, bw, 44, 10, "#B3261E", ca, stroke="#FF8A80", lw=2, sa=ca)
                                cv.text(badge, x, y, 36, WHITE, ca, shadow=False, maxw=cw - 10, minsz=36)
                        elif v is None:
                            with LAY.role("badge"):
                                bw = min(cw - 12, cv.tw("NO DATA", 36, False) + 24)
                                cv.rrect(x - bw / 2, y - 22, bw, 44, 10, "#3A4A66", ca)
                                cv.text("NO DATA", x, y, 36, "#D5DEEC", ca, bold=False, shadow=False, maxw=cw - 16, minsz=36)
                        else: WG.mark(cv, v, x, y, 21, ca, s_)
                    if t >= st["fillt"][c] and SCORE_ON:
                        sc = score(st, c, t); ya = ROW0 + NR * ROWH - ROWH / 2 + 34
                        with LAY.role("score"): cv.text(f"{sc}/{NRs}", x, ya, 50, GOLD if gold else WHITE, on, maxw=cw - 10)
        for sp in SPANS:
            sa = pa * win(t, sp["t0"], sp["t1"], 0.12, 0.25)
            if sa <= 0.01: continue
            y = ROW0 + sp["row"] * ROWH; x0, x1 = PX0 + LABW + 6, PX1 - 18; cx_ = (x0 + x1) / 2; s_ = WG.pop_s(t, sp["t0"])
            sz_ = sp.get("sz", CSZ) * (0.85 + 0.15 * min(1.0, s_))
            pc = {"R": ("#7A2430", "#FF7B86"), "N": ("#3A4A66", None), "Y": ("#7A5A18", "#F2C14E"), "G": ("#5A4A12", GOLD)}.get(sp.get("pill"))
            if pc:
                bw = min(x1 - x0, cv.tw(sp["txt"], sz_) + 44)
                cv.rrect(cx_ - bw / 2, y - ROWH / 2 + 5, bw, ROWH - 10, 12, pc[0], 0.95 * sa, stroke=pc[1], lw=2, sa=sa if pc[1] else 0)
            with LAY.role("cell"):
                cv.text(sp["txt"], cx_, y, sz_, RCOL.get(sp.get("col", "W"), sp.get("col", WHITE)), sa, maxw=x1 - x0 - 30, minsz=36,
                        shadow=not pc)
        # ------------------------------------------------ fact chips
        for f in FACTS:
            fa = win(t, f["t0"] - 0.1, f["t1"], 0.3, 0.3)
            if fa <= 0.01: continue
            y0 = f.get("y", 425); h = 240; sc = 0.94 + 0.06 * eout(seg(t, f["t0"] - 0.1, f["t0"] + 0.25, lambda u: u))
            c = cv.c; c.save(); c.translate(CX, y0 + h / 2); c.scale(sc, sc); c.translate(-CX, -(y0 + h / 2))
            cv.rrect(PX0, y0, PX1 - PX0, h, 26, "#06122B", 0.92 * fa, stroke=GOLD, lw=2.5, sa=0.9 * fa)
            tx0 = PX0 + 32
            if f.get("_im") is not None:
                im = f["_im"]; rgba = np.dstack([im[..., ::-1], np.full(im.shape[:2], 255, np.uint8)])
                cv.image(rgba, PX0 + 20 + 80, y0 + h / 2, 1.0, fa); cv.rrect(PX0 + 20, y0 + h / 2 - 80, 160, 160, 14, None, 0, stroke="#FFFFFF", lw=2, sa=0.6 * fa)
                tx0 = PX0 + 205
            tw_ = PX1 - 28 - tx0
            with LAY.role("fact source"): HO.mono(cv, f["src"], tx0, y0 + 44, 36, HO.CYAN_HEX, fa, 1.5, align="l", maxw=tw_)
            words = f["text"].split(); lines = [[]]
            for w_ in words:
                if lines[-1] and cv.tw(" ".join(x.replace("*", "") for x in lines[-1] + [w_]), 50) > tw_: lines.append([w_])
                else: lines[-1].append(w_)
            with LAY.role("fact"):
                with LAY.group():
                    for k, ln in enumerate(lines[:2]):
                        parts, on_ = [], False
                        for w_ in ln:
                            st_ = w_.startswith("*"); en = w_.rstrip(".,!?:;").endswith("*")
                            parts.append((w_.replace("*", "") + " ", YEL if (st_ or on_) else WHITE)); on_ = (on_ or st_) and not en
                        x = tx0
                        for p_, col in parts: cv.text(p_.strip(), x, y0 + 102 + k * 56, 50, col, fa, align="l", maxw=2000); x += cv.tw(p_, 50)
            if f.get("credit"):
                with LAY.role("photo credit"): cv.text("Photo: " + f["credit"], tx0, y0 + h - 24, 36, "#9FB0C8", fa, bold=False, align="l", shadow=False, maxw=tw_, minsz=36)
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
                    cv.rrect(PX0, 700, PX1 - PX0, 460, 36, "#06122B", 0.94 * ca, stroke=GOLD, lw=3, sa=0.9 * ca)
                    cv.text(cd.get("q", q_), CX, 790, 58, WHITE, ca, maxw=800)
                    cv.text("Comment", CX, 880, 52, "#C9D6EA", ca, bold=False, maxw=800)
                    cv.text(kw_, CX, 1010, 130, YEL, ca, maxw=800)
                elif cd["kind"] == "text":
                    ls_ = cd.get("lines", []); hh_ = 120 + 86 * len(ls_)
                    cv.rrect(PX0, 930 - hh_ / 2, PX1 - PX0, hh_, 36, "#06122B", 0.94 * ca, stroke=GOLD, lw=3, sa=0.9 * ca)
                    with LAY.group():
                        for k, l_ in enumerate(ls_): _rich(cv, l_, CX, 930 + (k - (len(ls_) - 1) / 2) * 86, cd.get("sz", 64), ca, hl=YEL, maxw=780)
                else:
                    cv.rrect(PX0 + 40, 780, PX1 - PX0 - 80, 300, 36, "#06122B", 0.94 * ca, stroke=SKY, lw=3, sa=0.9 * ca)
                    cv.text("Like Israel facts?", CX, 860, 62, WHITE, ca, maxw=740)
                    _rich(cv, "Follow *@noamroz__*", CX, 960, 66, ca, hl=YEL, maxw=740)
                    cv.circ(CX, 1150, 42, SKY, ca)
                    cv.line([(CX - 18, 1143), (CX, 1161), (CX + 18, 1143)], "#FFFFFF", 8, ca)
            c.restore()
        # ------------------------------------------------ brand strip + title
        with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#9FD8F0", 1.0, 2.0, cols=BRAND_COLS, maxw=SAFE["w"])
        lab_a = max([win(t, l["t0"] - 0.1, l["t1"], 0.35, 0.3) for l in LABS] or [0.0])
        tov = max([win(t, x["t0"], x["t1"], 0.3, 0.3) for x in TITLES] or [0.0])
        ta = win(t, TT0, TT1, 0.35, 0.3) * (1 - lab_a) * (1 - tov)
        if ta > 0.01:
            with LAY.role("title"): _rich(cv, TI.get("text", ""), CX, 350, 62, ta)
        for x in TITLES:
            xa = win(t, x["t0"], x["t1"], 0.3, 0.3) * (1 - lab_a)
            if xa > 0.01:
                with LAY.role("title"): _rich(cv, x["text"], CX, 350, 62, xa)
        draw_sources(cv, S, T, t)
        out = cv.out().astype(np.float32)
        ha = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        if ha > 0.01:
            pop = 0.94 + 0.06 * eout(t / 0.2) if t < 1 else 1.0
            lay_img(hook_img, CX, HY, pop, ha, "hook", role="hook"); out = HK.paste(out, hook_img, CX, HY, pop, ha)
        cv2_ = Canvas(out)
        _subs(cv2_, t)
        with LAY.role("hebrew"):
            for txt, a0, a1 in HE:
                if a0 <= t <= a1:
                    al = min(1, (t - a0) / 0.12, (a1 - t) / 0.12 + 1e-4); sz = 38; im = HEIMG.get(txt)
                    if im is None:
                        im = hebrew_img(txt, sz, (200, 214, 234))
                        while im.shape[1] > SAFE["w"] - 20 and sz > 36: sz -= 1; im = hebrew_img(txt, sz, (200, 214, 234))
                        HEIMG[txt] = im
                    cv2_.image(im, CX, 1472, 1.0, al); lay_img(im, CX, 1472, 1.0, al, txt); break
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    def _subs(cv, t):
        if t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1): return      # the hook card says it already
        with LAY.role("subtitle"):
            for txt, a, b in CH:
                if a - 0.05 <= t <= b:
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 56
                    ws = txt.split(); lines = [txt]
                    if cv.tw(txt, sz) > 780 and len(ws) > 1:
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = 40 + 64 * len(lines); yc = 1378
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.78 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * 64, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    # ---------------------------------------------------------------- sound
    ev = []
    for st in STEPS:
        ev.append((st["t0"] - 0.2, "whoosh", -30))
        for c in st["cols"]:
            if st["fillt"][c] > st["t0"] + 0.05 or c == st.get("mystery") or STEPS.index(st) == 0:
                ev += [(pop_t(st, c, j), "tick", -30) for j in range(nrows(st))]
        if st.get("hl"): ev.append((max(pop_t(st, st["hl"], j) for j in range(nrows(st))) + 0.1 if nrows(st) else st["fillt"][st["hl"]], "ding", -24))
    ev += [(sp["t0"], "pop", -26) for sp in SPANS]
    ev += [(f["t0"], "pop", -26) for f in FACTS] + [(c["t0"], "pop", -26) for c in CARDS] + [(r["t"], "tick", -32) for r in ROWS]
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
