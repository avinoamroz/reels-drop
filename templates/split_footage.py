"""split_footage: "real footage on top" split screen (18 Dec 2026, Noam: remake a winner with photos or videos of the places on
the top part; inspired by a Tal Shenhav reel). Built for remakes of narrated winners: the original's script, voice, data
and ending are kept, the top part shows real, freely licensed photos (slow Ken Burns) of each place or event on the line
that names it, and the bottom part carries the original's board ONE card at a time (the full board cannot shrink and stay
legible), so every body text stays at 64 px and nothing goes under 36 px.

Screen (all text inside x 60 to 920, y 250 to 1500, the safe layout is on and enforced):
  footage band   y 0 to 880, edge to edge (fades into navy at the bottom; darker at the top for the brand strip and hook)
  brand strip    y 276 (tracked mono caps over the footage)
  hook           y 470 over the footage at frame 0 and again from loop_at (circular ending)
  place chip     y 780 (e.g. "ISTANBUL, TURKEY"), photo credit y 842 (36 px, also listed in the caption)
  card panel     y 905 to 1262 (glass), one card at a time
  source label   y 1290 | subtitles 1320 to 1480 (lines[i].he: small Hebrew line y 1472, only with one-line subtitles)

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  brand     {year, text}  brand strip (default ISRAEL FACTS, NOAM ROZ, year), hidden while the hook shows
  footage   [{at, file: "photos/x.jpg", credit, label, kb: [cx0, cy0, z0, cx1, cy1, z1], blur_until: anchor}
             | {at, map: {view: [lon, lat, width_deg], lit: [ISO3], israel_flag: false, labels: [{text, lon, lat, dx, dy, lead, size}]}}]
             each item shows from its `at` to the next item's `at` (0.4 s cross dissolve); the first item is frame 0
  cards     [{at, until, kind, ...}]  kinds:
             intro    {head, flags: ["TR", ...], line}
             text     {head, lines: ["...", "*yellow* word"], sz}
             question {n, of, text, icon}
             country  {flag, name, cells: ["Y"|"N"|"P"|null, ...], fill: anchor, icons: [...], note, note_col: "R"|"A"|"G", gold}
             mystery  {text: "?", sub}
             stat     {head, big, sub, col}
             checks   {head, rows: [{label, mark, at}]}
             quote    {text, by}
             follow   {q}   "Like Israel facts? / Follow @noamroz__" (+ an optional question line)
  loop_at   anchor: the hook comes back over the first footage item (circular ending)
  hook_size 104, tail 0.6
"""
import os, sys, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np, cv2
from common import *
import common as CM
import holo as HO

GOLD = "#FFC94D"; AMBER = "#F2A93B"; GLASS = "#071430"; EDGE = "#9FD8F0"
FB = 880                                   # footage band bottom
PX0, PX1, PY0, PY1 = 60, 920, 905, 1262    # card panel
HY = 470; CHIP_Y = 780; CRED_Y = 842
NOTE_COL = {"R": ("#7A2430", "#FF7B86"), "A": ("#6E4A10", AMBER), "G": ("#5A4A12", GOLD), "S": ("#123B5E", SKY)}


def _pull(path):
    p = os.path.join(REPO, path)
    if not os.path.exists(p):
        subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + path], check=False, capture_output=True)
    return p


def _cover(im, w, h, cx, cy, z):
    ih, iw = im.shape[:2]; s = max(w / iw, h / ih) * max(1.0, z); cw, ch = w / s, h / s
    x0 = min(max(cx * iw - cw / 2, 0), iw - cw); y0 = min(max(cy * ih - ch / 2, 0), ih - ch)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _rich(cv, txt, cx, cy, sz, a, hl=YEL, maxw=840, align="c"):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:;").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    if align == "c": cv.rich(parts, cx, cy, sz, a, maxw)
    else:
        x = cx
        with LAY.group():
            for p_, col in parts: cv.text(p_.strip(), x, cy, sz, col, a, align="l", maxw=2000); x += cv.tw(p_, sz)


def _wrap(cv, txt, sz, maxw):
    out, cur = [], ""
    for w in txt.split():
        tst = (cur + " " + w).strip()
        if cur and cv.tw(tst.replace("*", ""), sz) > maxw: out.append(cur); cur = w
        else: cur = tst
    if cur: out.append(cur)
    return out


def run(S):
    import cairo as _c; globals()["cairo"] = _c
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at; END = T.END
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None

    # ---------------------------------------------------------------- footage
    FT = []
    raw = D["footage"]
    for k, f in enumerate(raw):
        f = dict(f, t0=0.0 if k == 0 else A(f["at"]))
        if f.get("file"):
            im = cv2.imread(_pull(f["file"]), cv2.IMREAD_COLOR)
            if im is None: raise SystemExit(f"split_footage: cannot read {f['file']}")
            f["_im"] = im
            f["_bu"] = A(f["blur_until"]) if f.get("blur_until") else None
        FT.append(f)
    for k, f in enumerate(FT): f["t1"] = FT[k + 1]["t0"] if k + 1 < len(FT) else END + 1
    if LOOP is not None and FT[0].get("file"):
        FT[-1]["t1"] = LOOP; FT.append(dict(FT[0], t0=LOOP, t1=END + 1, _loop=True))
    R = HO.Holo() if any(f.get("map") for f in FT) else None

    def camv(lon, lat, wd, sy=520.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return (lon, lat, W / (wd * cosf), cosf, sy)

    def shot(f, t):
        """the band image (FB x W, float32 BGR) of footage item f at time t, plus the map transform (or None)"""
        if f.get("file"):
            kb = f.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]
            span = max(1.0, (f["t1"] if not f.get("_loop") else END) - f["t0"] + 0.8)
            u = min(1.0, max(0.0, (t - f["t0"] + 0.4) / span)); u = u * u * (3 - 2 * u)
            cx, cy, z = (kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
            img = _cover(f["_im"], W, FB, cx, cy, z).astype(np.float32)
            if f.get("_bu") is not None:
                b = 1 - seg(t, f["_bu"] - 0.1, f["_bu"] + 0.5)
                if b > 0.01: img = cv2.GaussianBlur(img, (0, 0), 1 + 26 * b) * (1 - 0.35 * b)
            return img, None
        m = f["map"]; v = camv(*m["view"])
        lit = {c: 1.0 for c in m.get("lit", [])}
        img, M = R.render(R.MR.view(*v), H, t, lit, {}, {}, 1.0 if m.get("israel_flag") else 0.0)
        return img[:FB].astype(np.float32), M

    yv = np.arange(FB, dtype=np.float32)[:, None, None]
    TOPV = 0.55 + 0.45 * np.clip((yv - 140) / 360, 0, 1)                 # darker top for the brand strip and hook
    FADE = np.clip((FB - yv) / 150, 0, 1)                                 # fades into navy at the bottom

    # ---------------------------------------------------------------- cards
    CARDS = []
    cr = D.get("cards", [])
    for k, c in enumerate(cr):
        t0 = A(c["at"]); t1 = A(c["until"]) if c.get("until") else (A(cr[k + 1]["at"]) if k + 1 < len(cr) else END + 1)
        c = dict(c, t0=t0, t1=t1)
        if c["kind"] == "country": c["_fill"] = A(c.get("fill"), t0 + 0.2)
        if c["kind"] == "checks": c["_rows"] = [dict(r, t=A(r.get("at"), t0 + 0.2 + 0.25 * j)) for j, r in enumerate(c["rows"])]
        CARDS.append(c)

    BRAND = D.get("brand", {}).get("text") or "ISRAEL FACTS · NOAM ROZ · {}".format(D.get("brand", {}).get("year", 2026))
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    hook_img = hook_make(S, size=D.get("hook_size", 104))
    CH = sub_chunks(T, S.get("subs_replace"))
    HE = []
    for i, L in enumerate([L for L in S["lines"] if L.get("say", "").strip()]):
        if L.get("he"): HE.append((L["he"], T.S(i) - 0.05, T.E(i) + 0.25))
    for k in range(len(HE) - 1): HE[k] = (HE[k][0], HE[k][1], min(HE[k][2], HE[k + 1][1] - 0.02))
    HEIMG = {}
    ICONS = D.get("icons", [])

    def cscore(c, t):
        return sum(1 for j, v in enumerate(c["cells"]) if v == "Y" and t >= c["_fill"] + 0.09 * j + 0.1)

    def draw_card(cv, c, t, a):
        k = c["kind"]; y0 = PY0
        if k == "intro":
            with LAY.role("card head"): HO.mono(cv, c.get("head", ""), CX, y0 + 52, 38, HO.CYAN_HEX, a, 2.5, maxw=820)
            fl = c.get("flags", []); n = len(fl)
            if n:
                fs = min(66, 800 / n / 1.2)
                for q, code in enumerate(fl):
                    fa = a if c["t0"] <= 0 else a * seg(t, c["t0"] + 0.05 * q, c["t0"] + 0.05 * q + 0.25)
                    WG.flag(cv, code, CX + (q - (n - 1) / 2) * (800 / n), y0 + 160, fs, fa)
            if c.get("line"):
                with LAY.role("card"): _rich(cv, c["line"], CX, y0 + 280, c.get("sz", 60), a)
        elif k == "text":
            ls = c.get("lines", []); sz = c.get("sz", 64); top = y0 + 30
            if c.get("head"):
                with LAY.role("card head"): HO.mono(cv, c["head"], CX, y0 + 52, 38, HO.CYAN_HEX, a, 2.5, maxw=820)
                top = y0 + 90
            mid = (top + PY1 - 20) / 2; lh = sz * 1.22
            with LAY.role("card"):
                with LAY.group():
                    for j, l in enumerate(ls): _rich(cv, l, CX, mid + (j - (len(ls) - 1) / 2) * lh, sz, a)
        elif k == "question":
            with LAY.role("card head"): HO.mono(cv, f"QUESTION {c['n']} OF {c.get('of', 7)}", CX, y0 + 52, 38, HO.CYAN_HEX, a, 3, maxw=820)
            if c.get("icon"): WG.emo(cv, c["icon"], 150, y0 + 180, 120, a)
            ls = _wrap(cv, c["text"], 64, 640)
            with LAY.role("card"):
                with LAY.group():
                    for j, l in enumerate(ls[:2]): _rich(cv, l, 245, y0 + 180 + (j - (len(ls[:2]) - 1) / 2) * 76, 64, a, align="l")
            n_ = c.get("of", 7)
            for j in range(n_):
                x = CX + (j - (n_ - 1) / 2) * 44
                cv.circ(x, y0 + 312, 11, YEL if j < c["n"] else "#3A4A66", a)
        elif k == "country":
            gold = c.get("gold"); hc = GOLD if gold else WHITE
            if c.get("flag"): WG.flag(cv, c["flag"], 125, y0 + 70, 84, a)
            with LAY.role("card"): cv.text(c["name"], 185, y0 + 70, 72, hc, a, align="l", maxw=480, minsz=56)
            sc = cscore(c, t)
            with LAY.role("score"): cv.text(f"{sc}/{len(c['cells'])}", 900, y0 + 74, 96, GOLD if gold else YEL, a, align="r", maxw=230)
            n = len(c["cells"]); xs = [125 + (855 - 125) * j / max(1, n - 1) for j in range(n)]
            for j, v in enumerate(c["cells"]):
                ic = (c.get("icons") or ICONS)
                if j < len(ic): WG.emo(cv, ic[j], xs[j], y0 + 160, 48, a * 0.95)
                tp = c["_fill"] + 0.09 * j
                if t < tp: cv.circ(xs[j], y0 + 230, 31, "#3A4A66", 0.6 * a); continue
                s_ = WG.pop_s(t, tp)
                if v is None:
                    cv.circ(xs[j], y0 + 230, 31, "#3A4A66", a)
                else: WG.mark(cv, v, xs[j], y0 + 230, 31, a * seg(t, tp, tp + 0.12), s_)
            if c.get("note") and t >= c["_fill"] + 0.09 * n:
                na = a * seg(t, c["_fill"] + 0.09 * n, c["_fill"] + 0.09 * n + 0.25)
                bg_, st_ = NOTE_COL.get(c.get("note_col", "R"))
                with LAY.role("note"):
                    bw = min(820, cv.tw(c["note"], 44) + 48)
                    cv.rrect(CX - bw / 2, y0 + 312 - 30, bw, 60, 14, bg_, 0.95 * na, stroke=st_, lw=2, sa=na)
                    cv.text(c["note"], CX, y0 + 312, 44, WHITE, na, shadow=False, maxw=800, minsz=40)
        elif k == "mystery":
            with LAY.role("card"): cv.text(c.get("text", "?"), CX, y0 + 140, 190, GOLD, a * (0.8 + 0.2 * math.sin(t * 6)), maxw=400)
            if c.get("sub"):
                with LAY.role("card sub"): _rich(cv, c["sub"], CX, y0 + 300, 60, a)
        elif k == "stat":
            if c.get("head"):
                with LAY.role("card head"): HO.mono(cv, c["head"], CX, y0 + 52, 36, HO.CYAN_HEX, a, 2, maxw=820)
            s_ = WG.pop_s(t, c["t0"]); sz = c.get("big_sz", 150) * (0.85 + 0.15 * min(1.0, s_))
            with LAY.role("card"): cv.text(c["big"], CX, y0 + 175, sz, {"G": GOLD, "S": SKY, "W": WHITE}.get(c.get("col"), YEL), a, maxw=820)
            if c.get("sub"):
                with LAY.role("card sub"): _rich(cv, c["sub"], CX, y0 + 300, c.get("sub_sz", 60), a)
        elif k == "checks":
            if c.get("head"):
                with LAY.role("card head"): HO.mono(cv, c["head"], CX, y0 + 52, 38, HO.CYAN_HEX, a, 2.5, maxw=820)
            rows = c["_rows"]; top = y0 + (125 if c.get("head") else 75); rh = 92
            for j, r in enumerate(rows):
                ra = a * seg(t, r["t"] - 0.1, r["t"] + 0.2)
                if ra <= 0.01: continue
                y = top + j * rh
                with LAY.role("row label"): cv.text(r["label"], 100, y, 64, WHITE, ra, align="l", maxw=640, minsz=48)
                WG.mark(cv, r.get("mark", "N"), 850, y, 34, ra, WG.pop_s(t, r["t"]))
        elif k == "quote":
            ls = _wrap(cv, '"' + c["text"] + '"', 56, 780)
            with LAY.role("card"):
                with LAY.group():
                    for j, l in enumerate(ls[:3]): _rich(cv, l, CX, y0 + 150 + (j - (len(ls[:3]) - 1) / 2) * 68, 56, a)
            if c.get("by"):
                with LAY.role("card sub"): HO.mono(cv, c["by"], CX, y0 + 312, 36, HO.CYAN_HEX, a, 2, maxw=820)
        elif k == "follow":
            q = c.get("q")
            with LAY.role("card"):
                with LAY.group():
                    cv.text("Like Israel facts?", CX, y0 + (70 if q else 110), 60, WHITE, a, maxw=760)
                    _rich(cv, "Follow *@noamroz__*", CX, y0 + (160 if q else 220), 68, a, hl=YEL, maxw=760)
            if q:
                with LAY.role("card sub"): _rich(cv, q, CX, y0 + 290, 56, a, hl=SKY, maxw=820)

    # ---------------------------------------------------------------- frame
    def frame(t):
        base = CM.bars_moving_bg(t)
        # footage band: current item, cross dissolve from the previous one
        cur = max([k for k, f in enumerate(FT) if f["t0"] <= t] or [0])
        f = FT[cur]; img, M = shot(f, t); u = seg(t, f["t0"], f["t0"] + 0.4) if cur else 1.0
        if u < 1 and cur:
            img2, M2 = shot(FT[cur - 1], t); img = img2 * (1 - u) + img * u
            if u < 0.5: M = M2
        img = img * TOPV * 0.96
        base[:FB] = base[:FB] * (1 - FADE) + img * FADE
        cv = Canvas(base)
        # map labels (map items in the band)
        mf = f if f.get("map") else None
        if mf and M is not None:
            la = seg(t, f["t0"] + 0.5, f["t0"] + 0.9) * (1 - seg(t, f["t1"] - 0.3, f["t1"]))
            for l in mf["map"].get("labels", []):
                px, py = geo2px(M, l["lon"], l["lat"]); x, y = px + l.get("dx", 0), py + l.get("dy", 0); sz = l.get("size", 42)
                parts = l["text"].split("|")
                hw = max(cv.tw(p_, sz) for p_ in parts) / 2 + 6
                x = min(max(x, SAFE["x0"] + hw), SAFE["x1"] - hw)
                if l.get("lead"): cv.line([(x, y + (24 if py > y else -24)), (px, py)], "#E8F7FF", 2.5, 0.8 * la); cv.circ(px, py, 6, "#E8F7FF", la)
                with LAY.role("map label"):
                    with LAY.group():
                        for q, p_ in enumerate(parts):
                            yy = y + (q - (len(parts) - 1) / 2) * sz * 1.15
                            c_ = cv.c; cv.face(True); c_.set_font_size(sz); e = c_.text_extents(p_)
                            c_.new_path(); c_.move_to(x - e.x_advance / 2, yy + sz * 0.35); c_.text_path(p_)
                            cv.col("#020814", 0.85 * la); c_.set_line_width(7); c_.set_line_join(cairo.LINE_JOIN_ROUND); c_.stroke()
                            cv.text(p_, x, yy, sz, WHITE, la, shadow=False, maxw=2000, minsz=40)
        # hook (frame 0 and the loop)
        ha = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        # place chip + photo credit (not under the hook)
        ff = f if u >= 0.5 or not cur else FT[cur - 1]
        ca = (1 - ha) * ((1 - seg(t, ff["t1"] - 0.35, ff["t1"])) if ff["t1"] < END else 1.0)
        if ff.get("_bu") is not None: ca *= seg(t, ff["_bu"] + 0.2, ff["_bu"] + 0.6)       # no place name while the photo is a mystery
        if ff.get("label") and ca > 0.01:
            with LAY.role("place chip"): HO.chip(cv, ff["label"], CX, CHIP_Y, 40, ca * seg(t, ff["t0"] + 0.15, ff["t0"] + 0.45), maxw=800)
        if ff.get("credit") and ca > 0.01:
            with LAY.role("photo credit"):
                cv.text("Photo: " + ff["credit"], SAFE["x0"], CRED_Y, 36, "#D5DEEC", ca * 0.9, bold=False, align="l", maxw=SAFE["w"], minsz=36)
        # brand strip
        if ha < 0.99 and not mf:
            with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#CFEFFF", 1 - ha, 2.0, cols=BRAND_COLS, maxw=SAFE["w"])
        # glass panel + the card
        vis = [(c, (1 - seg(t, c["t1"] - 0.25, c["t1"])) if c["t0"] <= 0 else win(t, c["t0"] - 0.1, c["t1"], 0.25, 0.25)) for c in CARDS]
        vis = [(c, x) for c, x in vis if x > 0.01]
        if vis:
            pa = max(x for _, x in vis)
            gold = any(c.get("gold") for c, x in vis if x > 0.5)
            cv.rrect(PX0, PY0, PX1 - PX0, PY1 - PY0, 34, GLASS, 0.88 * min(1, pa * 1.5), stroke=GOLD if gold else EDGE, lw=3 if gold else 2,
                     sa=(0.9 if gold else 0.45) * pa)
            cv.line([(PX0 + 40, PY0 + 1.5), (PX1 - 40, PY0 + 1.5)], "#FFFFFF", 1.5, 0.25 * pa)
            for c, x in vis:
                sc = 0.96 + 0.04 * eout(seg(t, c["t0"] - 0.1, c["t0"] + 0.25, lambda q: q))
                cc = cv.c; yc = (PY0 + PY1) / 2; cc.save(); cc.translate(CX, yc); cc.scale(sc, sc); cc.translate(-CX, -yc)
                draw_card(cv, c, t, x); cc.restore()
        draw_sources(cv, S, T, t)
        out = cv.out().astype(np.float32)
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
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 54
                    ws = txt.split(); lines = [txt]
                    if cv.tw(txt, sz) > 780 and len(ws) > 1:
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = 36 + 60 * len(lines); yc = 1402
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.8 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * 60, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    # ---------------------------------------------------------------- sound
    ev = [(f["t0"] - 0.15, "whoosh", -32) for f in FT[1:]]
    for c in CARDS:
        ev.append((c["t0"], "pop", -28))
        if c["kind"] == "country": ev += [(c["_fill"] + 0.09 * j, "tick", -30) for j in range(len(c["cells"]))]
        if c["kind"] == "checks": ev += [(r["t"], "thud", -26) for r in c["_rows"]]
        if c.get("gold"): ev.append((c["_fill"] + 0.09 * len(c["cells"]) + 0.1, "ding", -24))
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
