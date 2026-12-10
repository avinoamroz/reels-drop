"""scatter_flags (@noamroz__, "two-axis flag chart", Noam 10 Dec 2026): a business style 2x2 scatter on the full canvas.
X axis and Y axis are two real measures (e.g. Freedom House score vs GDP per person). Every country is a round flag
icon WITH ITS NAME next to it (Noam's labelling rule: not everyone knows the flags). Honest axes: linear, fixed ranges
from the spec, ticks labelled, the quadrant split lines are named (e.g. "World average"), a missing value never drops a
country: it sits in a "No data" lane under the X axis (missing X: in a lane at the right).

Frame 0: "Israel Facts" mark, the hook in the top band over EMPTY axes with the four quadrant labels. Flags drop in
by group (the first group by about 1.5 s), each flag a small white dot at its exact value plus the round flag (nudged
apart with a thin leader line where flags would overlap), name pill beside it. Focus beats dim the rest and ring the
named flags; a "club" draws a dashed ellipse with a tag round a set of flags (Israel + the benchmarks); the camera can
zoom on a point (positions zoom, flag and text sizes stay readable); end card (balance line + optional debate line);
connect-the-dots overlay joins chosen flags with sky lines and yellow dots ("We connect the dots." + follow pill); the
flags lift off ("exit") so the last frame is the empty chart again, which dissolves into frame 0 (circular).

data keys (anchors as everywhere: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  x, y      {label, min, max, ticks: [..], tick_fmt: "{:,.0f}" | "k$" | "{:.0f}%", split, split_label, src}
            src = the small source + year label for that axis (both always on screen with the chart)
  quads     {tr, tl, br, bl}  quadrant names (top right, top left, bottom right, bottom left)
  points    [{code, name, x, y, flag, hl, note}]  name may use | for two lines; x or y null = "no data" lane;
            flag = 2 letter code (SY is drawn as the current Syrian flag), hl = yellow ring once landed
  groups    [{at, codes: [..], step: 0.09}]  drop-in order (codes not in any group drop with the last group)
  cams      [{at, x, y, z, dur}]  camera target in DATA units, z = zoom (1 = whole chart)
  focus     [{at, until, codes, tag, tag_at}]  dims the others, sky rings on these; tag = a pill near them
  club      [{at, until, codes, label}]  dashed yellow ellipse round these flags with a label pill
  end       (spec top level) {at, until, balance, balance2}  card over the dimmed chart
  dots      {at, until, codes: [..], text, follow, text_at}  connect-the-dots overlay over the dimmed chart
  exit      anchor: flags lift off and fade (do it on the last line so the reel loops into the empty axes)
  box       [x0, y0, x1, y1] chart box (default 175, 580, 1010, 1260); hook_y (395), title_y (395), subs_y (1612)
  nodata    "No data" lane label
  brand     "Israel Facts" ("" = none)
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
from PIL import Image, ImageDraw, ImageFont

LAB = "#C9D6EA"; DARK = "#0B1730"; GRID = "#2C4A7A"; QTXT = "#7F9CC6"
R0 = 29            # flag radius at zoom 1 (58 px across)
_FL = {}


def _star5(cv, x, y, r, col, a):
    c = cv.c; c.new_path()
    for k in range(10):
        ang = -math.pi / 2 + k * math.pi / 5; rr = r if k % 2 == 0 else r * 0.4
        (c.move_to if k == 0 else c.line_to)(x + rr * math.cos(ang), y + rr * math.sin(ang))
    c.close_path(); cv.col(col, a); c.fill()


def round_flag(code, D=128):
    """RGBA uint8 DxD round flag. Noto emoji flag (wave edges trimmed) squeezed into a square and masked round;
    SY drawn by hand as the current Syrian flag (green, white, black, three red stars)."""
    code = code.upper()
    if code in _FL: return _FL[code]
    if code == "GREY":
        # territory, not a state (Noam 10 Dec 04:36): plain slate disc with a white ring, no flag
        yy, xx = np.mgrid[0:D, 0:D]; r = np.sqrt((xx - D / 2 + .5) ** 2 + (yy - D / 2 + .5) ** 2)
        a = np.zeros((D, D, 4), np.float32); a[..., 0:3] = (120, 132, 150)
        ring = (r > D / 2 - 12) & (r <= D / 2 - 1); a[ring, 0:3] = 255
        a[..., 3] = 255 * np.clip(D / 2 - 1 - r, 0, 1)
        _FL[code] = a.astype(np.uint8); return _FL[code]
    if code == "SY":
        import cairo
        sf = cairo.ImageSurface(cairo.FORMAT_ARGB32, D, D); c = cairo.Context(sf)
        for k, col in enumerate(((0, .478, .239), (1, 1, 1), (0, 0, 0))):
            c.set_source_rgb(*col); c.rectangle(0, k * D / 3, D, D / 3 + 1); c.fill()
        for k in (-1, 0, 1):
            c.new_path()
            for j in range(10):
                ang = -math.pi / 2 + j * math.pi / 5; rr = D * 0.085 if j % 2 == 0 else D * 0.034
                (c.move_to if j == 0 else c.line_to)(D / 2 + k * D * 0.25 + rr * math.cos(ang), D / 2 + rr * math.sin(ang))
            c.close_path(); c.set_source_rgb(.808, .067, .149); c.fill()
        sf.flush(); b = np.ndarray((D, D, 4), np.uint8, sf.get_data()).copy()
        a = b[..., [2, 1, 0, 3]].astype(np.float32)
    else:
        f = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf", 109)
        ch = "".join(chr(0x1F1E6 + ord(x) - 65) for x in code)
        im = Image.new("RGBA", (136, 128), (0, 0, 0, 0)); ImageDraw.Draw(im).text((0, 0), ch, font=f, embedded_color=True)
        e = np.asarray(im); ys, xs = np.where(e[..., 3] > 200)
        if len(xs) == 0: e = np.zeros((128, 136, 4), np.uint8); ys, xs = np.array([0, 127]), np.array([0, 135])
        y0, y1, x0, x1 = ys.min() + 7, ys.max() - 6, xs.min() + 5, xs.max() - 4
        a = cv2.resize(e[y0:y1, x0:x1], (D, D), interpolation=cv2.INTER_AREA).astype(np.float32)
    yy, xx = np.mgrid[0:D, 0:D]; r = np.sqrt((xx - D / 2 + .5) ** 2 + (yy - D / 2 + .5) ** 2)
    a[..., 3] = 255 * np.clip(D / 2 - 1 - r, 0, 1) * (a[..., 3] / 255 > -1)
    _FL[code] = a.astype(np.uint8); return _FL[code]


def run(S):
    D = S["data"]; work = workdir(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    X, Y = D["x"], D["y"]; Q = D.get("quads") or {}
    BX0, BY0, BX1, BY1 = D.get("box", [185, 560, 1040, 1320]); BW, BH = BX1 - BX0, BY1 - BY0
    HY = D.get("hook_y", 395); TY = D.get("title_y", 395); SUBY = D.get("subs_y", 1650)
    LANE_Y = BY1 + 128; BRAND = D.get("brand", "Israel Facts")

    def fx(v): return BX0 + (v - X["min"]) / (X["max"] - X["min"]) * BW
    def fy(v): return BY1 - (v - Y["min"]) / (Y["max"] - Y["min"]) * BH

    # ---------------------------------------------------------------- points, groups
    P = []
    for p in D["points"]:
        q = dict(p); q["nod"] = p.get("y") is None or p.get("x") is None
        P.append(q)
    order = []
    GR = [dict(g, t0=A(g["at"])) for g in D.get("groups", [])]
    seen = set()
    for g in GR:
        for k, c in enumerate(g["codes"]):
            for p in P:
                if p["code"] == c and c not in seen:
                    p["t0"] = g["t0"] + k * float(g.get("step", 0.09)); seen.add(c); order.append(c)
    last = GR[-1]["t0"] if GR else 1.2
    for k, p in enumerate(P):
        if p["code"] not in seen: p["t0"] = last + 0.09 * k
    BY = {p["code"]: p for p in P}

    # exact anchor (zoom 1, px) + lane positions for "no data"
    nod = [p for p in P if p["nod"]]
    for p in P:
        if not p["nod"]: p["ax"], p["ay"] = fx(p["x"]), fy(p["y"])
    # lane: at their own x when known and few; else left to right by name width (names to the right of the flags)
    SEQ = any(p.get("x") is None for p in nod) or len(nod) >= 2
    if SEQ:
        tmp0 = Canvas(BG.copy()); ws_ = [tmp0.tw(p["name"].split("|")[0], 36) + 26 for p in nod]
        need = sum(2 * R0 + 12 + w for w in ws_); gap = max(6.0, (1060 - 20 - need) / max(1, len(nod)))
        x_ = 20 + R0 + gap / 2
        for p, w in zip(nod, ws_): p["ax"] = x_; x_ += 2 * R0 + 12 + w + gap
    else:
        for p in nod: p["ax"] = fx(p["x"])
    for p in nod: p["ay"] = LANE_Y

    # relax flags apart (zoom 1); thin leader from the exact dot where a flag had to move
    pos = {p["code"]: np.array([p["ax"], p["ay"]], float) for p in P}
    for it in range(400):
        for i, a in enumerate(P):
            for b in P[i + 1:]:
                if a["nod"] != b["nod"]: continue
                d = pos[b["code"]] - pos[a["code"]]; n = np.hypot(*d) + 1e-6; m = 2 * R0 + 8
                if n < m:
                    push = (m - n) / 2 * d / n
                    if n < 1e-3: push = np.array([0.0, m / 2])
                    pos[a["code"]] -= push; pos[b["code"]] += push
        for p in P:
            pos[p["code"]] += 0.06 * (np.array([p["ax"], p["ay"]]) - pos[p["code"]])
            if p["nod"]: pos[p["code"]][1] = p["ay"]
    for p in P: p["fx_"], p["fy_"] = pos[p["code"]]

    # name pill placement (zoom 1): try 8 spots, least overlap with flags, other pills and the box edge
    tmp = Canvas(BG.copy()); LS = 36
    def lab_size(p):
        ls = p["name"].split("|"); w = max(tmp.tw(x, LS) for x in ls) + 26; h = 46 * len(ls) + 6; return ls, w, h
    def ov(r1, r2):
        return max(0, min(r1[2], r2[2]) - max(r1[0], r2[0])) * max(0, min(r1[3], r2[3]) - max(r1[1], r2[1]))
    placed = []
    flag_boxes = [(p["fx_"] - R0, p["fy_"] - R0, p["fx_"] + R0, p["fy_"] + R0) for p in P]
    for p in sorted(P, key=lambda p: (not p.get("hl"), p["nod"])):
        ls, w, h = lab_size(p); x, y = p["fx_"], p["fy_"]; g = R0 + 8
        cands = [(x + g, y - h / 2), (x - g - w, y - h / 2), (x - w / 2, y - g - h), (x - w / 2, y + g),
                 (x + g * 0.75, y - g * 0.75 - h), (x - g * 0.75 - w, y - g * 0.75 - h), (x + g * 0.75, y + g * 0.75), (x - g * 0.75 - w, y + g * 0.75)]
        best = None
        if p["nod"] and SEQ: cands = cands[:1]
        for k, (lx, ly) in enumerate(cands):
            r = (lx, ly, lx + w, ly + h)
            sc = sum(ov(r, fb) for fb in flag_boxes) * 2 + sum(ov(r, q) for q in placed) * 3 + k * 40
            lim = (BX0 - 150, BY0 - 20, 1070, BY1 + 30) if not p["nod"] else (10, LANE_Y - 80, 1070, LANE_Y + 80)
            sc += 50 * (max(0, lim[0] - r[0]) + max(0, r[2] - lim[2]) + max(0, lim[1] - r[1]) + max(0, r[3] - lim[3])) * h
            if best is None or sc < best[0]: best = (sc, r)
        placed.append(best[1]); p["lab"] = (best[1][0] - x, best[1][1] - y, w, h, ls)
        r = best[1]; p["crowd"] = sum(ov(r, fb) for fb in flag_boxes) + sum(ov(r, q) for q in placed[:-1]) > 0.04 * w * h

    # ---------------------------------------------------------------- camera
    CAMS = [dict(c, t0=A(c["at"])) for c in D.get("cams", [])]
    C0 = ((BX0 + BX1) / 2, (BY0 + BY1) / 2, 1.0)
    def cam(t):
        cur = C0
        for c in CAMS:
            tgt = (fx(c["x"]) if "x" in c else C0[0], fy(c["y"]) if "y" in c else C0[1], float(c.get("z", 1)))
            if c.get("z", 1) == 1 and "x" not in c: tgt = C0
            u = seg(t, c["t0"], c["t0"] + float(c.get("dur", 1.2)))
            if u <= 0: break
            cur = tuple(cur[i] + (tgt[i] - cur[i]) * u for i in range(3))
        return cur
    def tr(px, py, cm):
        cx, cy, z = cm
        # keep the view inside the chart: the target can't pull an edge past the box
        hw, hh = BW / 2 / z, BH / 2 / z
        cx = min(max(cx, BX0 + hw), BX1 - hw) if z > 1 else (BX0 + BX1) / 2
        cy = min(max(cy, BY0 + hh), BY1 - hh) if z > 1 else (BY0 + BY1) / 2
        return (BX0 + BX1) / 2 + (px - cx) * z, (BY0 + BY1) / 2 + (py - cy) * z

    FOC = [dict(f, t0=A(f["at"]), t1=A(f.get("until"), T.END - 0.6)) for f in D.get("focus", [])]
    CLB = [dict(f, t0=A(f["at"]), t1=A(f.get("until"), T.END - 0.6)) for f in D.get("club", [])]
    E = S.get("end") or {}; E0 = A(E.get("at"), T.END + 9) if E else T.END + 9; E1 = A(E.get("until"), E0 + 4) if E else 0
    DT = D.get("dots"); DT0 = A(DT["at"]) if DT else T.END + 9; DT1 = A(DT.get("until"), T.END - 0.6) if DT else 0
    EX = A(D.get("exit"), T.END + 9)
    cards = screen_cards(S, T); CH = sub_chunks(T, S.get("subs_replace")); hook_img = HK.make(S["_hook"], size=112)

    def fmt(ax, v):
        f = ax.get("tick_fmt", "{:,.0f}")
        if f == "k$": return "$0" if v == 0 else f"${v / 1000:,.0f}k"
        return f.format(v)

    def focus_of(code, t):
        g, any_ = 0.0, 0.0
        for f in FOC:
            w_ = win(t, f["t0"], f["t1"], 0.3, 0.3)
            if w_ <= 0: continue
            any_ = max(any_, w_)
            if code in f["codes"]: g = max(g, w_)
        return g, any_

    # ---------------------------------------------------------------- draw
    def axes(cv, t, cm, dim):
        z = cm[2]; a = 1 - 0.5 * dim
        cv.rrect(BX0, BY0, BW, BH, 18, "#0E2147", 0.55 * a, stroke=GRID, lw=2, sa=0.9 * a)
        c = cv.c; c.save(); c.rectangle(BX0, BY0, BW, BH); c.clip()
        for v in X.get("ticks", []):
            x, _ = tr(fx(v), BY0, cm)
            if BX0 - 1 <= x <= BX1 + 1: cv.line([(x, BY0), (x, BY1)], GRID, 2, 0.6 * a)
        for v in Y.get("ticks", []):
            _, y = tr(BX0, fy(v), cm)
            if BY0 - 1 <= y <= BY1 + 1: cv.line([(BX0, y), (BX1, y)], GRID, 2, 0.6 * a)
        # quadrant split lines + their labels
        sx, sy = tr(fx(X["split"]), fy(Y["split"]), cm)
        cv.line([(sx, BY0), (sx, BY1)], SKY, 3, 0.75 * a, dash=[16, 12]); cv.line([(BX0, sy), (BX1, sy)], SKY, 3, 0.75 * a, dash=[16, 12])
        # quadrant names, in the corners of each quadrant
        qa = a * (1 - 0.6 * max(focus_of(None, t)[1], 0))
        for key, (qx, qy, al) in dict(tl=(BX0 + 20, BY0 + 34, "l"), tr=(BX1 - 20, BY0 + 34, "r"),
                                      bl=(BX0 + 20, BY1 - 34, "l"), br=(BX1 - 20, BY1 - 34, "r")).items():
            if not Q.get(key): continue
            if key in ("tr", "br"): qx = max(qx, sx + 20 + cv.tw(Q[key], 40)) if al == "r" else qx
            if key in ("tl", "tr"): qy = qy if qy < sy - 30 else BY0 + 34
            cv.text(Q[key], qx, qy, 40, "#9DB8E0", 0.85 * qa, align=al, maxw=BW / 2 - 30, minsz=36, shadow=False)
        if Y.get("split_label"):
            cv.text(Y["split_label"], BX1 - 16, sy - 24, 36, SKY, 0.95 * a, align="r", maxw=BW / 2, shadow=True)
        c.restore()
        # tick labels outside the box
        for v in X.get("ticks", []):
            x, _ = tr(fx(v), BY0, cm)
            if BX0 - 2 <= x <= BX1 + 2: cv.text(fmt(X, v), x, BY1 + 34, 38, LAB, a, bold=False, maxw=200)
        for v in Y.get("ticks", []):
            _, y = tr(BX0, fy(v), cm)
            if BY0 - 2 <= y <= BY1 + 2: cv.text(fmt(Y, v), BX0 - 14, y, 38, LAB, a, bold=False, align="r", maxw=170)
        cv.text(X["label"], (BX0 + BX1) / 2, BY1 + 86, 44, WHITE, a, maxw=BW + 120, minsz=36)
        c.save(); c.translate(40, (BY0 + BY1) / 2); c.rotate(-math.pi / 2)
        cv.text(Y["label"], 0, 0, 44, WHITE, a, maxw=BH, minsz=36); c.restore()
        if nod:
            if SEQ:
                cv.text(D.get("nodata", "No data") + ":", 24, BY1 + 86, 38, "#8FA3C0", a, align="l", bold=False, maxw=240)
                cv.line([(20, LANE_Y), (1060, LANE_Y)], "#3A527A", 2, 0.8 * a, dash=[6, 10])
            else:
                cv.text(D.get("nodata", "No data"), 30, LANE_Y, 38, "#8FA3C0", a, align="l", bold=False, maxw=200)
                cv.line([(30 + cv.tw(D.get("nodata", "No data"), 38, False) + 16, LANE_Y), (1050, LANE_Y)], "#3A527A", 2, 0.8 * a, dash=[6, 10])
        # axis sources, small, always with the chart
        sy0 = LANE_Y + 62 if nod else BY1 + 128
        for k, s in enumerate([s for s in (X.get("src"), Y.get("src")) if s]):
            cv.text(s, 540, sy0 + k * 44, 36, "#AFC0DA", a, bold=False, maxw=1040, minsz=36)

    def flag_at(p, t, cm):
        """screen pos of the flag, its exact dot, alpha, scale"""
        if t < p["t0"]: return None
        u = (t - p["t0"]) / 0.55
        drop = (1 - eout(min(1, u))) * -320
        ea = 1.0
        if t > EX:
            v = (t - EX - 0.05 * (hash(p["code"]) % 7)) / 0.5
            drop += -420 * ease(max(0, v)); ea = 1 - seg(t, EX, EX + 0.55)
        z = cm[2]
        ax, ay = tr(p["ax"], p["ay"], cm) if not p["nod"] else (p["ax"], p["ay"])
        dx, dy = (p["fx_"] - p["ax"]), (p["fy_"] - p["ay"])
        fx_, fy_ = ax + dx, ay + dy + drop
        s = 1 + 0.3 * (z - 1)
        return fx_, fy_, ax, ay, min(1, u * 2.5) * ea, s, WG.pop_s(t, p["t0"] + 0.35)

    def flags(cv, t, cm, dim):
        c = cv.c
        res = {}
        for p in P:
            r_ = flag_at(p, t, cm)
            if r_: res[p["code"]] = r_
        # clubs (behind flags)
        for cl in CLB:
            a = win(t, cl["t0"], cl["t1"], 0.35, 0.3) * (1 - dim)
            pts = [res[c_][:2] for c_ in cl["codes"] if c_ in res]
            if a <= 0.01 or not pts: continue
            xs = [x for x, _ in pts]; ys = [y for _, y in pts]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            rx, ry = (max(xs) - min(xs)) / 2 + 95, (max(ys) - min(ys)) / 2 + 85
            u = seg(t, cl["t0"], cl["t0"] + 0.7)
            c.save(); c.translate(cx, cy); c.scale(rx, ry); c.new_path(); c.arc(0, 0, 1, -math.pi / 2, -math.pi / 2 + 2 * math.pi * u); c.restore()
            cv.col(YEL, 0.9 * a); c.set_line_width(5); c.set_dash([18, 12]); c.stroke(); c.set_dash([]); c.new_path()
            c.save(); c.translate(cx, cy); c.scale(rx, ry); c.new_path(); c.arc(0, 0, 1, 0, 2 * math.pi); c.restore()
            cv.col(YEL, 0.07 * a); c.fill(); c.new_path()
            if cl.get("label"):
                la = a * seg(t, cl["t0"] + 0.4, cl["t0"] + 0.8); txt = cl["label"]
                w = min(1000, cv.tw(txt.replace("*", ""), 46) + 50); ly = max(BY0 + 40, cy - ry - 40)
                lx = min(max(cx, w / 2 + 20), W - w / 2 - 20)
                cv.rrect(lx - w / 2, ly - 36, w, 72, 36, YEL, 0.95 * la); cv.text(txt.replace("*", ""), lx, ly, 46, DARK, la, maxw=w - 30, shadow=False)
        zc = cm[2]; mg = max(0.0, 1 - (zc - 1) / 0.35)
        pills = []
        for p in P:
            if p["code"] not in res: continue
            fx_, fy_, ax, ay, a, s, lp = res[p["code"]]
            clip = not p["nod"] and mg < 1
            if clip:
                c.save(); c.rectangle(BX0 - 160 * mg, BY0 - 60 * mg, BW + 200 * mg, BH + 90 * mg); c.clip()
            g, anyf = focus_of(p["code"], t)
            da = a * (1 - 0.72 * anyf * (1 - g)) * (1 - 0.65 * dim)
            if da <= 0.01: continue
            R = R0 * s
            if not p["nod"] and np.hypot(fx_ - ax, fy_ - ay) > 10 and t > p["t0"] + 0.4:
                cv.line([(ax, ay), (fx_, fy_)], "#DDE7F5", 2.5, 0.7 * da)
            if not p["nod"]: cv.circ(ax, ay, 6.5, WHITE, da * min(1, (t - p["t0"]) * 3), stroke=DARK, lw=2)
            if g > 0.01:
                pr = (t * 1.1) % 1.0
                cv.circ(fx_, fy_, R + 10 + 14 * pr, None, 1, stroke=SKY, lw=4 * (1 - pr) * g)
                cv.circ(fx_, fy_, R + 9, SKY, 0.35 * g * da)
            if p.get("hl") and lp > 0:
                cv.circ(fx_, fy_, R + 8, YEL, da)
            cv.circ(fx_, fy_, R + 3.5, WHITE, da)
            cv.image(round_flag(p["flag"]), fx_, fy_, 2 * R / 128, da)
            # name pill: always unless crowded; crowded names show as a callout when the flag lands, in focus, in a club
            la = da * min(1, lp)
            if p.get("crowd") and not p.get("hl"):
                inclub = max([win(t, cl["t0"], cl["t1"], 0.3, 0.3) for cl in CLB if p["code"] in cl["codes"]] + [0])
                la *= max(win(t, p["t0"] + 0.3, p["t0"] + 2.6, 0.2, 0.35), g, inclub)
            if la > 0.01: pills.append((p, fx_, fy_, s, la, clip))
            if clip: c.restore()
        # name pills on top of every flag (a later flag never hides a name); callouts (crowded) last
        for p, fx_, fy_, s, la, clip in sorted(pills, key=lambda x: (bool(x[0].get("crowd")) and not x[0].get("hl"), bool(x[0].get("hl")))):
            if clip:
                c.save(); c.rectangle(BX0 - 160 * mg, BY0 - 60 * mg, BW + 200 * mg, BH + 90 * mg); c.clip()
            ox, oy, w, h, ls = p["lab"]
            sc = s if s > 1 else 1
            lx, ly = fx_ + ox * sc, fy_ + oy * sc
            if clip and (lx < BX0 + 4 or lx + w > BX1 - 4 or ly < BY0 + 4 or ly + h > BY1 - 4):
                c.restore(); continue          # zoomed in: a name the box edge would cut is left out
            hl = p.get("hl")
            cv.rrect(lx, ly, w, h, 20, YEL if hl else DARK, (0.95 if hl else 0.85) * la, stroke=None if hl else "#4A6590", lw=1.5, sa=0.8 * la)
            for k, txt in enumerate(ls):
                cv.text(txt, lx + w / 2, ly + 26 + 46 * k, LS, DARK if hl else WHITE, la, maxw=w - 16, shadow=False)
            if clip: c.restore()
        # focus tags
        for f in FOC:
            if not f.get("tag"): continue
            ta = win(t, A(f.get("tag_at"), f["t0"] + 0.3), f["t1"], 0.3, 0.3) * (1 - dim)
            pts = [res[c_][:2] for c_ in f["codes"] if c_ in res]
            if ta <= 0.01 or not pts: continue
            cx = sum(x for x, _ in pts) / len(pts); cy = min(y for _, y in pts) - 110
            txt = f["tag"]; w = min(1000, cv.tw(txt.replace("*", ""), 48) + 54)
            cx = min(max(cx, w / 2 + 20), W - w / 2 - 20); cy = min(max(cy, BY0 + 46), BY1 - 46)
            cv.rrect(cx - w / 2, cy - 38, w, 76, 38, SKY, 0.95 * ta); cv.text(txt.replace("*", ""), cx, cy, 48, WHITE, ta, maxw=w - 30, shadow=False)
        return res

    def dots(cv, t, res):
        if not DT: return
        a = win(t, DT0, DT1, 0.3, 0.3)
        if a <= 0.01: return
        cds = [c_ for c_ in DT["codes"] if c_ in res]; n = len(cds)
        span = max(0.8, min(2.0, (DT1 - DT0) * 0.45))
        tk = [DT0 + 0.15 + span * k / max(1, n - 1) for k in range(n)]
        pts = [res[c_][:2] for c_ in cds]
        for j in range(1, n):
            u = seg(t, tk[j] - 0.12, tk[j] + 0.12)
            if u <= 0: continue
            (x0, y0), (x1, y1) = pts[j - 1], pts[j]
            cv.line([(x0, y0), (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)], SKY, 8, 0.95 * a)
        for j, (x, y) in enumerate(pts):
            if t < tk[j]: continue
            r = 17 * WG.pop_s(t, tk[j]); cv.circ(x, y, r + 14, YEL, 0.2 * a); cv.circ(x, y, r, YEL, a)
        ta = a * seg(t, A(DT.get("text_at"), tk[-1] + 0.2), A(DT.get("text_at"), tk[-1] + 0.2) + 0.35)
        if ta > 0.01:
            WG.title(cv, DT.get("text", "We connect the *dots.*"), TY - 20, ta, 84)
            txt = DT.get("follow", "Follow *@noamroz__*"); w = min(980, cv.tw(txt.replace("*", ""), 64) + 110)
            cv.rrect(540 - w / 2, TY + 70, w, 110, 55, SKY, ta); WG.title(cv, txt, TY + 125, ta, 64, col=DARK)

    def end_card(cv, t):
        if not E: return 0.0
        a = win(t, E0 - 0.1, E1, 0.35, 0.3)
        if a <= 0.01: return 0.0
        y = E.get("y", 920)
        WG.panel(cv, 40, y - 230, 1000, 460 if E.get("balance2") else 300, a)
        WG.title(cv, E["balance"], y - 120, a, 64, maxw=920)
        if E.get("balance2"):
            t2 = A(E.get("balance2_at"), E0 + 0.8); WG.title(cv, E["balance2"], y + 90, a * seg(t, t2 - 0.1, t2 + 0.3), 60, col=YEL, maxw=920)
        return a

    def frame(t):
        base = bars_moving_bg(t, 8)
        cv = Canvas(base); cm = cam(t)
        ea = win(t, E0 - 0.1, E1, 0.35, 0.3) if E else 0
        dd = win(t, DT0, DT1, 0.3, 0.3) if DT else 0
        dim = max(ea, dd * 0.75)
        axes(cv, t, cm, dim)
        res = flags(cv, t, cm, dim)
        if BRAND: WG_brand(cv, BRAND)
        for txt, t0, t1, yy, ss in cards:
            a = win(t, t0 - 0.1, t1, 0.3, 0.3) * (1 - dd)
            if a > 0.01: WG.title(cv, txt.replace("|", " "), yy or TY, a, ss or 72, maxw=1000)
        end_card(cv, t); dots(cv, t, res)
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, T.E(0), HY, 1.0)
        c2 = Canvas(out); draw_subs(c2, CH, t, SUBY); return np.clip(c2.out(), 0, 255).astype(np.uint8)

    def WG_brand(cv, txt):
        w = cv.tw(txt, 38) + 56
        cv.rrect(70, 196, w, 64, 32, "#0B1730", 0.8, stroke=SKY, lw=2, sa=0.7)
        cv.circ(70 + 30, 228, 9, YEL, 1.0); cv.text(txt, 70 + 50, 228, 38, WHITE, 1.0, maxw=w, align="l", shadow=False)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(0.05, "whoosh", -30)] + [(p["t0"] + 0.45, "pop", -30) for p in P]
    ev += [(f["t0"], "whoosh", -34) for f in FOC] + [(c["t0"], "ding", -30) for c in CLB] + [(c["t0"], "whoosh", -32) for c in CAMS]
    if DT: ev += [(DT0 + 0.15, "tick", -26)]
    if D.get("exit") is not None: ev += [(EX, "whoosh", -30)]
    for p in P:
        if p.get("hl"): ev.append((p["t0"] + 0.45, "ding", -26))
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    table = [dict(name=p["name"].replace("|", " "), x=p.get("x"), y=p.get("y"), note=p.get("note")) for p in P]
    return dict(voice=J["voice"], mix=aud, points=table, x_axis=X.get("src"), y_axis=Y.get("src"))
