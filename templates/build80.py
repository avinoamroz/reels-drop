"""build80: "Building Israel in 80 years" (26 Dec 2026). One reel per system (water, Hebrew, electricity, money, army).
A close, dark satellite map of Israel (journey.Geo) on which the system draws itself: glowing pipes with flowing water, or
dots that multiply, plus full-bleed real photos between the map beats. Series strip on top (5 steps, the current one lit),
one big number zone, source label, subtitles, a comment card, and a loop back to frame 0.

Safe layout (enforced): strip y 285 | head y 380 to 540 | visual | big number y 1050 to 1215 | source 1290 | subtitles 1405.

data keys (times are anchors, see common.Timing):
  strip    {steps: [emoji, ...], lit: 0}
  cam0     [lon, lat, k]    cams [{at, cam, dur}]
  photos   [{at, until, src, credit, focus: [x, y], zoom: [z0, z1], crop: [x0, y0, x1, y1], dim, fit: "portrait"}]
  heads    [{at, until, text, size, y}]          big top line, *word* yellow, "|" = second line
  bigs     [{at, until, value, from, fmt, suffix, prefix, label, dur}]
  routes   [{pts, at, until, dur, col, w, speed, rev_at}]     glowing pipe drawn over dur, dashes flow along it; at rev_at the flow turns round
  nodes    [{lon, lat, at, until, label, dx, dy, col, r, big}]
  lake     [[anchor, level], ...]                 Sea of Galilee fill 0 to 1
  sea      {at, until}                            the Mediterranean coast glows
  dots     {steps: [[anchor, count], ...], unit, points: [[lon, lat, weight, spread]], until}
  rows     {at, until, items: [{label, value, txt, col}], vmax}        bars
  words    [{at, until, emoji, en, he}]           word cards over a photo
  comment  {at, until, word, tease}
  stickers [{at, until, emoji, x, y, size}]       emoji on top of a photo
  (lines) sub_he  Hebrew subtitles, see he_chunks
  loop_at  anchor: everything resets to the frame 0 state
"""
import os, re, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
import common as CM
from common import _draw_subs
import journey as JN

CYAN, ICE = "#35C3FF", "#D9F6FF"
CX = 490


class BrightGeo(JN.Geo):
    """the journey map, brighter: blue sea, sunlit gold for the whole land of Israel, Judea and Samaria (West Bank) and Gaza a
    slightly different shade, Green Line in green, neighbours dimmed; no inner helper lines"""
    def render(s, cam):
        M = s.view(cam); inv = np.linalg.inv(M); mt = JN.mt; k = cam[2]; HX = JN._hexf
        c = mt.apply(inv, np.array([[-40, -40], [W + 40, -40], [-40, H + 40], [W + 40, H + 40]], float)); vb = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
        Tg = np.array([[JN.TRES, 0, JN.TX0], [0, -JN.TRES, JN.TY1], [0, 0, 1.0]]); Td = np.array([[JN.DRES, 0, 0], [0, -JN.DRES, 0], [0, 0, 1.0]])
        aff = lambda T_, X, **q: cv2.warpAffine(X, (M @ T_)[:2].astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, **q).astype(np.float32)
        rel = 1 + (aff(Td, JN.DET, borderMode=cv2.BORDER_REFLECT_101)[..., None] - 128) / 128 * 0.26
        land = aff(Tg, JN.TEX, borderMode=cv2.BORDER_CONSTANT, borderValue=JN.TEX_AVG)
        full = np.array([255.0]); ms, mi, mt_ = (np.zeros((H, W), np.uint8) for _ in range(3))
        for code in s.m.world:
            if code not in ("ISR", "PSE"): mt.fill(ms, M, s.shape[code], full, 1.0, vb)
        mt.fill(mi, M, s.m.isr, full, 1.0, vb); mt.fill(mi, M, s.m.golan, full, 1.0, vb); mt.fill(mt_, M, s.m.terr, full, 1.0, vb); mt.fill(ms, M, s.m.sinai, full, 1.0, vb)
        allm = np.maximum(np.maximum(ms, mi), mt_); small = cv2.resize(allm, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        glow = np.exp(-cv2.resize(cv2.distanceTransform(255 - small, cv2.DIST_L2, 5), (W, H)) * 4 / 90.0)[..., None]
        img = HX("0B3358") * (1 - glow * 0.8) + HX("2C86B8") * glow * 0.8
        m = lambda x: (x.astype(np.float32) / 255)[..., None]
        img = img * (1 - m(allm)) + (land * 0.75 + HX("3A3F45") * 0.25) * m(allm)
        img = img * (1 - m(mi)) + (HX("DDB25A") * 0.78 + land * 0.35) * rel * m(mi)
        img = img * (1 - m(mt_)) + (HX("B88F52") * 0.78 + land * 0.32) * rel * m(mt_)
        cv = np.clip(img, 0, 255).astype(np.uint8)
        mt.fill(cv, M, s.m.isr, HX("DDB25A"), 0.0, vb, outline=HX("FFF0C2"), lw=max(2, min(k / 60, 4)), oalpha=0.85)
        mt.fill(cv, M, s.m.terr, HX("B88F52"), 0.0, vb, outline=HX("2FAE6B"), lw=max(2.5, min(k / 40, 5)), oalpha=1.0)
        return cv.astype(np.float32) * MAPSH, M


_y = np.arange(H, dtype=np.float32)[:, None, None]
MAPSH = 1 - 0.55 * np.clip(1 - _y / 620, 0, 1) ** 0.8 - 0.55 * np.clip((_y - 1120) / 420, 0, 1)


def rich(cv, txt, cy, sz, a, hl=YEL, maxw=850):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1]); cv.rich(parts, CX, cy, sz, a, maxw)


def fmtv(v, f):
    if f == "M1": return f"{v:,.1f}"
    return f"{v:,.0f}"


def he_chunks(S, T):
    """Hebrew subtitles: a line's "sub_he" is a list with one text per English sentence (null = the previous text stays on);
    "|" splits a sentence's text into parts shown one after the other, by the share of English words"""
    out = []
    for i, L in enumerate(S["lines"]):
        if not L.get("sub_he"): continue
        sents, cur = [], []
        for w in T.L[i]["words"]:
            cur.append(w)
            if re.search(r"[.?!]$", w["w"]): sents.append(cur); cur = []
        if cur: sents.append(cur)
        if len(sents) != len(L["sub_he"]): raise ValueError(f"line {i}: {len(sents)} English sentences, {len(L['sub_he'])} Hebrew texts")
        for ws, he in zip(sents, L["sub_he"]):
            if he is None: out[-1][2] = ws[-1]["t1"]; continue
            parts = he.split("|"); n = len(parts); tot = sum(len(p) for p in parts); c = 0; cuts = [0]
            for p in parts[:-1]: c += len(p); cuts.append(max(cuts[-1] + 1, round(len(ws) * c / tot)))
            cuts.append(len(ws))
            for j, p in enumerate(parts): out.append([p.strip(), ws[cuts[j]]["t0"], ws[cuts[j + 1] - 1]["t1"]])
    for a, b in zip(out, out[1:]): a[2] = min(b[1] - 0.02, a[2] + 0.5)
    if out: out[-1][2] += 0.4
    return out


def draw_he(cv, HEB, t, y=1460):
    for txt, a, b in HEB:
        if a - 0.05 <= t <= b:
            al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 50; im = hebrew_img(txt, sz)
            while im.shape[1] > SAFE["w"] - 30 and sz > 38: sz -= 2; im = hebrew_img(txt, sz)
            w = min(SAFE["w"], im.shape[1] + 44)
            cv.rrect(SAFE["cx"] - w / 2, y - 36, w, 72, 22, "#0B1730", 0.82 * al)
            cv.image(im, SAFE["cx"], y, 1.0, al); lay_img(im, SAFE["cx"], y, 1.0, al, txt); return


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.3)); A = T.at; END = T.END
    G = BrightGeo(); LOOP = A(D.get("loop_at"), END + 9)
    def per(it): return A(it.get("at"), 0.0), A(it.get("until"), LOOP)
    KEYS = sorted([(A(c["at"]), float(c.get("dur", 1.3)), c["cam"]) for c in D.get("cams", [])], key=lambda x: x[0])
    PH = []
    for p in D.get("photos", []):
        im = cv2.imread(os.path.join(REPO, p["src"])); assert im is not None, p["src"]
        t0, t1 = per(p); fit = p.get("fit"); h, w = im.shape[:2]
        if p.get("crop"): a_, b_, c_, d_ = p["crop"]; im = im[int(b_ * h):int(d_ * h), int(a_ * w):int(c_ * w)]; h, w = im.shape[:2]      # crop: fractions x0 y0 x1 y1
        if fit == "portrait":                                    # small old portrait: sharp panel on its own blurred backdrop
            s = max(W / w, H / h); bg = cv2.resize(im, None, fx=s, fy=s)[:H, :W]; bg = cv2.GaussianBlur(cv2.resize(bg, (W // 4, H // 4)), (0, 0), 14)
            bg = cv2.resize(bg, (W, H)) .astype(np.float32) * 0.42
            k_ = min(640 / h, 860 / w); ph, pw = int(h * k_), int(w * k_); pim = cv2.resize(im, (pw, ph), interpolation=cv2.INTER_LANCZOS4)
            x0, y0 = CX - pw // 2, 565 + (640 - ph) // 2; bg = bg.astype(np.uint8); cv2.rectangle(bg, (x0 - 10, y0 - 10), (x0 + pw + 9, y0 + ph + 9), (235, 240, 243), -1)
            bg[y0:y0 + ph, x0:x0 + pw] = pim; im = bg
        else:
            s = max(W / w, H / h) * 1.14
            im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            fx = p.get("focus", [0.5, 0.5])[0]; hh, ww = im.shape[:2]; m = int(W * 0.09)       # keep only the strip the move needs
            x = int(np.clip(fx * ww - W / 2 - m, 0, max(0, ww - W - 2 * m))); im = im[:, x:x + W + 2 * m].copy()
        PH.append(dict(p, t0=t0, t1=t1, im=im))
    for p in PH:                                                 # a photo that follows a photo fades in on top of it: no dip to the map
        if any(q is not p and abs(q["t0"] - p["t1"]) < 0.06 for q in PH): p["t1"] += 0.45
    PH.sort(key=lambda p: p["t0"])
    ST_ = [dict(k, t0=per(k)[0], t1=per(k)[1]) for k in D.get("stickers", [])]
    yy = np.arange(H, dtype=np.float32)[:, None, None]
    PSH = 1 - 0.62 * np.clip(1 - yy / 640, 0, 1) - 0.72 * np.clip((yy - 1000) / 420, 0, 1)
    RT = [dict(r, t0=A(r.get("at"), 0.0), t1=A(r.get("until"), LOOP), pts=JN.smooth([tuple(q) for q in r["pts"]]),
               rv=A(r["rev_at"]) if r.get("rev_at") is not None else None) for r in D.get("routes", [])]
    ND = [dict(n, t0=per(n)[0], t1=per(n)[1]) for n in D.get("nodes", [])]
    HD = [dict(h, t0=per(h)[0], t1=per(h)[1]) for h in D.get("heads", [])]
    BG_ = [dict(b, t0=per(b)[0], t1=per(b)[1]) for b in D.get("bigs", [])]
    WD = [dict(w, t0=per(w)[0], t1=per(w)[1]) for w in D.get("words", [])]
    RW = D.get("rows"); CM_ = D.get("comment"); SEA = D.get("sea")
    LK = [(A(a), v) for a, v in D.get("lake", [])]
    HOOK = hook_make(S, size=D.get("hook_size", 112)); HE_ = T.E(0) + float(D.get("hook_hold", 0.0)); HY = D.get("hook_y", 430)
    CH = [c for c in sub_chunks(T, S.get("subs_replace")) if c[1] >= T.E(0) - 0.05]
    DT = D.get("dots")
    if DT:
        rng = np.random.default_rng(7); P = DT["points"]; w = np.array([p[2] for p in P], float); w /= w.sum()
        n = int(max(s[1] for s in DT["steps"])); ix = rng.choice(len(P), n, p=w)
        rings = [np.asarray(r, np.float32).reshape(-1, 1, 2) for r, _ in G.m.isr]; DP = []
        for i in ix:                                             # spread around each city, always on land inside the map shape
            for tr in range(60):
                r = abs(rng.normal(0, 1)); th = rng.uniform(0, 2 * np.pi); sp = P[i][3] * float(DT.get("spread", 3.0))
                q = (P[i][0] + r * sp * 0.7 * math.cos(th), P[i][1] + r * sp * math.sin(th))
                if any(cv2.pointPolygonTest(g, (float(q[0]), float(q[1])), False) > 0 for g in rings): break
            else: q = (P[i][0], P[i][1])
            DP.append(q)
        DS = [(A(a), float(v)) for a, v in DT["steps"]]

    HEB = he_chunks(S, T)

    def cam_at(t):
        cur = D["cam0"]
        if t >= LOOP: return cur
        for t0, d, c in KEYS:
            if t < t0: break
            u = ease((t - t0) / d); cur = [cur[0] + (c[0] - cur[0]) * u, cur[1] + (c[1] - cur[1]) * u, math.exp(math.log(cur[2]) * (1 - u) + math.log(c[2]) * u)]
        return cur

    def lerp(steps, t):
        if not steps or t <= steps[0][0]: return steps[0][1] if steps else 0
        for (a, x), (b, y) in zip(steps, steps[1:]):
            if t < b: return x + (y - x) * ease((t - a) / (b - a))
        return steps[-1][1]

    def photo(p, t):
        u = np.clip((t - p["t0"]) / max(0.1, p["t1"] - p["t0"]), 0, 1); z0, z1 = p.get("zoom", [1.0, 1.09]); im = p["im"]
        z = z0 + (z1 - z0) * u
        if p.get("fit") == "portrait":
            Mz = np.float32([[z, 0, CX * (1 - z)], [0, z, 900 * (1 - z)]]); return cv2.warpAffine(im, Mz, (W, H)).astype(np.float32) * (1 - 0.35 * np.clip((yy - 1250) / 200, 0, 1))
        h, w = im.shape[:2]; cw, ch = W / z, H / z; fy = p.get("focus", [0.5, 0.5])[1]
        x = np.clip(w / 2 + (u - 0.5) * p.get("pan", 24), cw / 2, w - cw / 2); y = np.clip(fy * h, ch / 2, h - ch / 2)
        crop = cv2.getRectSubPix(im, (int(cw), int(ch)), (float(x), float(y)))
        return cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) * PSH

    def flow(cv, r, M, t, a):
        u = ease((t - r["t0"]) / float(r.get("dur", 1.4))) if r["t0"] > 0 else 1.0
        g = JN.cut(r["pts"], u); pts = [geo2px(M, x, y) for x, y in g]
        if len(pts) < 2: return
        c, w = r.get("col", CYAN), float(r.get("w", 10))
        for m, al in ((4.2, 0.10), (2.4, 0.22), (1.25, 0.6)): cv.line(pts, c, w * m, al * a)
        cv.line(pts, "#0A3A66", w * 0.75, 0.85 * a)
        sp = float(r.get("speed", 150)); off = -sp * t
        if r["rv"] is not None and t > r["rv"]: off = -sp * r["rv"] + sp * 1.3 * (t - r["rv"])
        k = cv.c; k.set_line_width(w * 0.55); k.set_line_cap(cairo.LINE_CAP_ROUND); cv.col(ICE, a); k.set_dash([w * 1.6, w * 2.4], off)
        k.move_to(*pts[0]); [k.line_to(*q) for q in pts[1:]]; k.stroke(); k.set_dash([])
        if u < 1: cv.circ(*pts[-1], w * 1.5, ICE, a)

    LAKE = JN.LAKES[1]

    def frame(t):
        tt = t; lp = t >= LOOP
        if lp: t_ = 0.02 + (t - LOOP) * 0.0
        else: t_ = t
        cam = cam_at(t); act = [(p, win(t, p["t0"], p["t1"], 0.0 if p["t0"] <= 0.01 else 0.25, 0.25)) for p in PH if p["t0"] - 0.01 <= t <= p["t1"]]
        full = max([a for _, a in act] or [0.0])
        if full < 0.999 or not act:
            base, M = G.render(cam)
        else: base, M = np.zeros((H, W, 3), np.float32), G.view(cam)
        ma = 1 - full
        cv = Canvas(base)
        if ma > 0.01:
            # ---- the lake
            if LK:
                lv = lerp(LK, 0.0 if lp else t); q = [geo2px(M, x, y) for x, y in LAKE]
                y0, y1 = min(p[1] for p in q), max(p[1] for p in q)
                def lakepath(): cv.c.new_path(); cv.c.move_to(*q[0]); [cv.c.line_to(*z) for z in q[1:]]; cv.c.close_path()
                for wd, al in ((34, 0.10), (18, 0.18)): lakepath(); cv.col(CYAN, al * lv); cv.c.set_line_width(wd * (1 + 0.15 * math.sin(tt * 3))); cv.c.set_line_join(cairo.LINE_JOIN_ROUND); cv.c.stroke()
                lakepath(); cv.col("#4A3A26", 1); cv.c.fill()
                cv.c.save(); lakepath(); cv.c.clip(); cv.col("#1E9BE8", 1); top = y1 - (y1 - y0) * lv
                cv.c.move_to(0, H); cv.c.line_to(0, top)
                for x in range(0, W + 20, 20): cv.c.line_to(x, top + 5 * math.sin(x / 26 + tt * 4))
                cv.c.line_to(W, H); cv.c.close_path(); cv.c.fill(); cv.c.restore()
                lakepath(); cv.col(ICE, 0.9); cv.c.set_line_width(3.5); cv.c.stroke()
            if SEA:
                sa = win(t, A(SEA["at"]), A(SEA["until"]), 0.5, 0.4)
                if sa > 0.01:
                    co = [geo2px(M, x, y) for x, y in ((35.10, 33.08), (34.95, 32.80), (34.87, 32.45), (34.74, 32.03), (34.60, 31.78), (34.40, 31.52), (34.20, 31.32))]
                    for i in range(4):
                        ph_ = (tt * 0.5 + i / 4) % 1; cv.line([(x - 190 * (1 - ph_) - 14, y) for x, y in co], CYAN, 9, 0.65 * sa * math.sin(math.pi * ph_))
            for r in RT:
                a = win(t, r["t0"], r["t1"], 0.0 if r["t0"] <= 0 else 0.2, 0.3)
                if lp: a = 1.0 if r["t0"] <= 0 else 0.0
                if a > 0.01: flow(cv, r, M, t, a * ma)
            if DT and not lp:
                n = int(round(lerp(DS, t))); da = 1 - seg(t, A(DT.get("until"), LOOP) - 0.3, A(DT.get("until"), LOOP))
                if n > 0 and da > 0.01:
                    r = 14 - 8.5 * min(1.0, math.log(max(1, n / 8)) / math.log(110)); cv.rrect(0, 0, W, H, 0, "#050B18", 0.38 * da * min(1.0, n / 300))
                    pp = [geo2px(M, x, y) for x, y in DP[:n]]
                    for x, y in pp: cv.circ(x, y, r * 2.1, YEL, 0.22 * da)
                    for x, y in pp: cv.circ(x, y, r, "#FFE27A", da)
            for n in ND:
                a = win(t, n["t0"], n["t1"], 0.0 if n["t0"] <= 0 else 0.2, 0.25)
                if lp: a = 1.0 if n["t0"] <= 0 else 0.0
                a *= ma
                if a <= 0.01: continue
                x, y = geo2px(M, n["lon"], n["lat"]); r = n.get("r", 11)
                if n.get("emoji"): WG.emo(cv, n["emoji"], x, y, n.get("esize", 120) * WG.pop_s(t, n["t0"]), a)
                elif r:
                    pr = (tt * 0.8) % 1; cv.c.new_path(); cv.c.arc(x, y, r + 34 * pr, 0, 7); cv.col(n.get("col", YEL), a * (1 - pr) * 0.8); cv.c.set_line_width(3); cv.c.stroke()
                    cv.circ(x, y, r * WG.pop_s(t, n["t0"]) if n["t0"] > 0 else r, n.get("col", YEL), a, stroke=None)
                if n.get("label"):
                    with LAY.role("map label"), LAY.group():
                        for i, ln in enumerate(n["label"].split("|")):
                            cv.text(ln, x + n.get("dx", 0), y + n.get("dy", -46) + i * 46, n.get("size", 42), n.get("tcol", WHITE), a, align=n.get("align", "c"), maxw=700)
        img = cv.out()
        for p, a in act:
            f_ = photo(p, t) * p.get("dim", 1.0); img = (img.astype(np.float32) * (1 - a) + f_ * a) if a < 0.999 else f_
        dk = max([win(t, w["t0"], w["t1"], 0.25, 0.25) for w in WD] or [0.0])
        ca = win(t, A(CM_["at"]), A(CM_["until"]), 0.3, 0.3) if CM_ else 0.0
        if dk or ca: img = img.astype(np.float32) * (1 - 0.45 * dk) * (1 - 0.72 * ca)
        cv = Canvas(img)
        # ---- series strip
        st = D["strip"]; n = len(st["steps"])
        with LAY.role("strip"):
            cv.text("BUILDING ISRAEL", 70, 285, 38, "#FFFFFF", 0.95, align="l", maxw=420)
        for i, e in enumerate(st["steps"]):
            x = 905 - 24 - (n - 1 - i) * 66; on = i == st["lit"]
            cv.circ(x, 285, 29, YEL if on else "#0B1730", 1.0 if on else 0.6); WG.emo(cv, e, x, 285, 38 if on else 32, 1.0 if on else 0.75)
        # ---- photo credit
        for p, a in act[-1:]:                                    # only the photo on top
            if p.get("credit") and a > 0.5:
                with LAY.role("photo credit"): cv.text(("" if p["credit"].startswith("Drawing") else "Photo: ") + p["credit"], CX, 1236, 36, "#D5DEEA", (a - 0.5) * 2 * (1 - ca), bold=False, maxw=850)
        for k in ST_:
            a = win(t, k["t0"], k["t1"], 0.0 if k["t0"] <= 0.01 else 0.15, 0.2)
            if a > 0.01: WG.emo(cv, k["emoji"], k["x"], k["y"] + 9 * math.sin(t * 5), k["size"] * (WG.pop_s(t, k["t0"]) if k["t0"] > 0.01 else 1), a)
        for h in HD:
            a = win(t, h["t0"], h["t1"], 0.22, 0.22)
            if a > 0.01:
                with LAY.role("title"):
                    ls = h["text"].split("|"); sz = h.get("size", 104); y = h.get("y", 400)
                    for i, l in enumerate(ls): rich(cv, l, y + i * sz * 1.05 + 14 * (1 - eout((t - h["t0"]) / 0.35)), sz if i == 0 else h.get("size2", sz), a)
        for b in BG_:
            a = win(t, b["t0"], b["t1"], 0.2, 0.25)
            if a > 0.01:
                v0 = float(b.get("from", 0)); v = v0 + (float(b["value"]) - v0) * eout((t - b["t0"]) / float(b.get("dur", 1.0)))
                with LAY.role("big"):
                    cv.text(b.get("prefix", "") + fmtv(v, b.get("fmt")) + b.get("suffix", ""), CX, b.get("y", 1060), b.get("size", 150), YEL, a, maxw=850)
                    cv.text(b["label"], CX, b.get("y", 1060) + 106, 50, WHITE, a, maxw=850)
        if RW:
            a = win(t, A(RW["at"]), A(RW["until"]), 0.25, 0.25)
            if a > 0.01:
                y = RW.get("y", 930); cv.rrect(62, y - 50, 856, 316, 34, "#071430", 0.9 * a, stroke=CYAN, lw=2.5, sa=0.6 * a)
                for i, it in enumerate(RW["items"]):
                    t0 = A(it.get("at", RW["at"])); ra = a * seg(t, t0, t0 + 0.2); u = eout((t - t0) / 0.9); yy_ = y + i * 145
                    with LAY.role("bars"):
                        cv.text(it["label"], 100, yy_, 48, WHITE, ra, align="l", maxw=780)
                        w_ = max(24, 500 * it["value"] / RW["vmax"] * u); cv.rrect(100, yy_ + 34, w_, 60, 18, it.get("col", CYAN), ra); cv.text(it["txt"], 100 + 500 * it["value"] / RW["vmax"] + 24, yy_ + 65, 56, YEL, ra, align="l", maxw=290)
        for w in WD:
            a = win(t, w["t0"], w["t1"], 0.15, 0.2)
            if a > 0.01:
                p = WG.pop_s(t, w["t0"]); y = w["y"]; cv.rrect(80, y - 84, 820, 168, 40, "#0B1730", 0.9 * a, stroke=YEL, lw=3, sa=0.8 * a)
                WG.emo(cv, w["emoji"], 175, y, 108 * p, a)
                with LAY.role("word"):
                    cv.text(w["en"], 260, y, 56, WHITE, a, align="l", maxw=330); im = hebrew_img(w["he"], 78); hebrew(cv, w["he"], 875 - im.shape[1] / 2, y, 78, (255, 210, 63), a * seg(t, w["t0"] + 0.15, w["t0"] + 0.4))
        if ca > 0.01:
            with LAY.role("comment card"):
                ka = seg(t, A(CM_["word_at"]), A(CM_["word_at"]) + 0.3); WG.emo(cv, CM_["emoji"], CX, 610, 190, ca)
                rich(cv, CM_["tease"], 790, 72, ca)
                cv.rrect(110, 900, 760, 290, 60, YEL, ca * ka); cv.text("Comment", CX, 965, 60, "#0B1730", ca * ka, shadow=False); cv.text(CM_["word"], CX, 1085, 150, "#0B1730", ca * ka, shadow=False, maxw=700)
        draw_sources(cv, S, T, t)
        if HEB:                                          # two pills inside the safe box: English 1322 to 1418, Hebrew 1424 to 1496
            with LAY.role("subtitle"): _draw_subs(cv, CH, t, 1370, 56); draw_he(cv, HEB, t)
        else: draw_subs(cv, CH, t)
        out = cv.out()
        ht = 0.5 if lp else t
        if lp: out = paste_hook(out, HOOK, 0.5, 9, y=HY) if t > LOOP + 0.15 else out
        else: out = paste_hook(out, HOOK, t, HE_, y=HY)
        return out if out.dtype == np.uint8 else np.clip(out, 0, 255).astype(np.uint8)

    ev = [(p["t0"], "whoosh", -30) for p in PH if p["t0"] > 0.1] + [(n["t0"], "pop", -26) for n in ND if n["t0"] > 0.1] + [(w["t0"], "pop", -24) for w in WD]
    ev += [(b["t0"], "ding", -32) for b in BG_] + ([(A(CM_["word_at"]), "ding", -26)] if CM_ else [])
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    au = build_mix(S, T, work, ev)
    encode(frame, END, f"{work}/mix.m4a", os.path.join(REPO, "out", f"{S['id']}.mp4"), loop=True, crf=19)
    return dict(audio_mix=au, voice=J["voice"])
