"""bible_scroll (@noamroz__, 20 Dec 2026, built for zion_origin_bible): "where is <word> in the Bible?".

Look (v2): the holo map behind everything (dimmed while the book is open). A parchment page fills the visual zone and
scrolls through the Hebrew Bible in Tanakh order from frame 0, fast and motion blurred, the current book name big in the
title zone. It slows and stops with a thud on a verse: the page dims, the real verse (public-domain translation, serif)
appears in up to two parts, the key word gets a yellow marker sweep; an optional Hebrew word + English gloss under it.
A thin ribbon under the page is the whole Bible (one segment per book): a yellow playhead shows where the page is and
yellow dots light up where the word occurs. A counter beat hides the page: big rolling yellow number + label while all
the dots pop across the ribbon. Map beats hide the page and fly the camera (pins with mono chips, a lit country, an arc
between two pins). Brand strip y 276, title y 410 (one line, *word* = sky, a ref like "5:7" in yellow), source label 1290,
subtitles in their own band (1390). Hook from frame 0 over the scrolling page; on `loop_at` the page scrolls Genesis again
and the hook comes back (circular ending, the last 0.5 s dissolves into frame 0).

data keys (anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  brand   {topic}
  books   [name, ...]                       Tanakh order; position p = book index + fraction (0 = start of the first book)
  hits    {book index: count}               where the word occurs (ribbon dots; illustrative density, the total is sourced)
  scroll  [[anchor, p], ...]                scroll keyframes (monotonic in time); between keys p eases, the speed sets the blur
  stops   [{at, until, ref, part1, part2, at2, hl, hl2, he, gloss, he_at}]  verse cards on the dimmed page
          part1/part2: lines split by "|", *word* = marker highlight; hl/hl2: anchors for the highlight sweeps
  titles  [{at, until, text}]               title zone text (else the current book name while the page shows)
  counter {at, until, roll: [anchor0, anchor1], to, plus_at, label}
  maps    [{at, until, cam: [lon, lat, width_deg], pins: [{lon, lat, label, at}], lit: ISO3, arc: [[lon, lat], [lon, lat], at]}]
  cam0    [lon, lat, width_deg]
  loop_at anchor
"""
import os, sys, math, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import holo as HO


def lin(t, a, b): return min(1.0, max(0.0, (t - a) / (b - a))) if b > a else float(t >= a)

GOLD = "#FFC94D"; INK = (42, 36, 24); PAPER = (236, 226, 204); NAVY_RGB = (22, 50, 97)
PX0, PX1, PY0, PY1 = 76, 904, 548, 1166          # page
RIB_Y = 1238; RX0, RX1 = 96, 884                    # ribbon (graphics only)
SERIF = os.path.join(HERE, "fonts", "DejaVuSerif-Bold.ttf")
BOOK_PX = 1500.0                                    # scroll pixels per book


def _rich(cv, txt, cx, cy, sz, a, maxw=840):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*") or w.startswith("^"); en = w.rstrip(".,!?:;").endswith("*") or w.rstrip(".,!?:;").endswith("^")
        col = YEL if (w.startswith("^") or (on and on == "^")) else (SKY if (st or on) else WHITE)
        parts.append((w.replace("*", "").replace("^", "") + " ", col))
        on = (w[0] if st else on) if not en else False
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    cv.rich(parts, cx, cy, sz, a, maxw)


_FONTS = {}
def _font(sz):
    from PIL import ImageFont
    if sz not in _FONTS: _FONTS[sz] = ImageFont.truetype(SERIF, sz)
    return _FONTS[sz]


def verse_img(text, sz, u_hl, maxw=760):
    """RGBA image of a verse (lines split by |, *word* gets a yellow marker sweep drawn to fraction u_hl)"""
    from PIL import Image, ImageDraw
    lines = [l.strip() for l in text.split("|")]
    while True:
        f = _font(sz); ws = [f.getlength(l.replace("*", "")) for l in lines]
        if max(ws) <= maxw or sz <= 48: break
        sz -= 2
    lh = int(sz * 1.32); pad = 24; Wd = int(max(ws)) + 2 * pad; Hd = lh * len(lines) + 2 * pad
    im = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    for i, l in enumerate(lines):
        x = pad + (max(ws) - ws[i]) / 2; y = pad + i * lh + lh / 2
        for w in l.split():
            wt = w.replace("*", ""); wl = f.getlength(wt)
            if w.startswith("*") and u_hl > 0.01:
                core = wt.rstrip(".,:;!?"); cl = f.getlength(core)
                d.rectangle([x - 6, y - sz * 0.52, x - 6 + (cl + 12) * u_hl, y + sz * 0.50], fill=(255, 216, 77, 235))
            d.text((x, y), wt, font=f, fill=INK + (255,), anchor="lm")
            x += wl + f.getlength(" ")
    return np.asarray(im)


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at
    R = HO.Holo(); END = T.END
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None
    BOOKS = D["books"]; NB = len(BOOKS)
    HITS = {int(k): v for k, v in (D.get("hits") or {}).items()}
    rng = np.random.default_rng(7)
    DOTS = []                                    # (p position, x, y offset) of every occurrence
    for bi, n in sorted(HITS.items()):
        for j in range(n):
            DOTS.append(bi + (j + 0.5) / n)
    DOTS.sort()

    # ---------------------------------------------------------------- scroll position p(t)
    KEYS = [(A(a), float(p)) for a, p in D["scroll"]]
    if LOOP is not None: KEYS.append((LOOP - 0.25, 0.0))
    def p_at(t):
        if t <= KEYS[0][0]: return KEYS[0][1] + 0.12 * t if KEYS[0][0] > 0 else KEYS[0][1]
        for (t0, p0), (t1, p1) in zip(KEYS, KEYS[1:]):
            if t0 <= t < t1:
                if p1 < p0: return p1 + 0.1 * (t - t1 + 0.25)          # the loop jump: back to Genesis, already moving
                u = (t - t0) / max(1e-3, t1 - t0)
                return p0 + (p1 - p0) * (u if p1 - p0 > 0.6 else ease(u))
        tl, pl = KEYS[-1]
        return pl + (0.14 * (t - tl) if LOOP is not None and t >= LOOP else 0.0)
    def speed_at(t): return abs(p_at(t + 1 / 60) - p_at(t - 1 / 60)) * 30 * BOOK_PX   # px per second

    STOPS = [dict(s, t0=A(s["at"]), t1=A(s["until"])) for s in D.get("stops", [])]
    TITLES = [dict(x, t0=A(x["at"]), t1=A(x["until"])) for x in D.get("titles", [])]
    MAPS = [dict(m, t0=A(m["at"]), t1=A(m["until"])) for m in D.get("maps", [])]
    C = D.get("counter")
    if C: C = dict(C, t0=A(C["at"]), t1=A(C["until"]), r0=A(C["roll"][0]), r1=A(C["roll"][1]), tp=A(C["plus_at"]) if C.get("plus_at") else None)

    def page_alpha(t):
        a = 1.0
        for m in MAPS: a = min(a, 1 - win(t, m["t0"], m["t1"], 0.45, 0.45))
        if C: a = min(a, 1 - win(t, C["t0"], C["t1"], 0.35, 0.35))
        return a

    # ---------------------------------------------------------------- camera
    def camv(lon, lat, wd, sy=860.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return np.array([lon, lat, math.log(W / (wd * cosf)), cosf, sy], float)
    K0 = camv(*D["cam0"])
    ckeys = []
    for m in MAPS:
        ckeys.append((m["t0"] - 0.3, 1.4, camv(*m["cam"])))
    if MAPS: ckeys.append((MAPS[-1]["t1"], 1.2, K0))
    def cam_at(t):
        cur = K0.copy(); cur[0] += 0.4 * math.sin(t * 0.25)
        for t0, d, k in ckeys:
            if t < t0: break
            cur = cur + (k - cur) * ease((t - t0) / d)
        return cur

    # ---------------------------------------------------------------- page content (scrolling text bars)
    pw, ph = PX1 - PX0, PY1 - PY0
    LINE_H = 46; COLS = 1
    HEAD = {}
    def head_img(bi):
        """book heading as a BGR + alpha patch (serif caps, navy), drawn into the page layer (background, clipped)"""
        if bi not in HEAD:
            from PIL import Image, ImageDraw
            f = _font(62); txt = BOOKS[bi].upper(); w = int(f.getlength(txt)) + 20
            im = Image.new("RGBA", (w, 90), (0, 0, 0, 0)); ImageDraw.Draw(im).text((10, 45), txt, font=f, fill=NAVY_RGB + (255,), anchor="lm")
            a = np.asarray(im).astype(np.float32); HEAD[bi] = (a[..., [2, 1, 0]], a[..., 3:4] / 255)
        return HEAD[bi]
    NUMS = {}
    def num_img(n):
        if n not in NUMS:
            from PIL import Image, ImageDraw
            f = _font(54); im = Image.new("RGBA", (90, 70), (0, 0, 0, 0)); ImageDraw.Draw(im).text((45, 35), str(n), font=f, fill=(150, 40, 40, 255), anchor="mm")
            a = np.asarray(im).astype(np.float32); NUMS[n] = (a[..., [2, 1, 0]], a[..., 3:4] / 255)
        return NUMS[n]
    def paste(img, patch, x, y):
        col, al = patch; h, w = al.shape[:2]; x, y = int(x), int(y)
        x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
        if x1 <= x0 or y1 <= y0: return
        sl = (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x))
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - al[sl]) + col[sl] * al[sl]
    GUT = pw // 2; CW = (pw - 3 * 52) // 2
    def page_layer(p, blur_px, t):
        """BGR float32 (ph, pw) page content at scroll position p: two columns of text lines, book headings, chapter numbers"""
        img = np.zeros((ph, pw, 3), np.float32); img[:] = PAPER[::-1]
        yy = np.arange(ph, dtype=np.float32)[:, None]
        img *= (1 - 0.10 * (np.abs(yy - ph / 2) / (ph / 2)) ** 2)[..., None]
        top = p * BOOK_PX - ph * 0.42                         # scroll pixel at the top of the page
        k0 = int(math.floor(top / LINE_H)) - 2; k1 = int(math.ceil((top + ph) / LINE_H)) + 1
        heads = []
        for k in range(k0, k1):
            y = k * LINE_H - top
            bi = int(math.floor(k * LINE_H / BOOK_PX)); within = k * LINE_H - bi * BOOK_PX
            if bi < 0 or bi >= NB: continue
            if within < 4 * LINE_H:                            # book heading block
                if within < LINE_H: heads.append((bi, y))
                continue
            r = np.random.default_rng(k * 7919 + 13)
            for col in range(2):
                cx0 = 52 + col * (CW + 52); xe = cx0 + CW
                if r.random() < 0.06:                          # chapter number
                    paste(img, num_img(int(r.integers(1, 51))), cx0 - 8, y - 6); x = cx0 + 80
                else: x = cx0
                if r.random() < 0.12: xe -= r.random() * 160
                while x < xe - 24:
                    wl = int(18 + r.random() * 70); wl = min(wl, int(xe - x))
                    cv2.rectangle(img, (int(x), int(y + 18)), (int(x + wl), int(y + 29)), (118, 116, 124), -1)
                    x += wl + 11
        cv2.line(img, (GUT, 0), (GUT, ph), (170, 180, 196), 2)
        for bi, y in heads:
            hp = head_img(bi); w = hp[1].shape[1]
            cv2.rectangle(img, (40, int(y + 18)), (pw - 40, int(y + 150)), PAPER[::-1], -1)
            paste(img, hp, pw / 2 - w / 2, y + 40)
            cv2.line(img, (int(pw / 2 - 160), int(y + 140)), (int(pw / 2 + 160), int(y + 140)), (60, 120, 170), 3)
        if blur_px > 2:
            kk = int(min(141, blur_px)) | 1
            img = cv2.blur(img, (1, kk))
        return img

    # ---------------------------------------------------------------- helpers
    def book_name(p):
        bi = int(min(NB - 1, max(0, math.floor(p + 0.02)))); return BOOKS[bi]
    def stop_at(t):
        for s in STOPS:
            if s["t0"] - 0.05 <= t < s["t1"] + 0.3: return s
        return None
    def title_at(t):
        for x in TITLES:
            if x["t0"] - 0.05 <= t < x["t1"]: return x
        return None
    def rx(p): return RX0 + p / NB * (RX1 - RX0)

    BRAND = "ISRAEL FACTS · NOAM ROZ · " + D.get("brand", {}).get("topic", "FACTS").upper()
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    hook_img = hook_make(S, size=D.get("hook_size", 104)); HY = D.get("hook_y", 404)
    CH = sub_chunks(T, S.get("subs_replace"))
    yv = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - yv / 520, 0, 1) ** 1.6 * 0.5, np.clip((yv - 1250) / 670, 0, 1) ** 1.2 * 0.55))[..., None]
    CORNER = np.ones((ph, pw), np.float32); r_ = 30
    yy_, xx_ = np.mgrid[0:ph, 0:pw]
    for (cx_, cy_) in ((r_, r_), (pw - r_, r_), (r_, ph - r_), (pw - r_, ph - r_)):
        sel = (np.abs(xx_ - cx_) <= r_) & (np.abs(yy_ - cy_) <= r_) & ((xx_ < r_) | (xx_ >= pw - r_)) & ((yy_ < r_) | (yy_ >= ph - r_))
        CORNER[sel & ((xx_ - cx_) ** 2 + (yy_ - cy_) ** 2 > r_ * r_)] = 0

    def frame(t):
        v = cam_at(t)
        lit = {}
        for m in MAPS:
            if m.get("lit"):
                la = win(t, m["t0"], m["t1"], 0.4, 0.4)
                if la > 0.01: lit[m["lit"]] = max(lit.get(m["lit"], 0), la)
        img, M = R.render(R.MR.view(v[0], v[1], math.exp(v[2]), v[3], v[4]), H, t, lit, {}, {}, 0.0)
        pa = page_alpha(t)
        base = img.astype(np.float32) * VIG * (0.92 - 0.30 * pa)
        p = p_at(t); spd = speed_at(t); st = stop_at(t)
        looping = LOOP is not None and t >= LOOP - 0.25
        if looping: st = None
        # page
        if pa > 0.01:
            dy = (1 - pa) * 120
            lay = page_layer(p, spd / 30 * 0.9, t)
            dim = 0.0
            if st is not None: dim = win(t, st["t0"], st["t1"] + 0.3, 0.35, 0.3)
            lay = lay * (1 - 0.86 * dim) + np.array(PAPER[::-1], np.float32) * 0.86 * dim
            y0 = int(PY0 + dy); y1 = min(H, y0 + ph)
            al = (CORNER * pa)[:y1 - y0, :, None]
            base[y0:y1, PX0:PX1] = base[y0:y1, PX0:PX1] * (1 - al) + lay[:y1 - y0] * al
        cv = Canvas(base)
        if pa > 0.01:
            dy = (1 - pa) * 120
            cv.rrect(PX0, PY0 + dy, pw, ph, 30, None, 1.0, stroke=GOLD, lw=3, sa=0.55 * pa)
            # reading line marker (left gold tick) while scrolling
            if st is None or looping:
                yl = PY0 + dy + ph * 0.42 + 23
                cv.line([(PX0 + 22, yl), (PX0 + 46, yl)], GOLD, 6, 0.8 * pa)
        # verse card on the dimmed page
        if st is not None and pa > 0.01:
            a1 = win(t, st["t0"] + 0.15, (A(st["at2"]) if st.get("part2") else st["t1"] + 0.3), 0.3, 0.25)
            if st.get("part1") and a1 > 0.01:
                u = seg(t, A(st["hl"]), A(st["hl"]) + 0.45, eout) if st.get("hl") else 0.0
                im = verse_img(st["part1"], st.get("sz", 66), u)
                cy = st.get("y1", 760); cv.image(im, CX, cy, 1.0, a1 * pa); lay_img(im, CX, cy, 1.0, a1 * pa, st["part1"].replace("*", ""))
            if st.get("part2"):
                a2 = win(t, A(st["at2"]), st["t1"] + 0.3, 0.3, 0.3)
                if a2 > 0.01:
                    u = seg(t, A(st["hl2"]), A(st["hl2"]) + 0.45, eout) if st.get("hl2") else 0.0
                    im = verse_img(st["part2"], st.get("sz", 66), u)
                    cy = st.get("y1", 760); cv.image(im, CX, cy, 1.0, a2 * pa); lay_img(im, CX, cy, 1.0, a2 * pa, st["part2"].replace("*", ""))
            if st.get("he"):
                ha = win(t, A(st["he_at"]), st["t1"] + 0.3, 0.35, 0.3) * pa
                if ha > 0.01:
                    sc = 0.85 + 0.15 * eout(seg(t, A(st["he_at"]), A(st["he_at"]) + 0.35, lambda x: x))
                    cv.rrect(CX - 300, 900, 600, 230, 28, "#163261", 0.95 * ha)
                    im = hebrew_img(st["he"], 112, (255, 216, 77))
                    cv.image(im, CX - 130, 1012, sc, ha); lay_img(im, CX - 130, 1012, sc, ha, st["he"])
                    with LAY.role("gloss"): cv.text(st.get("gloss", ""), CX + 140, 1012, 84, WHITE, ha, maxw=300, shadow=False)
        # counter
        if C:
            ca = win(t, C["t0"], C["t1"], 0.35, 0.35)
            if ca > 0.01:
                u = 1 - (1 - lin(t, C["r0"], C["r1"])) ** 2
                n = int(round(1 + (C["to"] - 1) * u)) if t >= C["r0"] else None
                txt = "?" if n is None else f"{n}"
                if C.get("tp") is not None and t >= C["tp"]: txt = f"{C['to']}+"
                pop = 1.0 + 0.08 * (1 - seg(t, C["tp"], C["tp"] + 0.3)) * (t >= (C["tp"] or 1e9))
                cv.rrect(PX0, PY0, pw, ph, 30, "#071430", 0.88 * ca, stroke=GOLD, lw=3, sa=0.5 * ca)
                with LAY.role("counter"): cv.text(txt, CX, 820, int(250 * pop), YEL, ca, maxw=820)
                with LAY.role("label"): _rich(cv, C["label"], CX, 1010, 60, ca)
        # ribbon: the whole Bible, playhead + occurrence dots
        ra = max(pa, win(t, C["t0"], C["t1"], 0.35, 0.35) if C else 0.0) * (1 - win(t, MAPS[0]["t0"], MAPS[-1]["t1"], 0.4, 0.4) if MAPS else 1)
        if ra > 0.01:
            cv.line([(RX0, RIB_Y), (RX1, RIB_Y)], "#FFFFFF", 3, 0.22 * ra)
            for bi in range(NB + 1):
                x = rx(bi); hh = 9 if bi in (0, 5, 26, NB) else 4
                cv.line([(x, RIB_Y - hh), (x, RIB_Y + hh)], "#FFFFFF", 2, 0.35 * ra)
            sweep = None
            if C and t >= C["r0"] and not looping: sweep = NB * lin(t, C["r0"], C["r1"])
            pp = -1.0 if looping else p
            mx_ = max(HITS.values()) if HITS else 1
            for bi, n in HITS.items():
                f = max(lin(pp, bi, bi + 0.6), lin(sweep, bi, bi + 0.8) if sweep is not None else 0.0)
                if f <= 0.01: continue
                hb = (8 + 44 * math.sqrt(n / mx_)) * f; x0_, x1_ = rx(bi) + 2, rx(bi + 1) - 2
                cv.rrect(x0_, RIB_Y - hb, x1_ - x0_, hb, 3, YEL, 0.95 * ra)
            if pa > 0.01 and not (C and C["t0"] <= t <= C["t1"]):
                x = rx(min(NB, max(0, pp))); cv.line([(x, RIB_Y - 16), (x, RIB_Y + 16)], WHITE, 4, ra); cv.circ(x, RIB_Y, 9, WHITE, 0.6 * ra)
        # map pins, chips, arc
        for m in MAPS:
            ma = win(t, m["t0"], m["t1"], 0.5, 0.4)
            if ma <= 0.01: continue
            for pn in m.get("pins", []):
                pa_ = ma * seg(t, A(pn["at"]), A(pn["at"]) + 0.35)
                if pa_ <= 0.01: continue
                x, y = geo2px(M, pn["lon"], pn["lat"])
                ring = (t - A(pn["at"])) % 1.4 / 1.4
                cv.c.new_path(); cv.c.arc(x, y, 14 + 46 * ring, 0, 2 * math.pi); cv.col(YEL, 0.7 * (1 - ring) * pa_); cv.c.set_line_width(4); cv.c.stroke()
                cv.circ(x, y, 13, YEL, pa_); cv.circ(x, y, 5, "#0B1730", pa_)
                cy_ = y + pn.get("dy", -80)
                if pn.get("dy", -80) < 0: cv.line([(x, y - 14), (x, cy_ + 30)], YEL, 2, 0.8 * pa_)
                with LAY.role("pin"): HO.chip(cv, pn["label"], x + pn.get("dx", 0), cy_, 44, pa_, border=YEL)
            if m.get("arc"):
                (lo0, la0), (lo1, la1), aat = m["arc"]
                u = eout(seg(t, A(aat), A(aat) + 1.6, lambda x: x))
                if u > 0.01:
                    x0, y0 = geo2px(M, lo0, la0); x1, y1 = geo2px(M, lo1, la1)
                    mx, my = (x0 + x1) / 2 + (y1 - y0) * 0.25, (y0 + y1) / 2 - (x1 - x0) * 0.25
                    pts = []
                    for i in range(int(60 * u) + 1):
                        s_ = i / 60
                        pts.append(((1 - s_) ** 2 * x0 + 2 * (1 - s_) * s_ * mx + s_ ** 2 * x1, (1 - s_) ** 2 * y0 + 2 * (1 - s_) * s_ * my + s_ ** 2 * y1))
                    if len(pts) > 1:
                        cv.line(pts, YEL, 18, 0.18 * ma); cv.line(pts, YEL, 7, ma)
                        cv.circ(pts[-1][0], pts[-1][1], 12, WHITE, ma)
        # title zone: hook (frame 0 and loop) or brand + title / book name
        hook_on = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        ba_ = 1 - hook_on
        if ba_ > 0.01:
            with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#9FD8F0", ba_, 1.0, cols=BRAND_COLS, maxw=SAFE["w"] - 40)
            ti = title_at(t)
            with LAY.role("title"):
                if ti is not None:
                    _rich(cv, ti["text"], CX, 420, ti.get("sz", 88), ba_ * win(t, ti["t0"], ti["t1"], 0.25, 0.2))
                elif pa > 0.01:
                    nm = book_name(p)
                    cv.text(nm.upper(), CX, 420, 96, WHITE, ba_ * pa, maxw=820)
        draw_sources(cv, S, T, t)
        out = cv.out().astype(np.float32)
        if hook_on > 0.01:
            pop = 0.94 + 0.06 * eout(t / 0.2) if t < 1 else 1.0
            lay_img(hook_img, CX, HY, pop, hook_on, "hook", role="hook"); out = HK.paste(out, hook_img, CX, HY, pop, hook_on)
        cv2_ = Canvas(out); _subs(cv2_, t)
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    def _subs(cv, t):
        if t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1): return
        with LAY.role("subtitle"):
            for txt, a, b in CH:
                if a - 0.05 <= t <= b:
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 56
                    ws = txt.split(); lines = [txt]
                    while cv.tw(txt, sz) > 800 and sz > 46: sz -= 2
                    if cv.tw(txt, sz) > 800 and len(ws) > 1:
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = 40 + 64 * len(lines); yc = 1400
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.78 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * 64, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    # sound: page flutter ticks while scrolling fast, a thud on each stop, a ding on each highlight, ticks on the counter
    ev = [(0.05, "whoosh", -30)]
    tt_ = 0.1
    while tt_ < END - 0.5:
        if speed_at(tt_) > 900 and stop_at(tt_) is None: ev.append((tt_, "tick", -38))
        tt_ += 0.12
    for s in STOPS:
        ev.append((s["t0"], "thud", -22))
        for k in ("hl", "hl2", "he_at"):
            if s.get(k): ev.append((A(s[k]), "ding" if k != "he_at" else "pop", -34))
    if C:
        x = C["r0"]
        while x < C["r1"]: ev.append((x, "tick", -36)); x += 0.08
        if C.get("tp"): ev.append((C["tp"], "pop", -28))
    for m in MAPS: ev.append((m["t0"], "whoosh", -30))
    if LOOP is not None: ev.append((LOOP, "whoosh", -30))
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
