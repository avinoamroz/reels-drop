"""ink_scroll: one long parchment. The camera moves along it from right to left, the way Hebrew is read, over the stitched seams
from sheet to sheet, and every drawing inks itself in. Real photos are pasted on the parchment. Look of the series "HOW THE
WORDS SURVIVED". First reel: how the Dead Sea Scrolls were found (27 Dec 2026).

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  dir      folder with the drawings (1080 x 1920, ink on parchment)
  sheets   [{at, kind, ...}]     each lasts until the next. kinds:
             ink:    {img, d, z: [cx, cy, zoom0, zoom1], drawn}   a drawing; drawn = already inked when it arrives;
                      shake = anchor of an impact; crop = [y0, y1] uses only that band of the drawing, placed at y = place
             photo:  {photo, kb, h, credit}                      a real photo pasted on the sheet
             route:  {names: [a, b], back}                       a drawn hill road, a small bus drives a to b, then back
             ad:     {head, lines, circle}                       a newspaper advertisement, typed line by line, circled in red
             graph:  {v0, v1, y0, y1, rise}                      a price line that climbs
             long:   {strip, page, zoom_at, dim, credit}         a real long scroll unrolls, then one real column fills the screen
             blank
  throw    [{at, d, p0, p1, bend}]     a stone flies from p0 to p1 (0..1 of the drawing) on the ink sheet that is on screen
  marks    [{at, until, step, pts, glow}]   numbered marks (glow = a warm light without a number) at points of the drawing
  title    [{at, until, big, small, size, red}]
  count    [{at, until, from, to, prefix, suffix, sub, y, d}]
  cta      {at, until, word, sub}
  note     small label under the drawings
"""
import os, re, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
from common import _draw_subs
from photo_story import _load, _kb

HE_Y, SUB_Y = 1467, 1385
DARK, RED, PALE = "#35200F", "#A3271A", "#F6E9CF"
PAPER = np.array([186, 218, 238], np.float32)      # BGR


def parchment():
    r = np.random.RandomState(3); n = lambda a, b: cv2.resize(r.randn(b, a).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    v = 1 + 0.012 * n(5, 9) + 0.014 * n(28, 50) + 0.010 * n(270, 480) + 0.008 * n(1080, 24)
    yy, xx = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]; v = v - 0.10 * np.clip(np.sqrt(xx ** 2 * 0.6 + yy ** 2 * 0.7) - 0.6, 0, 1).astype(np.float32)
    return np.clip(PAPER * v[..., None], 0, 255).astype(np.uint8)


def ink(im):
    """drawing -> multiply layer: 255 where the picture is plain paper"""
    f = im.astype(np.float32); p = np.percentile(f.reshape(-1, 3), 88, axis=0); return np.clip(f / p * 272, 0, 255).astype(np.uint8)


def order(m, seed=0):
    """when each pixel is inked (0..255): right to left, lines before shading, with a brushy edge"""
    r = np.random.RandomState(seed); n = cv2.resize(r.rand(60, 34).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255; x = np.linspace(1, 0, W, dtype=np.float32)[None]
    v = 0.62 * x + 0.22 * n + 0.16 * g; return (np.clip((v - 0.02) / 0.96, 0, 1) * 255).astype(np.uint8)


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S); CX = CXS()
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.1)); A = T.at
    PAP = parchment(); SH = [dict(s_, t0=A(s_["at"])) for s_ in D["sheets"]]
    for k, s_ in enumerate(SH):
        s_["t1"] = SH[k + 1]["t0"] if k + 1 < len(SH) else T.END
        if s_["kind"] == "ink":
            m = ink(cv2.resize(_load(f"{D['dir']}/{s_['img']}"), (W, H), interpolation=cv2.INTER_AREA))
            if s_.get("crop"):
                a, b = (int(v * H) for v in s_["crop"]); band = m[a:b].copy(); m = np.full_like(m, 255); y = s_["place"]; f = np.ones((b - a, 1, 1), np.float32)
                f[:50, 0, 0] = np.linspace(0, 1, 50); f[-50:, 0, 0] = np.linspace(1, 0, 50); m[y:y + b - a] = (band * f + 255 * (1 - f)).astype(np.uint8)
            if s_.get("fit"):                       # [scale, x, y]: the drawing smaller on the sheet, plain parchment around it
                e = np.clip(np.minimum(np.arange(W), np.arange(W)[::-1]) / 90, 0, 1).astype(np.float32)[None, :, None] * np.clip(np.minimum(np.arange(H), np.arange(H)[::-1]) / 90, 0, 1).astype(np.float32)[:, None, None]
                m = (m * e + 255 * (1 - e)).astype(np.uint8); f, x, y = s_["fit"]; m = cv2.warpAffine(m, np.array([[f, 0, x], [0, f, y]], np.float64), (W, H), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
            if s_.get("top"):                       # a hard upper edge of the drawing becomes a brushed one
                r = np.random.RandomState(5).rand(1, 90).astype(np.float32); e = cv2.resize(r, (W, 1), interpolation=cv2.INTER_CUBIC)[0]
                yy = np.arange(H, dtype=np.float32)[:, None]; f = np.clip((yy - (s_["top"] * H + 30 + 110 * e[None])) / 60, 0, 1)[..., None]; m = (m * f + 255 * (1 - f)).astype(np.uint8)
            s_["m"] = m; s_["o"] = order(m, k)
        if s_["kind"] == "photo": s_["im"] = _load(s_["photo"], s_.get("gray", False))
        if s_["kind"] == "long": s_["st"] = _load(s_["strip"]); s_["pg"] = _load(s_["page"])
    lst = lambda k: [dict(d, t0=A(d["at"]), t1=A(d.get("until"), T.END)) for d in D.get(k, [])]
    TH, MK, TT, CN = lst("throw"), lst("marks"), lst("title"), lst("count")
    CTA = dict(D["cta"], t0=A(D["cta"]["at"]), t1=A(D["cta"].get("until"), T.END)) if D.get("cta") else None
    CH = sub_chunks(T, S.get("subs_replace")); HKL = [re.split(r"\*", l) for l in S["hook"].split("|")]; HY = D.get("hook_y", 360)
    HE = [(l["t0"], T.L[k + 1]["t0"] if k + 1 < len(T.L) else T.END, S["lines"][k].get("he")) for k, l in enumerate(T.L)]
    FONT = "DejaVu Serif"

    def tf(s_, t):
        """zoom transform of an ink sheet: drawing 0..1 -> screen"""
        cx, cy, z0, z1 = s_.get("z", [0.5, 0.5, 1.0, 1.05]); u = min(1.0, max(0.0, (t - s_["t0"]) / max(0.5, s_["t1"] - s_["t0"])))
        z = z0 + (z1 - z0) * u; x0 = min(max(cx * W * z - W / 2, 0), W * z - W); y0 = min(max(cy * H * z - H / 2, 0), H * z - H); q = [0, 0]
        if s_.get("shake"):
            k = t - A(s_["shake"])
            if 0 <= k < 0.5: f = 26 * (1 - k / 0.5) ** 2; q = [f * math.sin(k * 90), f * math.cos(k * 77)]
        return z, -x0 + q[0], -y0 + q[1]

    def serif(cv, txt, cx, cy, sz, a, col=DARK, maxw=760, bold=True, role=None, align="c"):
        if a <= 0.01: return
        c = cv.c; c.select_font_face(FONT, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL); c.set_font_size(sz)
        while c.text_extents(txt).x_advance > maxw and sz > 36: sz -= 1; c.set_font_size(sz)
        e = c.text_extents(txt); x = cx - e.x_advance / 2 if align == "c" else cx; y = cy + sz * 0.35; cv.col(col, a); c.move_to(x, y); c.show_text(txt)
        if LAY.on:
            with LAY.role(role or "map label"): LAY.add((x + e.x_bearing, y + e.y_bearing, x + e.x_bearing + e.width, y + e.y_bearing + e.height), a, txt, sz)

    def wob(pts, k=2.2, seed=1):
        r = np.random.RandomState(seed); return [(x + k * r.randn(), y + k * r.randn()) for x, y in pts]

    ROAD = [(760, 640), (700, 700), (560, 720), (470, 780), (560, 850), (690, 880), (700, 950), (560, 990), (400, 1010), (300, 1075)]
    def road(u):
        P = np.array(ROAD, np.float32); q = [P[0]]                      # Catmull-Rom through the points
        for i in range(len(P) - 1):
            a, b, c_, d = P[max(0, i - 1)], P[i], P[i + 1], P[min(len(P) - 1, i + 2)]
            for v in np.linspace(0, 1, 14)[1:]: q.append(0.5 * (2 * b + (c_ - a) * v + (2 * a - 5 * b + 4 * c_ - d) * v * v + (3 * b - a - 3 * c_ + d) * v ** 3))
        q = np.array(q); L = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; s_ = u * L[-1]
        return [(float(np.interp(v, L, q[:, 0])), float(np.interp(v, L, q[:, 1]))) for v in np.linspace(0, s_, max(2, int(60 * u) + 2))]

    def bus(cv, x, y, flip, a, k=1.0):
        c = cv.c; c.save(); c.translate(x, y); c.scale(k * flip, k)
        cv.rrect(-88, -92, 176, 74, 24, PALE, a, stroke=DARK, lw=6, sa=a); cv.rrect(-88, -46, 176, 14, 4, RED, a)
        for i in range(4): cv.rrect(-70 + 36 * i, -80, 26, 28, 5, "#8C6B45", 0.75 * a, stroke=DARK, lw=3, sa=a)
        for w_ in (-50, 50): cv.circ(w_, -16, 17, DARK, a); cv.circ(w_, -16, 7, PALE, a)
        c.restore()

    def sheet(s_, t):
        """the moving part of a sheet: parchment, drawing, photo"""
        k = s_["kind"]; tt = t - s_["t0"]
        if k == "ink":
            z, tx, ty = tf(s_, t); M = np.array([[z, 0, tx], [0, z, ty]], np.float64)
            if s_.get("drawn"): m = s_["m"]
            else:
                u = min(1.0, max(0.0, (tt - 0.12) / s_.get("d", 1.1))) * 1.12
                g = np.clip((u * 255 - s_["o"].astype(np.int16)) * 9, 0, 255).astype(np.uint8)
                m = 255 - cv2.multiply(255 - s_["m"], cv2.merge([g, g, g]), scale=1 / 255)
            m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return cv2.multiply(PAP, m, scale=1 / 255)
        cv = Canvas(PAP); c = cv.c
        if k == "photo":
            h = s_.get("h", 640); y0 = 900 - h // 2; kb = s_.get("kb", [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]); u = min(1.0, tt / max(0.5, s_["t1"] - s_["t0"]))
            cx, cy, z = (kb[j] + (kb[j + 3] - kb[j]) * u for j in range(3)); im = s_["im"]; ih, iw = im.shape[:2]; w = 860; f = max(w / iw, h / ih) * z
            x_ = min(max(cx * iw - w / 2 / f, 0), iw - w / f); y_ = min(max(cy * ih - h / 2 / f, 0), ih - h / f)
            p = cv2.warpAffine(im, np.array([[f, 0, -x_ * f], [0, f, -y_ * f]]), (w, h), flags=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
            cv.rrect(44, y0 - 8, 900, h + 40, 6, "#2A1809", 0.28); cv.rrect(40, y0 - 20, 900, h + 40, 6, "#FFFDF6", 1.0)
            out = cv.out(); out[y0:y0 + h, 60:60 + w] = p; return out
        if k == "route":
            for i, (x, y, w) in enumerate([(120, 640, 210), (880, 780, 250), (170, 900, 230), (900, 1010, 200), (640, 1130, 300)]):
                p = [(x - w / 2 + w * v, y - math.sin(math.pi * v) * w * 0.27) for v in np.linspace(0, 1, 22)]; a = seg(tt, 0.1 + 0.05 * i, 0.5 + 0.05 * i)
                cv.line(wob(p, 1.6, i), DARK, 4, 0.75 * a)
                for j in range(3, 20, 2): cv.line([p[j], (p[j][0] - 10, p[j][1] + 16 + (j * 7) % 13)], DARK, 2, 0.5 * a)
            u = max(0.02, seg(tt, 0.15, 0.9)); r = road(u); cv.line(r, DARK, 30, 0.9); cv.line(r, PALE, 20, 1.0); cv.line(r, DARK, 3, 0.7, dash=[16, 14])
        return cv.out()

    def live(cv, s_, t, a):
        """the part of a sheet that has text or timed marks; only drawn while the sheet stands still"""
        k = s_["kind"]; tt = t - s_["t0"]; c = cv.c
        if k == "route":
            go, there, back = s_["t0"] + 0.5, A(s_["there"]), A(s_["back"]); R = road(1.0)
            def pos(u): f = u * (len(R) - 1); i = min(len(R) - 2, int(f)); return R[i][0] + (R[i + 1][0] - R[i][0]) * (f - i), R[i][1] + (R[i + 1][1] - R[i][1]) * (f - i)
            u = seg(t, go, there) - seg(t, back, back + 1.5); x, y = pos(u); home = t >= back
            for (nx, ny), nm, on in ((ROAD[0], s_["names"][0], not (0.15 < u)), (ROAD[-1], s_["names"][1], u > 0.9)):
                cv.circ(nx, ny, 17, RED, a, stroke=DARK, lw=5)
            serif(cv, s_["names"][0], 470, 612, 62, a, maxw=400); serif(cv, s_["names"][1], 300, 1160, 62, a, maxw=460)
            bus(cv, x, y + 6 - abs(math.sin(t * 16)) * 4, 1 if home else -1, a, 0.95)
            if home:
                for i in range(2): cv.rrect(x - 30 + 34 * i, y - 122, 26, 40, 8, "#C79A5B", a, stroke=DARK, lw=4, sa=a)
        if k == "ad":
            y0 = 590; cv.rrect(76, y0 + 14, 836, 640, 4, "#2A1809", 0.25 * a); cv.rrect(70, y0, 836, 640, 4, "#FBF6E9", a, stroke=DARK, lw=3, sa=a)
            serif(cv, s_["head"], 488, y0 + 62, 46, a * seg(tt, 0.1, 0.3)); cv.line([(110, y0 + 104), (866, y0 + 104)], DARK, 4, a); cv.line([(110, y0 + 113), (866, y0 + 113)], DARK, 2, a)
            for i, (txt, sz) in enumerate(s_["lines"]):
                n = int(len(txt) * min(1.0, max(0.0, (tt - 0.35 - 0.22 * i) / 0.3))); full = txt[:n]
                if full.strip(): serif(cv, txt if n == len(txt) else full, 488, y0 + 184 + s_.get("lh", 84) * i + (44 if i > 1 else 0), sz, a, bold=i < 2)
            q = seg(t, A(s_["circle"]), A(s_["circle"]) + 0.45)
            if q > 0.01:
                p = [(488 + (400 + 9 * v) * math.cos(-2.0 + 6.9 * v), y0 + 226 + (104 + 7 * v) * math.sin(-2.0 + 6.9 * v)) for v in np.linspace(0, q, 70)]; cv.line(p, RED, 12, 0.92 * a)
        if k == "graph":
            q = seg(t, A(s_["rise"]), A(s_["rise"]) + 1.1, lambda v: min(1.0, max(0.0, v))); X0, X1, Y0, Y1 = 170, 800, 1170, 760
            g = seg(tt, 0.1, 0.6); cv.line([(X0, Y1 - 60), (X0, Y0), (X0 + (X1 + 60 - X0) * g, Y0)], DARK, 7, a)
            P = [(X0 + (X1 - X0) * v, Y0 - 14 - (Y0 - Y1) * (v ** 3.2)) for v in np.linspace(0, max(0.03, q), 60)]
            cv.line(P, RED, 16, a); cv.circ(P[0][0], P[0][1], 17, DARK, a); cv.circ(P[-1][0], P[-1][1], 23, RED, a, stroke=DARK, lw=5)
            serif(cv, str(s_["y0"]), X0 + 46, Y0 + 48, 46, a); serif(cv, str(s_["y1"]), X1, Y0 + 48, 46, a * seg(q, 0.7, 1.0)); serif(cv, s_["v0"], X0 + 110, Y0 - 78, 56, a)
        if k == "long":
            st = s_["st"]; zt = A(s_["zoom_at"]); w = 900; u = seg(tt, 0.15, 1.3); hh = 200
            b = seg(t, zt, zt + 0.5)
            if b < 1:
                im = cv2.resize(st, (3840, hh), interpolation=cv2.INTER_CUBIC); x0 = int((3840 - w) * (1 - seg(tt, 0.2, zt - s_["t0"] + 0.2)) * 1.0)
                n = max(20, int(w * u)); r = 940; out = im[:, x0:x0 + w][:, w - n:]; rgba = np.dstack([out[..., ::-1], np.full(out.shape[:2], 255, np.uint8)])
                cv.rrect(r - n + 6, 700 + 12, n, hh, 4, "#2A1809", 0.3 * a); cv.image(np.ascontiguousarray(rgba), r - n / 2, 700 + hh / 2, 1.0, a)
                for ex in (r, r - n): cv.rrect(ex - 17, 680, 34, hh + 40, 15, "#B98A4C", a, stroke=DARK, lw=5, sa=a)
                full = cv2.resize(st, (800, 31), interpolation=cv2.INTER_AREA); rg = np.dstack([full[..., ::-1], np.full(full.shape[:2], 255, np.uint8)]); q = a * seg(t, A(s_["dim_at"]) - 0.1, A(s_["dim_at"]) + 0.25)
                if q > 0.01:
                    cv.image(np.ascontiguousarray(rg), 490, 1010, 1.0, q); cv.line([(90, 1060), (890, 1060)], RED, 7, q)
                    for ex, sg in ((90, 1), (890, -1)): cv.line([(ex + 26 * sg, 1040), (ex, 1060), (ex + 26 * sg, 1080)], RED, 7, q)
                    serif(cv, s_["dim"], 490, 1150, 92, q, RED)

    def frame(t):
        k = max(i for i, s_ in enumerate(SH) if t >= s_["t0"] or i == 0); s_ = SH[k]; MV = 0.42; still = 1.0
        img = sheet(s_, t)
        if k and t < s_["t0"] + MV and not s_.get("cut"):             # the next sheet comes in from the left, past a stitched seam
            u = ease((t - s_["t0"]) / MV); d = int(W * u); prev = sheet(SH[k - 1], t); out = np.empty_like(img); out[:, d:] = prev[:, :W - d]; out[:, :d] = img[:, W - d:] if d else out[:, :0]
            if 0 < d < W:
                x0, x1 = max(0, d - 9), min(W, d + 9); out[:, x0:x1] = (out[:, x0:x1] * 0.72).astype(np.uint8)
                for y in range(14, H, 74): cv2.line(out, (d - 26, y), (d + 26, y + 22), (22, 40, 66), 6, cv2.LINE_AA)
            v = abs(ease((t + 0.02 - s_["t0"]) / MV) - u) * W
            if v > 16: out = cv2.blur(out, (int(min(70, v * 0.7)) | 1, 1))
            img = out; still = seg(t, s_["t0"] + MV - 0.08, s_["t0"] + MV + 0.12)
        nxt = SH[k + 1]["t0"] if k + 1 < len(SH) else T.END + 9; still *= 1 - seg(t, nxt - 0.12, nxt)
        credit = s_.get("credit")
        if s_["kind"] == "long":
            zt = A(s_["zoom_at"]); b = seg(t, zt, zt + 0.45)
            if b > 0.01:
                u = min(1.0, (t - zt) / max(0.5, s_["t1"] - zt)); pg = _kb(s_["pg"], 0.62 - 0.24 * u, 0.42 + 0.06 * u, 1.12).astype(np.uint8); img = cv2.addWeighted(img, 1 - b, pg, b, 0)
        dim = win(t, CTA["t0"], CTA["t1"], 0.2, 0.2) if CTA else 0
        if dim > 0.01: img = cv2.addWeighted(img, 1 - 0.62 * dim, PAP, 0.62 * dim, 0)
        cv = Canvas(img); live(cv, s_, t, still); page = s_["kind"] == "long" and t > A(s_["zoom_at"]) + 0.2
        if s_["kind"] == "ink":
            z, tx, ty = tf(s_, t); P = lambda p: (p[0] * W * z + tx, p[1] * H * z + ty)
            for d in TH:
                if not d["t0"] - d.get("hold", 0) <= t < d["t0"] + d["d"] + 0.55 or not s_["t0"] <= d["t0"] < s_["t1"] + 0.01: continue
                u = min(1.0, max(0.0, (t - d["t0"]) / d["d"])); a_, b_ = P(d["p0"]), P(d["p1"]); f = lambda v: (a_[0] + (b_[0] - a_[0]) * v, a_[1] + (b_[1] - a_[1]) * v - d["bend"] * 4 * v * (1 - v))
                if u > 0.02: cv.line([f(v) for v in np.linspace(0, u, 40)], RED, 9, 0.85 * (1 - seg(t, d["t0"] + d["d"] + 0.2, d["t0"] + d["d"] + 0.5)), dash=[22, 18])
                if u < 1: x, y = f(u); cv.circ(x, y, 23 - 9 * u, "#4A3018", 1.0, stroke="#1E1107", lw=5)
                else:
                    q = (t - d["t0"] - d["d"]) / 0.5
                    for i in range(10): an = i * 0.628 + 0.2; cv.line([(b_[0] + math.cos(an) * (30 + 90 * eout(q)), b_[1] + math.sin(an) * (30 + 90 * eout(q))), (b_[0] + math.cos(an) * (50 + 130 * eout(q)), b_[1] + math.sin(an) * (50 + 130 * eout(q)))], RED, 8, max(0.0, 1 - q))
            for d in MK:
                for i, p in enumerate(d["pts"]):
                    t0 = d["t0"] + d["step"] * i; a = still * win(t, t0, d["t1"], 0.15, 0.2)
                    if a <= 0.01: continue
                    x, y = P(p); q = WG.pop_s(t, t0)
                    if d.get("glow"):
                        for r_, o in ((60, 0.16), (42, 0.30), (25, 0.95)): cv.circ(x, y, r_ * q, "#FFB52E", o * a)
                    else:
                        cv.circ(x, y, 40 * q, RED, a, stroke=PALE, lw=5)
                        with LAY.role("map label"): cv.text(str(i + 1), x, y, 50, WHITE, a, shadow=False)
        for d in TT:
            a = win(t, d["t0"], d["t1"], 0.18, 0.15)
            if a <= 0.01: continue
            if page or d.get("plate"): cv.rrect(60, 252, 860, 270, 30, PALE, 0.93 * a, stroke=DARK, lw=4, sa=a)
            with LAY.role("title"):
                cv.text(d["big"], CX, 335, d.get("size", 120), RED if d.get("red", True) else DARK, a, maxw=SAFE["w"] - 50, shadow=False)
                if d.get("small"): cv.text(d["small"], CX, 455, 64, DARK, a, maxw=SAFE["w"] - 50, shadow=False)
        for d in CN:
            a = win(t, d["t0"], d["t1"], 0.18, 0.2)
            if a <= 0.01: continue
            v = WG.roll(t, d["t0"], float(d["from"]), float(d["to"]), d.get("d", 0.9)); y = d["y"]
            if d.get("plate"): cv.rrect(CX - 390, y - 125, 780, 270, 36, PALE, 0.95 * a, stroke=DARK, lw=5, sa=a)
            with LAY.role("big number"):
                cv.text(WG.fmtn(v, 0, d.get("prefix", ""), d.get("suffix", "")), CX, y, d.get("size", 170), RED, a, maxw=740, shadow=False)
                if d.get("sub"): cv.text(d["sub"], CX, y + 105, 56, DARK, a, maxw=740, shadow=False)
        if CTA and dim > 0.01:
            a = dim
            with LAY.role("cta"):
                cv.text("Comment", CX, 640, 96, DARK, a, shadow=False); p = 0.9 + 0.1 * WG.pop_s(t, CTA["t0"] + 0.1); w_ = min(850, cv.tw(CTA["word"], 134) + 120)
                cv.rrect(CX - w_ / 2 * p, 800 - 100 * p, w_ * p, 200 * p, 54, RED, a); cv.text(CTA["word"], CX, 800, 134, WHITE, a, maxw=w_ - 80, shadow=False)
                cv.text(CTA["sub"], CX, 975, 60, DARK, a, maxw=850, shadow=False)
        lab = credit or (D.get("note") if s_["kind"] in ("ink", "route", "graph") else None) or s_.get("src")
        la = still * seg(t, T.E(0), T.E(0) + 0.3) * (1 - seg(t, T.END - 0.6, T.END - 0.45))
        if lab and la > 0.01:
            w_ = min(SAFE["w"], cv.tw(lab, 36, False) + 36); cv.rrect(CX - w_ / 2, 1276, w_, 48, 14, PALE, 0.86 * la)
            with LAY.role("photo credit" if credit else "source"): cv.text(lab, CX, 1300, 36, DARK, la, bold=False, maxw=SAFE["w"] - 20, shadow=False)
        ha = 1 - seg(t, T.E(0) - 0.1, T.E(0) + 0.2)              # the hook is written in ink, *red* words
        if ha > 0.01:
            with LAY.role("hook"):
                for i, parts in enumerate(HKL):
                    P_ = [(p, RED if j % 2 else DARK) for j, p in enumerate(parts) if p]; z = 88; w_ = lambda z: sum(cv.tw(p, z) for p, _ in P_)
                    while w_(z) > SAFE["w"]: z -= 2
                    x = CX - w_(z) / 2
                    with LAY.group():
                        for p, col in P_: cv.text(p, x, HY + (i - (len(HKL) - 1) / 2) * 108, z, col, ha, align="l", maxw=2000, shadow=False); x += cv.tw(p, z)
        c2 = Canvas(cv.out())
        with LAY.role("subtitle"):
            _draw_subs(c2, CH, t, SUB_Y, 56)
            for a0, a1, he in HE:
                if he and a0 - 0.05 <= t < a1 - 0.05:
                    p = he.split("|"); i = min(len(p) - 1, int((t - a0) / max(0.1, a1 - a0) * len(p))); im = hebrew_img(p[i], 44, (255, 210, 63))
                    sc = min(1.0, (SAFE["w"] - 40) / im.shape[1]); w_ = im.shape[1] * sc + 30; c2.rrect(CX - w_ / 2, HE_Y - 31, w_, 62, 16, "#2A1809", 0.88)
                    c2.image(im, CX, HE_Y, sc, 1.0); lay_img(im, CX, HE_Y, sc, 1.0, p[i])
        return c2.out()

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(s_["t0"], "whoosh", -30) for s_ in SH[1:]] + [(d["t0"], "whoosh", -28) for d in TH] + [(d["t0"] + d["d"], "thud", -15) for d in TH]
    ev += [(d["t0"], "roll", d["t0"] + d.get("d", 0.9)) for d in CN] + [(d["t0"] + d["step"] * i, "pop", -30) for d in MK for i in range(len(d["pts"]))]
    if CTA: ev.append((CTA["t0"] + 0.1, "pop", -24))
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True, crf=19)
    return dict(voice=J["voice"], mix=aud, line_times=[[round(l["t0"], 2), l["text"]] for l in T.L])
