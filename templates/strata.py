"""strata: fall through the ground, one civilisation at a time. A tall stack of cut-away pictures (one per layer) and its
blueprint twin (white lines on deep blue). The camera falls from layer to layer; when it lands, a glowing scan line turns the
blueprint into the real thing. Look of the series "HOW IT WAS BUILT". First reel: Jerusalem, layer by layer (27 Dec 2026).

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  dir      folder with the pictures, all 1080 x 1345
  layers   [{img, focus}]        top to bottom; focus = 0..1, the height in the picture that the camera looks at
  cam      [{at, layer, zoom, zy, cx, d}]   camera moves: start time, target layer (may be 2.5), zoom, zy = separate height
                                  zoom (section view), cx = screen x of the column centre, d = seconds of the move
  scan     [{at, layer, d}]      the scan line runs down to the bottom of this layer (-1 = everything is blueprint)
  photo    [{at, until, photo, kb, credit}]  a real photo, full screen
  macro    [{at, until, img, kb}]            a close-up picture from `dir`: starts as blueprint, turns real
  title    [{at, until, big, small, from}]   title zone
  section  {at, until, count, unit, sub}     the section drawing: numbered layer lines and a counter
  labels   {at, until, rows: [[layer, text]]}   names beside the column
  dim      [{at, until, y, text, x0, x1}]    dimension arrow across the screen
  person   {at, until, x, foot, h, text}     outline of a person for scale
  lift     {at, layer, y0, y1, h}            the stones between y0 and y1 of the picture rise by h px
  seal     {at, until, he_at, he, en_at, en}    a lump of clay whose stamp is read
  depth    [[layer, metres]]                 the ruler; the number shows only near these layers
  cta      {at, until, word, sub}
  note     small label for every picture that is an illustration
Line fields: "say" (voice), "he" (small Hebrew line under the subtitle).
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
from common import _draw_subs
from photo_story import _load, _kb

HE_Y, SUB_Y = 1467, 1385
LH, FE, TOP = 1345, 160, 700                 # picture height, blend between pictures, extra sky above the first one
PITCH = LH - FE
CY = 860                                     # screen height that the camera looks at
BP0, BP1, INK = (96, 50, 12), (74, 36, 9), "#EAF4FF"     # blueprint paper (BGR), top and bottom


def blueprint(im):
    """a picture as white drawing lines on blue paper, with a faint grid"""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); g = cv2.createCLAHE(3.0, (8, 8)).apply(g); g = cv2.bilateralFilter(g, 7, 45, 7)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); m = cv2.GaussianBlur(cv2.magnitude(gx, gy), (0, 0), 0.8)
    e = np.clip((m / (np.percentile(m, 97) + 1e-6) - 0.22) / 0.78, 0, 1) ** 1.15
    h, w = g.shape; y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    out = np.array(BP0, np.float32) * (1 - y) + np.array(BP1, np.float32) * y + g[..., None] * np.array([0.20, 0.13, 0.05], np.float32)
    grid = np.zeros((h, w), np.float32); grid[::45] = grid[:, ::45] = 0.07; grid[::180] = grid[:, ::180] = 0.15
    k = np.maximum(e, grid)[..., None]
    return np.clip(out * (1 - k) + np.array([255, 246, 232], np.float32) * k, 0, 255).astype(np.uint8)


def stack(ims):
    """pictures on top of each other, blended into one tall picture"""
    n = len(ims); w = np.zeros((TOP + PITCH * n + FE, W, 3), np.float32)
    w[:TOP] = ims[0][:6].mean((0, 1))
    for k, im in enumerate(ims):
        a = np.ones((LH, 1, 1), np.float32)
        if k: a[:FE, 0, 0] = np.linspace(0, 1, FE)
        y = TOP + PITCH * k; w[y:y + LH] = w[y:y + LH] * (1 - a) + im * a
    return w.astype(np.uint8)


def clay(sz=760):
    """a small lump of clay with an oval stamp, lit from the left: height field + noise -> shading"""
    r = np.random.RandomState(7); yy, xx = np.mgrid[-1:1:sz * 1j, -1:1:sz * 1j].astype(np.float32)
    def noise(s): return cv2.resize(r.randn(s, s).astype(np.float32), (sz, sz), interpolation=cv2.INTER_CUBIC)
    rim = 0.80 + 0.05 * noise(7); d = np.sqrt((xx / 1.0) ** 2 + (yy / 0.86) ** 2) / rim
    hgt = np.sqrt(np.clip(1 - d ** 2.6, 0, 1)) * 0.55
    ov = np.sqrt((xx / 0.56) ** 2 + (yy / 0.47) ** 2); hgt -= 0.13 * np.clip((1.04 - ov) / 0.09, 0, 1)
    ln = (np.abs(yy + 0.02) < 0.016) & (np.abs(xx) < 0.47); hgt -= 0.03 * cv2.GaussianBlur(ln.astype(np.float32), (0, 0), 3)
    hgt += 0.012 * noise(26) + 0.006 * noise(90) + 0.0028 * noise(260); hgt = cv2.GaussianBlur(hgt, (0, 0), 1.4)
    gy, gx = np.gradient(hgt * sz / 2); nz = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)
    li = np.clip((gx * 0.62 + gy * 0.55 + 0.56) * nz, 0, 1.25)
    col = np.array([92, 132, 188], np.float32) * (0.86 + 0.07 * noise(14)[..., None]); rgb_ = np.clip(col * (0.10 + 1.0 * li[..., None]), 0, 255)
    al = np.clip((1 - d) / 0.02, 0, 1) * 255
    return np.dstack([rgb_[..., 2], rgb_[..., 1], rgb_[..., 0], al]).astype(np.uint8)


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S); CX = CXS()
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.1)); A = T.at
    LY = D["layers"]; ims = [cv2.resize(_load(f"{D['dir']}/{l['img']}"), (W, LH), interpolation=cv2.INTER_AREA) for l in LY]
    REAL = stack(ims); BLUE = blueprint(REAL); WH = REAL.shape[0]
    def fy(k):                                 # world height that the camera looks at for layer k (may be between two layers)
        i = max(0, min(len(LY) - 1, int(math.floor(k)))); f = lambda j: TOP + PITCH * j + LY[j]["focus"] * LH
        return f(i) + (f(min(i + 1, len(LY) - 1)) - f(i)) * (k - i)
    CAM = [dict(c, t=A(c["at"]), y=fy(c["layer"]) + c.get("dy", 0), z=c.get("zoom", 1.04), h=c.get("zy", c.get("zoom", 1.04)), x=c.get("cx", 540), dd=c.get("d", 0.8)) for c in D["cam"]]
    SCN = [dict(c, t=A(c["at"]), y=(TOP * 0.2 if c["layer"] < 0 else TOP + PITCH * c["layer"] + c.get("to", 0.94) * LH)) for c in D["scan"]]
    PH = [dict(p, t0=A(p["at"]), t1=A(p["until"]), im=_load(p["photo"])) for p in D.get("photo", [])]
    MC = [dict(p, t0=A(p["at"]), t1=A(p["until"]), im=_load(f"{D['dir']}/{p['img']}")) for p in D.get("macro", [])]
    for p in MC: p["bp"] = blueprint(p["im"])
    TT = [dict(d, t0=A(d["at"]), t1=A(d["until"])) for d in D.get("title", [])]
    DM = [dict(d, t0=A(d["at"]), t1=A(d["until"])) for d in D.get("dim", [])]
    one = lambda k: dict(D[k], t0=A(D[k]["at"]), t1=A(D[k].get("until"), T.END)) if D.get(k) else None
    SEC, LAB, PER, LIFT, SEAL, CTA = (one(k) for k in ("section", "labels", "person", "lift", "seal", "cta"))
    CLAY = clay() if SEAL else None; HEI = hebrew_img(SEAL["he"], 150, (255, 210, 63)) if SEAL else None
    DEP = [(fy(k), m) for k, m in D.get("depth", [])]
    CH = sub_chunks(T, S.get("subs_replace")); hook_img = hook_make(S); HY = D.get("hook_y", 640)
    HE = [(l["t0"], T.L[k + 1]["t0"] if k + 1 < len(T.L) else T.END, S["lines"][k].get("he")) for k, l in enumerate(T.L)]
    y_ = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - y_ / 620, 0, 1) ** 1.1 * 0.72, np.clip((y_ - 1060) / 420, 0, 1) ** 1.1 * 0.62))[..., None]

    def cam(t):
        """camera (y, zoom, height zoom, column x): every move starts from wherever the camera is at that moment"""
        v = None
        for c in CAM:
            if v is None: v = (c["y"], c["z"], c["h"], c["x"]); drift = c; continue
            if t < c["t"]: break
            u = ease((t - c["t"]) / c["dd"]); b = (c["y"], c["z"], c["h"], c["x"])
            lg = lambda p, q: math.exp(math.log(p) + (math.log(q) - math.log(p)) * u)
            v = (v[0] + (b[0] - v[0]) * u, lg(v[1], b[1]), lg(v[2], b[2]), v[3] + (b[3] - v[3]) * u); drift = c
        k = max(0.0, t - drift["t"]) * (0 if v[1] < 1 else 1)          # a slow push-in while the camera rests
        g = 1 + min(0.09, 0.016 * k); return v[0] + drift.get("creep", 10) * k, v[1] * g, v[2] * g, v[3]

    def scan_y(t):
        y = SCN[0]["y"]; on = 0.0
        for c in SCN[1:]:
            if t < c["t"]: break
            u = min(1.0, (t - c["t"]) / c.get("d", 0.7)); y = y + (c["y"] - y) * (u * u * (3 - 2 * u)); on = 1.0 if u < 1 else 0.0
        return y, on

    def world(t):
        y, z, h, x = cam(t); sy, on = scan_y(t)
        a, b = max(0, int(y - CY / h) - 4), min(WH, int(y + (H - CY) / h) + 4); k = int(round(sy))
        src = np.empty((b - a, W, 3), np.uint8); m = min(max(k, a), b); src[:m - a] = REAL[a:m]; src[m - a:] = BLUE[m:b]
        if LIFT and t >= LIFT["t0"]:           # the paving stones rise and leave a dark gap that glows blue
            o = TOP + PITCH * LIFT["layer"]; p, q = int(o + LIFT["y0"] * LH) - a, int(o + LIFT["y1"] * LH) - a
            up = int(LIFT["h"] * ease((t - LIFT["t0"]) / 0.9))
            if up > 0 and p - up > 0 and q < b - a:
                sl = src[p:q].copy(); src[p:q] = (src[p:q] * 0.12 + np.array([60, 34, 10])).astype(np.uint8); src[p - up:q - up] = sl
        if h < 0.6: src = cv2.resize(src, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA); f = 2.0
        else: f = 1.0
        M = np.array([[z * f, 0, x - 540 * z], [0, h * f, CY - (y - a) * h]], np.float64)
        out = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(84, 42, 10))
        v = abs(cam(t + 0.017)[0] - cam(t - 0.017)[0]) * h
        if v > 14: out = cv2.blur(out, (1, int(min(110, v * 0.7)) | 1))
        return out, (y, z, h, x), CY + (sy - y) * h, on

    def cover(pic, bp, kb, u, wipe):
        v = [kb[j] + (kb[j + 3] - kb[j]) * u for j in range(3)]; im = _kb(pic, *v).astype(np.uint8)
        if wipe < 1:
            k = int(H * wipe); b = _kb(bp, *v).astype(np.uint8); im[k:] = b[k:]
        return im

    def frame(t):
        base, C, sy, on = world(t); line_y = sy if on else None; seen = "world"; credit = None; al_w = 1.0
        for p in PH + MC:
            a = win(t, p["t0"], p["t1"], 0.12, 0.18)
            if a <= 0.01: continue
            u = min(1.0, (t - p["t0"]) / (p["t1"] - p["t0"])); w_ = min(1.0, max(0.0, (t - p["t0"] - 0.25) / 0.6)) if "bp" in p else 1.0
            im = cover(p["im"], p.get("bp"), p.get("kb", [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]), u, w_)
            base = cv2.addWeighted(base, 1 - a, im, a, 0); al_w = 1 - a; seen = "pic"; credit = p.get("credit")
            line_y = H * w_ if 0 < w_ < 1 else None
        if SEAL:
            sa = win(t, SEAL["t0"], SEAL["t1"], 0.25, 0.25); 
            if sa > 0.01: base = (base * (1 - 0.72 * sa)).astype(np.uint8)
        dim = 0.55 * win(t, CTA["t0"], CTA["t1"], 0.2, 0.2) if CTA else 0
        cv = Canvas((base * VIG * (1 - dim)).astype(np.uint8)); c = cv.c; y, z, h, x = C
        if line_y is not None and -40 < line_y < H + 40:
            for lw, a in ((60, 0.10), (26, 0.22), (7, 1.0)): cv.line([(0, line_y), (W, line_y)], "#8FE3FF" if lw > 7 else "#FFFFFF", lw, a)
        Y = lambda wy: CY + (wy - y) * h; X = lambda wx: x + (wx - 540) * z
        # ---- ruler with the depth, only when the camera is close and the world is on screen
        ra = al_w * (1 - dim * 1.8) * (1 if h > 0.7 else 0) * (0 if SEAL and win(t, SEAL["t0"], SEAL["t1"]) > 0.3 else 1) * seg(t, T.E(0) + 0.1, T.E(0) + 0.5)
        if ra > 0.02 and DEP:
            cv.line([(78, 560), (78, 1240)], INK, 4, 0.9 * ra)
            for wy in range(int((y - (CY - 560) / h) // 60 + 1) * 60, int(y + (1240 - CY) / h), 60):
                cv.line([(78, Y(wy)), (78 + (34 if wy % 300 == 0 else 18), Y(wy))], INK, 3, 0.8 * ra)
            for wy, m in DEP:
                a = ra * max(0.0, 1 - abs(y - wy) / 420)
                if a > 0.02:
                    s_ = f"{m} m"; w_ = cv.tw(s_, 58) + 44; cv.rrect(78, CY - 44, w_, 88, 20, YEL, a)
                    with LAY.role("map label"): cv.text(s_, 78 + w_ / 2, CY, 58, NAVY0, a, shadow=False)
        # ---- section drawing: numbered layer lines, counter
        if SEC:
            a = win(t, SEC["t0"], SEC["t1"], 0.25, 0.2)
            if a > 0.01:
                y0, y1 = Y(TOP + 0.45 * LH), Y(WH - 0.40 * LH); n = SEC["count"]; k = min(n, 1 + int(max(0, t - SEC["t0"] - 0.15) / SEC.get("d", 0.9) * n))
                l, r = X(0), X(W); cv.rrect(l, Y(TOP * 0.55), r - l, Y(WH) - Y(TOP * 0.55), 6, None, stroke=INK, lw=4, sa=a)
                for i in range(k):
                    yy = y0 + (y1 - y0) * i / (n - 1); f = 1.0 if i == k - 1 else 0.75
                    cv.line([(l, yy), (r + 46, yy)], YEL if i == k - 1 else INK, 6 if i == k - 1 else 4, f * a)
                with LAY.role("big number"):
                    cv.text(str(k), 700, 780, 300, YEL, a, maxw=380); cv.text(SEC["unit"], 700, 965, 84, WHITE, a, maxw=400)
                    if SEC.get("sub"): cv.text(SEC["sub"], 700, 1060, 54, INK, a, maxw=420)
        if LAB:
            for i, (k, s_) in enumerate(LAB["rows"]):
                a = win(t, LAB["t0"] + 0.35 + 0.28 * i, LAB["t1"], 0.25, 0.2)
                if a <= 0.01: continue
                yy = Y(fy(k)); r = X(W); cv.line([(r - 30, yy), (r + 34, yy)], YEL, 6, a); cv.circ(r - 30, yy, 11, YEL, a)
                with LAY.role("map label"): cv.text(s_, r + 50, yy, 50, WHITE, a, align="l", maxw=SAFE["x1"] - r - 50)
        for d in DM:
            a = al_w * win(t, d["t0"], d["t1"], 0.15, 0.2)
            if a <= 0.01: continue
            u = eout((t - d["t0"]) / 0.6); xm = (d["x0"] + d["x1"]) / 2; l, r = xm + (d["x0"] - xm) * u, xm + (d["x1"] - xm) * u; yy = Y(TOP + PITCH * d["layer"] + d["y"] * LH)
            cv.line([(l, yy), (r, yy)], "#0B1730", 14, 0.55 * a); cv.line([(l, yy), (r, yy)], WHITE, 7, a)
            for e_, s_ in ((l, 1), (r, -1)):
                cv.line([(e_ + 30 * s_, yy - 20), (e_, yy), (e_ + 30 * s_, yy + 20)], WHITE, 7, a); cv.line([(e_, yy - 44), (e_, yy + 44)], WHITE, 5, a)
            w_ = cv.tw(d["text"], 84) + 56; cv.rrect(xm - w_ / 2, yy - 58, w_, 116, 26, "#0B2A5B", 0.95 * a, stroke=WHITE, lw=4, sa=a)
            with LAY.role("map label"): cv.text(d["text"], xm, yy, 84, WHITE, a, shadow=False)
        if PER:
            a = al_w * win(t, PER["t0"], PER["t1"], 0.25, 0.2)
            if a > 0.01:
                fx, ft, ph = PER["x"], Y(TOP + PITCH * PER["layer"] + PER["foot"] * LH), PER["h"] * h * eout((t - PER["t0"]) / 0.5)
                q = ph / 100
                for col, lw in (("#0B1730", 15 * q), (WHITE, 9 * q)):
                    cv.circ(fx, ft - 91 * q, (9 if col == WHITE else 12) * q, col, a)
                    for pts in ([(0, 76), (0, 42)], [(0, 42), (-9, 4)], [(0, 42), (9, 4)], [(0, 74), (-15, 48)], [(0, 74), (15, 48)]):
                        cv.line([(fx + px_ * q, ft - py * q) for px_, py in pts], col, lw, a)
                with LAY.role("map label"): cv.text(PER["text"], fx, ft - ph - 44, 56, YEL, a)
        # ---- clay stamp
        if SEAL:
            a = win(t, SEAL["t0"], SEAL["t1"], 0.25, 0.25)
            if a > 0.01:
                p = 0.55 + 0.45 * eout((t - SEAL["t0"]) / 0.7); cv.image(CLAY, CX, 800, p * (0.92 + 0.012 * (t - SEAL["t0"])), a)
                ha = a * seg(t, A(SEAL["he_at"]), A(SEAL["he_at"]) + 0.4); ea = a * seg(t, A(SEAL["en_at"]), A(SEAL["en_at"]) + 0.3)
                if ha > 0.01: cv.image(HEI, CX, 800, 1.0, ha); lay_img(HEI, CX, 800, 1.0, ha, SEAL["he"], role="big number")
                with LAY.role("map label"): cv.text(SEAL["en"], CX, 1210, 72, WHITE, ea, maxw=SAFE["w"])
        for d in TT:
            a = win(t, d["t0"], d["t1"], 0.18, 0.15)
            if a <= 0.01: continue
            with LAY.role("title"):
                s_ = d["big"]
                if d.get("from") is not None: s_ = WG.fmtn(WG.roll(t, d["t0"], float(d["from"]), float(d["to"]), 0.8), 0) if t < d["t0"] + 0.85 else d["big"]
                cv.text(s_, CX, 335, d.get("size", 140), YEL, a, maxw=SAFE["w"])
                if d.get("small"): cv.text(d["small"], CX, 458, 66, WHITE, a, maxw=SAFE["w"])
        if CTA:
            a = win(t, CTA["t0"], CTA["t1"], 0.2, 0.2)
            if a > 0.01:
                with LAY.role("cta"):
                    cv.text("Comment", CX, 640, 96, WHITE, a); p = 0.9 + 0.1 * WG.pop_s(t, CTA["t0"] + 0.1); w_ = min(850, cv.tw(CTA["word"], 124) + 110)
                    cv.rrect(CX - w_ / 2 * p, 800 - 100 * p, w_ * p, 200 * p, 54, YEL, a); cv.text(CTA["word"], CX, 800, 124, NAVY0, a, maxw=w_ - 80, shadow=False)
                    cv.text(CTA["sub"], CX, 975, 60, WHITE, a, maxw=850)
        s_ = credit or D.get("note")
        if s_:
            with LAY.role("photo credit" if credit else "source"): cv.text(s_, CX, 1300, 36, "#C9D6EA", 0.9 * seg(t, T.E(0) + 0.1, T.E(0) + 0.4) * (1 - seg(t, T.END - 0.6, T.END - 0.45)), bold=False, maxw=SAFE["w"])
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, T.E(0) - 0.25, HY, 1.0); c2 = Canvas(out)
        with LAY.role("subtitle"):
            _draw_subs(c2, CH, t, SUB_Y, 56)
            for a0, a1, he in HE:
                if he and a0 - 0.05 <= t < a1 - 0.05:
                    p = he.split("|"); i = min(len(p) - 1, int((t - a0) / max(0.1, a1 - a0) * len(p))); im = hebrew_img(p[i], 44, (255, 210, 63))
                    sc = min(1.0, SAFE["w"] / im.shape[1]); c2.image(im, CX, HE_Y, sc, 1.0); lay_img(im, CX, HE_Y, sc, 1.0, p[i])
        return c2.out()

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(c["t"], "whoosh", -29) for c in CAM[1:]] + [(p["t0"], "whoosh", -33) for p in PH + MC]
    if SEC: ev.append((SEC["t0"] + 0.15, "roll", SEC["t0"] + 0.15 + SEC.get("d", 0.9)))
    if CTA: ev.append((CTA["t0"] + 0.1, "pop", -24))
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True, crf=19)
    return dict(voice=J["voice"], mix=aud, line_times=[[round(l["t0"], 2), l["text"]] for l in T.L])
