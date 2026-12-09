"""claim_split (@noamroz__ "conflict" remakes, 9 Dec 2026): the accusation against the record, as a split screen.

Look: two worlds that never mix. THE CLAIM lives in deep crimson (top or left), THE RECORD in navy with sky light and yellow
numbers (bottom or right). A slanted glowing seam divides them. Every beat is one scene; scenes wipe in from the right on a
slanted sky edge (whoosh). "Israel Facts" mark top left, small source chips, burned-in 64 px subtitles, connect-the-dots
ending drawn with this reel's own facts as the dots, and a circular ending (the last scene is the claim again, then the
last 0.5 s dissolves into frame 0).

Frame 0 (scene kind "claim"): the hook in the crimson half, a yellow counter already moving in the navy half (by 1.5 s it
has landed), a stamp ("LET'S CHECK") slams on the seam on the "Really?" beat.

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  scenes  [{kind, at, ...}] in order; a scene shows from its `at` until the next scene's `at`.
    claim    label ("THE CLAIM"), label2 ("THE RECORD"), seam (y, default 960), hook_size (default 112),
             teaser {value, from, dec, prefix, suffix, era (years as BCE/CE), dur, sub, txt}, stamp {text, at}
    split    title, unit, left/right {label, flag, emo, value, dec, prefix, suffix, txt, sub}, vmax, punch {txt, sub, at},
             left is the yellow side, right the sky side (never red: red is only the claim's colour)
    rank     title, unit, rows [{label, flag, emo, value (null = "no data"), dec, prefix, suffix, txt, hl, at}] best first,
             vmax, punch {txt, sub, at}, note
    photo    file (repo path, pulled into the sparse CI checkout), credit, kb [cx0, cy0, z0, cx1, cy1, z1], dim,
             year (big yellow chip), title (*word* yellow), sub, low (true: text block lower, for portraits)
    duel     two photos side by side (left/right halves): left {file, credit, kb, tag}, right {...}, title, sub
    verdict  claim (text in the crimson half), strike_at, strike (default true; false = the claim only fades), big {value, from, dec, prefix, suffix, era, txt, sub}, stamp {text, at}
    card     title (*word* yellow), sub, emo, photo {file, credit, kb, dim}
    dots     dots [{label, at}] (this reel's facts), text ("We connect the dots."), follow ("Follow *@noamroz__*"), text_at
  brand    "Israel Facts" ("" = none);  subs_y (1650), subs_size (64), src_y (1532)
"""
import os, sys, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
from map_counter import draw_brand

LAB = "#C9D6EA"; DARK = "#0B1A3C"; GREYP = "#5B6B85"
CR0, CR1, CRH = "#2B0710", "#7A1626", "#FF5A64"          # crimson claim world
NV0, NV1 = "#061229", "#163261"                          # navy record world
YW0, YW1 = "#0A1C3E", "#1B3E78"                          # split: yellow side (navy, warmer light)
SK0, SK1 = "#04202E", "#0D4A66"                          # split: sky side (deep teal)


def _bgr(h): r, g, b = rgb(h); return np.array([b, g, r], np.float32) * 255


def _grad(c0, c1, vertical=True):
    a, b = _bgr(c0), _bgr(c1)
    u = (np.arange(H, dtype=np.float32) / H)[:, None, None] if vertical else (np.arange(W, dtype=np.float32) / W)[None, :, None]
    g = a * (1 - u) + b * u
    return np.broadcast_to(g, (H, W, 3)).astype(np.float32).copy()


G_CLAIM = _grad(CR0, CR1); G_REC = _grad(NV1, NV0); G_YEL = _grad(YW1, YW0); G_SKY = _grad(SK1, SK0)
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
GLOW = np.exp(-(((_xx - 540) / 620) ** 2 + ((_yy - 1250) / 520) ** 2))[..., None].astype(np.float32)
del _yy, _xx


def _grid(t, speed=16.0, step=120, alpha=0.06):
    off = int(t * speed) % step
    g = np.zeros((H, W), np.float32); g[:, (np.arange(W) + off) % step == 0] = 1; g[(np.arange(H) + off) % step == 0, :] = 1
    return g[..., None] * _bgr(SKY)[None, None] * alpha


def _photo(path):
    p = path if os.path.isabs(path) else os.path.join(REPO, path)
    if not os.path.exists(p):                          # the CI checkout is sparse (templates/ only): pull the photo in
        subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + path], check=False, capture_output=True)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: raise SystemExit(f"claim_split: cannot read photo {path}")
    return im


def _kb(im, cx, cy, z, w_=W, h_=H):
    h, w = im.shape[:2]; s = max(w_ / w, h_ / h) * max(1.0, z)
    cw, ch = w_ / s, h_ / s
    x0 = min(max(cx * w - cw / 2, 0), w - cw); y0 = min(max(cy * h - ch / 2, 0), h - ch)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(im, M, (w_, h_), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)


def _poly_mask(pts):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [np.array(pts, np.int32)], 255, cv2.LINE_AA)
    return (m.astype(np.float32) / 255)[..., None]


def fmt_val(v, d, done=True):
    """number formatting with optional era (years) and a fixed final text"""
    if done and d.get("txt"): return d["txt"]
    if d.get("era"):
        y = int(round(v))
        return f"{-y} BCE" if y < 0 else (f"{y} CE" if y < 1000 else f"{y}")
    dec = d.get("dec")
    if dec is None:
        vv = d.get("value"); dec = len(repr(float(vv)).split(".")[1].rstrip("0")) if isinstance(vv, float) else 0
    return WG.fmtn(v, int(dec), d.get("prefix", ""), d.get("suffix", ""))


def run(S):
    D = S["data"]; work = workdir(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    BRAND = D.get("brand", "Israel Facts")
    SC = [dict(s) for s in D["scenes"]]
    for i, s in enumerate(SC):
        s["t0"] = A(s.get("at", 0.0))
        s["t1"] = A(s["until"]) if s.get("until") is not None else (SC[i + 1]["t0"] if False else None)
    for i, s in enumerate(SC):
        if s["t1"] is None: s["t1"] = SC[i + 1]["t0"] if i + 1 < len(SC) else T.END + 1
        k = s["kind"]
        if k in ("photo", "card") and (s.get("file") or (s.get("photo") or {}).get("file")):
            s["_im"] = _photo(s.get("file") or s["photo"]["file"])
        if k == "duel":
            s["_iml"] = _photo(s["left"]["file"]); s["_imr"] = _photo(s["right"]["file"])
        if k == "rank":
            for j, r in enumerate(s["rows"]):
                r["t"] = A(r["at"]) if r.get("at") is not None else s["t0"] + 0.3 + 0.16 * j
        if k == "split":
            for j, side in enumerate(("left", "right")):
                sd = s[side]; sd["t"] = A(sd["at"]) if sd.get("at") is not None else s["t0"] + 0.3 + 0.45 * j
        if s.get("punch"):
            p = s["punch"]; s["pt"] = A(p["at"]) if p.get("at") is not None else s["t0"] + 1.6
        if s.get("stamp"): s["st"] = A(s["stamp"].get("at"), s["t0"] + 1.0)
        if k == "verdict": s["sk"] = A(s.get("strike_at"), s["t0"] + 0.8)
        if k == "dots":
            for j, d in enumerate(s["dots"]): d["t"] = A(d["at"]) if d.get("at") is not None else s["t0"] + 0.25 + 0.28 * j
            s["tt"] = A(s.get("text_at"), s["dots"][-1]["t"] + 0.4)
    hook_img = HK.make(S["_hook"], size=int(D.get("hook_size", 112)), maxw=940)
    CH = sub_chunks(T, S.get("subs_replace")); SUBY = D.get("subs_y", 1650); SUBS = D.get("subs_size", 64)

    # ------------------------------------------------------------------ helpers
    def pill(cv, txt, x, y, col, a, fg=WHITE, sz=40, align="c"):
        w = cv.tw(txt, sz) + 56
        x0 = x - w / 2 if align == "c" else x
        cv.rrect(x0, y - 33, w, 66, 33, col, a); cv.text(txt, x0 + w / 2, y, sz, fg, a, maxw=w, shadow=False)

    def stamp(cv, txt, x, y, ts, t, a, col=YEL, ang=-6):
        if t < ts: return
        u = (t - ts) / 0.28; s_ = 1 + 1.4 * (1 - eout(min(1, u))); al = a * min(1, u * 3)
        c = cv.c; c.save(); c.translate(x, y); c.rotate(math.radians(ang)); c.scale(s_, s_)
        w = cv.tw(txt, 84) + 90
        cv.rrect(-w / 2, -66, w, 132, 22, "#0B1730", 0.92 * al, stroke=col, lw=8, sa=al)
        cv.text(txt, 0, 0, 84, col, al, maxw=w - 40, shadow=False); c.restore()

    def sticker(cv, p, ts, t, y, a):
        if ts is None or t < ts: return
        pp = WG.pop_s(t, ts); sub = p.get("sub"); bh = 150 if sub else 120
        w = max(cv.tw(p["txt"], 84) + 80, (cv.tw(sub, 42, False) + 60) if sub else 0, 260); w = min(w, 1000)
        al = a * min(1, pp); c = cv.c; c.save(); c.translate(540, y); c.scale(min(1.12, pp), min(1.12, pp)); c.translate(-540, -y)
        cv.rrect(540 - w / 2, y - bh / 2, w, bh, 34, YEL, al)
        cv.text(p["txt"], 540, y - (22 if sub else 0), 84, DARK, al, maxw=w - 30, shadow=False, minsz=48)
        if sub: cv.text(sub, 540, y + 44, 42, DARK, al, maxw=w - 30, shadow=False, bold=False, minsz=36)
        c.restore()

    def wrapped(cv, txt, cy, a, sz, maxw=960, col=WHITE):
        toks, hl = [], False
        for w in txt.replace("|", " | ").split():
            if w == "|": toks.append(("|", False)); continue
            on = w.startswith("*"); off = w.rstrip(".,!?:;").endswith("*")
            toks.append((w.replace("*", ""), hl or on)); hl = (hl or on) and not off
        lines = [[]]
        for tk in toks:
            if tk[0] == "|": lines.append([]); continue
            if lines[-1] and cv.tw(" ".join(x[0] for x in lines[-1] + [tk]), sz) > maxw: lines.append([tk])
            else: lines[-1].append(tk)
        lines = [l for l in lines if l]
        lh = sz * 1.18; y0 = cy - lh * (len(lines) - 1) / 2
        for i, ln in enumerate(lines):
            parts = [(w + (" " if k < len(ln) - 1 else ""), YEL if h else col) for k, (w, h) in enumerate(ln)]
            cv.rich(parts, 540, y0 + i * lh, sz, a, maxw + 40)

    def credit(cv, txt, y=1452, a=0.85, cx=540, maxw=1000):
        if not txt or a <= 0.01: return
        if cv.tw(txt, 36, False) <= maxw: cv.text(txt, cx, y, 36, LAB, a, bold=False, maxw=maxw, minsz=36); return
        w = txt.split(); best = None
        for k in range(1, len(w)):
            l1, l2 = " ".join(w[:k]), " ".join(w[k:]); m = max(cv.tw(l1, 36, False), cv.tw(l2, 36, False))
            if best is None or m < best[0]: best = (m, l1, l2)
        cv.text(best[1], cx, y - 22, 36, LAB, a, bold=False, maxw=maxw, minsz=36); cv.text(best[2], cx, y + 22, 36, LAB, a, bold=False, maxw=maxw, minsz=36)

    def seam_pts(y, t, slant=70):
        wob = 6 * math.sin(t * 2.1)
        return (0, y + slant + wob), (W, y - slant - wob)

    def draw_seam(cv, p0, p1, a, col=YEL):
        cv.line([p0, p1], col, 22, 0.10 * a); cv.line([p0, p1], col, 10, 0.25 * a); cv.line([p0, p1], "#FFFFFF", 3.5, 0.95 * a)

    # ------------------------------------------------------------------ scenes: each returns a float32 BGR image
    def sc_claim(s, t):
        sy = s.get("seam", 960); lt = t - s["t0"]
        (x0, y0), (x1, y1) = seam_pts(sy, t)
        top = _poly_mask([(0, 0), (W, 0), (x1, y1), (x0, y0)])
        base = G_CLAIM * top + (G_REC + _grid(t) + GLOW * _bgr(SKY) * 0.16) * (1 - top)
        cv = Canvas(base)
        pulse = 0.5 + 0.5 * math.sin(t * 5)
        pill(cv, s.get("label", "THE CLAIM"), 540, 330, CRH, 0.95, sz=42)
        pill(cv, s.get("label2", "THE RECORD"), 540, sy + 150, SKY, 0.95, fg=DARK, sz=42)
        tz = s.get("teaser") or {}
        if tz:
            d0 = float(tz.get("delay", 0.25)); dur = float(tz.get("dur", 1.1))
            u = eout((lt - d0) / dur); v = float(tz.get("from", 0)) + (float(tz["value"]) - float(tz.get("from", 0))) * u
            done = u > 0.995
            cy = sy + 380
            cv.text(fmt_val(v, tz, done), 540, cy, tz.get("size", 190), YEL, 1.0, maxw=980, minsz=90)
            if tz.get("sub"): cv.text(tz["sub"], 540, cy + 150, 52, WHITE, seg(lt, d0 + dur - 0.3, d0 + dur + 0.1), maxw=960, bold=False)
        draw_seam(cv, (x0, y0), (x1, y1), 0.8 + 0.2 * pulse)
        out = cv.out().astype(np.float32)
        hp = 0.96 + 0.04 * eout(lt / 0.25)
        out = HK.paste(out, hook_img, 540, s.get("hook_y", 600), hp, 1.0)
        if s.get("stamp"):
            cv = Canvas(out); stamp(cv, s["stamp"]["text"], 540, sy, s["st"], t, 1.0, YEL, -5); out = cv.out().astype(np.float32)
        return out

    def sc_split(s, t):
        lt = t - s["t0"]
        sl = 50 * math.sin(t * 1.3) * 0.4
        TB = 520
        left = _poly_mask([(0, TB), (540 + 50 + sl, TB), (540 - 60 - sl, H), (0, H)])
        top = _poly_mask([(0, 0), (W, 0), (W, TB), (0, TB)])
        base = (G_YEL + GLOW * _bgr(YEL) * 0.05) * left + (G_SKY + _grid(t, 10, 120, 0.05)) * (1 - left)
        base = base * (1 - top) + (G_REC * 0.85) * top
        cv = Canvas(base)
        cv.line([(0, TB), (W, TB)], SKY, 3, 0.5)
        draw_seam(cv, (540 + 50 + sl, TB), (540 - 60 - sl, H), 0.9, SKY)
        WG.title(cv, s.get("title", ""), 370, seg(lt, 0.05, 0.35), 70, maxw=960)
        if s.get("unit"): cv.text(s["unit"], 540, 470, 44, LAB, seg(lt, 0.1, 0.4), bold=False, maxw=960)
        L, R = s["left"], s["right"]
        vmax = s.get("vmax") or max(L.get("value") or 0, R.get("value") or 0) or 1
        base_y, hmax = 1400, 340
        for side, cx, col in ((L, 280, YEL), (R, 800, SKY)):
            ra = seg(t, side["t"] - 0.15, side["t"] + 0.2)
            if ra <= 0.01: continue
            if side.get("flag"): WG.flag(cv, side["flag"], cx, 640, 120, ra)
            elif side.get("emo"): WG.emo(cv, side["emo"], cx, 640, 120, ra)
            cv.text(side["label"], cx, 750, 60, WHITE, ra, maxw=440, minsz=40)
            if side.get("value") is None:
                cv.rrect(cx - 130, base_y - 80, 260, 80, 40, GREYP, ra); cv.text("no data", cx, base_y - 40, 46, WHITE, ra, shadow=False); continue
            u = eout((t - side["t"]) / 1.0); v = side["value"] * u
            h = max(16, hmax * (side["value"] / vmax) * u)
            cv.rrect(cx - 120, base_y - h, 240, h, 28, col, 0.95 * ra)
            cv.text(fmt_val(v, side, u > 0.995), cx, base_y - h - 62, 100, col, ra, maxw=430, minsz=56)
            if side.get("sub"): cv.text(side["sub"], cx, base_y + 50, 40, LAB, ra, bold=False, maxw=460, minsz=36)
        # VS badge on the seam
        va = seg(lt, 0.2, 0.5)
        cv.circ(540, 690, 62 * (0.9 + 0.1 * va), DARK, 0.95 * va, stroke=WHITE, lw=4); cv.text("VS", 540, 690, 52, WHITE, va, shadow=False)
        if s.get("punch"): sticker(cv, s["punch"], s.get("pt"), t, s["punch"].get("y", 870), 1.0)
        return cv.out().astype(np.float32)

    def sc_rank(s, t):
        lt = t - s["t0"]
        cv = Canvas(G_REC + _grid(t) + GLOW * _bgr(SKY) * 0.10)
        WG.title(cv, s.get("title", ""), 370, seg(lt, 0.05, 0.35), 70, maxw=960)
        if s.get("unit"): cv.text(s["unit"], 540, 466, 44, LAB, seg(lt, 0.1, 0.4), bold=False, maxw=960)
        rows = s["rows"]; n = len(rows); rowh = min(112, 820 // max(1, n)); y0 = 570 + rowh / 2
        vals = [r["value"] for r in rows if r.get("value") is not None]; vmax = s.get("vmax") or max(vals)
        xl, xb, bwmax = 56, 450, 380
        for k, r in enumerate(rows):
            y = y0 + k * rowh; ra = seg(t, r["t"] - 0.1, r["t"] + 0.2)
            if ra <= 0.01: continue
            if r.get("hl"): cv.rrect(36, y - rowh / 2 + 6, 1008, rowh - 12, 24, YEL, 0.16 * ra, stroke=YEL, lw=3, sa=0.8 * ra)
            if r.get("flag"): WG.flag(cv, r["flag"], xl + 36, y, 62, ra)
            elif r.get("emo"): WG.emo(cv, r["emo"], xl + 36, y, 62, ra)
            cv.text(r["label"], xl + 84, y, 58, YEL if r.get("hl") else WHITE, ra, align="l", maxw=xb - xl - 96, minsz=40)
            if r.get("value") is None:
                cv.rrect(xb, y - 30, 200, 60, 30, GREYP, ra); cv.text("no data", xb + 100, y, 42, WHITE, ra, maxw=190, shadow=False)
                continue
            u = eout((t - r["t"]) / 0.8); v = r["value"] * u
            w1 = max(12, bwmax * v / vmax)
            cv.rrect(xb, y - rowh * 0.3, w1, rowh * 0.6, 16, YEL if r.get("hl") else SKY, ra)
            cv.text(fmt_val(v, r, u > 0.995), xb + w1 + 18, y, 58, YEL if r.get("hl") else WHITE, ra, align="l",
                    maxw=1060 - xb - w1 - 18, minsz=40)
        if s.get("punch"): sticker(cv, s["punch"], s.get("pt"), t, min(1420, y0 + n * rowh + 50), 1.0)
        if s.get("note"): credit(cv, s["note"], 1450, seg(lt, 0.4, 0.8))
        return cv.out().astype(np.float32)

    VIG = None
    def sc_photo(s, t):
        nonlocal VIG
        if VIG is None:
            y_ = np.arange(H, dtype=np.float32)[:, None]
            VIG = (1 - np.maximum(np.clip(1 - y_ / 520, 0, 1) ** 1.5 * 0.55, np.clip((y_ - 900) / 800, 0, 1) ** 1.0 * 0.88))[..., None]
        kb = s.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]
        u = ease((t - s["t0"]) / max(0.6, s["t1"] - s["t0"] + 0.3))
        img = _kb(s["_im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
        dim = s.get("dim", 0.15)
        img = img * (1 - dim) * VIG + _bgr(NV0) * (1 - VIG) * 0.9
        cv = Canvas(img); lt = t - s["t0"]
        if s.get("year"):
            ya = seg(lt, 0.15, 0.45); w = cv.tw(s["year"], 96) + 80; yy = 1060 + (170 if s.get("low") else 0)
            c = cv.c; c.save(); c.translate(540, yy); c.scale(0.9 + 0.1 * ya, 0.9 + 0.1 * ya); c.translate(-540, -yy)
            cv.rrect(540 - w / 2, yy - 70, w, 140, 36, YEL, ya); cv.text(s["year"], 540, yy, 96, DARK, ya, maxw=w - 30, shadow=False)
            c.restore()
        if s.get("title"): wrapped(cv, s["title"], 1215 + (130 if s.get("low") else 0), seg(lt, 0.3, 0.6), 72, 960)
        if s.get("sub"): cv.text(s["sub"], 540, 1335 + (95 if s.get("low") else 0), 46, LAB, seg(lt, 0.45, 0.75), bold=False, maxw=980, minsz=36)
        if s.get("credit"): credit(cv, "Photo: " + s["credit"], 312, 0.85 * seg(lt, 0.2, 0.5))
        return cv.out().astype(np.float32)

    def sc_duel(s, t):
        lt = t - s["t0"]; out = np.zeros((H, W, 3), np.float32)
        for side, x0, im in (("left", 0, s["_iml"]), ("right", 540, s["_imr"])):
            d = s[side]; kb = d.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.1]
            u = ease(lt / max(0.6, s["t1"] - s["t0"]))
            img = _kb(im, kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u, 540, H)
            out[:, x0:x0 + 540] = img * (1 - d.get("dim", 0.2))
        y_ = np.arange(H, dtype=np.float32)[:, None, None]
        out = out * (1 - np.clip((y_ - 950) / 600, 0, 0.9)) + _bgr(NV0) * np.clip((y_ - 950) / 600, 0, 0.9)
        cv = Canvas(out)
        draw_seam(cv, (540, 0), (540, H), 1.0, YEL)
        for side, cx in (("left", 270), ("right", 810)):
            d = s[side]
            if d.get("tag"): pill(cv, d["tag"], cx, 560, YEL if side == "left" else SKY, seg(lt, 0.2, 0.45), fg=DARK, sz=44)
            if d.get("credit"): credit(cv, d["credit"], 330, 0.85, cx, 500)
        if s.get("title"): wrapped(cv, s["title"], 1240, seg(lt, 0.3, 0.6), 72, 960)
        if s.get("sub"): cv.text(s["sub"], 540, 1390, 46, LAB, seg(lt, 0.45, 0.75), bold=False, maxw=980, minsz=36)
        return cv.out().astype(np.float32)

    def sc_verdict(s, t):
        sy = s.get("seam", 820); lt = t - s["t0"]
        (x0, y0), (x1, y1) = seam_pts(sy, t, 50)
        top = _poly_mask([(0, 0), (W, 0), (x1, y1), (x0, y0)])
        base = G_CLAIM * top * 0.8 + (G_REC + _grid(t) + GLOW * _bgr(YEL) * 0.06) * (1 - top)
        cv = Canvas(base)
        pill(cv, s.get("label", "THE CLAIM"), 540, 330, CRH, 0.9, sz=40)
        ST = s.get("strike", True)
        ca = 1 - 0.45 * seg(t, s["sk"] + 0.2, s["sk"] + 0.6) * (1 if ST else 0.5)
        wrapped(cv, s["claim"], 560, ca, s.get("claim_size", 84), 940)
        u = seg(t, s["sk"], s["sk"] + 0.35)
        if u > 0 and ST:
            cw = min(960, max(cv.tw(x.replace("*", ""), s.get("claim_size", 84)) for x in s["claim"].split("|")) + 60)
            cv.line([(540 - cw / 2, 590), (540 - cw / 2 + cw * u, 530)], CRH, 14, 0.95)
        pill(cv, s.get("label2", "THE RECORD"), 540, sy + 160, SKY, 0.95, fg=DARK, sz=40)
        B = s.get("big") or {}
        if B:
            bt = s["sk"] + 0.25; ba = seg(t, bt - 0.1, bt + 0.25)
            v = WG.roll(t, bt, float(B.get("from", 0)), float(B["value"]), B.get("roll", 0.9)) if not B.get("era") else \
                float(B.get("from", 0)) + (float(B["value"]) - float(B.get("from", 0))) * eout((t - bt) / 0.9)
            done = t > bt + 0.95
            cv.text(fmt_val(v, B, done), 540, sy + 420, B.get("size", 180), YEL, ba, maxw=980, minsz=80)
            if B.get("sub"): wrapped(cv, B["sub"], sy + 580, ba * seg(t, bt + 0.3, bt + 0.6), 56, 960)
        draw_seam(cv, (x0, y0), (x1, y1), 0.9)
        if s.get("stamp"): stamp(cv, s["stamp"]["text"], 540, sy, s["st"], t, 1.0, s["stamp"].get("color", YEL), -5)
        return cv.out().astype(np.float32)

    def sc_card(s, t):
        lt = t - s["t0"]
        if s.get("_im") is not None:
            ph = s["photo"]; kb = ph.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.1]
            u = ease(lt / max(0.6, s["t1"] - s["t0"]))
            img = _kb(s["_im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
            dm = ph.get("dim", 0.62); base = img * (1 - dm) + _bgr(NV0) * dm
        else: base = G_REC + _grid(t) + GLOW * _bgr(SKY) * 0.10
        cv = Canvas(base)
        if s.get("emo"): WG.emo(cv, s["emo"], 540, 600, 150, seg(lt, 0.05, 0.3))
        WG.panel(cv, 60, 760, 960, 520, seg(lt, 0.0, 0.3), stroke=s.get("stroke", SKY))
        wrapped(cv, s.get("title", ""), 960, seg(lt, 0.1, 0.4), s.get("size", 72), 880)
        if s.get("sub"): wrapped(cv, s["sub"], 1190, seg(lt, 0.35, 0.65), 46, 880, LAB)
        if s.get("photo", {}).get("credit"): credit(cv, "Photo: " + s["photo"]["credit"], 312)
        return cv.out().astype(np.float32)

    DOTP = [(170, 760), (420, 600), (700, 700), (900, 540), (820, 900), (520, 1000), (260, 1080), (640, 1220)]
    def sc_dots(s, t):
        lt = t - s["t0"]
        cv = Canvas(G_REC + _grid(t) + GLOW * _bgr(YEL) * 0.05)
        ds = s["dots"]; pts = DOTP[:len(ds)]
        for j in range(1, len(ds)):
            u = seg(t, ds[j]["t"] - 0.05, ds[j]["t"] + 0.25)
            if u <= 0: continue
            (ax, ay), (bx, by) = pts[j - 1], pts[j]
            cv.line([(ax, ay), (ax + (bx - ax) * u, ay + (by - ay) * u)], SKY, 9, 0.9)
        for j, d in enumerate(ds):
            if t < d["t"]: continue
            r = 26 * WG.pop_s(t, d["t"]); x, y = pts[j]
            cv.circ(x, y, r + 16, YEL, 0.18); cv.circ(x, y, r, YEL, 1.0)
            if d.get("label"):
                la = seg(t, d["t"] + 0.05, d["t"] + 0.3)
                tw_ = cv.tw(d["label"], 40) + 36; lx = min(max(x, tw_ / 2 + 16), W - tw_ / 2 - 16); ly = y - 64
                cv.rrect(lx - tw_ / 2, ly - 30, tw_, 60, 30, DARK, 0.85 * la, stroke=YEL, lw=2, sa=0.6 * la)
                cv.text(d["label"], lx, ly, 40, WHITE, la, maxw=tw_, shadow=False)
        ta = seg(t, s["tt"], s["tt"] + 0.35)
        wrapped(cv, s.get("text", "We connect the *dots.*"), 370, ta, 84, 960)
        fa = seg(t, s["tt"] + 0.4, s["tt"] + 0.75)
        if fa > 0:
            txt = s.get("follow", "Follow *@noamroz__*"); w = min(980, cv.tw(txt.replace("*", ""), 66) + 110)
            cv.rrect(540 - w / 2, 1330, w, 120, 60, SKY, fa); WG.title(cv, txt, 1390, fa, 66, col=DARK)
        return cv.out().astype(np.float32)

    DRAW = dict(claim=sc_claim, split=sc_split, rank=sc_rank, photo=sc_photo, duel=sc_duel, verdict=sc_verdict, card=sc_card, dots=sc_dots)

    def scene_img(i, t): return DRAW[SC[i]["kind"]](SC[i], t)

    def frame(t):
        cur = 0
        for i, s in enumerate(SC):
            if t >= s["t0"] - 1e-6: cur = i
        img = scene_img(cur, t)
        s = SC[cur]; wd = 0.34
        if cur > 0 and t < s["t0"] + wd:                    # slanted wipe in from the right over the previous scene
            u = ease((t - s["t0"]) / wd); edge = W + 220 - (W + 440) * u
            prev = scene_img(cur - 1, t)
            m = _poly_mask([(edge + 110, 0), (W + 400, 0), (W + 400, H), (edge - 110, H)])
            img = img * m + prev * (1 - m)
            cvw = Canvas(img); cvw.line([(edge + 110, 0), (edge - 110, H)], SKY, 16, 0.9); cvw.line([(edge + 110, 0), (edge - 110, H)], "#FFFFFF", 4, 1.0)
            img = cvw.out().astype(np.float32)
        cv = Canvas(img)
        if BRAND: draw_brand(cv, BRAND, 1.0)
        draw_sources(cv, S, T, t, D.get("src_y", 1532))
        draw_subs(cv, CH, t, SUBY, SUBS)
        return np.clip(cv.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = []
    for i, s in enumerate(SC):
        if i > 0: ev.append((s["t0"] - 0.05, "whoosh", -26))
        if s.get("st") is not None: ev += [(s["st"], "thud", -18), (s["st"], "pop", -26)]
        if s.get("pt") is not None: ev.append((s["pt"], "ding", -26))
        if s["kind"] == "rank": ev += [(r["t"], "tick", -30) for r in s["rows"]]
        if s["kind"] == "split": ev += [(s[k]["t"], "pop", -28) for k in ("left", "right")]
        if s["kind"] == "verdict" and s.get("strike", True): ev.append((s["sk"], "buzz", -30))
        if s["kind"] == "dots": ev += [(d["t"], "tick", -26) for d in s["dots"]]
        if s["kind"] == "claim" and s.get("teaser"): ev.append((s["t0"] + 0.25, "roll", s["t0"] + 1.3))
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], scenes=len(SC))
