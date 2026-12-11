"""whiteboard_math: deadpan "whiteboard math" comedy (format of itsbobbyfinn's "When you ask AI to summarize an email",
Noam 5 Dec 2026: "If you love this, then that... cynical, but fun to watch").

A clean whiteboard fills most of the frame. A white scene line sits on top (the hook, max 8 words). Handwritten equations
appear one line at a time with a marker-write animation (a marker follows the ink, soft marker squeak), each line a beat,
building an escalating list to an absurd total. Key lines get a red circle, underline or box; a line can be crossed out.
Pages are wiped with an eraser. Polaroid photos are magneted onto the board for real-photo beats (credit on the polaroid).
Optional running-total box (old values crossed out). Connect-the-dots ending drawn on the board. Loops: the last line
wipes the board back to its frame-0 state and the last 0.5 s dissolves into frame 0.

AVATAR SLOT: the bottom-left of the frame (data.slot, default x 20, y 1290, w 440, h 630) is kept free of board text,
so a HeyGen avatar of Noam (lip-synced to the Cartesia narration) can stand there later, in front of the board's corner.
Text rows that would fall into the slot start right of it. "show_slot": true draws a dashed outline (layout check only).
data.avatar is reserved for that clip ({"file": "heygen/<id>.mp4"}); it is not composited yet.

data keys:
  caption       scene line at the top (default: the spec hook). *word* = yellow. Max 8 words.
  caption_y     (default 300)   caption_size (default 84)
  mark          small top-left mark (default "Israel Facts"); mark_y (default 150)
  board         {x, y, w, h} (default 40, 430, 1000, 1000)
  slot          {x, y, w, h} avatar slot (see above); show_slot (default false)
  size          default handwriting size (default 78, never under 64)
  row_h         row height in px (default size * 1.28)
  pages         [{at, erase_at, lines: [...]}] one board page each. erase_at: when the eraser wipes it (default: just
                before the next page's first line). lines:
                  text       handwriting; *x* = blue marker with a yellow highlighter swipe behind it
                  at         anchor when the pen starts (L3, L3:word, 12.5 ...)
                  dur        writing time (default by length: 0.05 s per character, 0.45 to 1.5 s)
                  pre        true: already written at frame 0 (frame-0 number for the hook)
                  color      "navy" (default) | "red" | "blue" | "black"
                  size       px (min 64)        x  extra indent px        gap  extra px above the row
                  align      "l" (default) | "c"
                  mark       "circle" | "underline" | "box"     mark_at (default: just after the line is written)
                  strike_at  anchor: a red line crosses the line out
  total         {label, x, y, w, steps: [{at, text}]} running total box on the board; earlier values get crossed out
  photos        [{file, at, until, credit, x, y, w, rot}] polaroid magneted onto the board (x, y = centre; w = photo width)
  dots          {at, until, text, sub, n, y, sub_y, w, sub_w} (y/sub_y: px below the board top, default 560/720; w/sub_w: max width) connect-the-dots ending drawn on a clean board: n yellow dots joined by sky
                lines, then `text` (handwriting) and `sub` (red marker), e.g. "We connect the dots." / "Follow @noamroz__"
  loop_at       anchor: board wipes and page 0's pre lines are rewritten for the loop (default: start of the last line)
  subs_y        subtitle centre y (default 1600)
  squeak_db     marker squeak level (default -21)
  sfx           [{at, kind, db, shift}] extra sound cues: common SFX (buzz, ding, pop...) or "applause:<dur>" (synth, licence-free)
  Two speakers: a spec line can set "voice_id" (another Cartesia voice), see specs/thats_why_un.json
  GRID MODE (5 Dec 2026, specs/double_standard_101.json, Noam's own whiteboard table):
  grid          {title: {text, y, size, color, underline}, draw_at, cols: [{text, x, at}], head_y, head_size,
                 rows: [{text: [line, ...], y, at}], label_x, label_size, lines_y: [...], line_x: [x0, x1],
                 cells: [{row, col, kind: "x" | "tick" | "ticks", at, color, r}], boxes: [{col | row, at, color}],
                 erase_at}. A hand-drawn table: rules drawn from draw_at, headers and row labels written on their
                 anchors, X and ticks drawn on the beat with squeaks; boxes = red box round a whole column/row.
                 The title stays on the board all reel (frame 0 and the loop frame match).
  scrawls       [{text, x, y, at, until, size, color, rot, dur}] free handwriting anywhere (notes like "Resistance").
  stickies      [{at, until, x, y, w, rot, lines: [{text, size, color}]}] yellow sticky notes slapped on the board.
  tag           {text, color} persistent pill top right (e.g. "SATIRE").
  speakers      {"<voice_id>": "PROFESSOR", "default": "NOAM"} speaker pill above the subtitles; speaker_colors same keys.
  cam           [{at, z, cx, cy, dur}] camera keys on the board layer (zoom z around cx, cy; eased over dur).
Example: specs/whiteboard_un_math.json
"""
import os, sys, math, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import *
import common as CMN

MARKER_TTF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "PermanentMarker-Regular.ttf")
INK = {"navy": (22, 50, 97), "black": (28, 30, 36), "red": (214, 48, 49), "blue": (31, 102, 204)}
HILITE = (255, 222, 64)
BOARD_W = "#F7F8FA"

# ------------------------------------------------------------------ sound: marker squeak + eraser rub
def _band_noise(n, lo, hi, rng):
    x = rng.standard_normal(n); X = np.fft.rfft(x); f = np.fft.rfftfreq(n, 1 / SR)
    X[(f < lo) | (f > hi)] = 0; y = np.fft.irfft(X, n); return y / (np.abs(y).max() + 1e-9)


def squeak(d, seed=0):
    """soft dry-erase marker: short strokes of band-passed felt noise with a faint squeal on some strokes"""
    rng = np.random.default_rng(seed); n = int(d * SR); out = np.zeros(n); t = 0.0
    while t < d - 0.04:
        L = float(rng.uniform(0.06, 0.2)); L = min(L, d - t); m = int(L * SR); x = np.arange(m) / SR
        env = np.sin(np.pi * np.clip(x / L, 0, 1)) ** 0.7
        felt = _band_noise(m, 2200, 6500, rng) * 0.55
        sq = np.zeros(m)
        if rng.random() < 0.55:          # the squeal
            f0 = rng.uniform(2300, 3300); vib = 1 + 0.03 * np.sin(2 * np.pi * rng.uniform(18, 30) * x)
            sq = np.sin(2 * np.pi * np.cumsum(f0 * vib) / SR) * 0.35 * env ** 2
        i = int(t * SR); out[i:i + m] += (felt * env + sq)[:n - i]
        t += L + float(rng.uniform(0.01, 0.06))
    return out / (np.abs(out).max() + 1e-9)


def rub(d, seed=1):
    rng = np.random.default_rng(seed); n = int(d * SR); x = np.arange(n) / SR
    y = _band_noise(n, 250, 1600, rng) * (0.55 + 0.45 * np.abs(np.sin(2 * np.pi * 2.6 * x)))
    return y * np.sin(np.pi * np.clip(x / d, 0, 1)) ** 0.5


def applause(d=2.5, seed=11):
    """synth studio applause (licence-free): many random hand claps, swell in, fade out"""
    rng = np.random.default_rng(seed); n = int(d * SR); out = np.zeros(n)
    for _ in range(int(d * 260)):
        t0 = rng.uniform(0, d - 0.05); m = int(0.035 * SR); x = np.arange(m) / SR
        c = _band_noise(m, rng.uniform(800, 1400), rng.uniform(3500, 6000), rng) * np.exp(-x * rng.uniform(90, 160))
        i = int(t0 * SR); out[i:i + m] += c[:n - i] * rng.uniform(0.3, 1.0)
    x = np.arange(n) / SR; env = np.clip(x / 0.35, 0, 1) * np.clip((d - x) / 0.9, 0, 1)
    out *= env; return out / (np.abs(out).max() + 1e-9)


class _SFX(dict):
    """common._sfx_lib() plus "squeak:<dur>:<seed>" and "rub:<dur>" kinds"""
    def __missing__(self, k):
        p = k.split(":")
        if p[0] == "squeak": return lambda: squeak(float(p[1]), int(p[2]) if len(p) > 2 else 0)
        if p[0] == "rub": return lambda: rub(float(p[1]))
        if p[0] == "applause": return lambda: applause(float(p[1]) if len(p) > 1 else 2.5)
        raise KeyError(k)


_orig_sfx = CMN._sfx_lib
CMN._sfx_lib = lambda: _SFX(_orig_sfx())

def _lin(u): return min(1.0, max(0.0, u))


# ------------------------------------------------------------------ handwriting
_FONTS = {}
def _font(sz):
    if sz not in _FONTS: _FONTS[sz] = ImageFont.truetype(MARKER_TTF, int(sz))
    return _FONTS[sz]


def parse(txt):
    """'Israel = *15*' -> [('Israel = ', False), ('15', True)]"""
    out = []
    for k, part in enumerate(re.split(r"\*", txt)):
        if part: out.append((part, k % 2 == 1))
    return out


def hand_img(txt, sz, color="navy", seed=0):
    """RGBA handwriting with a tiny tilt and baseline wobble; *x* in blue over a yellow highlighter swipe"""
    rng = np.random.default_rng(seed); F = _font(sz); parts = parse(txt)
    wid = int(sum(F.getlength(p) for p, _ in parts)) + 60; hh = int(sz * 1.75)
    im = Image.new("RGBA", (wid, hh), (0, 0, 0, 0)); hl = Image.new("RGBA", (wid, hh), (0, 0, 0, 0))
    d = ImageDraw.Draw(im); dh = ImageDraw.Draw(hl); x = 30; base = hh * 0.56
    for p, em in parts:
        w = F.getlength(p)
        if em:
            sk = rng.uniform(-6, 6)
            dh.polygon([(x - 8, base - sz * 0.42 + sk), (x + w + 8, base - sz * 0.48 - sk), (x + w + 10, base + sz * 0.34 - sk),
                        (x - 6, base + sz * 0.38 + sk)], fill=HILITE + (150,))
        col = INK["blue"] if em else INK.get(color, INK["navy"])
        for ch in p:                        # per-character wobble: handwritten, not typeset
            d.text((x, base + rng.uniform(-2.5, 2.5)), ch, font=F, fill=col + (255,), anchor="ls")
            x += F.getlength(ch)
    out = Image.alpha_composite(hl, im)
    ang = float(rng.uniform(-0.9, 0.9))
    out = out.rotate(ang, resample=Image.BICUBIC, expand=True)
    a = np.asarray(out); ys, xs = np.where(a[..., 3] > 8)
    if len(xs): a = a[max(0, ys.min() - 6):ys.max() + 7, max(0, xs.min() - 6):xs.max() + 7]
    return np.ascontiguousarray(a)


def reveal(img, p, soft=14):
    """left-to-right write-on: columns past p*width hidden, soft edge"""
    if p >= 1: return img
    w = img.shape[1]; e = p * (w + soft)
    m = np.clip((e - np.arange(w)) / soft, 0, 1).astype(np.float32)
    out = img.copy(); out[..., 3] = (out[..., 3].astype(np.float32) * m[None, :]).astype(np.uint8); return out


def marker_pen(cv, x, y, col_ink, a=1.0):
    """a dry-erase marker, tip at (x, y), body up and to the right"""
    if a <= 0.01: return
    c = cv.c; c.save(); c.translate(x, y); c.rotate(-0.62)
    cv.rrect(10, -13, 150, 26, 11, "#2B2F36", 0.30 * a)                          # shadow
    c.translate(-4, -8)
    cv.rrect(0, -8, 16, 16, 4, col_ink, a)                                        # felt tip
    cv.rrect(14, -12, 34, 24, 6, "#E9ECF1", a, stroke="#9AA3AF", lw=1.5, sa=a)    # collar
    cv.rrect(46, -15, 118, 30, 9, "#FAFBFC", a, stroke="#9AA3AF", lw=1.5, sa=a)   # barrel
    cv.rrect(150, -16, 36, 32, 8, col_ink, a)                                     # end cap
    cv.rrect(62, -5, 74, 10, 5, col_ink, 0.85 * a)                                # label stripe
    c.restore()


def eraser(cv, x, y, a=1.0):
    if a <= 0.01: return
    cv.rrect(x - 92, y - 42, 184, 84, 14, "#000000", 0.18 * a)
    cv.rrect(x - 90, y - 46, 180, 56, 12, "#1E2A44", a)
    cv.rrect(x - 90, y + 6, 180, 30, 8, "#5C6470", a)


def _credit_font(fs):
    import subprocess as _sp
    for f in ("/usr/share/fonts/opentype/inter/Inter-Regular.otf", "/usr/share/fonts/truetype/inter/Inter-Regular.ttf"):
        if os.path.exists(f): return ImageFont.truetype(f, fs)
    try:
        f = _sp.run(["fc-match", "-f", "%{file}", "Inter:style=Regular"], capture_output=True, text=True).stdout.strip()
        if f: return ImageFont.truetype(f, fs)
    except Exception: pass
    return ImageFont.truetype(MARKER_TTF, fs)


# ------------------------------------------------------------------ hand-drawn marks
def hand_ellipse(cv, cx, cy, rx, ry, p, col, lw=9, a=1.0, seed=0):
    if p <= 0.01 or a <= 0.01: return
    rng = np.random.default_rng(seed); ph = rng.uniform(0, 2 * math.pi); sweep = 2 * math.pi * 1.12
    n = max(4, int(90 * p)); pts = []
    for k in range(n + 1):
        u = k / 90; th = ph + sweep * u
        wob = 1 + 0.035 * math.sin(3 * th + ph) + 0.05 * u
        pts.append((cx + rx * wob * math.cos(th), cy + ry * wob * math.sin(th)))
    cv.line(pts, col, lw, a)


def hand_line(cv, x0, y0, x1, y1, p, col, lw=8, a=1.0, bow=4):
    if p <= 0.01 or a <= 0.01: return
    n = 24; pts = []
    for k in range(int(n * min(1, p)) + 1):
        u = k / n; pts.append((x0 + (x1 - x0) * u, y0 + (y1 - y0) * u + bow * math.sin(math.pi * u)))
    if len(pts) > 1: cv.line(pts, col, lw, a)


# ------------------------------------------------------------------ the template
def run(S):
    D = S["data"]; work = workdir(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.9)); A = T.at
    B = dict(x=40, y=430, w=1000, h=1000); B.update(D.get("board") or {})
    SL = dict(x=20, y=1290, w=440, h=630); SL.update(D.get("slot") or {})
    SZ = max(64, int(D.get("size", 78))); ROWH = int(D.get("row_h", SZ * 1.28))
    RED_ = "#D63031"; SKYM = "#2E86DE"
    # ---------------- pages and lines
    pages = []; seed = 7
    for pi, P in enumerate(D.get("pages", [])):
        y = B["y"] + 40 + ROWH * 0.5; L_ = []
        for li, L in enumerate(P["lines"]):
            sz = max(64, int(L.get("size", SZ))); y += float(L.get("gap", 0))
            x0 = B["x"] + 56 + float(L.get("x", 0)); right = B["x"] + B["w"] - 46
            if y + sz * 0.6 > SL["y"] and x0 < SL["x"] + SL["w"] + 24: x0 = SL["x"] + SL["w"] + 24     # keep the avatar slot clean
            seed += 1; img = hand_img(L["text"], sz, L.get("color", "navy"), seed)
            while img.shape[1] > right - x0 and sz > 64:
                sz -= 4; img = hand_img(L["text"], sz, L.get("color", "navy"), seed)
            if img.shape[1] > right - x0:
                k_ = (right - x0) / img.shape[1]; import cv2 as _c
                img = _c.resize(img, (int(img.shape[1] * k_), int(img.shape[0] * k_)), interpolation=_c.INTER_AREA)
            w_, h_ = img.shape[1], img.shape[0]
            cx = (B["x"] + B["w"] / 2 if L.get("align") == "c" else x0 + w_ / 2)
            pre = bool(L.get("pre"))
            t0 = -1.0 if pre else A(L["at"])
            nch = len(L["text"].replace("*", ""))
            dur = float(L.get("dur", min(1.5, max(0.45, 0.05 * nch))))
            t1 = t0 + dur if not pre else -0.5
            mk = L.get("mark"); mk_at = A(L["mark_at"]) if L.get("mark_at") is not None else t1 + 0.15
            L_.append(dict(img=img, cx=cx, cy=y, w=w_, h=h_, t0=t0, t1=t1, dur=dur, pre=pre, ink=L.get("color", "navy"),
                           mark=mk, mark_at=mk_at, strike=A(L["strike_at"]) if L.get("strike_at") is not None else None, seed=seed))
            y += ROWH
        pages.append(dict(lines=L_, at=A(P["at"]) if P.get("at") is not None else (min(l["t0"] for l in L_) if L_ else 0.0),
                          erase=P.get("erase_at")))
    LOOP = A(D.get("loop_at"), T.S(len(T.L) - 1))
    # dots ending (its own clean board)
    DT = D.get("dots")
    if DT:
        DT = dict(DT); DT["t0"] = A(DT["at"]); DT["t1"] = A(DT.get("until"), LOOP)
        n = int(DT.get("n", 6)); rng = np.random.default_rng(42)
        cxs = np.linspace(B["x"] + 150, B["x"] + B["w"] - 120, n)
        DT["pts"] = [(float(x + rng.uniform(-30, 30)), float(B["y"] + 210 + (110 if k % 2 else -40) + rng.uniform(-30, 30))) for k, x in enumerate(cxs)]
        DT["img"] = hand_img(DT.get("text", "We connect the dots."), 104, "navy", 91)
        DT["sub_img"] = hand_img(DT.get("sub", "Follow @noamroz__"), 100, "red", 92) if DT.get("sub", True) else None
    # erase times: each page wiped before the next page / the dots board / the loop
    starts = [p["at"] for p in pages[1:]] + ([DT["t0"]] if DT else []) + [LOOP]
    for k, p in enumerate(pages):
        nxt = min([s for s in starts if s > p["at"] + 0.3] or [LOOP])
        p["erase_t"] = A(p["erase"]) if p["erase"] is not None else max(p["at"] + 0.4, nxt - 0.75)
    if DT: DT["erase_t"] = min(DT["t1"], LOOP - 0.05) - 0.7
    # the loop: page 0's frame-0 lines are rewritten during the last line
    loop_lines = []
    if pages:
        tt = LOOP + 0.15
        for l in pages[0]["lines"]:
            if l["pre"]:
                q = dict(l); q["t0"] = tt; q["t1"] = tt + max(0.6, l["dur"]); q["mark"] = None; q["strike"] = None; q["pre"] = False
                loop_lines.append(q); tt = q["t1"] + 0.05
    # running total
    TOT = D.get("total")
    if TOT:
        TOT = dict(TOT); TOT["steps"] = [dict(s, t=A(s["at"]), img=hand_img(s["text"], int(TOT.get("size", 72)), "red", 300 + k))
                                         for k, s in enumerate(TOT["steps"])]
    # photos (polaroids)
    PH = []
    for k, p in enumerate(D.get("photos", [])):
        from photo_story import _load
        im = _load(p["file"]); pw = int(p.get("w", 420)); ph_ = int(pw * float(p.get("aspect", 0.72)))
        h0, w0 = im.shape[:2]; s = max(pw / w0, ph_ / h0); cx_, cy_ = p.get("focus", [0.5, 0.5])
        rs = cv2.resize(im, (int(w0 * s) + 2, int(h0 * s) + 2), interpolation=cv2.INTER_AREA)
        ox = int(min(max(cx_ * rs.shape[1] - pw / 2, 0), rs.shape[1] - pw)); oy = int(min(max(cy_ * rs.shape[0] - ph_ / 2, 0), rs.shape[0] - ph_))
        crop = rs[oy:oy + ph_, ox:ox + pw]
        mg, bot = 18, 74; card = np.full((ph_ + mg + bot, pw + 2 * mg, 4), 255, np.uint8)
        card[mg:mg + ph_, mg:mg + pw, :3] = crop[..., ::-1]
        pc = Image.fromarray(card); dr = ImageDraw.Draw(pc)
        if p.get("credit"):
            fs = 36; F = _credit_font(fs)
            words = p["credit"].split(); rows = [""]
            for w in words:
                tst = (rows[-1] + " " + w).strip()
                if rows[-1] and F.getlength(tst) > pw + 2 * mg - 24: rows.append(w)
                else: rows[-1] = tst
            rows = rows[:2]
            if len(rows) == 2:          # two credit lines: taller bottom margin
                card2 = np.full((ph_ + mg + bot + 40, pw + 2 * mg, 4), 255, np.uint8); card2[:card.shape[0]] = card
                pc = Image.fromarray(card2); dr = ImageDraw.Draw(pc)
            for k, row in enumerate(rows):
                dr.text(((pw + 2 * mg) / 2, ph_ + mg + 40 + 42 * k), row, font=F, fill=(80, 86, 96, 255), anchor="mm")
        pc = pc.rotate(float(p.get("rot", (-3 if k % 2 else 3))), resample=Image.BICUBIC, expand=True)
        PH.append(dict(img=np.asarray(pc), t0=A(p["at"]), t1=A(p.get("until"), A(p["at"]) + 2.5),
                       x=float(p.get("x", B["x"] + B["w"] - 260)), y=float(p.get("y", B["y"] + 330))))
    # ---------------- grid mode
    G = D.get("grid"); GI = {}
    if G:
        gsz = max(64, int(G.get("head_size", 84))); lsz = max(64, int(G.get("label_size", 72)))
        GI["t_draw"] = A(G.get("draw_at"), 0.15)
        GI["erase"] = G.get("erase_at")
        GI["lines"] = [dict(y=float(y), x0=float((G.get("line_x") or [80, 1010])[0]), x1=float((G.get("line_x") or [80, 1010])[1]),
                            t0=GI["t_draw"] + 0.28 * k) for k, y in enumerate(G.get("lines_y", []))]
        GI["texts"] = []; sd = 600
        if G.get("title"):
            tt_ = G["title"]; sd += 1
            GI["title"] = dict(img=hand_img(tt_["text"], max(64, int(tt_.get("size", 84))), tt_.get("color", "navy"), sd),
                               y=float(tt_.get("y", B["y"] + 85)), ul=tt_.get("underline", "red"))
        for k, c in enumerate(G.get("cols", [])):
            sd += 1; GI["texts"].append(dict(img=hand_img(c["text"], gsz, c.get("color", "navy"), sd), cx=float(c["x"]),
                                             cy=float(G.get("head_y", 620)), t0=A(c.get("at"), GI["t_draw"] + 0.2 + 0.4 * k), dur=0.5, seed=sd))
        for r in G.get("rows", []):
            txts = r["text"] if isinstance(r["text"], list) else [r["text"]]; n_ = len(txts); t_r = A(r.get("at"), GI["t_draw"])
            for j, tx in enumerate(txts):
                sd += 1; im = hand_img(tx, lsz, r.get("color", "navy"), sd)
                cy_ = float(r["y"]) + (j - (n_ - 1) / 2) * lsz * 1.05
                GI["texts"].append(dict(img=im, cx=float(G.get("label_x", 85)) + im.shape[1] / 2, cy=cy_, t0=t_r + 0.45 * j, dur=0.45, seed=sd))
        cxs = [float(c["x"]) for c in G.get("cols", [])]; rys = [float(r["y"]) for r in G.get("rows", [])]
        GI["cells"] = [dict(cx=cxs[c["col"]], cy=rys[c["row"]], kind=c.get("kind", "x"), t0=A(c["at"]), col=c.get("color", "#1F66CC"),
                            r=float(c.get("r", G.get("mark_r", 62)))) for c in G.get("cells", [])]
        ly = sorted(float(y) for y in G.get("lines_y", []))
        GI["boxes"] = []
        for b in G.get("boxes", []):
            if "col" in b:
                x0, x1 = cxs[b["col"]] - 130, cxs[b["col"]] + 130; y0, y1 = (ly[0] - 150 if ly else 560), (ly[-1] + 10 if ly else 1150)
            else:
                x0, x1 = float(G.get("label_x", 85)) - 15, (ly and float((G.get("line_x") or [80, 1010])[1]) or 1010); y0, y1 = rys[b["row"]] - 100, rys[b["row"]] + 100
            GI["boxes"].append(dict(x0=x0, y0=y0, x1=x1, y1=y1, t0=A(b["at"]), col=b.get("color", "#D63031")))
    SCR = []
    for k, s_ in enumerate(D.get("scrawls", [])):
        im = hand_img(s_["text"], max(64, int(s_.get("size", 64))), s_.get("color", "blue"), 700 + k)
        if s_.get("rot"): im = np.asarray(Image.fromarray(im).rotate(float(s_["rot"]), resample=Image.BICUBIC, expand=True))
        nch = len(s_["text"].replace("*", ""))
        t0_ = A(s_["at"]); SCR.append(dict(img=im, cx=float(s_["x"]), cy=float(s_["y"]), t0=t0_, t1=t0_ + float(s_.get("dur", min(1.3, max(0.4, 0.05 * nch)))),
                                           until=A(s_.get("until"), 1e9) if s_.get("until") is not None else None, seed=700 + k))
    STK = []
    for k, st in enumerate(D.get("stickies", [])):
        w_ = int(st.get("w", 460)); ims = []
        for j, ln in enumerate(st["lines"]):
            im = hand_img(ln["text"], max(64, int(ln.get("size", 64))), ln.get("color", "navy"), 800 + 10 * k + j)
            if im.shape[1] > w_ - 40:
                import cv2 as _c; kk = (w_ - 40) / im.shape[1]
                im = _c.resize(im, (int(im.shape[1] * kk), int(im.shape[0] * kk)), interpolation=_c.INTER_AREA)
            ims.append(im)
        h_ = int(sum(i.shape[0] for i in ims) + 22 * (len(ims) - 1) + 70)
        card = Image.new("RGBA", (w_ + 40, h_ + 40), (0, 0, 0, 0)); dc = ImageDraw.Draw(card)
        dc.rectangle([26, 30, w_ + 30, h_ + 34], fill=(0, 0, 0, 55))                              # shadow
        dc.rectangle([14, 14, w_ + 14, h_ + 14], fill=(255, 226, 92, 255))                        # sticky
        dc.rectangle([14, 14, w_ + 14, 48], fill=(246, 210, 70, 255))                             # glue strip
        yk = 14 + 40
        for im in ims:
            pim = Image.fromarray(im); card.alpha_composite(pim, (int(14 + (w_ - im.shape[1]) / 2), int(yk))); yk += im.shape[0] + 22
        card = card.rotate(float(st.get("rot", 3 if k % 2 else -3)), resample=Image.BICUBIC, expand=True)
        STK.append(dict(img=np.asarray(card), x=float(st["x"]), y=float(st["y"]), t0=A(st["at"]), t1=A(st.get("until"), A(st["at"]) + 3)))
    CAM = [dict(t=A(c["at"]), z=float(c.get("z", 1.0)), cx=float(c.get("cx", 540)), cy=float(c.get("cy", 960)), dur=float(c.get("dur", 0.6)))
           for c in D.get("cam", [])]
    SPK = D.get("speakers") or {}; SPC = D.get("speaker_colors") or {}
    SAYL = [L for L in S["lines"] if L.get("say", "").strip()]
    LSPK = [(T.S(i), T.E(i), SPK.get(L.get("voice_id") or "default"), SPC.get(L.get("voice_id") or "default", "#45A4DD")) for i, L in enumerate(SAYL)]
    TAG = D.get("tag")
    CH = sub_chunks(T, S.get("subs_replace")); SUBY = D.get("subs_y", 1600)
    CAP = D.get("caption") or S.get("hook", "").replace("|", " ")
    MARK = D.get("mark", "Israel Facts"); MY = D.get("mark_y", 150)

    # ---------------- static layers
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    spot = np.exp(-(((xx - 540) / 700) ** 2 + ((yy - 900) / 900) ** 2))[..., None]
    WALL = BG.copy() * (0.78 + 0.32 * spot)
    cvb = Canvas(WALL)
    bx, by, bw, bh = B["x"], B["y"], B["w"], B["h"]
    cvb.rrect(bx - 10, by - 8, bw + 20, bh + 26, 22, "#000000", 0.35)                       # shadow
    cvb.rrect(bx - 14, by - 14, bw + 28, bh + 28, 20, "#C3C9D1", 1.0, stroke="#8E97A3", lw=3)  # aluminium frame
    cvb.rrect(bx - 4, by - 4, bw + 8, bh + 8, 12, "#E4E8EE", 1.0)
    cvb.rrect(bx, by, bw, bh, 10, BOARD_W, 1.0)
    BOARD0 = cvb.out().astype(np.float32)
    # faint sheen + leftover ghost marks: a used board
    sheen = np.clip(1 - np.abs((xx - yy * 0.55) - 300) / 260, 0, 1)[..., None] * 10.0
    inside = np.zeros((H, W, 1), np.float32); inside[by:by + bh, bx:bx + bw] = 1
    BOARD0 = BOARD0 + sheen * inside
    cvg = Canvas(BOARD0); rng = np.random.default_rng(5)
    for _ in range(7):
        x0 = bx + rng.uniform(80, bw - 300); y0 = by + rng.uniform(80, bh - 120)
        cvg.line([(x0 + k * 30, y0 + 8 * math.sin(k)) for k in range(int(rng.uniform(4, 9)))], "#9AA6B8", 14, 0.05)
    # marker tray
    ty = by + bh + 14
    cvg.rrect(bx + 120, ty, bw - 240, 26, 8, "#AEB6C0", 1.0, stroke="#7F8894", lw=2)
    for k, col in enumerate(("#D63031", "#1F66CC")):
        cvg.rrect(bx + bw - 330 + k * 120, ty - 14, 100, 20, 8, "#FAFBFC", 1.0, stroke="#9AA3AF", lw=1.5); cvg.rrect(bx + bw - 330 + k * 120 + 76, ty - 15, 26, 22, 6, col, 1.0)
    BOARD0 = cvg.out().astype(np.float32)

    def wipe_alpha(t, te):
        """content alpha during an eraser wipe starting at te (0.7 s): left half then right half"""
        return 1 - seg(t, te + 0.05, te + 0.65, _lin)

    def draw_line(cv, l, t, a):
        if a <= 0.01: return
        if not l["pre"] and t < l["t0"]: return
        p = 1.0 if l["pre"] else seg(t, l["t0"], l["t1"], _lin)
        img = reveal(l["img"], p)
        cv.image(img, l["cx"], l["cy"], 1.0, a)
        x_left = l["cx"] - l["w"] / 2
        if 0 < p < 1:      # the pen rides the ink
            px = x_left + p * l["w"]; py = l["cy"] + 6 * math.sin(t * 38) + 8
            marker_pen(cv, px, py, "#%02X%02X%02X" % INK.get(l["ink"], INK["navy"]), a)
        if l.get("mark") and t >= l["mark_at"]:
            q = seg(t, l["mark_at"], l["mark_at"] + 0.55, _lin)
            if l["mark"] == "circle":
                hand_ellipse(cv, l["cx"], l["cy"], l["w"] / 2 + 46, l["h"] / 2 + 30, q, RED_, 9, a, l["seed"])
            elif l["mark"] == "underline":
                yb = l["cy"] + l["h"] / 2 + 6
                hand_line(cv, x_left - 6, yb, x_left + l["w"] + 10, yb - 4, q * 2, RED_, 8, a)
                hand_line(cv, x_left + 14, yb + 16, x_left + l["w"] - 4, yb + 12, q * 2 - 1, RED_, 7, a)
            elif l["mark"] == "box":
                x0, y0, x1, y1 = x_left - 24, l["cy"] - l["h"] / 2 - 14, x_left + l["w"] + 24, l["cy"] + l["h"] / 2 + 14
                segs = [(x0, y0, x1, y0 - 3), (x1, y0 - 3, x1 + 3, y1), (x1 + 3, y1, x0, y1 + 2), (x0, y1 + 2, x0 - 2, y0)]
                for k, sg in enumerate(segs): hand_line(cv, *sg, q * 4 - k, RED_, 8, a, bow=2)
        if l.get("strike") is not None and t >= l["strike"]:
            q = seg(t, l["strike"], l["strike"] + 0.35, _lin)
            hand_line(cv, x_left - 10, l["cy"] + 4, x_left + l["w"] + 10, l["cy"] - 8, q, RED_, 9, a, bow=-3)

    def frame(t):
        cv = Canvas(BOARD0.copy())
        # pages
        for k, pg in enumerate(pages):
            te = pg["erase_t"]
            if t > te + 0.7 or (k > 0 and t < pg["at"] - 0.05): continue
            a = wipe_alpha(t, te) if t >= te else 1.0
            for l in pg["lines"]: draw_line(cv, l, t, a)
            if te <= t <= te + 0.7:      # eraser sweeps left-right twice
                u = (t - te) / 0.7; ex = bx + 140 + (bw - 280) * (0.5 - 0.5 * math.cos(2 * math.pi * u * 1.5))
                ey = by + 240 + (bh - 520) * u
                eraser(cv, ex, ey, min(1, 6 * u, 6 * (1 - u)))
        if TOT:
            tx, tyy, tw_ = TOT.get("x", bx + bw - 330), TOT.get("y", by + 40), TOT.get("w", 300)
            ta = 1.0 if not TOT["steps"] else seg(t, TOT["steps"][0]["t"] - 0.3, TOT["steps"][0]["t"])
            ta *= 1 - seg(t, A(TOT.get("until"), LOOP) - 0.4, A(TOT.get("until"), LOOP))
            if ta > 0.01:
                n_on = [s for s in TOT["steps"] if t >= s["t"]]
                cv.rrect(tx, tyy, tw_, 90 + 84 * max(1, len(n_on)), 12, "#FFFFFF", ta, stroke=RED_, lw=4, sa=ta)
                cv.text(TOT.get("label", "TOTAL"), tx + tw_ / 2, tyy + 40, 44, RED_, ta, maxw=tw_ - 20)
                for k, s in enumerate(n_on):
                    p = seg(t, s["t"], s["t"] + 0.6, _lin); yk = tyy + 112 + 84 * k
                    cv.image(reveal(s["img"], p), tx + tw_ / 2, yk, min(1.0, (tw_ - 30) / s["img"].shape[1]), ta)
                    if k < len(n_on) - 1:
                        hand_line(cv, tx + 30, yk + 4, tx + tw_ - 30, yk - 6, seg(t, n_on[k + 1]["t"] - 0.3, n_on[k + 1]["t"], _lin), RED_, 7, ta)
        if DT and DT["t0"] - 0.05 <= t <= DT["erase_t"] + 0.7:
            a = wipe_alpha(t, DT["erase_t"]) if t >= DT["erase_t"] else 1.0
            pts = DT["pts"]; n = len(pts); span = 1.6
            for k in range(n - 1):
                q = seg(t, DT["t0"] + 0.25 + k * span / n, DT["t0"] + 0.25 + (k + 1) * span / n, _lin)
                if q > 0: hand_line(cv, pts[k][0], pts[k][1], pts[k][0] + (pts[k + 1][0] - pts[k][0]) * q, pts[k][1] + (pts[k + 1][1] - pts[k][1]) * q, 1.0, SKYM, 9, a, bow=0)
            for k, (x, y) in enumerate(pts):
                da = a * seg(t, DT["t0"] + k * span / n, DT["t0"] + k * span / n + 0.2)
                if da > 0.01: cv.circ(x, y, 26, YEL, da, stroke="#163261", lw=5)
            p = seg(t, DT["t0"] + 1.0, DT["t0"] + 2.0, _lin)
            cv.image(reveal(DT["img"], p), bx + bw / 2, by + float(DT.get("y", 560)), min(1.0, float(DT.get("w", bw - 100)) / DT["img"].shape[1]), a)
            if DT["sub_img"] is not None:
                p2 = seg(t, DT["t0"] + 2.0, DT["t0"] + 2.9, _lin)
                cv.image(reveal(DT["sub_img"], p2), bx + bw / 2, by + float(DT.get("sub_y", 720)), min(1.0, float(DT.get("sub_w", bw - 100)) / DT["sub_img"].shape[1]), a)
        if G:
            g_er = A(GI["erase"]) if GI["erase"] is not None else ((DT["t0"] - 0.8) if DT else LOOP - 0.8)
            ga = wipe_alpha(t, g_er) if t >= g_er else 1.0
            if "title" in GI:     # the course title: on the board all reel
                ti = GI["title"]; cv.image(ti["img"], bx + bw / 2, ti["y"], 1.0, 1.0)
                if ti["ul"]:
                    xl = bx + bw / 2 - ti["img"].shape[1] / 2; yb = ti["y"] + ti["img"].shape[0] / 2 + 4
                    hand_line(cv, xl, yb, xl + ti["img"].shape[1], yb - 5, 1.0, RED_ if ti["ul"] == "red" else ti["ul"], 7, 1.0)
            if ga > 0.01 and t >= GI["t_draw"] - 0.05:
                for ln in GI["lines"]:
                    q = seg(t, ln["t0"], ln["t0"] + 0.45, _lin)
                    if q > 0: hand_line(cv, ln["x0"], ln["y"], ln["x1"], ln["y"] + 10, q, "#1F66CC", 6, ga, bow=-6)
                for tx in GI["texts"]:
                    if t < tx["t0"]: continue
                    p = seg(t, tx["t0"], tx["t0"] + tx["dur"], _lin); cv.image(reveal(tx["img"], p), tx["cx"], tx["cy"], 1.0, ga)
                    if 0 < p < 1: marker_pen(cv, tx["cx"] - tx["img"].shape[1] / 2 + p * tx["img"].shape[1], tx["cy"] + 8, "#163261", ga)
                for c in GI["cells"]:
                    if t < c["t0"]: continue
                    q = seg(t, c["t0"], c["t0"] + 0.45, _lin); r = c["r"]; x, y = c["cx"], c["cy"]; col = c["col"]
                    if c["kind"] == "x":
                        hand_line(cv, x - r, y - r, x + r, y + r, q * 2, col, 10, ga, bow=3)
                        hand_line(cv, x + r, y - r, x - r, y + r, q * 2 - 1, col, 10, ga, bow=-3)
                    else:
                        offs = [(-r * 0.75, 0.0), (r * 0.55, -r * 0.12)] if c["kind"] == "ticks" else [(0.0, 0.0)]
                        for j, (ox, oy) in enumerate(offs):
                            qq = q * len(offs) - j; kx = x + ox; ky = y + oy; rr = r * (0.8 if len(offs) > 1 else 1.0)
                            hand_line(cv, kx - rr * 0.55, ky, kx - rr * 0.1, ky + rr * 0.5, qq * 2.5, col, 10, ga, bow=0)
                            hand_line(cv, kx - rr * 0.1, ky + rr * 0.5, kx + rr * 0.65, ky - rr * 0.85, qq * 2.5 - 1, col, 10, ga, bow=-4)
                for b in GI["boxes"]:
                    if t < b["t0"]: continue
                    q = seg(t, b["t0"], b["t0"] + 0.6, _lin)
                    segs = [(b["x0"], b["y0"], b["x1"], b["y0"] - 4), (b["x1"], b["y0"] - 4, b["x1"] + 4, b["y1"]),
                            (b["x1"] + 4, b["y1"], b["x0"], b["y1"] + 3), (b["x0"], b["y1"] + 3, b["x0"] - 3, b["y0"])]
                    for k, sg in enumerate(segs): hand_line(cv, *sg, q * 4 - k, b["col"], 10, ga, bow=2)
            for s_ in SCR:
                if t < s_["t0"]: continue
                sa_ = ga if s_["until"] is None else ga * (1 - seg(t, s_["until"], s_["until"] + 0.3))
                if s_["t0"] >= g_er + 0.7: sa_ = 1.0 if s_["until"] is None else (1 - seg(t, s_["until"], s_["until"] + 0.3))
                p = seg(t, s_["t0"], s_["t1"], _lin); cv.image(reveal(s_["img"], p), s_["cx"], s_["cy"], 1.0, sa_)
                if 0 < p < 1: marker_pen(cv, s_["cx"] - s_["img"].shape[1] / 2 + p * s_["img"].shape[1], s_["cy"] + 8, "#D63031", sa_)
        for st in STK:
            if not (st["t0"] - 0.05 <= t <= st["t1"] + 0.3): continue
            s2 = back(seg(t, st["t0"], st["t0"] + 0.3, _lin)) * (1 - 0.1 * seg(t, st["t1"], st["t1"] + 0.3))
            a2_ = seg(t, st["t0"], st["t0"] + 0.1) * (1 - seg(t, st["t1"], st["t1"] + 0.3))
            cv.image(st["img"], st["x"], st["y"], s2, a2_)
        for l in loop_lines: draw_line(cv, l, t, 1.0)
        # polaroids
        for p in PH:
            if not (p["t0"] - 0.05 <= t <= p["t1"] + 0.3): continue
            s = back(seg(t, p["t0"], p["t0"] + 0.35, _lin)) * (1 - 0.15 * seg(t, p["t1"], p["t1"] + 0.3))
            a = seg(t, p["t0"], p["t0"] + 0.12) * (1 - seg(t, p["t1"], p["t1"] + 0.3))
            cv.rrect(p["x"] - p["img"].shape[1] / 2 * s + 14, p["y"] - p["img"].shape[0] / 2 * s + 18, p["img"].shape[1] * s, p["img"].shape[0] * s, 6, "#000000", 0.25 * a)
            cv.image(p["img"], p["x"], p["y"], s, a)
            cv.circ(p["x"], p["y"] - p["img"].shape[0] / 2 * s + 26, 22 * s, RED_, a, stroke="#8E1B1C", lw=3)
        if CAM:       # camera: zoom the board layer only (top line, tag, sources and subtitles stay put)
            z, zx, zy = 1.0, 540.0, 960.0
            for c in CAM:
                if t >= c["t"]:
                    u = ease(seg(t, c["t"], c["t"] + c["dur"], _lin))
                    z, zx, zy = z + (c["z"] - z) * u, zx + (c["cx"] - zx) * u, zy + (c["cy"] - zy) * u
            if abs(z - 1) > 1e-3:
                M = np.float32([[z, 0, zx - zx * z], [0, z, zy - zy * z]])
                arr = cv2.warpAffine(cv.out(), M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                cv = Canvas(arr.astype(np.float32))
        # top: mark + scene line
        w_ = cv.tw(MARK, 38) + 56
        cv.rrect(70, MY - 32, w_, 64, 32, "#0B1730", 0.8, stroke=SKY, lw=2, sa=0.7); cv.circ(100, MY, 9, YEL, 1.0)
        cv.text(MARK, 120, MY, 38, WHITE, 1.0, maxw=w_, align="l", shadow=False)
        WG.title(cv, CAP, D.get("caption_y", 300), 1.0, D.get("caption_size", 84))
        draw_sources(cv, S, T, t, D.get("src_y", B["y"] + B["h"] + 80))
        if D.get("show_slot"):
            cv.line([(SL["x"], SL["y"]), (SL["x"] + SL["w"], SL["y"]), (SL["x"] + SL["w"], SL["y"] + SL["h"]), (SL["x"], SL["y"] + SL["h"]), (SL["x"], SL["y"])], "#FF4FD8", 4, 0.9, dash=[18, 12])
            cv.text("avatar slot", SL["x"] + SL["w"] / 2, SL["y"] + 60, 40, "#FF4FD8", 0.9)
        if TAG:
            tw_ = cv.tw(TAG.get("text", "SATIRE"), 42) + 60
            cv.rrect(1010 - tw_, MY - 34, tw_, 68, 34, TAG.get("color", "#D63031"), 0.95, stroke="#FFFFFF", lw=3, sa=0.9)
            cv.text(TAG.get("text", "SATIRE"), 1010 - tw_ / 2, MY, 42, WHITE, 1.0, shadow=False)
        for (s0, s1, lab, col) in reversed(LSPK):
            if lab and s0 - 0.1 <= t <= s1 + 0.25:
                la = min(1, (t - s0 + 0.1) / 0.1) * min(1, (s1 + 0.25 - t) / 0.1 + 1e-4)
                lw_ = cv.tw(lab, 40) + 44
                cv.rrect(540 - lw_ / 2, SUBY - 112, lw_, 54, 27, col, 0.95 * la)
                cv.text(lab, 540, SUBY - 85, 40, "#0B1730" if col in ("#FFD84D", "#45A4DD") else WHITE, la, shadow=False)
                break
        draw_subs(cv, CH, t, SUBY)
        return np.clip(cv.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    sq_db = float(D.get("squeak_db", -21)); ev = []
    for k, pg in enumerate(pages):
        for l in pg["lines"]:
            if not l["pre"]: ev.append((l["t0"], f"squeak:{l['dur']:.2f}:{l['seed']}", sq_db))
            if l.get("mark"): ev.append((l["mark_at"], "squeak:0.5:%d" % (l["seed"] + 50), sq_db - 1))
            if l.get("strike") is not None: ev.append((l["strike"], "squeak:0.3:%d" % (l["seed"] + 70), sq_db - 1))
        ev.append((pg["erase_t"], "rub:0.7", -27))
    for l in loop_lines: ev.append((l["t0"], f"squeak:{l['dur']:.2f}:{l['seed'] + 90}", sq_db))
    if DT:
        ev += [(DT["t0"] + 0.25, "squeak:1.6:400", sq_db - 2), (DT["t0"] + 1.0, "squeak:1.0:401", sq_db), (DT["t0"] + 2.0, "squeak:0.9:402", sq_db), (DT["erase_t"], "rub:0.7", -27)]
    for s in (TOT or {}).get("steps", []): ev.append((s["t"], "squeak:0.6:500", sq_db))
    for p in PH: ev.append((p["t0"], "thud", -26))
    if G:
        for ln in GI["lines"]: ev.append((ln["t0"], "squeak:0.4:%d" % int(ln["y"]), sq_db - 2))
        for tx in GI["texts"]: ev.append((tx["t0"], f"squeak:{tx['dur']:.2f}:{tx['seed']}", sq_db))
        for c in GI["cells"]: ev.append((c["t0"], "squeak:0.45:%d" % int(c["cx"] + c["cy"]), sq_db + 1))
        for b in GI["boxes"]: ev.append((b["t0"], "squeak:0.6:77", sq_db))
        g_er = A(GI["erase"]) if GI["erase"] is not None else ((DT["t0"] - 0.8) if DT else LOOP - 0.8)
        ev.append((g_er, "rub:0.7", -27))
    for s_ in SCR: ev.append((s_["t0"], f"squeak:{s_['t1'] - s_['t0']:.2f}:{s_['seed']}", sq_db))
    for st in STK: ev.append((st["t0"], "thud", -26))
    for x in D.get("sfx", []): ev.append((A(x["at"]) + float(x.get("shift", 0)), x["kind"], float(x.get("db", -22))))   # spec SFX: buzz, ding, applause:<dur> ...
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud, avatar_slot=SL, pages=len(pages), photos=len(PH))
