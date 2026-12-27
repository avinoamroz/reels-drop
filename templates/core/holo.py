"""templates/core/holo.py: the "holo" map style (16 Dec 2026) and the small type helpers that go with it.

Look: dark blue ocean with a faint lon/lat grid, near-black navy land, coastlines and borders glowing cyan, soft
horizontal scanlines and a slow scan band. A focus country can be lifted (extruded a few px, teal side walls) and filled
with its own flag. Our map rules stay: the whole land of Israel is drawn (pre-1967 Israel plus Judea and Samaria (West Bank)
and Gaza), the territories a slightly different shade, the Green Line in green. "Palestine" is never a country here.

Used by scorecard_panel (always) and map_counter (spec "data": {"map_style": "holo"}).

  R = Holo()                               shapes from opener/data/geo.json (same as core/base.py MapR)
  img, M = R.render(view, bh, t, lit={code: alpha}, lift={code: u}, flags={code: "TR"}, isr_flag=u)
  R.centroid(code) -> (lon, lat) of the country's largest piece (chips, leader lines)
  R.bbox(code)     -> (lon0, lat0, lon1, lat1) of the largest piece (camera fit)
  mono(cv, txt, cx, cy, sz, col, a, track)   tracked mono caps (DejaVu Sans Mono Bold), one layout element
  chip(cv, txt, x, y, sz, a, col, border)    label chip "TURKEY 4/7" in tracked mono caps
"""
import math
import numpy as np, cv2, cairo
from base import *
import map_tear as mt

OCEAN0, OCEAN1 = mt.hexc("030A1C"), mt.hexc("08183A")
LANDC = mt.hexc("0A1A38")
CYAN = mt.hexc("3FD8FF")
CYAN_HEX = "#3FD8FF"
WALL = mt.hexc("0B4A63")
ISR_FILL, TERR_FILL = mt.hexc("2E86C1"), mt.hexc("1F5F8C")      # sky family; territories a slightly different shade
GREEN_LINE = mt.hexc("2ECC71")
MONO = "DejaVu Sans Mono"

_FLAGS = {}


def flag_tex(code):
    """the central part of the Noto flag emoji (the wave stays outside the crop) as BGR float32"""
    if code not in _FLAGS:
        im = emoji("".join(chr(0x1F1E6 + ord(c) - 65) for c in code.upper()))        # RGBA 136x128
        crop = im[34:96, 14:122, :3][..., ::-1].astype(np.float32)                    # BGR
        _FLAGS[code] = crop
    return _FLAGS[code]


class Holo:
    def __init__(s):
        s.MR = MapR()
        s._big = {}

    def rings(s, code):
        if code == "ISR": return s.MR.isr
        return s.MR.country(code)

    def largest(s, code):
        if code not in s._big:
            rs = s.rings(code)
            def area(r): x, y = r[:, 0], r[:, 1]; return abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) / 2
            s._big[code] = max(rs, key=lambda rb: area(rb[0]))
        return s._big[code]

    def bbox(s, code):
        if code == "ISR":
            pts = np.concatenate([r for r, _ in s.MR.isr + s.MR.terr])
            return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())
        return tuple(float(v) for v in s.largest(code)[1])

    def centroid(s, code):
        if code == "ISR": return 34.95, 31.45
        r = s.largest(code)[0]; x, y = r[:, 0], r[:, 1]
        a = np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))
        if abs(a) < 1e-9: return float(x.mean()), float(y.mean())
        cx = np.sum((x + np.roll(x, 1)) * (x * np.roll(y, 1) - np.roll(x, 1) * y)) / (3 * a)
        cy = np.sum((y + np.roll(y, 1)) * (x * np.roll(y, 1) - np.roll(x, 1) * y)) / (3 * a)
        return float(cx), float(cy)

    # ------------------------------------------------------------------ render
    def render(s, v, bh, t=0.0, lit=None, lift=None, flags=None, isr_flag=0.0, scan=True):
        """BGR uint8 (bh, W) + the view matrix. lit {code: alpha}: cyan tint. lift {code: 0..1}: extrude + flag fill
        (flags {code: two-letter flag}). isr_flag 0..1: Israel lifted with its flag (territories darker, Green Line green)."""
        lit, lift, flags = lit or {}, lift or {}, flags or {}
        M = v.M(); inv = np.linalg.inv(M)
        c = mt.apply(inv, np.array([[-60, -60], [W + 60, -60], [-60, bh + 60], [W + 60, bh + 60]], float))
        vb = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
        g = (np.arange(bh, dtype=np.float32) / bh)[:, None, None]
        cv = (OCEAN0 * (1 - g) + OCEAN1 * g).repeat(W, 1).astype(np.uint8)
        # lon/lat grid every 5 degrees, faint cyan
        grid = np.zeros_like(cv)
        for lon in range(-180, 181, 5):
            x = int(round(mt.apply(M, np.array([[lon, 0.0]]))[0, 0] * mt.SC))
            cv2.line(grid, (x, -10), (x, (bh + 10) * mt.SC), CYAN.tolist(), 1, cv2.LINE_AA, mt.SS)
        for lat in range(-80, 81, 5):
            y = int(round(mt.apply(M, np.array([[0.0, lat]]))[0, 1] * mt.SC))
            cv2.line(grid, (-10, y), ((W + 10) * mt.SC, y), CYAN.tolist(), 1, cv2.LINE_AA, mt.SS)
        cv = cv2.add(cv, (grid * 0.07).astype(np.uint8))
        lw = max(1.0, min(v.k / 45, 2.2))
        glow = np.zeros_like(cv)
        for code, rings in s.MR.world.items():
            if code in ("ISR", "PSE"): continue
            mt.fill(cv, M, rings, LANDC, 1.0, vb)
            mt.fill(glow, M, rings, np.zeros(3, np.float32), 1.0, vb, outline=CYAN, lw=lw)
        mt.fill(cv, M, s.MR.sinai, LANDC, 1.0, vb); mt.fill(cv, M, s.MR.golan, LANDC, 1.0, vb)
        for code, a in lit.items():
            if a > 0.02 and code != "ISR": mt.fill(cv, M, s.rings(code), CYAN, 0.22 * a, vb)
        # whole land of Israel (holo shade), territories a slightly different shade, Green Line green
        mt.fill(cv, M, s.MR.isr, ISR_FILL, 0.85, vb)
        mt.fill(cv, M, s.MR.terr, TERR_FILL, 0.85, vb)
        mt.fill(glow, M, s.MR.isr, np.zeros(3, np.float32), 1.0, vb, outline=CYAN, lw=lw)
        # coast glow: blurred copy + crisp line
        gb = cv2.GaussianBlur(glow, (0, 0), 5)
        cv = cv2.add(cv, (gb.astype(np.float32) * 0.9).astype(np.uint8))
        cv = cv2.add(cv, (glow.astype(np.float32) * 0.55).astype(np.uint8))
        mt.fill(cv, M, s.MR.terr, np.zeros(3, np.float32), 0.0, vb, outline=GREEN_LINE, lw=max(2, min(v.k / 40, 4)), oalpha=0.95)
        # lifted countries: side walls, flag top, bright edge
        for code, u in lift.items():
            if u > 0.01: cv = s._lift(cv, M, vb, s.rings(code), flags.get(code), u, bh)
        if isr_flag > 0.01:
            cv = s._lift(cv, M, vb, s.MR.isr + s.MR.terr, "IL", isr_flag, bh, terr=s.MR.terr)
        if scan: cv = scanlines(cv, t)
        return cv, M

    def _lift(s, cv, M, vb, rings, flag, u, bh, terr=None):
        E = 10.0 * u                                     # extrusion depth (px)
        up = np.array([[1, 0, 0], [0, 1, -E], [0, 0, 1.0]]) @ M          # top face moved up by E
        for k in range(int(E), 0, -2):                    # side walls
            Mk = np.array([[1, 0, 0], [0, 1, -k], [0, 0, 1.0]]) @ M
            mt.fill(cv, Mk, rings, WALL, 0.9, vb)
        mask = np.zeros(cv.shape[:2], np.uint8)
        mt.fill(mask, up, rings, np.array([255.0]), 1.0, vb)
        ys, xs = np.where(mask > 0)
        if len(xs):
            if flag:
                # flag spread over the largest piece's box (small islands just take the flag colours nearby)
                big = max(rings, key=lambda rb: (rb[1][2] - rb[1][0]) * (rb[1][3] - rb[1][1]))[0]
                p = mt.apply(up, big); x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
                bw_, bh_ = max(2, int(x1 - x0) + 2), max(2, int(y1 - y0) + 2); ft = flag_tex(flag); fh, fw = ft.shape[:2]
                sc_ = max(bw_ / fw, bh_ / fh)                     # cover fit (keeps the flag's proportions, centre crop)
                big_ = cv2.resize(ft, (max(bw_, int(fw * sc_) + 1), max(bh_, int(fh * sc_) + 1)), interpolation=cv2.INTER_LINEAR)
                ox, oy = (big_.shape[1] - bw_) // 2, (big_.shape[0] - bh_) // 2
                tex = big_[oy:oy + bh_, ox:ox + bw_]
                lay = cv.astype(np.float32).copy()
                X0, Y0 = int(x0), int(y0)
                sx0, sy0 = max(0, X0), max(0, Y0); sx1, sy1 = min(cv.shape[1], X0 + tex.shape[1]), min(cv.shape[0], Y0 + tex.shape[0])
                if sx1 > sx0 and sy1 > sy0: lay[sy0:sy1, sx0:sx1] = tex[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0]
                outside = np.ones(cv.shape[:2], bool); outside[sy0:sy1, sx0:sx1] = False
                lay[outside] = CYAN * 0.5                 # bits outside the box (far islands): cyan
            else:
                lay = np.zeros_like(cv, np.float32) + CYAN * 0.55
            m = (mask.astype(np.float32) / 255.0 * min(1.0, u * 1.4))[..., None]
            cv = (cv.astype(np.float32) * (1 - m) + lay * 0.92 * m).astype(np.uint8)
        if terr is not None:                              # Israel: territories a darker shade of the flag, Green Line green
            mt.fill(cv, up, terr, mt.hexc("0B1A38"), 0.35 * u, vb)
            mt.fill(cv, up, terr, np.zeros(3, np.float32), 0.0, vb, outline=GREEN_LINE, lw=3, oalpha=0.95 * u)
        mt.fill(cv, up, rings, np.zeros(3, np.float32), 0.0, vb, outline=mt.hexc("BFF3FF"), lw=2, oalpha=0.9 * u)
        return cv


def scanlines(img, t):
    """faint horizontal scanlines + a slow cyan scan band moving down (uint8 BGR in, uint8 out)"""
    f = img.astype(np.float32); bh = f.shape[0]
    f[::3] *= 0.84
    band = ((t * 260.0) % (bh + 400)) - 200
    yy = np.arange(bh, dtype=np.float32)
    f += (np.exp(-((yy - band) / 60.0) ** 2) * 0.06)[:, None, None] * CYAN[None, None, :]
    return np.clip(f, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ type helpers
def mono_w(cv, txt, sz, track):
    cv.c.select_font_face(MONO, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); cv.c.set_font_size(sz)
    return sum(cv.c.text_extents(ch).x_advance for ch in txt) + track * max(0, len(txt) - 1)


def mono(cv, txt, cx, cy, sz=36, col="#9FD8F0", a=1.0, track=3.0, align="c", cols=None, maxw=860):
    """tracked mono caps; cols: {index: colour} for single characters (the yellow dots of the brand strip)"""
    if a <= 0.01 or not txt: return 0
    assert not any(d in txt for d in DASHES), txt
    while mono_w(cv, txt, sz, track) > maxw and track > 0.5: track -= 0.5
    while mono_w(cv, txt, sz, track) > maxw and sz > 36: sz -= 1
    w = mono_w(cv, txt, sz, track)
    x = cx - w / 2 if align == "c" else (cx if align == "l" else cx - w)
    y = cy + sz * 0.36
    c = cv.c; c.select_font_face(MONO, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD); c.set_font_size(sz)
    x0 = x
    for i, ch in enumerate(txt):
        cv.col((cols or {}).get(i, col), a); c.move_to(x, y); c.show_text(ch)
        x += c.text_extents(ch).x_advance + track
    MINSZ[0] = min(MINSZ[0], sz); USED.append((txt, sz))
    if LAY.on:
        p0 = c.user_to_device(x0, cy - sz * 0.38); p1 = c.user_to_device(x0 + w, cy + sz * 0.38)
        LAY.add((min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])), a, txt, sz)
    return w


def chip(cv, txt, x, y, sz=40, a=1.0, col=WHITE, border=CYAN_HEX, fill="#06122B", track=2.0, maxw=600):
    """a label chip: dark glass pill with a thin border and tracked mono caps; returns its box"""
    if a <= 0.01: return None
    w = min(maxw, mono_w(cv, txt, sz, track)) + 44; h = sz * 1.55
    if SAFE["on"]: x = min(max(x, SAFE["x0"] + w / 2), SAFE["x1"] - w / 2)
    cv.rrect(x - w / 2, y - h / 2, w, h, 14, fill, 0.86 * a, stroke=border, lw=2.5, sa=0.9 * a)
    mono(cv, txt, x, y, sz, col, a, track, maxw=maxw)
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
