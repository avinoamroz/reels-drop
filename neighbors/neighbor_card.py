#!/usr/bin/env python3
"""neighbor_card.py: "Israel's neighbors, 2,000 years" reels (@noamroz__, 26 Dec 2026).
Full screen photos and map, a split-flap ID card (LANGUAGE / FAITH) that flips as the years pass, 100 dots inside the
country (1 dot = 1%), quote cards. Uses the reels-drop core (templates/core).

  python3 neighbor_card.py egypt|lebanon|iraq|jordan [--snaps 0,3,8]     paths: NB_DIR (voice, timing, music), NB_PH (photos)
"""
import os, sys, json, math, re
REPO = os.environ.get("REPO", "/home/user/reels-drop"); sys.path[:0] = [REPO + "/templates/core", REPO + "/templates/opener", REPO + "/templates"]
import numpy as np, cv2
cv2.setNumThreads(1)
import common as C
from common import *
from base import *
from holo import Holo, chip, mono
NB = os.environ.get("NB_DIR", "/tmp/nb"); PH = os.environ.get("NB_PH", "/tmp/nb/ph"); RP = REPO + "/photos"
GRN = "#35C46A"; CX = 490

NUM = [("two thousand and three.", "2003."), ("Two thousand", "2,000"), ("two thousand", "2,000"), ("four thousand", "4,000"), ("four hundred,", "400,"), ("four hundreds,", "400s,"),
       ("Six forty-one.", "641."), ("Twelve hundred", "1,200"), ("twelve hundred,", "1200,"), ("eight thirty-one,", "831,"), ("eighty-four percent", "84%"),
       ("sixteen hundreds,", "1600s,"), ("nineteen thirty-two,", "1932,"), ("Nineteen thirty-two.", "1932."), ("thirty percent.", "30%."), ("six thirties.", "630s."),
       ("Seven hundred", "700"), ("eighteen sixty.", "1860."), ("Nineteen twenty.", "1920."), ("Nineteen seventy-five.", "1975."), ("Nineteen ninety.", "1990."),
       ("ninety percent", "90%"), ("nineteen eighty-five,", "1985,"),
       ("six hundreds,", "600s,"), ("one thousand,", "1000,"), ("a thousand years", "1,000 years"), ("Nineteen seventeen:", "1917:"), ("four in ten", "4 in 10"), ("Nineteen thirty-three.", "1933."), ("nineteen fifty-one,", "1951,"),
       ("a hundred and twenty thousand", "120,000"), ("Twenty fourteen.", "2014."), ("One and a half million", "1.5 million"), ("a hundred and fifty thousand.", "150,000."), ("Three hundred", "300"),
       ("five hundreds,", "500s,"), ("Six thirty-six.", "636."), ("Nineteen twenty-one.", "1921."), ("Nineteen forty-eight.", "1948."), ("Nineteen fifty-four.", "1954."), ("nineteen ninety-four,", "1994,"), ("Hamas", "HAMAS")]


def digits(T):
    """subtitle copy of the timing with spoken numbers as digits"""
    out = []
    for l in T.L:
        w = [dict(x) for x in l["words"]]; i = 0
        while i < len(w) - 1:
            for a, b in NUM:
                n = len(a.split())
                if " ".join(x["w"] for x in w[i:i + n]) == a: w[i:i + n] = [dict(w=b, t0=w[i]["t0"], t1=w[i + n - 1]["t1"])]; break
            i += 1
        out.append(dict(l, words=w))
    return Timing(dict(lines=out), T.tail)


def chunks(T):
    """subtitles: never across a sentence end, up to 5 words, balanced"""
    CH = []
    for l in T.L:
        s = [[]]
        for w in l["words"]:
            s[-1].append(w)
            if re.search(r"[.?!:]$", w["w"]): s.append([])
        for q in s:
            if not q: continue
            n = math.ceil(len(q) / 5); c = [round(j * len(q) / n) for j in range(n + 1)]
            for a, b in zip(c, c[1:]): CH.append([" ".join(x["w"] for x in q[a:b]).rstrip(",:"), q[a]["t0"], q[b - 1]["t1"]])
    for j in range(len(CH)): CH[j][2] = min(CH[j + 1][1] - .02, CH[j][2] + .5) if j + 1 < len(CH) else CH[j][2] + .4
    CH[0][1] = -.2
    return CH


# ------------------------------------------------------------------ backgrounds
_yy = np.arange(H, dtype=np.float32) / H
_sh = np.clip(0.78 - 0.42 * np.exp(-((_yy - 0.17) / 0.13) ** 2) - 0.36 * np.clip((_yy - 0.46) / 0.24, 0, 1), 0.2, 1)
SHADE = cv2.merge([(np.repeat(_sh[:, None], W, 1) * 255).astype(np.uint8)] * 3)


class Photo:
    """cover-cropped photo with a slow push (z0 to z1); fx, fy: focal point 0..1"""
    def __init__(s, path, fx=0.5, fy=0.5, z0=1.0, z1=1.12, dim=1.0):
        im = cv2.imread(path); assert im is not None, path
        h, w = im.shape[:2]; r = max(W * 1.06 / w, H * 1.06 / h); im = cv2.resize(im, None, fx=r, fy=r, interpolation=cv2.INTER_CUBIC if r > 1 else cv2.INTER_AREA)
        h, w = im.shape[:2]; x = int((w - W * 1.06) * fx); y = int((h - H * 1.06) * fy)
        s.im = im[y:y + int(H * 1.06), x:x + int(W * 1.06)]; s.z = (z0, z1); s.dim = dim
        if dim < 1: s.im = cv2.convertScaleAbs(s.im, alpha=dim)
    def draw(s, u, t):
        h, w = s.im.shape[:2]; z = (s.z[0] + (s.z[1] - s.z[0]) * u) / 1.06 * 1.0001
        M = np.array([[z, 0, W / 2 - z * w / 2], [0, z, H / 2 - z * h / 2]], np.float32)
        return cv2.multiply(cv2.warpAffine(s.im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT), SHADE, scale=1 / 255)


HO = Holo(); LASTM = [None]


class Map:
    """camera a -> b as (lon, lat, px per degree); lift: {code: (anchor t0, flag or None)}; israel lifted from isr"""
    def __init__(s, a, b, lift=None, lit=None, isr=None, cy=880): s.a, s.b, s.lift, s.lit, s.isr, s.cy = a, b, lift or {}, lit or {}, isr, cy
    def view(s, u):
        e = ease(u); k = s.a[2] * (s.b[2] / s.a[2]) ** e; lon = s.a[0] + (s.b[0] - s.a[0]) * e; lat = s.a[1] + (s.b[1] - s.a[1]) * e
        v = HO.MR.view(lon, lat, k, 0.86, s.cy); v.sT = (CX, s.cy); return v
    def draw(s, u, t):
        img, M = HO.render(s.view(u), H, t, lit={c: seg(t, t0, t0 + .4) for c, t0 in s.lit.items()}, lift={c: seg(t, x[0], x[0] + .5) for c, x in s.lift.items()},
                           flags={c: x[1] for c, x in s.lift.items() if x[1]}, isr_flag=seg(t, s.isr, s.isr + .5) if s.isr is not None else 0)
        LASTM[0] = M; return img


# ------------------------------------------------------------------ elements: f(cv, t)
def fade(t, a, b, i=.18, o=.18): return win(t, a, b, i, o)


def big(txt, a, b, y=330, sz=140, sub=None, col=YEL, y2=None, x=CX, sc=WHITE):
    def f(cv, t):
        al = fade(t, a, b)
        if al <= .01: return
        with LAY.role("title"):
            z = 1 + .12 * (1 - eout((t - a) / .3)); cv.c.save(); cv.c.translate(x, y); cv.c.scale(z, z)
            cv.text(txt, 0, 0, sz, col, al, maxw=850); cv.c.restore()
            if sub:
                a2 = al * seg(t, a + .15, a + .4); cv.text(sub, CX, y2 or y + sz * .5 + 58, 64, sc, a2, maxw=850)
    return f


def word(txt, a, b, y, sz=80, col=WHITE, bg="#071126", ba=.8):
    """a line of text on a dark plate"""
    def f(cv, t):
        al = fade(t, a, b)
        if al <= .01: return
        z = sz
        while cv.tw(txt.replace("*", ""), z) > 790 and z > 40: z -= 2
        w = cv.tw(txt.replace("*", ""), z) + 64; x = CX - w / 2 - 30 * (1 - eout((t - a) / .25))
        cv.rrect(x, y - z * .78, w, z * 1.56, 22, bg, ba * al)
        parts = [(p, YEL if i % 2 else col) for i, p in enumerate(txt.split("*")) if p]
        with LAY.role("word"): cv.rich(parts, x + w / 2, y, z, al, maxw=800)
    return f


def source(txt, a, b):
    def f(cv, t):
        al = fade(t, a, b)
        if al > .01:
            with LAY.role("source"):
                w = min(860, cv.tw(txt, 36, False) + 36); cv.rrect(CX - w / 2, 1266, w, 50, 14, "#050B1A", .62 * al)
                cv.text(txt, CX, 1291, 36, "#D5E2F2", al, bold=False, maxw=830, shadow=False)
    return f


AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
COLS = dict(ARABIC=GRN, MUSLIM=GRN, EGYPTIAN=YEL, CHRISTIAN=YEL, ARAMAIC=YEL, HEBREW="#6CC4FF", JEWISH="#6CC4FF")


def flap(cv, x, y, evs, t, al, n=9, tw=62, th=104, ev=None):
    """one split-flap row: n tiles from x; evs [(t, word)]"""
    cur = prev = ""; t0 = -9
    for a, w in evs:
        if t >= a: prev, cur, t0 = cur, w, a
    for i in range(n):
        d = t - t0 - .035 * i; tgt = cur[i] if i < len(cur) else " "; old = prev[i] if i < len(prev) else " "
        ch, sq = tgt, 1.0
        if 0 <= t - t0 and d < .42 and not (tgt == old == " "):
            if d < 0: ch = old
            else:
                k = int(d / .07); ch = AZ[(i * 7 + k * 5 + len(cur)) % 26] if d < .35 else tgt; sq = abs(math.cos(math.pi * (d / .07)))*.6+.4
        X = x + i * (tw + 5); cv.rrect(X, y - th / 2, tw, th, 10, "#10192E" if ch != " " else "#0A1122", .97 * al)
        if ch.strip():
            c = cv.c; c.save(); c.translate(X + tw / 2, y); c.scale(1, sq); cv.face(); c.set_font_size(70); e = c.text_extents(ch); cv.col(COLS.get(cur, WHITE) if d >= .35 else "#C9D6EA", al)
            c.move_to(-e.width / 2 - e.x_bearing, 25); c.show_text(ch); c.restore()
        cv.line([(X, y), (X + tw, y)], "#000000", 3, .55 * al)
    LAY.add((x, y - th / 2, x + n * (tw + 5), y + th / 2), al, cur, 70)


def card(a, b, head, rows, y=905):
    """head [(t, text)]; rows [(label, [(t, word)], from)]"""
    def f(cv, t):
        al = fade(t, a, b, .25, .2)
        if al <= .01: return
        on = [r for r in rows if t >= r[2] - .01]; hh = 76 + sum(118 * eout((t - r[2]) / .3) for r in on) + 14
        Y = y + (118 * 2 + 90 - hh)
        cv.rrect(70, Y, 840, hh, 30, "#060D1D", .9 * al, stroke="#5B7299", lw=2.5, sa=.8 * al)
        h = [x for tt, x in head if t >= tt - .01]
        with LAY.role("card"):
            cv.text(h[-1] if h else head[0][1], CX, Y + 42, 44, WHITE, al, maxw=780)
            for i, (lab, evs, t0) in enumerate(on):
                q = al * seg(t, t0, t0 + .25); yy = Y + 76 + 118 * i + 56
                cv.text(lab, 92, yy, 38, "#A9BCD8", q, align="l", maxw=190); flap(cv, 290, yy, evs, t, q)
    return f


_DC = {}
def dots100(code, n=100):
    if code in _DC: return _DC[code]
    r = HO.largest(code)[0].astype(np.float32); x0, y0, x1, y1 = HO.bbox(code); f = .86
    def grid(d, ox=.37, oy=.41):
        p = []; j = 0; y = y0 + d * oy
        while y < y1:
            x = x0 + d * ox / f + (d / 2 / f if j % 2 else 0)
            while x < x1:
                q = cv2.pointPolygonTest(r.reshape(-1, 1, 2), (float(x), float(y)), True)
                if q > d * .30: p.append((x, y, q))
                x += d / f
            y += d * .866; j += 1
        return p
    lo, hi = .001, 3.
    for _ in range(40):
        m = (lo + hi) / 2
        if len(grid(m)) >= n: lo = m
        else: hi = m
    p = sorted(grid(lo), key=lambda q: -q[2])[:n]; o = np.random.default_rng(5).permutation(n)
    _DC[code] = ([p[i][:2] for i in o], lo); return _DC[code]


def dots(code, evs, a, b, c0=YEL, c1=GRN):
    """100 dots; evs [(t, number that are c1)], the change runs over 1.1 s"""
    P, d = dots100(code)
    def f(cv, t):
        al = fade(t, a, b, .3)
        if al <= .01: return
        v = evs[0][1]
        for tt, nv in evs[1:]: v = v + (nv - v) * seg(t, tt, tt + 1.1)
        M = LASTM[0]; R = abs(M[1, 1]) * d * .36
        for i, (lo, la) in enumerate(P):
            x, y = geo2px(M, lo, la); g = v - i; on = min(1, max(0, g)); rr = R * (1 + .35 * math.sin(math.pi * on)) * eout((t - a - i * .003) / .25) if t < a + .6 else R * (1 + .35 * math.sin(math.pi * on))
            if a < 0 and on < .5: rr *= 1 + .4 * math.sin(math.pi * min(1, max(0, (t - .45 - .004 * i) / .55)))
            cv.circ(x, y, max(rr, .1), c1 if on > .5 else c0, al)
    return f


def lab(txt, lon, lat, a, b, sz=40, col="#CFE6F5"):
    def f(cv, t):
        al = fade(t, a, b)
        if al <= .01: return
        x, y = geo2px(LASTM[0], lon, lat); w = cv.tw(txt, sz) / 2
        if x - w < 62 or x + w > 918 or y < 470 or y > 1240: return
        with LAY.role("map label"): cv.text(txt, x, y, sz, col, al)
    return f


def path(pts, a, d, b, col=GRN, lw=16, head=True):
    P = np.array(pts, float); u = np.linspace(0, 1, 60)
    if len(P) > 2:          # smooth curve through the points
        from scipy.interpolate import CubicSpline
        s = np.linspace(0, 1, len(P)); G = np.stack([CubicSpline(s, P[:, 0])(u), CubicSpline(s, P[:, 1])(u)], 1)
    else: G = P[0] + (P[1] - P[0]) * u[:, None]
    def f(cv, t):
        al = fade(t, a, b, .1)
        if al <= .01: return
        n = max(2, int(60 * ease((t - a) / d))); q = [geo2px(LASTM[0], *g) for g in G[:n]]
        cv.line(q, col, lw + 14, .22 * al); cv.line(q, col, lw, al)
        if head:
            (x0, y0), (x1, y1) = q[-2] if n > 2 else q[0], q[-1]; an = math.atan2(y1 - y0, x1 - x0); c = cv.c; c.new_path()
            for k, (r, o) in enumerate(((44, 0), (34, 2.4), (34, -2.4))): (c.move_to if k == 0 else c.line_to)(x1 + r * math.cos(an + o), y1 + r * math.sin(an + o))
            c.close_path(); cv.col(col, al); c.fill()
    return f


def quote(lines, who, a, b, y=760, hi=RED):
    """real quote on a dark card; *word* highlighted; a line appears at its own time [(t, text)]"""
    def f(cv, t):
        al = fade(t, a, b, .2)
        if al <= .01: return
        h = 100 + 96 * len(lines) + 24; Y = y - h / 2
        cv.rrect(70, Y, 840, h, 28, "#0A0F1C", .93 * al, stroke=hi, lw=4, sa=al); cv.rrect(70, Y, 840, 82, 28, hi, al)
        with LAY.role("quote"):
            cv.text(who, CX, Y + 42, 44, WHITE, al, maxw=780, shadow=False)
            for i, (t0, tx) in enumerate(lines):
                cv.rich([(p, YEL if k % 2 else WHITE) for k, p in enumerate(tx.split("*")) if p], CX, Y + 152 + 96 * i, 66, al * seg(t, t0, t0 + .2), maxw=770)
    return f


def tenrow(a, b, y, n1):
    def f(cv, t):
        al = fade(t, a, b)
        if al <= .01: return
        cv.rrect(70, y - 75, 840, 150, 26, "#071126", .8 * al)
        for i in range(10): cv.circ(130 + i * 80, y, 32 * back(min(1, max(0, (t - a - i * .04) / .25))) + .1, YEL if i < n1 else GRN, al)
    return f


def taxbar(a, t1, b, y=700):
    def f(cv, t):
        al = fade(t, a, b)
        if al <= .01: return
        u = ease((t - a) / (t1 - a)); yr = int(641 + 1215 * u); cv.rrect(70, y - 150, 840, 320, 28, "#071126", .84 * al)
        with LAY.role("tax"):
            cv.text(f"641 to {yr}", CX, y - 80, 84, WHITE, al, maxw=780); cv.rrect(110, y - 12, 760, 36, 18, "#24324F", al); cv.rrect(110, y - 12, max(36, 760 * u), 36, 18, YEL, al)
            cv.text(f"{yr - 641:,} years of tax", CX, y + 96, 80, YEL, al, maxw=780)
    return f


# ------------------------------------------------------------------ the two reels
def egypt(T):
    A = T.at; E = T.END; p = lambda n: f"{PH}/{n}.jpg"
    k = [A(f"L{i}") - .08 for i in range(13)] + [E]; mv = (33.2, 27.0, 50)
    look = A("L2:But") - .06; one = A("L9:One") - .05; gt = A("L4:Guess") - .05; rev = A("L5:Men") - .05
    bg = [(0, Photo(p("philae"), .45, .5, 1.1, 1.0)), (k[1], Photo(p("fayum"), .5, .25)), (k[2], Photo(p("cross"), .5, .3)),
          (look, Map((37.0, 27.0, 46), (33.0, 27.4, 60))), (k[4], Photo(p("amr"), .5, .5)), (k[5], Photo(p("red"), .5, .5, 1.15, 1.0)),
          (k[6], Map((31.0, 27.1, 60), (30.2, 26.7, 74), cy=870)), (k[7], Photo(p("codex"), .5, .4)), (k[8], Photo(RP + "/jl_eg_church_a.jpg", .5, .5)),
          (k[9], Photo(RP + "/jl_eg_cairo.jpg", .5, .5)), (k[10], Map((31.5, 28.6, 70), (33.4, 30.2, 120), isr=A("L10:That"), cy=1010)),
          (k[11], Photo(RP + "/iia_benyehuda.jpg", .5, .1)), (k[12], Map((35.0, 31.4, 120), (37.5, 30.2, 44), lift={"LBN": (A("L12:next"), "LB"), "IRQ": (A("L12:next") + .15, "IQ"), "JOR": (A("L12:next") + .3, "JO")}, isr=k[12], cy=1010))]
    el = [card(-1, k[3] - .6 if False else look, [(-1, "EGYPT")], [("LANGUAGE", [(-2, "EGYPTIAN"), (A("L0:Egyptian") - .1, "EGYPTIAN"), (A("L0:Arabic") - .1, "ARABIC"), (k[1], "EGYPTIAN")], -2),
                                         ("FAITH", [(A("L1:gods") - .1, "OLD GODS"), (A("L2:Christian") - .1, "CHRISTIAN")], A("L1:gods") - .1)]),
          big("2,000 YEARS AGO", k[1], k[2], sz=96, sub="Rome rules"), big("400", k[2], look, sub="Most of Egypt is Christian"),
          word("COPT = *EGYPTIAN*", A("L2:Copts") - .05, look, 640, 84), source("Bagnall, on 4th century Egypt", k[2] + .4, look),
          lab("EGYPT", 29.3, 26.6, look, k[4], 60, WHITE), lab("SAUDI ARABIA", 43.6, 23.0, look, k[4]), lab("LIBYA", 23, 27, look, k[4]), lab("SUDAN", 30.4, 20.2, look, k[4]), lab("ISRAEL", 32.9, 32.5, look, k[4], 38), lab("IRAQ", 43, 32.8, look, k[4]),
          big("641", k[3], k[4], sub="Arab armies take Egypt"), path([(39.6, 24.6), (37.6, 28.6), (35.6, 31.1), (33.4, 31.0), (31.4, 30.1)], look + .2, k[3] + .9 - look, k[4]),
          word("The *people* stay.", A("L3:people") - .1, A("L3:rulers") - .12, 1180, 72), word("The *rulers* change.", A("L3:rulers") - .1, k[4], 1180, 72),
          big("A TAX", k[4], k[5], sub="on every Christian man"), taxbar(gt, A("L4:years", 0) + .2, k[5]), source("Saleh 2018: Copts taxed until 1856", k[4] + .4, k[5]),
          big("831", k[5], k[6], sub="The Copts revolt"), word("*Crushed.*", A("L5:crushed") - .05, k[6], 640, 96),
          word("Men executed", rev, k[6], 800, 72), word("Women and children", A("L5:Women") - .05, k[6], 930, 72), word("deported or sold", A("L5:deported") - .05, k[6], 1060, 72), source("Bashmurian revolt, 831 to 832", k[5] + .3, k[6]),
          big("1200", k[6], k[7], sub="84% Muslim", sc=GRN), dots("EGY", [(0, 0), (k[6] + .5, 84)], k[6], k[7]), source("1 dot = 1%. Estimate: Saleh 2018", k[6] + .2, k[7]),
          big("1600s", k[7], k[8], sub="Almost nobody speaks Egyptian", y=330),
          card(k[7], k[9], [(k[7], "EGYPT"), (k[8], "COPTIC CHURCHES")], [("LANGUAGE", [(k[7] - 1, "EGYPTIAN"), (A("L7:Arabic") - .05, "ARABIC"), (k[8] + .1, "EGYPTIAN")], k[7] - 1), ("FAITH", [(k[7] - 1, "MUSLIM"), (k[8] + .1, "CHRISTIAN")], k[7] - 1)]),
          big("EXCEPT HERE", k[8], k[9], sz=110, sub="They still pray in Coptic"),
          big("TODAY", k[9], k[10]), quote([(k[9] + .6, '"Egypt is part'), (k[9] + .9, 'of the *Arab nation*"')], "EGYPT'S CONSTITUTION, 2014", k[9] + .4, one, 720, "#2B4C86"),
          tenrow(one, k[10], 700, 1), word("*1 in 10* is Christian", one + .1, k[10], 860, 72), source("Constitution, Article 1", k[9] + .4, one), source("US State Department, 2023", one, k[10]),
          quote([(k[10] + .2, '"any land the Moslems'), (A("L10:have") - .1, 'have *conquered by force*"')], "HAMAS CHARTER, ARTICLE 11, 1988", k[10] + .05, k[11], 470),
          word("*That means Israel too*", A("L10:That") - .05, k[11], 1190, 68), lab("EGYPT", 31.0, 28.6, k[10], A("L10:That") - .1, 54, WHITE), lab("ISRAEL", 33.65, 31.95, k[10] + .8, k[11], 44, WHITE), lab("JORDAN", 36.4, 31.2, k[10], k[11], 42),
          source("Photo: Eliezer Ben Yehuda, who revived Hebrew", k[11] + .2, k[12]), big("THE DIFFERENCE", k[11], k[12], sz=96, sub="We brought our language back"),
          card(k[11], k[12], [(0, "LANGUAGE TODAY")], [("EGYPT", [(k[11] - 1, "EGYPTIAN"), (A("L11:lost") - .05, "ARABIC")], k[11] - 1), ("ISRAEL", [(A("L11:We") - .2, "HEBREW")], A("L11:We") - .2)]),
          big("NEXT NEIGHBOR?", k[12], E, sz=96), lambda cv, t: ctabox(cv, t, k[12], E, "JORDAN", 545, "Follow and comment"), lab("LEBANON", 35.0, 34.9, A("L12:next") + 1.0, E, 38, WHITE), lab("ISRAEL", 32.6, 31.7, k[12] + .4, E, 40, WHITE), lab("JORDAN", 37.0, 30.0, A("L12:next") + .4, E, 38, WHITE), lab("IRAQ", 43.4, 32.0, A("L12:next") + .4, E, 44, WHITE), lab("EGYPT", 29.8, 27.2, k[12] + .4, E, 44, WHITE)]
    ev = [(A("L0:Arabic") - .1, "roll", A("L0:Arabic") + .5), (A("L2:Christian") - .1, "roll", A("L2:Christian") + .5), (k[6] + .5, "roll", k[6] + 1.6), (A("L7:Arabic"), "roll", A("L7:Arabic") + .5), (gt, "roll", A("L4:years")),
          (k[3], "thud", -14), (A("L5:crushed"), "thud", -14), (A("L10:That"), "thud", -14), (A("L4:years"), "ding", -26)] + [(x - .25, "whoosh", -30) for x, _ in bg[1:]]
    return dict(hook="4,000 years of *Egyptian.* Gone?", hend=k[1] - .5, bg=bg, el=el, ev=ev)


def lebanon(T):
    A = T.at; E = T.END; p = lambda n: f"{PH}/{n}.jpg"; k = [A(f"L{i}") - .08 for i in range(13)] + [E]
    un = A("L5:Until") - .05; jw = A("L11:Jews") - .1; m = (35.72, 33.87); cen = A("L6:Nineteen#2") - .05; th = A("L0:about") - .1; TEAL = "#4C7FA8"
    bg = [(0, Map((*m, 440), (*m, 400), cy=880)), (k[1], Photo(p("baal"), .5, .5)), (k[2], Photo(p("qoz"), .5, .5)), (k[3], Map((35.75, 33.9, 300), (35.7, 33.87, 420), cy=880)),
          (k[4], Photo(p("rab"), .5, .4)), (k[5], Photo(p("deir"), .5, .5)), (un, Photo(p("damas"), .5, .5)), (k[6], Map((35.9, 33.8, 260), (*m, 410), lit={"LBN": k[6] + .3}, cy=880)),
          (k[7], Photo(p("war"), .5, .5)), (k[8], Photo(p("mosq"), .5, .5)), (k[9], Photo(p("byb"), .5, .5)), (k[10], Photo(RP + "/ia_hezb_weapons.jpg", .5, .5, dim=.8)),
          (k[11], Map((35.7, 33.6, 300), (35.4, 32.3, 170), lift={"LBN": (k[11], "LB")}, isr=A("L11:Jews"), cy=850)), (k[12], Photo(RP + "/bh_pyramids.jpg", .5, .5))]
    gods = A("L1:pray") - .1; ara = A("L1:speak") - .1
    el = [dots("LBN", [(-9, 50), (th, 70)], -1, k[1], YEL, TEAL), big("50%", -1, th, 660, 120, x=230), big("30%", th, k[1], 660, 120, x=230),
          lambda cv, t: cv.text("Christian", 230, 760, 52, WHITE, fade(t, -1, k[1])), lambda cv, t: cv.text("LEBANON", 230, 572, 46, "#CFE6F5", fade(t, -1, k[1])), source("1 dot = 1%. 1932 census, 2023 estimate", -1, k[1]),
          big("2,000 YEARS AGO", k[1], k[2], sz=96, sub="Rome rules"),
          card(k[1], k[3], [(0, "LEBANON"), (k[2], "MOUNT LEBANON")], [("LANGUAGE", [(ara, "ARAMAIC")], ara), ("FAITH", [(gods, "OLD GODS"), (A("L2:Christian") - .1, "CHRISTIAN")], k[1])]),
          big("400s", k[2], k[3], sub="Monks climb the mountains"),
          big("630s", k[3], k[4], sub="Arab armies take the coast"), path([(35.13, 33.1), (35.33, 33.5), (35.47, 33.88), (35.63, 34.12), (35.8, 34.42), (35.98, 34.62)], k[3] + .5, 1.3, k[4], GRN, 22),
          path([(35.62, 33.62), (35.78, 33.92), (35.98, 34.2), (36.12, 34.4)], A("L3:look"), .7, k[4], YEL, 46, False), word("The mountains stay *Christian*", A("L3:mountains") - .1, k[4], 1190, 60),
          lab("SYRIA", 36.55, 34.0, k[3], k[4]),
          big("1300s", k[4], k[5], sub="Still speaking Aramaic"), card(k[4], un, [(0, "MOUNT LEBANON")], [("LANGUAGE", [(0, "ARAMAIC"), (A("L5:Arabic") - .1, "ARABIC")], 0), ("FAITH", [(0, "CHRISTIAN")], 0)]),
          source("Hitti, Lebanon in History, 1957", k[4] + .3, un), big("SLOWLY", k[5], un, sz=120, sub="Arabic wins. The faith holds."),
          big("1860", un, k[6], sub="War in the mountains"), word("*7,000 to 11,000* killed", A("L5:Thousands") - .05, k[6], 1080, 76), source("Photo: Christian quarter, Damascus, 1860", un + .1, A("L5:Thousands")), source("Estimates, Mount Lebanon and Damascus", A("L5:Thousands"), k[6]),
          big("1920", k[6], cen, sub="France draws a new country"), big("1932", cen, k[7], sub="Half are Christian"), dots("LBN", [(0, 50), (999, 50)], A("L6:They") - .1, k[7], YEL, TEAL),
          word("The *last* census ever held", A("L6:never") - .2, k[7], 1190, 60), source("1 dot = 1%. Census of 1932", cen, k[7]),
          big("1975 to 1990", k[7], k[8], sz=120, sub="15 years of civil war"), word("*Christians keep leaving*", A("L7:Christians") - .05, k[8], 1120, 72),
          big("1990", k[8], k[9], sub="The new constitution"), quote([(k[8] + .9, '"Lebanon is *Arab*'), (k[8] + 1.2, 'in its identity"')], "LEBANON'S CONSTITUTION", k[8] + .8, k[9], 990, "#2B4C86"), word("But the *DNA*...", A("L8:But") - .05, k[9], 1200, 64),
          big("90%+", k[9], k[10], 360, 190, sub="Canaanite ancestry", y2=500), word("Same people.", A("L9:Same") - .05, k[10], 960, 84), word("*New label.*", A("L9:New") - .05, k[10], 1110, 84), source("DNA study: Haber and others, 2017", k[9] + .3, k[10]),
          big("1985", k[10], A("L10:Our") - .1, sub="Hezbollah, backed by Iran"), quote([(A("L10:Our") - .05, '"our struggle will end only'), (A("L10:when") - .05, 'when this entity'), (A("L10:obliterated") - .1, 'is *obliterated*"')], "HEZBOLLAH OPEN LETTER, 1985", A("L10:Our") - .12, k[11], 720),
          word("This entity = *Israel*", A("L10:This#2") - .05, k[11], 1110, 84),
          big("LEBANON", k[11], jw, sz=110, sub="Once half Christian"), big("ONE COUNTRY", jw, k[12], sz=110, sub="And we're keeping it"), lab("LEBANON", 34.75, 33.95, k[11] + .3, k[12], 42, WHITE), lab("ISRAEL", 33.8, 32.3, k[11] + .3, k[12], 50, WHITE), lab("JORDAN", 36.5, 31.2, k[11] + .3, k[12], 42), lab("SYRIA", 36.9, 33.7, k[11] + .3, k[12], 42),
          big("WHAT ABOUT EGYPT?", k[12], E, sz=90), lambda cv, t: ctabox(cv, t, k[12], E)]
    ev = [(th, "roll", th + 1.1), (A("L2:Christian"), "roll", A("L2:Christian") + .5), (A("L5:Arabic"), "roll", A("L5:Arabic") + .5), (k[3], "thud", -14), (un, "thud", -12), (k[7], "thud", -12), (A("L10:obliterated"), "thud", -14), (k[12] + .2, "ding", -24)] + [(x - .25, "whoosh", -30) for x, _ in bg[1:]]
    return dict(hook="Half Christian. Now *30%.* What happened?", hend=k[1] - .5, bg=bg, el=el, ev=ev)


def ctabox(cv, t, a, b, full="EGYPT", y=760, head="Comment"):
    al = fade(t, a, b)
    if al <= .01: return
    z = 1 + .03 * math.sin((t - a) * 6); cv.c.save(); cv.c.translate(CX, y); cv.c.scale(z, z)
    cv.rrect(-390, -110, 780, 220, 50, "#FFFFFF", al); n = int(max(0, (t - a - .25) / .09))
    with LAY.role("cta"): cv.text(head, 0, -48, 56, "#4A5B78", al, shadow=False); cv.text(full[:n], 0, 38, 104, "#C4302B", al, shadow=False)
    cv.c.restore()


def iraq(T):
    A = T.at; E = T.END; p = lambda n: f"{PH}/{n}.jpg"; k = [A(f"L{i}") - .08 for i in range(14)] + [E]; m = (43.7, 33.1); GREY = "#3A4660"
    tal = A("L3:They") - .05; now = A("L10:Now") - .05; tod = A("L8:Today") - .05; rule = A("L11:same") - .1; ar = A("L0:Arabic") - .1; ch = A("L2:Christians") - .1
    bg = [(0, Photo(p("horm"), .3, .5, 1.12, 1.0)), (k[1], Photo(p("em_ishtar"), .2, .3)), (k[2], Photo(p("horm"), .8, .5, 1.0, 1.12)), (k[3], Photo(p("or_iq_tissot"), .5, .5)), (tal, Photo(p("or_iq_talmud"), .5, .3, 1.0, 1.15, dim=.8)),
          (k[4], Map((43.5, 31.5, 62), (43.9, 32.6, 84), cy=880)), (k[5], Photo(p("samar"), .5, .5)), (k[6], Photo(p("bagh"), .5, .4)), (k[7], Map((43.6, 34.2, 90), (43.0, 36.2, 190), cy=880)),
          (k[8], Photo(p("or_iq_immig1951"), .6, .5)), (k[9], Photo(RP + "/mcr_mosul_b.jpg", .5, .5)), (k[10], Map((*m, 88), (*m, 82), cy=880)), (k[11], Map((43.0, 32.6, 80), (36.6, 31.6, 110), isr=rule, cy=1010)),
          (k[12], Photo(p("or_iq_jews1941"), .5, .5)), (k[13], Photo(p("baal"), .5, .5))]
    el = [card(-1, k[1], [(-1, "IRAQ")], [("LANGUAGE", [(-2, "ARAMAIC"), (ar, "ARABIC")], -2)]),
          big("2,000 YEARS AGO", k[1], k[2], sz=96, sub="Persian kings rule"), card(k[1], tal, [(0, "IRAQ"), (k[3], "THE JEWS OF BABYLON")], [("LANGUAGE", [(0, "ARAMAIC")], 0), ("FAITH", [(A("L1:prays") - .1, "OLD GODS"), (ch, "CHRISTIAN"), (k[3], "JEWISH")], A("L1:prays") - .1)]),
          source("Photo: Ishtar Gate of Babylon, 575 BC", k[1] + .2, k[2]), big("600s", k[2], k[3], sub="Biggest group: probably Christians"), source("Photo: Rabban Hormizd Monastery, Iraq", k[2] + .2, k[3]),
          big("1,000 YEARS", k[3], tal, sz=120, sub="of Jews, before Islam"), source("Painting: James Tissot. Exile: 586 BC", k[3] + .2, tal), big("THE TALMUD", tal, k[4], sz=120, sub="Written in Iraq. In Aramaic."), source("Munich manuscript, 1342", tal + .1, k[4]),
          big("630s", k[4], k[5], sub="Arab armies take Iraq"), path([(41.2, 27.6), (42.6, 29.6), (44.0, 31.6), (44.5, 33.1)], k[4] + .5, 1.1, k[5]), path([(44.5, 33.1), (43.6, 35.0), (43.1, 36.3)], k[4] + 1.6, .7, k[5]), lab("IRAQ", 42.0, 33.3, k[4], k[5], 60, WHITE), lab("PERSIA", 48.3, 33.6, k[4], k[5], 44), lab("ARABIA", 43.6, 28.2, k[4], k[5], 44),
          big("YEAR 1000", k[5], k[6], sz=130, sub="Most people are Muslim", sc=GRN), card(k[5], k[6], [(0, "IRAQ")], [("FAITH", [(0, "CHRISTIAN"), (A("L5:most") - .1, "MUSLIM")], 0)]), source("Historian Hugh Kennedy. Minaret: Samarra", k[5] + .2, k[6]),
          big("1917", k[6], k[7], sub="Baghdad"), tenrow(A("L6:four") - .1, k[7], 760, 4), word("*4 in 10* are Jews", A("L6:four") - .05, k[7], 930, 84), source("Ottoman count: 80,000 of 202,000", A("L6:four"), k[7]),
          big("1933", k[7], k[8], sub="The Simele massacre"), lambda cv, t: pulse(cv, t, 42.85, 36.86, k[7] + .6, k[8]), lab("SIMELE", 42.85, 36.45, k[7] + .6, k[8], 48, WHITE), word("*600 to 6,000* Assyrians killed", A("L7:massacres") - .05, k[8], 1190, 62), source("British and Assyrian estimates", A("L7:massacres"), k[8]),
          big("1951", k[8], tod, sub="120,000 Jews are gone"), big("TODAY", tod, k[9], sub="A handful left"), source("Photo: Israel, 1951. Jewish Virtual Library", k[8] + .2, k[9]),
          big("2014", k[9], k[10], sub="ISIS in Mosul"), word("Convert", A("L9:convert") - .05, k[10], 800, 84), word("Pay", A("L9:pay") - .05, k[10], 940, 84), word("*Or die*", A("L9:or") - .05, k[10], 1080, 84), source("Photo: Al-Tahera Church, Mosul", k[9] + .2, k[10]),
          big("1.5 MILLION", k[10], now, sz=120, sub="Christians in 2003"), big("UNDER 150,000", now, k[11], sz=100, sub="Christians left"), dots("IRQ", [(0, 0), (now, 90)], k[10], k[11], YEL, GREY), source("1 dot = 15,000 people. US State Department, 2023", k[10] + .2, k[11]),
          quote([(k[11] + .3, '"conquered *Syria and Iraq*"'), (rule, '"any land the Moslems'), (rule + .25, 'have *conquered by force*"')], "HAMAS CHARTER, ARTICLE 11, 1988", k[11] + .05, k[12], 480), word("*Us* = Israel", A("L11:covers") - .05, k[12], 1190, 72),
          lab("IRAQ", 42.6, 32.9, k[11], k[12], 54, WHITE), lab("ISRAEL", 33.7, 31.9, rule, k[12], 44, WHITE), lab("JORDAN", 36.6, 30.9, k[11] + .3, k[12], 40),
          big("THEY CAME HOME", k[12], k[13], sz=100, sub="To Israel"), source("Photo: Iraqi Jews arriving in 1941", k[12] + .1, k[13]),
          big("WHAT ABOUT LEBANON?", k[13], E, sz=84), lambda cv, t: ctabox(cv, t, k[13], E, "LEBANON")]
    ev = [(ar, "roll", ar + .5), (ch, "roll", ch + .5), (A("L5:most"), "roll", A("L5:most") + .5), (now, "roll", now + 1.1), (k[4], "thud", -14), (k[7], "thud", -12), (A("L9:or"), "thud", -14), (rule, "thud", -14), (k[13] + .2, "ding", -24)] + [(x - .25, "whoosh", -30) for x, _ in bg[1:]]
    return dict(hook="Iraq spoke the language of *Jesus*", hend=k[1] - .3, bg=bg, el=el, ev=ev)


def pulse(cv, t, lon, lat, a, b):
    al = fade(t, a, b)
    if al <= .01: return
    x, y = geo2px(LASTM[0], lon, lat); u = ((t - a) % .9) / .9; cv.circ(x, y, 20 + 70 * u, RED, al * .5 * (1 - u)); cv.circ(x, y, 20, RED, al)


def count(n, a, d, b, x, y, sz, suf=""):
    def f(cv, t):
        al = fade(t, a, b)
        if al > .01:
            with LAY.role("title"): cv.text(f"{int(round(n * eout((t - a) / d))):,}{suf}", x, y, sz, YEL, al)
    return f


def jordan(T):
    A = T.at; E = T.END; p = lambda n: f"{PH}/{n}.jpg"; k = [A(f"L{i}") - .08 for i in range(13)] + [E]; m = (36.9, 31.2); GREY = "#3A4660"
    ham = A("L10:Hamas") - .08; ch = A("L2:Christian") - .1; jer = A("L3:And") - .05; three = A("L9:not") - .1; q = (k[6] - k[5]) / 5
    bg = [(0, Map((*m, 178), (*m, 160), cy=880)), (k[1], Photo(RP + "/ik_petra.jpg", .5, .5)), (k[2], Photo(p("jerash"), .5, .5)), (k[3], Photo(p("madaba2"), .35, .4, 1.0, 1.1)), (jer, Photo(p("madaba2"), .42, .4, 1.1, 1.4)),
          (k[4], Map((37.6, 30.6, 120), (36.2, 32.2, 230), cy=880)), (k[5], Map((*m, 178), (*m, 165), cy=880)), (k[6], Photo(RP + "/wbeb_church.jpg", .42, .5)), (k[7], Photo(p("hurva"), .66, .5)), (k[8], Photo(p("wein3"), .5, .5, 1.0, 1.05)),
          (k[9], Photo(RP + "/jl_jo_amman.jpg", .5, .5)), (k[10], Photo(p("peace"), .5, .5, 1.0, 1.05)), (ham, Photo(p("mesh"), .5, .3)), (k[11], Photo(RP + "/n8_han_wall.jpg", .5, .6)), (k[12], Photo(p("ctes"), .5, .5))]
    el = [dots("JOR", [(-9, 0), (999, 0)], -1, k[1], YEL, GREY), source("1 dot = 3 churches, not exact places. Schick", -1, k[1]),
          big("2,000 YEARS AGO", k[1], k[2], sz=96, sub="The Nabataeans"), card(k[1], k[3], [(0, "JORDAN")], [("WRITING", [(A("L1:Aramaic") - .1, "ARAMAIC")], k[1]), ("FAITH", [(A("L1:pray") - .1, "OLD GODS"), (ch, "CHRISTIAN")], A("L1:pray") - .1)]),
          big("500s", k[2], k[3], sub="Mostly Christian"), source("Historian Robert Schick. Photo: church in Jerash", k[2] + .1, k[3]),
          big("500s", k[3], jer, sub="A church floor in Madaba"), big("JERUSALEM", jer, k[4], sz=130, sub="In the middle of the map"), source("Oldest map of the Holy Land. National Geographic", k[3] + .2, k[4]),
          big("636", k[4], k[5], sub="Arab armies beat Byzantium"), path([(39.3, 27.6), (38.0, 29.6), (36.7, 31.6), (36.02, 32.68)], k[4] + .4, 1.4, k[5]), lab("YARMOUK", 35.55, 32.95, k[4] + 1.6, k[5], 46, WHITE), lab("JORDAN", 37.0, 31.0, k[4], k[5], 54, WHITE), lambda cv, t: pulse(cv, t, 35.95, 32.72, k[4] + 1.8, k[5]),
          big("CENTURIES", k[5], k[6], sz=120, sub="The churches empty slowly"), dots("JOR", [(0, 0)] + [(k[5] + .2 + q * i, 24 * (i + 1)) for i in range(4)], k[5], k[6], YEL, GREY), source("Decline from the late 700s on. Schick", k[5] + .1, k[6]),
          big("1921", k[6], k[7], sub="Prince Abdullah, from Mecca", y=990), source("Photo: Abdullah with Churchill, Jerusalem, 1921", k[6] + .2, k[7]),
          big("1948", k[7], k[8], sub="Jordan's army in Jerusalem"), word("*Every Jew* has to leave", A("L7:every") - .05, k[8], 680, 76), source("Photo: soldier with a Torah scroll, Hurva ruins", k[7] + .2, k[8]),
          quote([(k[8] + .5, '"not a *single Jew* remains'), (A("L8:remains") - .1, 'in the Jewish Quarter"')], "JORDANIAN COMMANDER, 1948", k[8] + .05, k[9], 1090), source("Quoted in Haaretz, 2006. Photo: the surrender", k[8] + .2, k[9]),
          big("1954", k[9], k[10], sub="Who can be a citizen?"), quote([(A("L9:law") - .05, '"Any person who,'), (three, '*not being Jewish*..."')], "JORDAN'S NATIONALITY LAW", A("L9:law") - .2, k[10], 860), source("Law No. 6 of 1954, Article 3", A("L9:law"), k[10]),
          big("1994", k[10], ham, sub="Jordan makes peace with Israel"), source("Photo: Yitzhak Rabin and King Hussein", k[10] + .2, ham), quote([(A("L10:want") - .05, '"from the sea to the river,'), (A("L10:sea") - .05, 'from *north to south*"')], "HAMAS LEADER MESHAAL, 2012", ham + .05, k[11], 1040), source("Khaled Meshaal, Gaza rally. Al Jazeera", ham + .1, k[11]),
          big("NEVER AGAIN", A("L11:Never") - .05, k[12], sz=120), big("JERUSALEM", k[11], A("L11:Never") - .06, sz=120, sub="We've seen it without Jews"),
          big("WHAT ABOUT IRAQ?", k[12], E, sz=96), lambda cv, t: ctabox(cv, t, k[12], E, "IRAQ")]
    ev = [(ch, "roll", ch + .5), (k[5] + .2, "roll", k[6] - .5), (k[4], "thud", -14), (k[7], "thud", -12), (three, "thud", -14), (ham, "thud", -12), (k[12] + .2, "ding", -24)] + [(x - .25, "whoosh", -30) for x, _ in bg[1:]]
    return dict(hook="*300* ancient churches. In Jordan?", hend=k[1] - .3, bg=bg, el=el, ev=ev)


FILES = dict(iraq=("iraq", "nb_iraq"), jordan=("jordan", "nb_jordan"), egypt=("egypt", "nb_egypt"), lebanon=("leb3", "nb_lebanon"))


def main():
    key = sys.argv[1]; fk, sid = FILES[key]; SAFE["on"] = True
    T = Timing(json.load(open(f"{NB}/{fk}_timing.json")), .45); R = globals()[key](T); dur = T.END
    S = dict(id=sid, template="neighbor_card", lines=[], sources=[], _hook=C.wrap_hook(R["hook"]), hook=R["hook"], layout={"enforce": True}, music=dict(bed="file:_nb_music.wav")); C.CUR["S"] = S
    CH = chunks(digits(T)); hk = hook_make(S, size=118); bg = R["bg"]; ts = [b[0] for b in bg] + [dur + .3]; X = .22

    def frame(t):
        i = max(j for j in range(len(bg)) if t >= ts[j] or j == 0)
        img = bg[i][1].draw((t - ts[i]) / (ts[i + 1] - ts[i]), t)
        if i and t < ts[i] + X:
            m = LASTM[0]; prev = bg[i - 1][1].draw(1.0, t); u = ease((t - ts[i]) / X); img = cv2.addWeighted(img, u, prev, 1 - u, 0)
            if isinstance(bg[i][1], Map): LASTM[0] = m
        if isinstance(bg[i][1], Map): img = cv2.multiply(img, MSH, scale=1 / 255)
        cv = Canvas(img)
        for e in R["el"]: e(cv, t)
        C.draw_subs(cv, CH, t, sz=62)
        return C.paste_hook(cv.out(), hk, t, R["hend"] - .4, y=385)
    if "--snaps" in sys.argv:
        tt = [float(x) for x in sys.argv[sys.argv.index("--snaps") + 1].split(",")]
        fs = [cv2.resize(frame(x), (400, 711), interpolation=cv2.INTER_AREA) for x in tt]
        while len(fs) % 5: fs.append(np.zeros_like(fs[0]))
        cv2.imwrite(f"/tmp/nb/{key}_snaps.jpg", np.vstack([np.hstack(fs[i:i + 5]) for i in range(0, len(fs), 5)]), [cv2.IMWRITE_JPEG_QUALITY, 88]); return
    if "--layout" in sys.argv: os.environ["LAYOUT_ONLY"] = "1"
    out = f"/tmp/nb/out/{sid}.mp4"; os.makedirs("/tmp/nb/out", exist_ok=True); C.REPO = "/tmp/nb"
    au = None
    if "--layout" not in sys.argv:
        S["music"]["bed"] = "file:music.wav"; mx = f"/tmp/nb/out/{sid}_mix"; os.makedirs(mx, exist_ok=True); print(C.build_mix(S, T, mx, R["ev"], vo_path=f"{NB}/{fk}_vo.wav", dur=dur))
        au = f"/tmp/nb/out/{sid}.m4a"; os.replace(f"{mx}/mix.m4a", au)
    try: C.encode(frame, dur, au, out)
    except C.LayoutOnly: return
    print(out, C.measure(out), C.dur_of(out))


_m = np.clip(1 - .55 * np.exp(-((_yy - .19) / .09) ** 2), .2, 1); MSH = cv2.merge([(np.repeat(_m[:, None], W, 1) * 255).astype(np.uint8)] * 3)
if __name__ == "__main__": main()
