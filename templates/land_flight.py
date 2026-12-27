"""land_flight: "The land from above" as one 3D flight (series C, 27 Dec 2026). Satellite pictures laid on real heights
(core/terrain.py), a wide Europe to Africa map, and the overlays the drop, reef and birds reels need.
Pictures are not in the repo: LAND_DATA holds ter_g.npy, ter_h.npy (tools/land_above/ter.py) and wide.jpg.

data keys (times are anchors, places are lon, lat):
  grounds [[at, "ter" | "wide"], ...]            which ground, 0.6 s dissolve
  cams [[at, lon, lat, km, pitch, heading], ...]  the flight, one smooth curve through all of them
  wcams [[at, lon, lat, km_wide], ...]            the same for the wide map
  heads, bigs, places, ring, dim, photos, comment  as in land_above
  route {pts, prog [[at, index]], col, from, until, drop}   a line that grows behind a moving point
  heights {at, until, pts, prog, names}            the height profile under the flight, with the live number
  sand {at, until, ...}  thermal {at, until}  flow {at, until, dir}  flock {at, until, ...}  jets {at, until, move_at}
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from scipy.interpolate import PchipInterpolator
from common import *
import hesubs
from build80 import rich, fmtv
from terrain import Terrain
import journey as JN
DATA = os.environ.get("LAND_DATA", "/home/user/land_data"); CX = 490; FY = 900.0
_yy = np.arange(H, dtype=np.float32)[:, None, None]
VSH = 1 - 0.42 * np.clip(1 - _yy / 560, 0, 1) - 0.60 * np.clip((_yy - 1200) / 420, 0, 1)
WIDE = [np.array(p, float) for p in (                                        # autumn roads of the big soaring birds, all through Israel
    [(20, 57), (24, 50), (27.5, 44), (29, 41.1), (33, 38.6), (36.3, 36.9), (36.1, 34.2), (35.35, 32), (34.8, 29.9), (33, 28), (32.3, 23), (32.5, 15), (33, 5), (30, -8), (27, -22)],
    [(12, 52), (18, 48), (23, 44), (28.6, 41.2), (32.5, 38), (36.2, 36.7), (36.0, 34.1), (35.2, 32), (34.7, 29.9), (32.8, 28), (31.5, 21), (28, 13), (22, 8), (18, 2)],
    [(34, 60), (32, 52), (30.5, 45.5), (29.2, 41.3), (34, 38.4), (36.4, 36.8), (36.2, 34.2), (35.4, 32), (34.9, 29.8), (33.3, 27.8), (33.5, 20), (35.5, 11), (36, 0), (33, -14)],
    [(48, 60), (44, 51), (41.5, 44), (41.4, 41.5), (39, 38.8), (36.8, 36.6), (36.3, 34.2), (35.5, 32), (34.9, 29.8), (33.2, 27.9), (33, 19), (38, 9), (38, -3), (34, -18)],
    [(68, 56), (58, 48), (49, 41), (45, 38.2), (39.5, 36.4), (36.9, 34.4), (35.5, 32), (34.9, 29.8), (33.1, 27.9), (32.6, 17), (34, 6), (31, -10)])]


class Wide:
    def __init__(s): s.im = cv2.imread(f"{DATA}/wide.jpg"); s.c = math.cos(math.radians(36)); s.pyr = [s.im, cv2.resize(s.im, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)]
    def view(s, cam): k = W / (cam[2] / 111.32); return k * s.c, k, cam[0], cam[1]
    def px(s, M, lon, lat, **k): return 540 + (lon - M[2]) * M[0], FY - (lat - M[3]) * M[1], 1.0
    def render(s, cam):
        M = s.view(cam); im, d = (s.pyr[1], 20) if M[1] < 26 else (s.pyr[0], 40)
        A = np.array([[M[0] / d, 0, 540 + (-30 - M[2]) * M[0]], [0, M[1] / d, FY - (72 - M[3]) * M[1]]]); a = cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_AREA if M[1] / d < .7 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        g = a.mean(-1, keepdims=True); return (g + (a - g) * .82) * .80, M


def bird(cv, x, y, z, flap, a, col="#FFFFFF", rot=0.0):
    """a soaring bird from above and behind: two bent wings and a body"""
    c = cv.c; c.save(); c.translate(x, y); c.rotate(rot); c.new_path(); f = flap * z * .5
    c.move_to(-z, -f); c.curve_to(-z * .6, -z * .42 - f * .4, -z * .25, -z * .16, 0, -z * .05); c.curve_to(z * .25, -z * .16, z * .6, -z * .42 - f * .4, z, -f)
    c.curve_to(z * .55, -z * .16 - f * .2, z * .22, z * .10, z * .07, z * .16); c.line_to(0, z * .42); c.line_to(-z * .07, z * .16); c.curve_to(-z * .22, z * .10, -z * .55, -z * .16 - f * .2, -z, -f); c.close_path(); cv.col(col, a); c.fill(); c.restore()


def plane(cv, x, y, z, rot, a, kind="jet", col="#DDE6F2"):
    c = cv.c; c.save(); c.translate(x, y); c.rotate(rot); c.new_path()
    P = [(0, -1), (.09, -.6), (.12, -.2), (.62, .28), (.62, .42), (.13, .36), (.12, .66), (.32, .88), (.32, .98), (0, .9)] if kind == "jet" else [(0, -.42), (.06, -.3), (.07, -.12), (1.25, -.02), (1.25, .06), (.07, .1), (.035, .62), (.26, .7), (.26, .78), (0, .76)]
    for i, (u, v) in enumerate(P + [(-u, v) for u, v in P[::-1]]): (c.move_to if i == 0 else c.line_to)(u * z, v * z)
    c.close_path(); cv.col("#0A1428", .45 * a); c.set_line_width(z * .10); c.stroke_preserve(); cv.col(col, a); c.fill()
    if kind == "jet": c.new_path(); c.move_to(0, -.55 * z); c.line_to(0, -.25 * z); cv.col("#233A5E", a); c.set_line_width(z * .1); c.stroke()
    c.restore()


def drop(cv, x, y, z, a, t):
    c = cv.c
    for r, al in ((3.2, .10), (2.2, .16), (1.5, .26)): cv.circ(x, y, z * r * (1 + .05 * math.sin(t * 5)), "#7FD8FF", al * a)
    c.new_path(); c.move_to(x, y - z * 1.5); c.curve_to(x + z * .35, y - z * .8, x + z * .95, y - z * .3, x + z * .95, y + z * .25); c.curve_to(x + z * .95, y + z * .8, x + z * .5, y + z * 1.12, x, y + z * 1.12)
    c.curve_to(x - z * .5, y + z * 1.12, x - z * .95, y + z * .8, x - z * .95, y + z * .25); c.curve_to(x - z * .95, y - z * .3, x - z * .35, y - z * .8, x, y - z * 1.5); c.close_path(); cv.col("#1FA8FF", a); c.fill_preserve(); cv.col("#FFFFFF", a); c.set_line_width(z * .16); c.stroke()
    cv.circ(x - z * .35, y + z * .15, z * .22, "#FFFFFF", .85 * a)


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S); J = build_voice(S, work); T = Timing(J, D.get("tail", 0.3)); A = T.at; END = T.END; LOOP = A(D.get("loop_at"), END + 9)
    G = Terrain(np.load(f"{DATA}/ter_g.npy", mmap_mode="r"), np.load(f"{DATA}/ter_h.npy"), 560000, 3730000, 60, exag=D.get("exag", 1.8)) if D.get("cams") else None
    WD = Wide() if D.get("wcams") else None; GR = [(A(a), k) for a, k in D["grounds"]]; MT = bool(os.environ.get("TPL_SNAPS"))
    if G: G.render((35.2, 31.3, 340, 90, 0))                                                          # compile before the workers start
    def curve(K, logs):
        if not K: return None
        t = np.array([A(k[0]) for k in K]); v = np.array([k[1:] for k in K], float); v[:, logs] = np.log(v[:, logs]); assert (np.diff(t) > 0).all(), [k[0] for k in K]
        p = PchipInterpolator(t, v) if len(t) > 1 else None
        def f(x): q = (p(np.clip(x, t[0], t[-1])) if p else v[0]).copy(); q[logs] = np.exp(q[logs]); return [float(z) for z in q]
        return f
    CAM, WCAM = curve(D.get("cams"), 2), curve(D.get("wcams"), 2)
    def per(it): return A(it.get("at"), 0.0), A(it.get("until"), LOOP)
    L_ = lambda k: [dict(x, t0=per(x)[0], t1=per(x)[1]) for x in D.get(k, [])]
    HD, BG_, PL, RG, DM, PH, FL, JT, FW, EM, DP, SK, BO = (L_(k) for k in ("heads", "bigs", "places", "ring", "dim", "photos", "flock", "jets", "flow", "emos", "drops", "skyroads", "borders"))
    BM = JN.Geo().m if BO else None
    for p in PH:
        im = cv2.imread(p["src"] if os.path.isabs(p["src"]) else os.path.join(REPO, p["src"])); assert im is not None, p["src"]
        k = max(W / im.shape[1], H / im.shape[0]) * 1.12; im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        x = int(np.clip(p.get("focus", .5) * im.shape[1] - W * .56, 0, im.shape[1] - int(W * 1.12))); p["im"] = im[:, x:x + int(W * 1.12)].copy()
    CM_, RT, HP, SD, TH, SH = (D.get(k) for k in ("comment", "route", "heights", "sand", "thermal", "shower")); HOOK = hook_make(S, size=D.get("hook_size", 112)); HE_ = A(D.get("hook_until"), T.E(0)); HY = D.get("hook_y", 400)
    CH = [c for c in sub_chunks(T, S.get("subs_replace")) if c[1] >= A(D.get("subs_from"), 0.0) - 0.01]
    CHE = [c for c in hesubs.he_chunks(S, T) if c[1] >= A(D.get("subs_from"), 0.0) - 0.01]
    def prog(K): t = [A(k[0]) for k in K]; v = [float(k[1]) for k in K]; q = PchipInterpolator(t, v); return lambda x: float(q(np.clip(x, t[0], t[-1])))
    def dense(P, n=24):
        out = []
        for i in range(len(P) - 1):
            p0, p1, p2, p3 = (np.array(P[j], float) for j in (max(0, i - 1), i, i + 1, min(len(P) - 1, i + 2)))
            for u in np.linspace(0, 1, n, endpoint=False): out.append(tuple(.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)))
        return out + [tuple(P[-1])]
    if RT: RP = dense(RT["pts"]); RQ = prog(RT["prog"])
    if HP:
        PP = dense(HP["pts"], 40); PQ = prog(HP["prog"]); hh = np.array([G.h(*p) for p in PP]); hh = np.where(hh < -405, -441, hh); hh = np.where((hh < 60) & (np.array([p[1] for p in PP]) < 29.56), 0, hh)
        hs = np.convolve(np.pad(hh, 5, "edge"), np.ones(11) / 11, "valid"); hs = np.where(hh == -441, -441, hs)
        for i, v in HP.get("fix", {}).items(): hs[int(float(i) * 40) - 8:int(float(i) * 40) + 9] = v
    if FW:
        g = np.random.default_rng(3); NB = 2600; FI = g.integers(0, len(WIDE), NB); FU = g.uniform(0, 1, NB); FS = g.uniform(.85, 1.2, NB); FO = g.normal(0, 1, NB); FZ = g.uniform(.7, 1.5, NB); FP = []
        for w_ in WIDE:
            q = np.array(dense([tuple(z) for z in w_], 30)); dd = np.hypot(np.diff(q[:, 0]) * .8, np.diff(q[:, 1])); s_ = np.r_[0, np.cumsum(dd)] / dd.sum(); u = np.linspace(0, 1, 900); x, y = np.interp(u, s_, q[:, 0]), np.interp(u, s_, q[:, 1])
            nx, ny = -np.gradient(y), np.gradient(x); n = np.hypot(nx, ny) + 1e-9; w = .20 + 3.6 * np.clip(np.abs(y - 33) / 26, 0, 1) ** 1.5; w = np.where((y > 27) & (y < 37.2), .20, w); FP.append((x, y, nx / n * w / .8, ny / n * w, u))
        FSP = D.get("flow_speed", .035); FB = A(D.get("flow_back"), END + 9)          # flow_back: from here the birds fly the other way, ending where frame 0 starts
        FPH = lambda t: FSP * t if t < FB else FSP * 1.6 * (END - t)
    if FL:
        g = np.random.default_rng(9); FN = 400; F0 = g.uniform(0, 1, FN); F1 = g.normal(0, 1, FN); F2 = g.uniform(0, 1, FN); F3 = g.uniform(0, 6.28, FN)

    def tag(cv, txt, x, y, sz, a, col=WHITE):
        w = cv.tw(txt, sz) + 40; x = min(max(x, 60 + w / 2), 920 - w / 2); cv.rrect(x - w / 2, y - sz * .78, w, sz * 1.56, sz * .5, "#071022", 0.78 * a); cv.text(txt, x, y, sz, col, a, shadow=False, maxw=840)

    def ground(kind, t):
        if os.environ.get("LAYOUT_ONLY") == "1" or LAY.on: return np.full((H, W, 3), 90, np.float32), (G.pose(CAM(t)) if kind == "ter" else WD.view(WCAM(t)))      # text check only: no picture needed
        return G.render(CAM(t), mt=MT) if kind == "ter" else WD.render(WCAM(t))

    def flow(img, M, t, a):
        """the birds as thousands of lights on the wide map"""
        lay = np.zeros((H // 2, W // 2), np.float32); ph = FPH(t); sg = 1 if t < FB else -1
        for back, al in ((0, 1.0), (.0016, .55), (.0032, .3)):
            for k, (x, y, nx, ny, u) in enumerate(FP):
                m = FI == k; q = (FU[m] + (ph - sg * back) * FS[m]) % 1.0; X = np.interp(q, u, x) + np.interp(q, u, nx) * FO[m]; Y = np.interp(q, u, y) + np.interp(q, u, ny) * FO[m]
                X, Y, _ = WD.px(M, X, Y); e = np.clip(np.minimum(q, 1 - q) * 14, 0, 1) * al * FZ[m]; X = (X / 2).astype(int); Y = (Y / 2).astype(int); ok = (X > 1) & (X < W // 2 - 2) & (Y > 1) & (Y < H // 2 - 2)
                np.maximum.at(lay, (Y[ok], X[ok]), e[ok]); np.maximum.at(lay, (Y[ok], X[ok] + 1), e[ok] * .8); np.maximum.at(lay, (Y[ok] + 1, X[ok]), e[ok] * .8)
        gl = cv2.GaussianBlur(lay, (0, 0), 2.2) * 1.5 + cv2.GaussianBlur(cv2.resize(lay, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 3).repeat(4, 0).repeat(4, 1)[:H // 2, :W // 2] * 2.2
        o = cv2.resize(np.clip(lay, 0, 1.4), (W, H), interpolation=cv2.INTER_LINEAR); gl = cv2.resize(gl, (W, H)); return img * (1 - .25 * a) + a * (o[..., None] * np.array([215, 240, 255], np.float32) + gl[..., None] * np.array([40, 150, 255], np.float32) * .8)

    def sand(t, a):
        """under the infiltration ponds: the drop sinks through sand into the aquifer, waits, and is pumped up"""
        yl = np.arange(H, dtype=np.float32)[:, None]; xl = np.arange(W, dtype=np.float32)[None]; img = np.zeros((H, W, 3), np.float32); k = np.clip(yl / 700, 0, 1)[..., None]
        img[:] = np.array([196, 140, 74], np.float32) * (1 - k) + np.array([222, 206, 188], np.float32) * k; top = 690 + 6 * np.sin(xl / 90); m = (yl > top)[..., None]
        st = 1 + .07 * np.sin((yl + 9 * np.sin(xl / 70)) / 19) + .05 * SDN; dp = np.clip((yl - top) / 700, 0, 1); s_ = np.stack([116 - 40 * dp, 178 - 52 * dp, 220 - 60 * dp], -1) * st[..., None]; img = np.where(m, s_, img)
        wt = (yl > 1085 + 5 * np.sin(xl / 60 + t * 1.5)); img = np.where(wt[..., None], img * .42 + np.array([190, 110, 24], np.float32) * .58, img); cv = Canvas(img)
        cv.rrect(110, 640, 560, 62, 22, "#2F9BE8", .95); cv.rrect(110, 640, 560, 12, 6, "#BFE8FF", .8)
        t0, t1 = A(SD["sink"]), A(SD["wait"]); t2 = A(SD["pump"]); u = float(np.clip((t - t0) / (t1 - t0), 0, 1)); y = 660 + (1150 - 660) * u; x = 390 + 26 * math.sin(y / 60)
        for i in range(26): q = (i * .137 + t * .16) % 1; cv.circ(140 + (i * 83) % 500 + 9 * math.sin(q * 20 + i), 712 + q * 360, 5, "#BFE8FF", .55 * (1 - abs(2 * q - 1)))
        cv.rrect(770, 560, 44, 640, 12, "#5B6B80", 1); cv.rrect(778, 560, 10, 640, 5, "#A9B8CB", .7); cv.rrect(735, 520, 114, 70, 16, "#34445C", 1)
        if t >= t2: v = ease((t - t2) / .9); xx = min(1, v * 2.2); x = x + (792 - x) * xx; y = 1150 if xx < 1 else 1150 - (1150 - 470) * (v * 2.2 - 1) / 1.2
        drop(cv, x, y, 34, 1, t)
        if t1 - .1 <= t < t2 + .3:
            mo = float(np.clip((t - t1) / (A(SD["year"]) - t1), 0, 1)) * 12
            with LAY.role("big"): cv.text((lambda q: f"{q} month" + "s" * (q > 1))(max(1, int(mo + .5))), CX, 440, 130, YEL, seg(t, t1 - .1, t1 + .1), maxw=850)
        return cv.out()

    def thermal(t, a):
        """land and sea side by side: warm air rises only over land, and only there the birds go up"""
        yl = np.arange(H, dtype=np.float32)[:, None]; k = np.clip(yl / 1150, 0, 1)[..., None]; img = np.zeros((H, W, 3), np.float32); img[:] = np.array([190, 116, 44], np.float32) * (1 - k) + np.array([226, 214, 196], np.float32) * k; cv = Canvas(img); c = cv.c
        cv.circ(800, 590, 74, "#FFD23F", .95); cv.circ(800, 590, 120, "#FFD23F", .18); hz = 1120
        c.new_path(); c.move_to(-20, H); c.line_to(-20, hz - 20); c.curve_to(150, hz - 70, 330, hz - 20, 560, hz + 30); c.line_to(560, H); c.close_path(); cv.col("#C79A5B", 1); c.fill()
        c.new_path(); c.move_to(540, H); c.line_to(540, hz + 30)
        for x in range(540, W + 40, 20): c.line_to(x, hz + 34 + 6 * math.sin(x / 40 + t * 2.4))
        c.line_to(W + 20, H); c.close_path(); cv.col("#0E5A9C", 1); c.fill()
        for i in range(5):
            x0 = 130 + i * 78; p = [(x0 + 20 * math.sin(y / 60 + i + t * 3), y) for y in range(hz - 60, 480, -16)]; q = (t * .5 + i * .23) % 1; cv.line(p, "#FF9B4A", 12, .22); n = int(q * (len(p) - 9)); cv.line(p[n:n + 9], "#FFE1B8", 10, .8)
        for i in range(16):
            u = (i / 16 + t * .10) % 1; an = u * 22 + i; cv_ = 1 - .35 * u; bird(cv, 285 + 150 * cv_ * math.cos(an), hz - 90 - u * 560, 30 + 8 * math.sin(an), .25 * math.sin(t * 2 + i), min(1, 8 * u, 8 * (1 - u)), rot=.25 * math.sin(an))
        ta = float(np.clip((t - A(TH["at"]) - .5) / 3.6, 0, 1)); y = 760 + 300 * ta ** 1.3; bird(cv, 640 + 180 * ta, y, 44, .9 * math.sin(t * 15), 1, rot=.12)
        with LAY.role("map label"): cv.text("land", 280, 1200, 60, "#3B2508", a, shadow=False); cv.text("sea", 760, 1215, 60, WHITE, a)
        return cv.out()

    def profile(cv, t, a):
        x0, x1, yb, yt = 90, 890, 1222, 1040; n = len(PP) - 1; u = PQ(t) / (len(HP["pts"]) - 1); f = lambda h: yb - (h + 500) / 2700 * (yb - yt) * 1.0; i1 = max(2, int(u * n)); P_ = [(x0 + (x1 - x0) * i / n, f(hs[i])) for i in range(0, n + 1, 2)]
        cv.rrect(60, 1012, 860, 236, 34, "#071022", .66 * a); y0 = f(0); cv.line([(x0, y0), (x1, y0)], "#7FD4FF", 3, .8 * a, dash=[10, 9]); cv.line(P_, "#FFFFFF", 3, .30 * a); cv.line(P_[:max(2, i1 // 2 + 1)], YEL, 7, a); x, y = x0 + (x1 - x0) * u, f(float(np.interp(u * n, range(n + 1), hs))); cv.circ(x, y, 13, YEL, a); cv.circ(x, y, 6, "#071022", a)
        h = float(np.interp(u * n, range(n + 1), hs)); h = round(h / 10) * 10 if abs(h + 441) > 3 else -441
        with LAY.role("big"):
            cv.text(f"{abs(h):,.0f} m", CX, HP.get("y", 372), 150, YEL if h >= 0 else "#6FD3FF", a, maxw=850); cv.text("above the ocean" if h > 0 else "below the ocean" if h < 0 else "at the ocean", CX, HP.get("y", 372) + 104, 56, WHITE, a, maxw=850)

    SDN = cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 3 if SD else None

    def frame(t):
        kind, prev, u = GR[0][1], None, 1.0
        for a, k in GR[1:]:
            if t >= a: prev, kind, u = kind, k, seg(t, a, a + .6)
        full = 0.0
        for it, fn in ((SD, sand), (TH, thermal)):
            if it: q = win(t, *per(it), .3, .3); full, fun = (q, fn) if q > full else (full, fn if full == 0 else fun)
        pmax = max([win(t, p["t0"], p["t1"], .25, .25) for p in PH] or [0])
        if full >= .999 or pmax >= .999: img, M = np.zeros((H, W, 3), np.float32), (G.pose(CAM(t)) if kind == "ter" else WD.view(WCAM(t)))
        else:
            img, M = ground(kind, t)
            if FW and kind == "wide": img = flow(img, M, t, 1.0)
            if u < 1 and prev != kind: b, M0 = ground(prev, t); b = flow(b, M0, t, 1.0) if FW and prev == "wide" else b; img = b * (1 - u) + img * u
        g_ = G if kind == "ter" else WD; img = img * VSH; cv = Canvas(img)
        if RT and kind == "ter":
            a = win(t, *per(RT), .2, .4)
            if a > .01:
                i = RQ(t) * 24; n = int(i); pts = [g_.px(M, *p, up=60) for p in RP[max(0, n - int(24 * RT.get("tail", 99))):n + 1]]; q0, q1 = RP[n], RP[min(n + 1, len(RP) - 1)]; hp = (q0[0] + (q1[0] - q0[0]) * (i - n), q0[1] + (q1[1] - q0[1]) * (i - n)); x, y, z = g_.px(M, *hp, up=60); run_ = []
                for p in pts + [(x, y, z)]:
                    if p[2] > 0: run_.append(p[:2])
                    else: run_ = []
                if len(run_) > 1: cv.line(run_, "#35C3FF", 26, .20 * a); cv.line(run_, "#35C3FF", 12, .9 * a); cv.line(run_, "#D8F4FF", 4, a)
                if z > 0: drop(cv, x, y - 30, RT.get("size", 30), a, t)
        for f in FL:
            a = win(t, f["t0"], f["t1"], .4, .4)
            if a > .01:
                n = int(f.get("n", 160)); s0, s1 = f.get("size", 26), f.get("spread", 150); P = np.array(f["scr"], float); L = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; L /= L[-1]; mv = seg(t, A(f["part_at"]), A(f["part_at"]) + 1.0) if f.get("part_at") else 0
                for i in np.argsort(F0[:n]):
                    v = (F0[i] + (t - f["t0"]) * f.get("speed", .09) * (.85 + .3 * F2[i])) % 1; x, y = np.interp(v, L, P[:, 0]), np.interp(v, L, P[:, 1]); ds = {'away': 1.3 - .8 * v, 'near': .55 + .75 * v, 'flat': 1.0}[f.get('go', 'away')]; x += F1[i] * s1 * ds + 12 * math.sin(t * 1.1 + F3[i]) - mv * f.get("part", 0); y += (F2[i] - .5) * s1 * 1.6
                    gl_ = math.sin(t * .7 + F3[i]) > .1; bird(cv, x, y, s0 * ds * (.8 + .4 * F2[i]), .8 * math.sin(t * 13 + F3[i]) if not gl_ else .12, a * min(1, 9 * v, 9 * (1 - v)), f.get("col", "#FFFFFF"), rot=.18 * math.sin(t * .8 + F3[i]))
        for r in RG:
            a = win(t, r["t0"], r["t1"], .2, .25)
            if a > .01: x, y, z = g_.px(M, r["lon"], r["lat"]); R = r["r"] * (1 + .9 * (1 - eout((t - r["t0"]) / .45))); cv.c.new_path(); cv.c.arc(x, y, R, 0, 7); cv.col(YEL, a); cv.c.set_line_width(8); cv.c.stroke()
        for p in PL:
            a = win(t, p["t0"], p["t1"], .25, .25)
            if a > .01:
                x, y, z = g_.px(M, p["lon"], p["lat"])
                if z < 0 or not (-60 < x < W + 60 and 200 < y < 1300): continue
                y1 = y + p.get("dy", -90); a *= float(np.clip((y1 - 545) / 35, 0, 1)); x1 = x + p.get("dx", 0); sz = p.get("size", 50)
                if p.get("tag"): cv.line([(x, y), (min(max(x1, 120), 860), y1 + 30)], WHITE, 3.5, .85 * a); cv.circ(x, y, 8, YEL, a)
                if a < .02: continue
                with LAY.role("map label"):
                    if p.get("tag"): tag(cv, p["label"], x1, y1, sz, a, p.get("col", WHITE))
                    else: ww = cv.tw(p["label"], sz); cv.text(p["label"], min(max(x1, 64 + ww / 2), 916 - ww / 2), y1, sz, p.get("col", WHITE), a * p.get("a", .95), maxw=560)
        for b in BO:
            a = win(t, b["t0"], b["t1"], .3, .3)
            if a > .01:
                for sh, col, al in ((BM.isr, "#FFFFFF", .8), (BM.golan, "#FFFFFF", .8), (BM.terr, "#2ECC71", .95)):
                    for r, _ in sh:
                        q = [g_.px(M, *p[:2])[:2] for p in np.asarray(r)[::max(1, len(r) // 500)]]; cv.line(q + q[:1], col, b.get("w", 5), al * a)
        for k in SK:                                                                  # the mapped roads in the sky: lines that draw themselves on the ground
            a = win(t, k["t0"], k["t1"], .3, .3)
            if a > .01:
                for i, r in enumerate(k["roads"]):
                    q = [g_.px(M, *p, up=400) for p in dense(r, 12)]; q = [p[:2] for p in q if p[2] > 0]; n = max(2, int(len(q) * eout((t - k["t0"] - .25 * i) / 1.4)))
                    if t > k["t0"] + .25 * i and len(q) > 2: cv.line(q[:n], YEL, 34, .22 * a); cv.line(q[:n], YEL, 9, .95 * a)
        for j in JT:
            a = win(t, j["t0"], j["t1"], .25, .3)
            if a > .01:
                mv = seg(t, A(j["move_at"]), A(j["move_at"]) + 1.1) if j.get("move_at") else 0
                for i, (x0, y0, x1, y1, d) in enumerate(j["paths"]):
                    v = (t - j["t0"] - d) / float(j.get("dur", 1.7))
                    if j.get("again"): v %= j["again"]
                    if 0 <= v <= 1.05: x = x0 + (x1 - x0) * v + mv * j.get("shift", 0); y = y0 + (y1 - y0) * v; plane(cv, x, y, j.get("size", 78), math.atan2(x1 - x0, -(y1 - y0)), a, j.get("kind", "jet")); r_ = math.atan2(y1 - y0, x1 - x0); cv.line([(x - math.cos(r_) * j.get("size", 78) * 1.1, y - math.sin(r_) * j.get("size", 78) * 1.1), (x - math.cos(r_) * 340, y - math.sin(r_) * 340)], WHITE, 9, .22 * a) if j.get("kind", "jet") == "jet" else None
        for d in DP:
            a = win(t, d["t0"], d["t1"], .2, .3)
            if a > .01: u = ease((t - d["t0"]) / (d["t1"] - d["t0"])); drop(cv, d["p0"][0] + (d["p1"][0] - d["p0"][0]) * u + 14 * math.sin(t * 3), d["p0"][1] + (d["p1"][1] - d["p0"][1]) * u, d.get("size", 40), a, t)
        for e in EM:
            a = win(t, e["t0"], e["t1"], .2, .25)
            if a > .01: WG.emo(cv, e["emoji"], e.get("x", CX), e.get("y", 700), e.get("size", 220) * (.7 + .3 * eout((t - e["t0"]) / .3)), a)
        img = cv.out()
        if full > .01: s_ = fun(t, full).astype(np.float32); img = img.astype(np.float32) * (1 - full) + s_ * (VSH * .3 + .7) * full
        pa, cr = 0.0, None
        for p in PH:
            a = win(t, p["t0"], p["t1"], .25, .25)
            if a > .01:
                u = np.clip((t - p["t0"]) / (p["t1"] - p["t0"]), 0, 1); z = 1 + .10 * u; im = p["im"]; h, w = im.shape[:2]; c = cv2.resize(cv2.getRectSubPix(im, (int(W / z), int(H / z)), (w / 2 + (u - .5) * 40, h / 2)), (W, H)).astype(np.float32) * VSH; img = img.astype(np.float32) * (1 - a) + c * a; pa, cr = a, p.get("credit")
        dk = max([win(t, d["t0"], d["t1"], .3, .3) * d.get("a", .5) for d in DM] or [0.0]); ca = win(t, A(CM_["at"]), A(CM_["until"]), .3, .3) if CM_ else 0.0
        if dk or ca: img = img.astype(np.float32) * (1 - dk) * (1 - CM_.get("dim", .66) * ca)
        cv = Canvas(img)
        if cr and pa > .5:
            with LAY.role("photo credit"): cv.text(cr, CX, 1236, 36, "#D5DEEA", (pa - .5) * 2, bold=False, maxw=850)
        if HP:
            a = win(t, *per(HP), .3, .3) * (1 - pa)
            if a > .01: profile(cv, t, a)
        if RT and pa > .5 and RT.get("over_photo"): drop(cv, 490, 760, 60, pa, t)
        for h in HD:
            a = win(t, h["t0"], h["t1"], .22, .22)
            if a > .01:
                with LAY.role("title"):
                    sz = h.get("size", 100); y = h.get("y", 330)
                    for i, l in enumerate(h["text"].split("|")): rich(cv, l, y + i * sz * 1.08 + 14 * (1 - eout((t - h["t0"]) / .35)), sz, a)
        for b in BG_:
            a = win(t, b["t0"], b["t1"], .2, .25)
            if a > .01:
                v0 = float(b.get("from", 0)); v = v0 + (float(b["value"]) - v0) * eout((t - A(b.get("run_at"), b["t0"])) / float(b.get("dur", 1.0)))
                if b.get("step"): v = round(v / b["step"]) * b["step"]
                with LAY.role("big"): cv.text(b.get("prefix", "") + fmtv(v, b.get("fmt")) + b.get("suffix", ""), CX, b.get("y", 370), b.get("size", 160), YEL, a, maxw=850); cv.text(b["label"], CX, b.get("y", 370) + b.get("size", 160) * .68, 52, WHITE, a, maxw=850)
        if ca > .01:
            with LAY.role("comment card"):
                ka = seg(t, A(CM_["word_at"]), A(CM_["word_at"]) + .3); WG.emo(cv, CM_["emoji"], CX, 560, 190, ca)
                for i, l in enumerate(CM_["tease"].split("|")): rich(cv, l, 735 + i * 84, 72, ca)
                cv.rrect(110, 900, 760, 290, 60, YEL, ca * ka); cv.text("Comment", CX, 965, 60, "#0B1730", ca * ka, shadow=False); cv.text(CM_["word"], CX, 1085, 150, "#0B1730", ca * ka, shadow=False, maxw=700)
        draw_sources(cv, S, T, t); hesubs.draw(cv, CH, CHE, t); out = cv.out()
        if t >= LOOP: out = paste_hook(out, HOOK, .5, 9, y=HY) if t > LOOP + D.get("hook_back", .9) else out
        else: out = paste_hook(out, HOOK, t, HE_, y=HY)
        return out if out.dtype == np.uint8 else np.clip(out, 0, 255).astype(np.uint8)

    ev = [(p["t0"], "pop", -27) for p in PL if p.get("tag")] + [(b["t0"], "ding", -32) for b in BG_] + [(p["t0"], "whoosh", -29) for p in PH] + [(a, "whoosh", -29) for a, _ in GR[1:]] + ([(A(CM_["word_at"]), "ding", -26)] if CM_ else []) + [(A(a), k, v) for a, k, v in D.get("sfx", [])]
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    au = build_mix(S, T, work, ev); encode(frame, END, f"{work}/mix.m4a", os.path.join(REPO, "out", f"{S['id']}.mp4"), loop=True, crf=20)
    return dict(audio_mix=au, voice=J["voice"])
