"""land_above: "The land from above" (series C, 27 Dec 2026). Real satellite pictures fill the screen and the camera never stops.
Two kinds of ground, chosen by data.kind:
  "sat"    yearly natural-colour pictures of one place (UTM metres). data.years = [[anchor, year], ...] drives time,
           data.detail = a sharper picture that takes over when the camera is close
  "night"  satellite night lights (lon/lat) as a glowing map. data.nights = [[anchor, year, fade], ...]
Pictures are not in the repo: LAND_DATA (default /home/user/land_data) holds them, built by tools/land_above/*.py.

data keys (times are anchors, see common.Timing; places are lon, lat):
  cam0 [lon, lat, km]      km = ground width of the frame    cams [{at, cam, dur}]
  yearbox [{at, until, y}]  the running year   heads / bigs   as in build80
  outline [{at, until, year, col, label}]    shoreline of a given year
  places [{at, until, lon, lat, label, size, dx, dy, dot, col}]   ring [{at, until, lon, lat, km}]
  lines [{at, until, dur, pts, col, w, w2, w2_at}]     path that draws itself
  photos [{at, until, src, credit, zoom}]
  drop {at, until, ...}      water level against a building (levels: [[year, m], ...])
  birds {at, until}          a flock crossing the map
  pits {at, until, pts, n}   sinkholes opening along a path (a drawing: say so in the source label)
  borders {at, until}        Israel outline, Green Line in green
  dim [{at, until, a}]       comment {at, until, word, word_at, tease, emoji}
  loop_at                    everything goes back to frame 0
"""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
import common as CM
import hesubs
from build80 import rich, fmtv
DATA = os.environ.get("LAND_DATA", "/home/user/land_data")
CX = 490; FY = 900.0                                             # screen y of the camera target
_yy = np.arange(H, dtype=np.float32)[:, None, None]
VSH = 1 - 0.50 * np.clip(1 - _yy / 620, 0, 1) - 0.62 * np.clip((_yy - 1180) / 420, 0, 1)
NVSH = 1 - 0.62 * np.clip((620 - _yy) / 260, 0, 1) - 0.55 * np.clip((_yy - 1380) / 320, 0, 1)


class Sat:
    """yearly pictures on one UTM 36N grid"""
    def __init__(s, D):
        J = json.load(open(f"{DATA}/ds/index.json")); s.x0, s.y1, s.res = J["x0"], J["y1"], J["res"]
        s.t = np.array([y for _, y in J["frames"]]); s.im = [cv2.imread(f"{DATA}/ds/{d}.jpg") for d, _ in J["frames"]]
        s.names = [d for d, _ in J["frames"]]
        s.det = cv2.imread(f"{DATA}/ds/{D['detail']['src']}") if D.get("detail") else None; s.dt = D.get("detail")
        from pyproj import Transformer
        s.T = Transformer.from_crs(4326, 32636, always_xy=True); s.cache = {}
    def xy(s, lon, lat): return s.T.transform(lon, lat)
    def view(s, cam):
        """UTM -> screen, kept inside the picture"""
        x, y = s.xy(cam[0], cam[1]); w = cam[2] * 1000.0; k = W / w; h, wd = (n * s.res for n in s.im[0].shape[:2])
        x = min(max(x, s.x0 + w / 2 + 40), s.x0 + wd - w / 2 - 40); y = min(max(y, s.y1 - h + (H - FY) / k + 40), s.y1 - FY / k - 40); return np.array([[k, 0, 540 - k * x], [0, -k, FY + k * y], [0, 0, 1.0]])
    def px(s, M, lon, lat):
        x, y = s.xy(lon, lat); return float(M[0, 0] * x + M[0, 2]), float(M[1, 1] * y + M[1, 2])
    def warp(s, im, x0, y1, res, M):
        G = np.array([[res, 0, x0], [0, -res, y1], [0, 0, 1.0]]); A = (M @ G)[:2].astype(np.float64)
        z = A[0, 0]
        if z < 0.7:                                              # shrinking: area average on a crop, no shimmer
            inv = np.linalg.inv(np.vstack([A, [0, 0, 1]])); a = inv @ [0, 0, 1]; b = inv @ [W, H, 1]
            X0, Y0 = max(0, int(a[0]) - 4), max(0, int(a[1]) - 4); X1, Y1 = min(im.shape[1], int(b[0]) + 5), min(im.shape[0], int(b[1]) + 5)
            c = im[Y0:Y1, X0:X1]; w, h = max(1, int(c.shape[1] * z * 1.5)), max(1, int(c.shape[0] * z * 1.5)); sx, sy = c.shape[1] / w, c.shape[0] / h
            c = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA); A2 = A @ np.array([[sx, 0, X0 + sx / 2 - .5], [0, sy, Y0 + sy / 2 - .5], [0, 0, 1.0]])
            return cv2.warpAffine(c, A2, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    def render(s, cam, yr):
        M = s.view(cam); i = int(np.clip(np.searchsorted(s.t, yr) - 1, 0, len(s.t) - 1)); j = min(i + 1, len(s.t) - 1)
        u = 0 if i == j else float(np.clip((yr - s.t[i]) / (s.t[j] - s.t[i]), 0, 1)); u = u * u * (3 - 2 * u)
        a = s.warp(s.im[i], s.x0, s.y1, s.res, M)
        if u > 0.01: a = cv2.addWeighted(a, 1 - u, s.warp(s.im[j], s.x0, s.y1, s.res, M), u, 0)
        if s.det is not None and yr > s.t[-1] - 0.6 and cam[2] < 34:
            d = s.dt; da = min(1.0, (34 - cam[2]) / 8.0); b = s.warp(s.det, d["x0"], d["y1"], d["res"], M)
            G = np.array([[d["res"], 0, d["x0"]], [0, -d["res"], d["y1"]], [0, 0, 1.0]]); q = (M @ G)[:2]
            m = np.zeros((H, W), np.uint8); h, w = s.det.shape[:2]; p0 = q @ [6, 6, 1]; p1 = q @ [w - 6, h - 6, 1]
            cv2.rectangle(m, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 255, -1); m = (m.astype(np.float32) / 255 * da)[..., None]
            a = a * (1 - m) + b * m
        return a.astype(np.float32) * VSH, M
    def shore(s, year):
        """smooth shoreline rings of the picture nearest to `year`, in UTM"""
        k = int(np.abs(s.t - year).argmin())
        if k not in s.cache:
            w = cv2.imread(f"{DATA}/ds/{s.names[k]}_w.png", 0); w = cv2.GaussianBlur(w, (0, 0), 1.6); w = (w > 127).astype(np.uint8)
            n, lab = cv2.connectedComponents(w); l = lab[633, 716]; w = (lab == l).astype(np.uint8)
            c = max(cv2.findContours(w, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(np.float32)
            kz = np.ones(9) / 9; c = np.stack([np.convolve(np.r_[c[-4:, i], c[:, i], c[:4, i]], kz, "valid") for i in (0, 1)], 1)[::2]
            s.cache[k] = np.stack([s.x0 + (c[:, 0] + .5) * s.res, s.y1 - (c[:, 1] + .5) * s.res], 1)
        return s.cache[k]


class Night:
    """night lights on a lon/lat grid, 1/240 degree; the land is a faint silhouette"""
    LON0, LAT1, R = 29.0, 38.0, 1 / 240.0
    def __init__(s, D):
        s.a = {}
        for y in D["night_years"]:
            a = np.load(f"{DATA}/night_{y}.npy"); s.a[y] = np.clip(np.log1p(a * 1.35) / np.log1p(140), 0, 1).astype(np.float32)
        import journey as JN
        s.JN = JN; s.m = JN.Geo().m; m = np.zeros((2640, 3360), np.uint8)
        P = lambda r: np.round(np.stack([(r[:, 0] - s.LON0) / s.R, (s.LAT1 - r[:, 1]) / s.R], 1) * 16).astype(np.int32)
        for code in s.m.world:
            for r, b in s.m.country(code):
                if b[2] > 28 and b[0] < 44 and b[3] > 26 and b[1] < 39: cv2.fillPoly(m, [P(np.asarray(r))], 255, shift=4, lineType=cv2.LINE_AA)
        for r, _ in list(s.m.isr) + list(s.m.terr) + list(s.m.golan) + list(s.m.sinai): cv2.fillPoly(m, [P(np.asarray(r))], 255, shift=4, lineType=cv2.LINE_AA)
        for lk in JN.LAKES[:2]: cv2.fillPoly(m, [P(np.array(lk))], 0, shift=4, lineType=cv2.LINE_AA)
        s.land = m
        lut = np.zeros((256, 3), np.float32); stops = [(0, (0, 0, 0)), (.10, (34, 16, 4)), (.28, (120, 62, 16)), (.5, (226, 140, 48)), (.72, (255, 206, 120)), (.9, (255, 243, 214)), (1, (255, 255, 250))]
        for i in range(256):
            v = i / 255
            for (a, c), (b, d) in zip(stops, stops[1:]):
                if a <= v <= b: u = (v - a) / (b - a); lut[i] = [c[k] + (d[k] - c[k]) * u for k in range(3)]; break
        s.lut = lut[:, ::-1]
    def view(s, cam):
        kx = W / (cam[2] / 111.32 / math.cos(math.radians(cam[1])) ); k = kx / math.cos(math.radians(32.0)) if False else W / (cam[2] / 111.32)
        c = math.cos(math.radians(32.0)); return np.array([[k * c, 0, 540 - k * c * cam[0]], [0, -k, FY + k * cam[1]], [0, 0, 1.0]])
    def px(s, M, lon, lat): return float(M[0, 0] * lon + M[0, 2]), float(M[1, 1] * lat + M[1, 2])
    def light(s, spec):
        """spec [(year, weight), ...] -> blended light map"""
        out = 0
        for y, w in spec:
            if w > 0.003: out = out + s.a[y] * w
        return out if not isinstance(out, int) else np.zeros((2640, 3360), np.float32)
    def render(s, cam, spec, wave=None, tw=0.0):
        M = s.view(cam); G = np.array([[s.R, 0, s.LON0 + s.R / 2], [0, -s.R, s.LAT1 - s.R / 2], [0, 0, 1.0]]); A = (M @ G)[:2]
        v = None
        for y, w in spec:
            if w > 0.003:
                q = cv2.warpAffine(s.a[y], A, (W, H), flags=cv2.INTER_CUBIC if A[0, 0] > 0.8 else cv2.INTER_AREA); v = q * w if v is None else v + q * w
        if v is None: v = np.zeros((H, W), np.float32)
        if wave is not None:                                     # lights switch on outward from a point: (lon, lat, km radius)
            x, y = s.px(M, wave[0], wave[1]); r = wave[2] / cam[2] * W; yy, xx = np.ogrid[0:H, 0:W]
            d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2).astype(np.float32); v = v * np.clip((r - d) / (0.10 * W) + 0.5, 0, 1); ring = np.exp(-((d - r) / (0.03 * W)) ** 2)
            v = v * (1 + 0.5 * ring)
        v = np.clip(v * min(1.0, 0.66 + 0.34 * max(0.0, cam[2] - 95) / 170), 0, 1); land = cv2.warpAffine(s.land, A, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)[..., None] / 255
        base = np.array([26, 13, 6], np.float32) * (1 - land) + np.array([44, 31, 22], np.float32) * land
        col = s.lut[(v * 255).astype(np.uint8)]
        sm = cv2.resize(col, (W // 4, H // 4), interpolation=cv2.INTER_AREA); gl = cv2.GaussianBlur(sm, (0, 0), 3) * .35 + cv2.GaussianBlur(sm, (0, 0), 12) * .30
        return np.clip(base + col + cv2.resize(gl, (W, H)), 0, 255) * NVSH, M


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S); J = build_voice(S, work); T = Timing(J, D.get("tail", 0.3)); A = T.at; END = T.END
    NG = D["kind"] == "night"; G = Night(D) if NG else Sat(D); LOOP = A(D.get("loop_at"), END + 9)
    def per(it): return A(it.get("at"), 0.0), A(it.get("until"), LOOP)
    L_ = lambda k: [dict(x, t0=per(x)[0], t1=per(x)[1]) for x in D.get(k, [])]
    KEYS = sorted([(A(c["at"]), float(c.get("dur", 1.3)), c["cam"]) for c in D.get("cams", [])], key=lambda x: x[0])
    YR = [(A(a), float(y)) for a, y in D.get("years", [])]; NT = [(A(n[0]), n[1], float(n[2]) if len(n) > 2 else 0.4) for n in D.get("nights", [])]
    HD, BG_, YB, OL, PL, RG, LN, DM = (L_(k) for k in ("heads", "bigs", "yearbox", "outline", "places", "ring", "lines", "dim")); PH = L_("photos")
    for p in PH:
        im = cv2.imread(p["src"] if os.path.isabs(p["src"]) else os.path.join(DATA, p["src"])); assert im is not None, p["src"]
        k = max(W / im.shape[1], H / im.shape[0]) * 1.12; im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        x = int(np.clip(p.get("focus", .5) * im.shape[1] - W * .56, 0, im.shape[1] - int(W * 1.12))); p["im"] = im[:, x:x + int(W * 1.12)].copy()
    CM_ = D.get("comment"); DR = D.get("drop"); BR = D.get("borders"); BD = D.get("birds")
    HOOK = hook_make(S, size=D.get("hook_size", 112)); HE_ = A(D.get("hook_until"), T.E(0)); HY = D.get("hook_y", 400)
    CH = sub_chunks(T, S.get("subs_replace")); CH = [c for c in CH if c[1] >= A(D.get("subs_from"), 0.0) - 0.01]
    CHE = [c for c in hesubs.he_chunks(S, T) if c[1] >= A(D.get("subs_from"), 0.0) - 0.01]
    PT = D.get("pits"); PITS = []
    if PT:
        g = np.random.default_rng(7); pp = np.array(PT["pts"], float)
        for i in range(int(PT.get("n", 90))):
            u = g.uniform(0, len(pp) - 1); k = min(int(u), len(pp) - 2); q = pp[k] + (pp[k + 1] - pp[k]) * (u - k); PITS.append((q[0] + g.normal(0, PT.get("spread", .003)), q[1] + g.normal(0, .001), g.uniform(5, 17), 1.3 * (i / float(PT.get('n', 90))) ** 0.6))
    if BD:
        g = np.random.default_rng(4); nb = 230; B0 = g.uniform(0, 1, nb); B1 = g.normal(0, 1, nb); B2 = g.uniform(.8, 1.25, nb); B3 = g.uniform(0, 6.28, nb)

    GONE = [0.0]

    def cam_at(t):
        cur = list(D["cam0"]); last = 0.0
        for t0, d, c in KEYS:
            if t < t0: break
            u = ease((t - t0) / d); cur = [cur[0] + (c[0] - cur[0]) * u, cur[1] + (c[1] - cur[1]) * u, math.exp(math.log(cur[2]) * (1 - u) + math.log(c[2]) * u)]; last = t0 + d
        if t < LOOP: cur[2] *= 1 - D.get("drift", 0.012) * max(0.0, t - last) / (1 + 0.12 * max(0.0, t - last))      # always moving
        return cur

    def year_at(t):
        if not YR or t <= YR[0][0]: return YR[0][1] if YR else 0
        for (a, x), (b, y) in zip(YR, YR[1:]):
            if t < b: return x if b - a < 1e-6 else x + (y - x) * (t - a) / (b - a)
        return YR[-1][1]

    def nights_at(t):
        cur = [(NT[0][1], 1.0)]
        for t0, y, f in NT[1:]:
            if t < t0: break
            u = seg(t, t0, t0 + f); cur = [(a, w * (1 - u)) for a, w in cur if w * (1 - u) > .003] + [(y, u)]
        return [(y, w) for y, w in cur if y]

    def tag(cv, txt, x, y, sz, a, col=WHITE):
        w = cv.tw(txt, sz) + 40; x = min(max(x, 60 + w / 2), 920 - w / 2)
        cv.rrect(x - w / 2, y - sz * .78, w, sz * 1.56, sz * .5, "#071022", 0.78 * a); cv.text(txt, x, y, sz, col, a, shadow=False, maxw=840)

    def section(t, a):
        """the drop: a building as tall as the water that is gone"""
        lv = DR["levels"]; t0, t1 = A(DR["run_at"]), A(DR["run_until"]); u = float(np.clip((t - t0) / (t1 - t0), 0, 1)); u = u * u * (3 - 2 * u)
        yr = lv[0][0] + (lv[-1][0] - lv[0][0]) * u; m = float(np.interp(yr, [q[0] for q in lv], [q[1] for q in lv])); gone = lv[0][1] - m
        img = np.zeros((H, W, 3), np.float32); k = np.clip(_yy / 1000, 0, 1); img[:] = np.array([120, 74, 34], np.float32) * (1 - k) + np.array([188, 176, 214], np.float32) * k
        top, ppm = 640.0, 13.6; ys = top + gone * ppm                                                # water surface y; 13.6 px a metre
        yl = np.arange(H, dtype=np.float32)[:, None]; xl = np.arange(W, dtype=np.float32)[None]
        cliff = 215 + 26 * np.sin(yl / 47) + 14 * np.sin(yl / 17 + 1); cl = (xl < cliff - (yl - 640) * -0.10)
        rock = np.array([96, 140, 178], np.float32) * (1 + .10 * np.sin(yl / 6.5 + np.sin(xl / 40)))[..., None]; img = np.where(cl[..., None], rock * (.75 + .25 * (xl / 260).clip(0, 1))[..., None], img)
        wet = cl & (yl > top) & (yl < ys)                                                            # salt left on the rock
        ring = .72 + .28 * (np.sin(yl / 4.1) > .2); img = np.where(wet[..., None], np.array([224, 232, 238], np.float32) * (ring * np.ones_like(xl))[..., None], img)
        cv = Canvas(img); bx, bw, n = 470, 300, 14; fh = 43.0 * ppm / n; by = top + 43.0 * ppm
        cv.rrect(bx, top, bw, 43.0 * ppm, 6, "#22324F", 1.0)
        for i in range(n):
            for j in range(5):
                on = (i * 7 + j * 3) % 5 != 0; cv.rrect(bx + 20 + j * 54, top + i * fh + 9, 38, fh - 18, 4, "#FFD978" if on else "#3A4E74", 1.0)
        c = cv.c; c.new_path(); c.move_to(-20, H + 20); c.line_to(-20, ys)                                  # the sea, see-through
        for x in range(-20, W + 40, 20): c.line_to(x, ys + 7 * math.sin(x / 60 + t * 2.6) + 4 * math.sin(x / 23 - t * 3.3))
        c.line_to(W + 20, H + 20); c.close_path(); cv.col("#0B4C86", 0.90); c.fill_preserve(); cv.col("#7FD4FF", 1); c.set_line_width(5); c.stroke()
        cv.line([(0, top), (W, top)], "#FFFFFF", 4, 0.9, dash=[18, 14])
        with LAY.role("level"):
            cv.text(str(DR["from_label"]), 900, top - 38, 44, WHITE, 1.0, align="r", maxw=500)
            if gone > 1.5:
                cv.line([(836, top + 8), (836, ys - 8)], YEL, 7, 1); [cv.line([(836 - 18, y), (836, y + d), (836 + 18, y)], YEL, 7, 1) for y, d in ((ys - 30, 22),)]
            if gone > 6 and u < 1: cv.text(f"{yr:.0f}", 365, (top + ys) / 2 + 0, 76, "#10213D", 1.0, shadow=False)
        if u >= 1:
            with LAY.role("level"): 
                with LAY.group(): cv.text("14", 372, (top + ys) / 2 - 30, 110, "#10213D", 1.0, shadow=False); cv.text("floors", 372, (top + ys) / 2 + 52, 50, "#10213D", 1.0, shadow=False)
        return cv.out(), gone

    def frame(t):
        lp = t >= LOOP; cam = cam_at(t); yr = year_at(t); sec = win(t, *per(DR), 0.45, 0.45) if DR else 0.0
        if NG:
            wv = None
            if D.get("wave"):
                w0, w1 = A(D["wave"]["at"]), A(D["wave"]["until"])
                if t < w1 or lp: wv = (*D["wave"]["from"], D["wave"]["km0"] + (D["wave"]["km1"] - D["wave"]["km0"]) * (0.0 if lp else seg(t, w0, w1, lambda u: u ** 1.6)))
                if lp: u = seg(t, LOOP, END); wv = (*D["wave"]["from"], D["wave"]["km1"] * (1 - u) + D["wave"]["km0"] * u)
            img, M = G.render(cam, nights_at(t), wv)
        elif sec >= 0.999: img, M = np.zeros((H, W, 3), np.float32), G.view(cam)
        else: img, M = G.render(cam, yr)
        cv = Canvas(img); k_ = W / (cam[2] * 1000.0)
        if BR and sec < .999:
            a = win(t, *per(BR), 0.5, 0.4)
            if a > 0.01:
                m_ = G.m if NG else BGEO[0]
                for sh, col, w, al in ((m_.isr, "#FFFFFF", 2.6, .55), (m_.golan, "#FFFFFF", 2.6, .55), (m_.terr, "#2ECC71", 3.4, .9)):
                    for r, b in sh:
                        r = np.asarray(r); r = r[::max(1, len(r) // 900)]; p = [G.px(M, *q) for q in r]; cv.line(p + p[:1], col, w, al * a)
        for o in OL:
            a = win(t, o["t0"], o["t1"], 0.35, 0.3)
            if a > 0.01:
                c = G.shore(o["year"]); p = np.stack([M[0, 0] * c[:, 0] + M[0, 2], M[1, 1] * c[:, 1] + M[1, 2]], 1); p = [tuple(q) for q in p]; p.append(p[0])
                cv.line(p, o.get("col", YEL), 11, 0.22 * a); cv.line(p, o.get("col", YEL), o.get("w", 5), a)
        for l in LN:
            a = win(t, l["t0"], l["t1"], 0.1, 0.3)
            if a > 0.01:
                p = JNsmooth(l["pts"]); u = ease((t - l["t0"]) / float(l.get("dur", 1.4))); p = JNcut(p, u); p = [G.px(M, x, y) for x, y in p]
                w = float(l.get("w", 8))
                if l.get("w2") is not None: w += (l["w2"] - w) * seg(t, A(l["w2_at"]), A(l["w2_at"]) + float(l.get("w2_dur", 1.2)))
                if len(p) > 1:
                    cv.line(p, l.get("col", "#35C3FF"), w * 2.2, 0.22 * a); cv.line(p, l.get("col", "#35C3FF"), w, a)
                    if l.get("head"): cv.circ(*p[-1], w * 1.6, WHITE, a)
        if PT:
            a = win(t, *per(PT), 0.1, 0.25)
            if a > 0.01:
                for (x, y, r, w) in PITS:
                    g_ = eout((t - per(PT)[0] - w) / 0.25)
                    if g_ > 0.01:
                        X, Y = G.px(M, x, y); r_ = r * g_; cv.circ(X, Y, r_ * 1.35, "#D9C7A0", 0.75 * a); cv.circ(X, Y, r_, "#1B130C", 0.96 * a); cv.circ(X + r_ * .18, Y + r_ * .22, r_ * .55, "#2E6E78", 0.55 * a)
        if BD:
            a = win(t, *per(BD), 0.5, 0.4)
            if a > 0.01:
                q = [G.px(M, *z) for z in BD["pts"]]; q = np.array(q); sg = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
                for i in range(nb):
                    u = (B0[i] + (t - per(BD)[0]) * 0.13 * B2[i]) % 1; x, y = (np.interp(u * sg[-1], sg, q[:, z]) for z in (0, 1)); x += B1[i] * 58 + 14 * math.sin(t * 1.7 + B3[i]); y += 26 * math.sin(B3[i] * 3)
                    f = 10 * math.sin(t * 11 * B2[i] + B3[i]); z = 17 * B2[i]; cv.line([(x - z, y - f), (x, y), (x + z, y - f)], WHITE, 3.2, 0.95 * a * min(1, 8 * u, 8 * (1 - u)))
        for r in RG:
            a = win(t, r["t0"], r["t1"], 0.2, 0.25)
            if a > 0.01:
                x, y = G.px(M, r["lon"], r["lat"]); R = r["km"] * 1000 * k_ * (1.0 + 0.9 * (1 - eout((t - r["t0"]) / 0.45))); cv.circ(x, y, R, None, stroke=None)
                cv.c.new_path(); cv.c.arc(x, y, R, 0, 7); cv.col(r.get("col", YEL), a); cv.c.set_line_width(7); cv.c.stroke()
        for p in PL:
            a = win(t, p["t0"], p["t1"], 0.25, 0.25)
            if a > 0.01:
                x, y = G.px(M, p["lon"], p["lat"]); y1 = y + p.get("dy", 0); x1 = x + p.get("dx", 0)
                if p.get("dot"):
                    pr = (t * 0.8) % 1; cv.c.new_path(); cv.c.arc(x, y, 10 + 30 * pr, 0, 7); cv.col(YEL, a * (1 - pr)); cv.c.set_line_width(3.5); cv.c.stroke(); cv.circ(x, y, 10, YEL, a)
                with LAY.role("map label"):
                    if p.get("tag"): tag(cv, p["label"], x1, y1, p.get("size", 48), a, p.get("col", WHITE))
                    else:
                        ww = max(cv.tw(q, p.get("size", 44)) for q in p["label"].split("|")); x1 = min(max(x1, 64 + ww / 2), 916 - ww / 2)
                        with LAY.group():
                            for i, ln in enumerate(p["label"].split("|")): cv.text(ln, x1, y1 + i * p.get("size", 44) * 1.12, p.get("size", 44), p.get("col", WHITE), a * p.get("a", 1.0), maxw=560)
        img = cv.out()
        if sec > 0.01:
            s_, GONE[0] = section(t, sec); img = s_ if sec >= 0.999 else cv2.addWeighted(img, 1 - sec, s_, sec, 0)
        pa, cr = 0.0, None
        for p in PH:
            a = win(t, p["t0"], p["t1"], 0.25, 0.25)
            if a > 0.01:
                u = np.clip((t - p["t0"]) / (p["t1"] - p["t0"]), 0, 1); z = 1.0 + .10 * u; im = p["im"]; h, w = im.shape[:2]
                c = cv2.resize(cv2.getRectSubPix(im, (int(W / z * 1.0), int(H / z)), (w / 2 + (u - .5) * 40, h / 2)), (W, H)).astype(np.float32) * VSH
                img = (img.astype(np.float32) * (1 - a) + c * a); pa, cr = a, p.get("credit")
        dk = max([win(t, d["t0"], d["t1"], 0.3, 0.3) * d.get("a", 0.5) for d in DM] or [0.0]); ca = win(t, A(CM_["at"]), A(CM_["until"]), 0.3, 0.3) if CM_ else 0.0
        if dk or ca: img = img.astype(np.float32) * (1 - dk) * (1 - CM_.get("dim", 0.68) * ca if CM_ else 1)
        cv = Canvas(img)
        if cr and pa > 0.5:
            with LAY.role("photo credit"): cv.text("Photo: " + cr, CX, 1236, 36, "#D5DEEA", (pa - .5) * 2, bold=False, maxw=850)
        for y in YB:
            a = win(t, y["t0"], y["t1"], 0.0 if y["t0"] <= 0.01 else 0.2, 0.2)
            if a > 0.01:
                v = yr if not NG else y["year"]
                with LAY.role("year"): cv.text(f"{int(v + 1e-6)}", y.get("x", CX), y.get("y", 1160), y.get("size", 170), y.get("col", YEL), a, align=y.get("align", "c"), maxw=850)
        for h in HD:
            a = win(t, h["t0"], h["t1"], 0.22, 0.22)
            if a > 0.01:
                with LAY.role("title"):
                    sz = h.get("size", 100); y = h.get("y", 330)
                    for i, l in enumerate(h["text"].split("|")): rich(cv, l, y + i * sz * 1.08 + 14 * (1 - eout((t - h["t0"]) / 0.35)), sz, a)
        for b in BG_:
            a = win(t, b["t0"], b["t1"], 0.2, 0.25)
            if a > 0.01:
                v0 = float(b.get("from", 0)); v = v0 + (float(b["value"]) - v0) * eout((t - A(b.get("run_at"), b["t0"])) / float(b.get("dur", 1.0)))
                if b.get("of_drop"): v = GONE[0]
                with LAY.role("big"):
                    cv.text(b.get("prefix", "") + fmtv(v, b.get("fmt")) + b.get("suffix", ""), CX, b.get("y", 1060), b.get("size", 150), YEL, a, maxw=850); cv.text(b["label"], CX, b.get("y", 1060) + b.get("size", 150) * .68, 52, WHITE, a, maxw=850)
        if ca > 0.01:
            with LAY.role("comment card"):
                ka = seg(t, A(CM_["word_at"]), A(CM_["word_at"]) + 0.3); WG.emo(cv, CM_["emoji"], CX, 560, 190, ca)
                for i, l in enumerate(CM_["tease"].split("|")): rich(cv, l, 735 + i * 84, 72, ca)
                cv.rrect(110, 900, 760, 290, 60, YEL, ca * ka); cv.text("Comment", CX, 965, 60, "#0B1730", ca * ka, shadow=False); cv.text(CM_["word"], CX, 1085, 150, "#0B1730", ca * ka, shadow=False, maxw=700)
        draw_sources(cv, S, T, t); hesubs.draw(cv, CH, CHE, t); out = cv.out()
        if lp: out = paste_hook(out, HOOK, 0.5, 9, y=HY) if t > LOOP + D.get("hook_back", 0.9) else out
        else: out = paste_hook(out, HOOK, t, HE_, y=HY)
        return out if out.dtype == np.uint8 else np.clip(out, 0, 255).astype(np.uint8)

    global JNsmooth, JNcut, BGEO
    import journey as JN
    JNsmooth = lambda p: JN.smooth([tuple(q) for q in p]) if len(p) > 2 else [tuple(q) for q in p]; JNcut = JN.cut; BGEO = [JN.Geo().m]
    for o in OL: G.shore(o["year"])
    ev = [(k[0], "whoosh", -31) for k in KEYS] + [(p["t0"], "pop", -27) for p in PL if p["t0"] > .1 and p.get("tag")] + [(b["t0"], "ding", -32) for b in BG_] + ([(A(CM_["word_at"]), "ding", -26)] if CM_ else [])
    ev += [(n[0], "thud", -20) for n in NT[1:]]
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    au = build_mix(S, T, work, ev); encode(frame, END, f"{work}/mix.m4a", os.path.join(REPO, "out", f"{S['id']}.mp4"), loop=True, crf=19)
    return dict(audio_mix=au, voice=J["voice"])
