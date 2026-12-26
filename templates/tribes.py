"""tribes: the "Comment LEVI / COHEN / JUDAH / DAVID" series (tribes_twelve, tribes_levi, tribes_cohen, tribes_judah, 26 Dec 2026).

A reel is a list of scenes; each lasts until the next one. Safe layout is enforced. Every scene can carry a big title (top zone),
a Hebrew line under it and a source line. English subtitles with a gold Hebrew line under them (line "sub_he", "|" splits it).

data.scenes [{at, kind, title, he, col, size, src, ...}]   kinds:
  map     colourful map of the tribes. cam [lon, lat, k], lit [[TRIBE, at], ...] (tribes stay lit in later map scenes unless
          reset: true), pins [{lon, lat, text, at, dx, dy}], names true (all names, for FULL cam), towns {at, until} (the 48
          Levite towns), focus TRIBE (the others are dimmed), split / fall (the two kingdoms), counter true (n of 12)
  photo   full screen photo, slow zoom: photo, fx, fy, z0, z1, credit, dim
  others  badge, tree, nested, chain, dna, dots, people, ranks, hands, words, coin, stars, band, cta
Borders are approximate and follow Joshua 13 to 19; the polygons share their edges. The whole land of Israel is drawn with the
Green Line in green and a key naming Judea and Samaria (West Bank) and Gaza."""
import os, sys, math, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
import common as CM

GOLD, INK = "#FFCD50", "#0B1730"
HEG = (242, 193, 78)
FOCUS = (490.0, 900.0)
FULL = [35.25, 32.1, 300.0]

# ------------------------------------------------------------------ the tribes
B = dict(   # shared borders, lon/lat; "a-b" is walked forwards or, with a minus, backwards
    ash_w=[(35.05, 33.42), (34.7, 33.3), (34.6, 32.9), (34.7, 32.58)],
    ash_nap=[(35.32, 33.42), (35.30, 33.1), (35.22, 32.90)], ash_zeb=[(35.22, 32.90), (35.17, 32.80), (35.08, 32.70)],
    ash_man=[(35.08, 32.70), (35.02, 32.62), (34.7, 32.58)],
    nap_zeb=[(35.22, 32.90), (35.36, 32.86), (35.42, 32.78), (35.46, 32.70)], nap_iss=[(35.46, 32.70), (35.57, 32.68)],
    nap_e=[(35.57, 32.68), (35.61, 32.78), (35.62, 32.90), (35.62, 33.10), (35.64, 33.25), (35.62, 33.42)],
    zeb_iss=[(35.46, 32.70), (35.33, 32.66), (35.20, 32.66), (35.08, 32.70)],
    iss_e=[(35.57, 32.68), (35.57, 32.50), (35.55, 32.45)], iss_man=[(35.55, 32.45), (35.40, 32.47), (35.28, 32.50), (35.15, 32.58), (35.08, 32.70)],
    man_e=[(35.55, 32.45), (35.56, 32.25), (35.54, 32.10)], man_eph=[(35.54, 32.10), (35.40, 32.12), (35.27, 32.16), (35.12, 32.14), (34.98, 32.17), (34.92, 32.15)],
    man_dan=[(34.92, 32.15), (34.6, 32.13)], man_w=[(34.6, 32.13), (34.6, 32.4), (34.7, 32.58)],
    eph_dan=[(34.92, 32.15), (34.97, 32.02), (35.02, 31.92)], eph_ben=[(35.02, 31.92), (35.12, 31.90), (35.24, 31.92), (35.35, 31.93), (35.48, 31.93), (35.54, 31.92)],
    eph_e=[(35.54, 31.92), (35.54, 32.10)], ben_dan=[(35.02, 31.92), (35.05, 31.81)],
    ben_jud=[(35.05, 31.81), (35.15, 31.78), (35.24, 31.765), (35.35, 31.78), (35.45, 31.79), (35.55, 31.78)], ben_e=[(35.55, 31.78), (35.54, 31.92)],
    dan_jud=[(35.05, 31.81), (34.98, 31.74), (34.80, 31.78), (34.66, 31.86), (34.4, 31.86)], dan_w=[(34.4, 31.86), (34.6, 32.13)],
    jud_e=[(35.55, 31.78), (35.50, 31.5), (35.45, 31.2), (35.40, 31.0), (35.35, 30.85)],
    jud_s=[(35.35, 30.85), (35.0, 30.72), (34.7, 30.68), (34.4, 30.85), (34.2, 31.15), (34.0, 31.35), (34.2, 31.6), (34.4, 31.86)],
    sim=[(34.45, 31.42), (34.68, 31.46), (34.90, 31.40), (35.02, 31.28), (34.95, 31.10), (34.72, 31.0), (34.48, 31.08), (34.38, 31.25), (34.45, 31.42)],
    reu_gad=[(35.55, 31.78), (35.62, 31.86), (35.85, 31.87), (36.15, 31.80)], reu_e=[(36.15, 31.80), (36.12, 31.42)],
    reu_s=[(36.12, 31.42), (35.75, 31.46), (35.57, 31.47)], reu_w=[(35.57, 31.47), (35.60, 31.6), (35.55, 31.78)],
    gad_e=[(36.15, 31.80), (36.2, 32.1)], gad_man=[(36.2, 32.1), (35.95, 32.25), (35.75, 32.35), (35.64, 32.55), (35.57, 32.68)],
    man2_e=[(36.2, 32.1), (36.45, 32.3), (36.5, 32.75), (36.3, 33.1), (35.95, 33.25), (35.64, 33.25)],
    man2_w=[(35.64, 33.25), (35.62, 33.10), (35.62, 32.90), (35.61, 32.78), (35.57, 32.68)],
    n_top=[(35.05, 33.42), (35.32, 33.42)], n_top2=[(35.32, 33.42), (35.62, 33.42)])
RING = {
    "ASHER": ["n_top", "ash_nap", "ash_zeb", "ash_man", "-ash_w"],
    "NAPHTALI": ["n_top2", "-nap_e", "-nap_iss", "-nap_zeb", "-ash_nap"],
    "ZEBULUN": ["nap_zeb", "zeb_iss", "-ash_zeb"],
    "ISSACHAR": ["nap_iss", "iss_e", "iss_man", "-zeb_iss"],
    "MANASSEH_W": ["-ash_man", "-iss_man", "man_e", "man_eph", "man_dan", "man_w"],
    "EPHRAIM": ["-man_eph", "-eph_e", "-eph_ben", "-eph_dan"],
    "BENJAMIN": ["eph_ben", "-ben_e", "-ben_jud", "-ben_dan"],
    "DAN": ["-man_dan", "eph_dan", "ben_dan", "dan_jud", "dan_w"],
    "JUDAH": ["ben_jud", "jud_e", "jud_s", "-dan_jud"],
    "SIMEON": ["sim"], "REUBEN": ["reu_gad", "reu_e", "reu_s", "reu_w"],
    "GAD": ["reu_gad", "gad_e", "gad_man", "iss_e", "man_e", "-eph_e", "-ben_e"],
    "MANASSEH_E": ["-gad_man", "man2_e", "man2_w"]}
COL = {"ASHER": "#8BD450", "NAPHTALI": "#2FB8A6", "ZEBULUN": "#F06BB3", "ISSACHAR": "#7C6BF2", "MANASSEH_W": "#FF8A3D", "MANASSEH_E": "#FF8A3D",
       "EPHRAIM": "#38B36A", "BENJAMIN": "#F2545B", "DAN": "#35A7F0", "JUDAH": "#F7C331", "SIMEON": "#B060E0", "REUBEN": "#E8743B", "GAD": "#4F7BF0"}
# names on the full map: screen position, and the point the thin line leads to (None = the name sits on its own land)
NAMES = {"ASHER": ((235, 688), (35.12, 32.88)), "ZEBULUN": ((215, 740), (35.26, 32.76)), "ISSACHAR": ((205, 792), (35.32, 32.58)),
         "MANASSEH_W": ((190, 844), (35.05, 32.35)), "EPHRAIM": ((185, 896), (35.12, 32.05)), "DAN": ((240, 948), (34.86, 31.98)),
         "NAPHTALI": ((800, 572), (35.45, 33.12)), "MANASSEH_E": ((722, 735), None), "GAD": ((640, 930), None), "REUBEN": ((652, 1030), None),
         "BENJAMIN": ((482, 972), None), "JUDAH": ((468, 1066), None), "SIMEON": ((370, 1146), None)}
# 48 Levite towns (Joshua 21, 1 Chronicles 6): approximate places, several identifications are debated
TOWNS = [(35.10, 31.53), (34.95, 31.60), (35.08, 31.35), (35.06, 31.42), (34.93, 31.63), (35.03, 31.44), (34.90, 31.45), (35.06, 31.54), (35.01, 31.75),
         (35.18, 31.85), (35.27, 31.89), (35.27, 31.82), (35.30, 31.83), (35.28, 32.21), (34.91, 31.86), (35.35, 32.02), (35.10, 31.89), (34.86, 31.90),
         (34.92, 31.93), (35.01, 31.85), (34.85, 32.02), (35.22, 32.55), (35.10, 32.45), (35.97, 32.80), (36.02, 32.60), (35.42, 32.62), (35.38, 32.63),
         (35.52, 32.58), (35.30, 32.55), (35.18, 32.88), (35.20, 32.97), (35.11, 32.94), (35.16, 32.86), (35.53, 33.11), (35.55, 32.77), (35.45, 32.83),
         (35.12, 32.66), (35.24, 32.79), (35.34, 32.74), (35.20, 32.70), (35.75, 31.72), (35.90, 31.65), (35.80, 31.55), (35.95, 31.52),
         (35.82, 32.08), (35.68, 32.20), (35.80, 31.80), (35.95, 31.95)]


def _rough(a, b, depth=3):
    """a natural looking border between two points: midpoint displacement, the same from both sides"""
    if depth == 0: return [a]
    k = tuple(sorted((a, b))); r = np.random.default_rng(abs(int(sum(v * 7919 * (i + 3) for i, v in enumerate(k[0] + k[1])) * 1000)) % 2 ** 31)
    d = math.hypot(b[0] - a[0], b[1] - a[1]); u = r.uniform(-0.16, 0.16) * d
    (x0, y0), (x1, y1) = k; nx, ny = -(y1 - y0) / (d + 1e-9), (x1 - x0) / (d + 1e-9)
    m = ((a[0] + b[0]) / 2 + nx * u, (a[1] + b[1]) / 2 + ny * u)
    return _rough(a, m, depth - 1) + _rough(m, b, depth - 1)


def ring(name):
    out = []
    for e in RING[name]:
        pts = B[e.lstrip("-")]; pts = pts[::-1] if e[0] == "-" else pts
        for i in range(len(pts) - 1): out += _rough(tuple(pts[i]), tuple(pts[i + 1]))
    r = np.array(out, float); return [(r, (r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max()))]


def hexb(h): return mt.hexc(h.lstrip("#")).astype(np.float32)
LAKES = [np.array([(35.48, 31.77), (35.58, 31.76), (35.61, 31.50), (35.55, 31.30), (35.47, 31.08), (35.40, 31.20), (35.43, 31.50)], float),
         np.array([(35.52, 32.89), (35.62, 32.88), (35.65, 32.76), (35.60, 32.70), (35.55, 32.72), (35.50, 32.81)], float)]
JORDAN = np.array([(35.62, 33.20), (35.60, 32.90), (35.57, 32.70), (35.57, 32.45), (35.55, 32.20), (35.55, 31.95), (35.55, 31.78)], float)


class Map:
    def __init__(s):
        s.m = MapR(); s.R = {k: ring(k) for k in RING}
        s.lakes = [(p, (p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max())) for p in LAKES]
        s.codes = ["LBN", "SYR", "JOR", "EGY", "SAU", "IRQ", "TUR", "CYP", "IRN", "KWT"]
        g = (np.arange(H, dtype=np.float32) / H)[:, None, None]
        s.sea = (hexb("#0F3D7A") * (1 - g) + hexb("#0A5C8F") * g).repeat(W, 1).astype(np.uint8)
    def view(s, cam): return mt.View((cam[0], cam[1]), FOCUS, cam[2], 0.0, math.cos(math.radians(cam[1]))).M()
    def render(s, cam, lit, dim=None):
        """lit {tribe: 0..1}; dim: tribe kept bright while the others fade"""
        M = s.view(cam); inv = np.linalg.inv(M)
        c = mt.apply(inv, np.array([[-60, -60], [W + 60, -60], [-60, H + 60], [W + 60, H + 60]], float))
        vb = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
        cv = s.sea.copy(); mask = np.zeros((H, W), np.uint8); one = np.array([255.0]); lw = max(1.5, min(cam[2] / 150, 3))
        for code in s.codes:
            r = s.m.country(code)
            mt.fill(cv, M, r, hexb("#2B4468"), 1.0, vb, outline=hexb("#6E8DB8"), lw=lw, oalpha=0.6); mt.fill(mask, M, r, one, 1.0, vb)
        for r in (s.m.sinai, s.m.golan): mt.fill(cv, M, r, hexb("#2B4468"), 1.0, vb)
        for r in (s.m.sinai, s.m.golan, s.m.isr, s.m.terr): mt.fill(mask, M, r, one, 1.0, vb)
        mt.fill(cv, M, s.m.isr, hexb("#4F719F"), 1.0, vb, outline=hexb("#C9DCF5"), lw=lw, oalpha=0.8); mt.fill(cv, M, s.m.terr, hexb("#64789A"), 1.0, vb)
        mt.fill(mask, M, s.lakes, np.array([0.0]), 1.0, vb)
        if any(v > 0.01 for v in lit.values()):
            top = cv.copy()
            for n, u in sorted(lit.items(), key=lambda x: x[0] == "SIMEON"):          # Simeon sits inside Judah
                if u <= 0.01: continue
                a = min(1.0, u) * (0.9 if dim in (None, n) or n.split("_")[0] == dim else 0.28)
                hc = hexb(COL[n]); hc = hc + (255 - hc) * 0.55 * max(0.0, 1 - abs(u - 0.6) * 2.5) if u < 1 else hc       # a short flash as it lights
                mt.fill(top, M, s.R[n], hc, a, vb, outline=hexb("#FFFFFF"), lw=lw * 1.3, oalpha=min(1.0, u) * 0.9)
            sh = cv2.GaussianBlur(mask, (0, 0), 7).astype(np.float32)[..., None] / 255                    # soft inner shade at the coast
            m = mask[..., None].astype(np.float32) / 255
            cv = (cv.astype(np.float32) * (1 - m) + top.astype(np.float32) * (0.80 + 0.20 * sh) * m).astype(np.uint8)
        mt.fill(cv, M, s.lakes, hexb("#1479B8"), 1.0, vb, outline=hexb("#BFE3FA"), lw=lw, oalpha=0.7)
        p = np.round(mt.apply(M, JORDAN) * mt.SC).astype(np.int32); cv2.polylines(cv, [p], False, (250, 215, 150), max(2, int(cam[2] / 90)), cv2.LINE_AA, mt.SS)
        mt.fill(cv, M, s.m.terr, np.zeros(3, np.float32), 0.0, vb, outline=hexb("#0E7A44"), lw=max(3, min(cam[2] / 70, 7)), oalpha=0.95)
        mt.fill(cv, M, s.m.terr, np.zeros(3, np.float32), 0.0, vb, outline=hexb("#5BE39A"), lw=max(2, min(cam[2] / 120, 4)), oalpha=0.95)
        return cv, M


GRADS = {}
def grad(a, b, t=0.0):
    k = (a, b)
    if k not in GRADS:
        y, x = np.mgrid[0:H, 0:W].astype(np.float32); u = np.clip((x / W * 0.35 + y / H * 0.65), 0, 1)[..., None]
        g = hexb(a) * (1 - u) + hexb(b) * u
        d = np.exp(-(((x - 300) / 620) ** 2 + ((y - 560) / 720) ** 2))[..., None]; GRADS[k] = np.clip(g + 34 * d, 0, 255).astype(np.uint8)
    return GRADS[k]
BGS = {"blue": ("#1267C4", "#0A2C66"), "teal": ("#0E8C8C", "#0A3350"), "purple": ("#6A3FD0", "#23145C"), "red": ("#D2433F", "#5A1230"),
       "orange": ("#E8852B", "#7A2A18"), "green": ("#1E9C62", "#0B3A3A"), "night": ("#1B2A5C", "#080D22"), "gold": ("#C98A12", "#5A3408")}


def person(cv, x, y, s, col, a=1.0):
    cv.circ(x, y - 0.62 * s, 0.24 * s, col, a); cv.rrect(x - 0.30 * s, y - 0.32 * s, 0.60 * s, 0.72 * s, 0.26 * s, col, a)


def chunks(T, repl):
    """subtitle cards: number words become digits first, then each phrase is split evenly (never a lone last word)"""
    out = []
    for l in T.L:
        ws = [[w["w"], w["t0"], w["t1"]] for w in l["words"]]
        for a, b in repl.items():
            n = len(a.split())
            for i in range(len(ws) - n + 1):
                got = " ".join(w[0] for w in ws[i:i + n])
                if got.rstrip(".,?!").lower() == a.lower(): ws[i:i + n] = [[b + got[len(got.rstrip(".,?!")):], ws[i][1], ws[i + n - 1][2]]]; break
        ph = [[]]
        for w in ws:
            ph[-1].append(w)
            if re.search(r"[.,?!]$", w[0]) and len(ph[-1]) >= 2: ph.append([])
        for p in [p for p in ph if p]:
            k = max(1, math.ceil(sum(len(w[0]) + 1 for w in p) / 34.0)); tot = sum(len(w[0]) + 1 for w in p); acc, cur = 0, []
            groups = [[]]
            for w in p:
                if len(groups) < k and groups[-1] and acc + (len(w[0]) + 1) / 2 > tot * len(groups) / k: groups.append([])
                groups[-1].append(w); acc += len(w[0]) + 1
            out += [[" ".join(w[0] for w in g).rstrip(","), g[0][1], g[-1][2]] for g in groups if g]
    for j in range(len(out) - 1): out[j][2] = out[j + 1][1] - 0.02 if out[j + 1][1] - out[j][2] < 0.5 else out[j][2] + 0.25
    out[-1][2] += 0.4
    return out


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.35)); A = T.at
    SC = [dict(s, t0=A(s["at"])) for s in D["scenes"]]
    for i, s in enumerate(SC):
        s["t1"] = SC[i + 1]["t0"] if i + 1 < len(SC) else T.END + 1; s["i"] = i
        for k in ("lit", ): s[k] = [(n, A(x)) for n, x in s.get(k, [])]
        s["pins"] = [dict(p, t=A(p["at"])) for p in s.get("pins", [])]
        for k in ("a1", "a2", "a3", "a4"):
            if k in s: s[k] = A(s[k])
    HOOK_END = T.E(0) if D.get("hook_until") is None else A(D["hook_until"]); hook_img = hook_make(S, size=124); HY = D.get("hook_y", 800)
    G = Map() if any(s["kind"] == "map" for s in SC) else None
    # what is lit when: map scenes in order carry their tribes over
    MS = [s for s in SC if s["kind"] == "map"]; acc = []
    for s in MS:
        if s.get("reset"): acc = []
        if s.get("all"): acc = [(n, -9) for n in RING]
        acc = acc + s["lit"]; s["acc"] = list(acc)
    PH = {}
    for s in SC:
        if s.get("photo"):
            im = cv2.imread(os.path.join(REPO, s["photo"]), cv2.IMREAD_COLOR)
            if im is None: raise SystemExit("photo missing: " + s["photo"])
            PH[s["photo"]] = im
    yy = np.arange(H, dtype=np.float32)
    sm = lambda q: (lambda v: v * v * (3 - 2 * v))(np.clip(q, 0, 1))
    def shade_of(top, bot): return ((1 - top * sm((760 - yy) / 360) - bot * sm((yy - 1110) / 230)) * 255).astype(np.uint8)[:, None, None].repeat(W, 1).repeat(3, 2)
    SHADE, SHADE_MAP = shade_of(0.50, 0.62), shade_of(0.28, 0.55)

    # subtitles
    CH = [c for c in chunks(T, S.get("subs_replace") or {}) if c[1] >= HOOK_END - 0.05]
    HE = []
    for i, L in enumerate(S["lines"]):
        if not L.get("sub_he") or T.S(i) < HOOK_END - 0.05: continue
        parts = [p.strip() for p in L["sub_he"].split("|")]; ch = [c for c in CH if T.S(i) - 0.08 <= c[1] <= T.E(i) + 0.08]
        n, m = len(ch), len(parts)
        for j, ptxt in enumerate(parts):
            k0 = min(n - 1, (j * n) // m); k1 = min(n - 1, max(k0, ((j + 1) * n) // m - 1)); HE.append([ptxt, ch[k0][1], ch[k1][2]])
    for j in range(len(HE) - 1): HE[j][2] = min(HE[j][2], HE[j + 1][1] - 0.02)

    def cam_at(t):
        cur = None
        for s in MS:
            tgt = s.get("cam") or FULL; f0 = s["t0"] - (0.0 if s.get("cut") else 0.35)
            if cur is None: cur = tgt; since = s["t0"]; continue
            if t < f0: break
            f1 = f0 + float(s.get("fly", 1.0)); c0 = [cur[0], cur[1], cur[2] * (1 + 0.010 * max(0, f0 - since))]
            if t < f1 and not s.get("cut"):
                u = ease((t - f0) / (f1 - f0)); arc = 0.12 * math.sin(math.pi * u)
                return [c0[0] + (tgt[0] - c0[0]) * u, c0[1] + (tgt[1] - c0[1]) * u, math.exp(math.log(c0[2]) * (1 - u) + math.log(tgt[2]) * u) * (1 - arc)]
            cur, since = tgt, (s["t0"] if s.get("cut") else f1)
        return [cur[0], cur[1], cur[2] * (1 + 0.010 * max(0, t - since))]

    # ------------------------------------------------------------ scene painters: base(s, t) -> uint8, fore(cv, s, t, a)
    def photo_base(s, t):
        im = PH[s["photo"]]; ih, iw = im.shape[:2]; u = min(1.0, max(0.0, (t - s["t0"]) / max(0.5, s["t1"] - s["t0"])))
        z0, z1 = s.get("z0", 1.04), s.get("z1", 1.14); z = z0 + (z1 - z0) * u; k = max(W / iw, H / ih) * z
        fx, fy = s.get("fx", 0.5), s.get("fy", 0.5); cw, ch = W / k, H / k; pan = s.get("pan", 0.0) * (u - 0.5)
        x0 = min(max((fx + pan) * iw - cw / 2, 0), iw - cw); y0 = min(max(fy * ih - ch / 2, 0), ih - ch)
        o = cv2.warpAffine(im, np.array([[k, 0, -x0 * k], [0, k, -y0 * k]], np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if s.get("dim"): o = cv2.convertScaleAbs(o, alpha=s["dim"])
        return o if s.get("bright") else cv2.multiply(o, SHADE, scale=1 / 255.0)

    def pilltext(cv, txt, x, y, sz, a, col=WHITE, bg=INK, stroke=None):
        w = cv.tw(txt, sz) + 44; x = min(max(x, 64 + w / 2), 916 - w / 2)
        cv.rrect(x - w / 2, y - sz * 0.78, w, sz * 1.56, sz * 0.5, bg, 0.88 * a, stroke=stroke, lw=3, sa=a); cv.text(txt, x, y, sz, col, a, shadow=False)

    def map_scene(s, t):
        cam = cam_at(t); lit = {}
        for n, x in s["acc"]: lit[n] = max(lit.get(n, 0), seg(t, x - 0.05, x + 0.4, lambda q: min(1, max(0, q))))
        if s.get("wave"):           # a quick flash runs over the tribes, so the map moves from the first second
            for j, n in enumerate(("ASHER", "NAPHTALI", "ZEBULUN", "ISSACHAR", "MANASSEH_W", "MANASSEH_E", "EPHRAIM", "GAD", "DAN", "BENJAMIN", "REUBEN", "JUDAH", "SIMEON")):
                lit[n] = min(lit.get(n, 0), 1 - 0.38 * max(0.0, 1 - abs(t - s["t0"] - 0.35 - 0.10 * j) / 0.2))
        K = s.get("kingdom")
        if K:           # the split kingdom: paint tribes in two colours
            return kingdom(s, t, cam)
        o, M = G.render(cam, lit, s.get("focus")); return cv2.multiply(o, SHADE_MAP, scale=1 / 255.0), M

    NORTH = [n for n in RING if n not in ("JUDAH", "SIMEON", "BENJAMIN")]
    def kingdom(s, t, cam):
        old = dict(COL); u = seg(t, s.get("a1", s["t0"]), s.get("a1", s["t0"]) + 0.4); f = seg(t, s["a3"], s["a3"] + 0.8) if s.get("a3") else 0.0
        def mix(a, b, w): x, y = hexb(a), hexb(b); z = (x * (1 - w) + y * w)[::-1]; return "#%02X%02X%02X" % tuple(int(v) for v in z)
        for n in RING:
            if n in NORTH: COL[n] = mix(mix("#F7C331", "#35A7F0", u), "#59606E", f)
            else: COL[n] = "#F7C331"
        try: o, M = G.render(cam, {n: 1.0 for n in RING}); return cv2.multiply(o, SHADE_MAP, scale=1 / 255.0), M
        finally: COL.update(old)

    def map_fore(cv, s, t, a, M):
        K = s.get("kingdom")
        fly = 1 - win(t, s["t0"] - 0.4, s["t0"] + 0.75, 0.1, 0.25) if s["i"] and not s.get("cut") else 1.0
        for p in s["pins"]:
            pa = a * seg(t, p["t"] - 0.05, p["t"] + 0.2)
            if pa <= 0.01: continue
            x, y = geo2px(M, p["lon"], p["lat"]); pop = pop_s(t, p["t"])
            pr = ((t - p["t"]) * 0.9) % 1.0; cv.circ(x, y, 14 + 34 * pr, None, 1, stroke="#FFFFFF", lw=3)
            cv.circ(x, y, 15 * max(0.1, pop), GOLD, pa, stroke="#FFFFFF", lw=4)
            with LAY.role("pin"): pilltext(cv, p["text"], x + p.get("dx", 0), y + p.get("dy", -70), p.get("sz", 52), pa)
        if s.get("names"):
            now = {n: x for n, x in s["acc"]}
            with LAY.role("map label"):
                for n, ((lx, ly), tip) in NAMES.items():
                    if n not in now: continue
                    na = a * seg(t, max(now[n], s["t0"] + 0.15), max(now[n], s["t0"] + 0.15) + 0.3); lab = n.split("_")[0]
                    hl = s.get("hl") and lab in s["hl"]
                    if na <= 0.01: continue
                    if tip:
                        tx, ty = geo2px(M, *tip); w = cv.tw(lab, 38) / 2 + 10; sx = lx + (w if tx > lx else -w)
                        cv.line([(sx, ly), (tx, ty)], "#FFFFFF", 3, 0.85 * na); cv.circ(tx, ty, 6, "#FFFFFF", na)
                    cv.text(lab, lx, ly, 38, GOLD if hl else WHITE, na, shadow=True)
        if s.get("towns"):
            t0, t1 = s["a1"], s["a2"]; n = 0
            order = np.random.default_rng(4).permutation(len(TOWNS))
            for j, k in enumerate(order):
                tt = t0 + (t1 - t0) * j / 47.0
                if t < tt: continue
                n += 1; x, y = geo2px(M, *TOWNS[k]); r = 13 * max(0.1, pop_s(t, tt)); cv.circ(x, y, r + 5, INK, 0.75 * a); cv.circ(x, y, r, "#FFFFFF", a)
            with LAY.role("counter"): cv.text(str(n), 205, 700, 190, GOLD, a * seg(t, t0 - 0.1, t0 + 0.1), maxw=280); cv.text("towns", 205, 815, 60, WHITE, a * seg(t, t0 - 0.1, t0 + 0.1))
        if s.get("zero"):
            z = a * seg(t, s["a1"], s["a1"] + 0.25)
            with LAY.role("counter"): cv.text("LEVI", 205, 650, 84, WHITE, z, maxw=280); cv.text("0", 205, 790, 220, GOLD, z)
        if K:
            for lab, he, x, y, at, col in (("ISRAEL", None, 205, 760, s.get("a1"), "#9AD8FF"), ("JUDAH", None, 205, 1080, s.get("a2"), GOLD)):
                if at is None: continue
                q = a * seg(t, at - 0.05, at + 0.25)
                with LAY.role("map label"): pilltext(cv, lab, x, y, 60, q, col=col)
            if s.get("a3"):
                u = ease((t - s["a3"] + 0.3) / 0.9)
                if u > 0:
                    p0, p1 = (930, 430), (585, 700); pts = [(p0[0] + (p1[0] - p0[0]) * v, p0[1] + (p1[1] - p0[1]) * v - 60 * math.sin(math.pi * v)) for v in np.linspace(0, u, 24)]
                    cv.line(pts, "#FFFFFF", 26, 0.9 * a); cv.line(pts, "#E5484D", 16, a); cv.circ(*pts[-1], 26, "#E5484D", a, stroke="#FFFFFF", lw=5)
                    with LAY.role("map label"): pilltext(cv, "ASSYRIA", 760, 585, 46, a * seg(t, s["a3"], s["a3"] + 0.3), bg="#A3262B")
        # modern names, faint: only where there is room
        if s.get("modern", True) and fly > 0.05:
            with LAY.role("map label"):
                for txt, lon, lat in (("MEDITERRANEAN|SEA", 34.33, 32.80), ("JORDAN", 36.42, 31.25), ("SYRIA", 36.55, 33.30), ("EGYPT", 34.10, 30.95), ("LEBANON", 35.55, 33.55)):
                    x, y = geo2px(M, lon, lat); w = max(cv.tw(q, 36) for q in txt.split("|")) / 2; y = 580 if s.get("names") and txt[0] == "M" else y; x = max(x, 66 + w) if x > 66 else x
                    if x - w < 64 or x + w > 916 or not 545 < y < 1190: continue
                    if s.get("counter") and x + w > 700 and y < 670: continue
                    if (s.get("towns") or s.get("zero") or K) and x < 420: continue
                    if s.get("hide_modern") and txt.split("|")[0] in s["hide_modern"]: continue
                    if any(abs(geo2px(M, p["lon"], p["lat"])[0] + p.get("dx", 0) - x) < w + 170 and abs(geo2px(M, p["lon"], p["lat"])[1] + p.get("dy", -70) - y) < 80 for p in s["pins"]): continue
                    with LAY.group():
                        for q, l in enumerate(txt.split("|")): cv.text(l, x, y + q * 42, 36, "#CFE2F8", 0.8 * a * fly, shadow=True)
        with LAY.role("key"):
            txt = "Judea and Samaria (West Bank), Gaza"; w = cv.tw(txt, 36, False)
            cv.rrect(490 - w / 2 - 66, 1206, w + 100, 54, 27, INK, 0.72 * a); cv.line([(490 - w / 2 - 44, 1233), (490 - w / 2 - 6, 1233)], "#5BE39A", 7, a)
            cv.text(txt, 490 + 14, 1232, 36, "#DDE8F6", a, bold=False, shadow=False)
        if s.get("counter"):
            n = len({k.split("_")[0] for k, x in s["acc"] if t >= x})
            with LAY.role("counter"):
                cv.rrect(716, 556, 196, 84, 42, INK, 0.85 * a, stroke=GOLD, lw=3, sa=a); cv.text(f"{n} / 12", 814, 598, 52, GOLD, a, shadow=False)

    def fore(cv, s, t, a):
        k = s["kind"]; u = t - s["t0"]
        if k == "badge":                                     # Hello, my name is ...
            sc = 0.94 + 0.06 * eout(u / 0.25) if s["i"] else 1.0; w, h = 760, 560; y0 = s.get("y", 900) - h / 2 + 5 * math.sin(t * 1.6)
            cv.c.save(); cv.c.translate(490, y0 + h / 2); cv.c.scale(sc, sc); cv.c.rotate(-0.035); cv.c.translate(-490, -y0 - h / 2)
            cv.rrect(490 - w / 2 + 10, y0 + 16, w, h, 54, "#000000", 0.28 * a); cv.rrect(490 - w / 2, y0, w, h, 54, "#E5332A", a)
            cv.c.save(); cv.c.rectangle(490 - w / 2, y0 + 170, w, h - 235); cv.c.set_source_rgba(1, 1, 1, a); cv.c.fill(); cv.c.restore()
            with LAY.role("badge"):
                cv.text(s.get("top", "HELLO, my name is"), 490, y0 + 88, 66, WHITE, a, shadow=False)
                if s.get("a1") and t > s["a1"]: hebrew(cv, s["name_he"], 490, y0 + 262, 150, (20, 30, 60), a * seg(t, s["a1"], s["a1"] + 0.2)); cv.text(s["name2"], 490, y0 + 418, 92, "#14213D", a * seg(t, s.get("a2", s["a1"]), s.get("a2", s["a1"]) + 0.2), shadow=False)
                else: cv.text(s["name"], 490, y0 + 332, 210, "#14213D", a, shadow=False, maxw=680)
            cv.c.restore()
        elif k == "tree":                                    # a father, his sons, one lit
            sons = s["sons"]; top = (490, 640); n = len(sons); per = 6 if n > 6 else n; pos = []
            for j in range(n):
                r, c = divmod(j, per); m = min(per, n - r * per); pos.append((490 + (c - (m - 1) / 2) * (140 if per > 3 else 300), 880 + r * 210))
            for j, (x, y) in enumerate(pos):
                q = a * seg(t, s["t0"] + 0.1 + j * 0.04, s["t0"] + 0.35 + j * 0.04)
                if not (n > 6 and j >= per): cv.line([(490, 700), (490, 770), (x, 770), (x, y - 60)], "#FFFFFF", 5, 0.7 * q)
                on = j in s["on"] and t >= s.get("a1", s["t0"] + 0.4); r = (54 if per > 3 else 84) * (1 + (0.18 * back(seg(t, s.get("a1", s["t0"] + 0.4), s.get("a1", s["t0"] + 0.4) + 0.35, lambda z: z)) if on else 0))
                cv.circ(x, y, r, GOLD if on else "#FFFFFF", q if on else 0.30 * q, stroke="#FFFFFF", lw=4)
                with LAY.role("tree"):
                    if per > 3: cv.text(str(j + 1), x, y, 50, INK if on else WHITE, q, shadow=False)
                    else: cv.text(sons[j], x, y + 134, 62, GOLD if on else WHITE, q); person(cv, x, y + 6, 84, INK if on else WHITE, q)
            cv.circ(*top, 66, "#FFFFFF", a); person(cv, 490, 648, 74, INK, a)
            with LAY.role("tree"): cv.text(s["father"], 590, 640, 64, WHITE, a, align="l", maxw=320)
            if s.get("tag") and per > 3:
                x, y = pos[s["on"][0]]; q = a * seg(t, s.get("a1", s["t0"] + 0.4), s.get("a1", s["t0"] + 0.4) + 0.25)
                with LAY.role("tree"): pilltext(cv, s["tag"], x, 990, 50, q, col=GOLD)
        elif k == "nested":                                  # one family inside a tribe
            q = eout(u / 0.5); cv.circ(490, 900, 330 * q, "#FFFFFF", 0.16 * a, stroke="#FFFFFF", lw=6)
            q2 = back(seg(t, s["a1"], s["a1"] + 0.45, lambda z: z)) if t > s["a1"] else 0
            for n_, rr in ((22, 222), (30, 288)):
                for j in range(n_):
                    an = 6.2832 * j / n_ + 0.1 * u; x, y = 490 + rr * math.cos(an), 905 + rr * math.sin(an)
                    if y > 720: person(cv, x, y, 44, "#FFFFFF", 0.6 * a * q)
            if q2 > 0:
                cv.circ(490, 905, 170 * q2, GOLD, a, stroke="#FFFFFF", lw=5)
                with LAY.role("circle"): cv.text("COHEN", 490, 888, 74, INK, a * min(1, q2), shadow=False); cv.text("one family", 490, 952, 42, INK, a * min(1, q2), shadow=False)
            with LAY.role("circle"): cv.text("LEVI", 490, 655, 84, WHITE, a * q); 
        elif k == "chain":                                   # father to son
            n = 7; adv = u * 1.6
            for j in range(n):
                y = 640 + j * 92; x = 490 + 230 * math.sin(j * 0.9 + 0.4); q = a * seg(t, s["t0"] + j * 0.13, s["t0"] + j * 0.13 + 0.2)
                if j: xp = 490 + 230 * math.sin((j - 1) * 0.9 + 0.4); cv.line([(xp, y - 92 + 34), (x, y - 34)], "#FFFFFF", 5, 0.7 * q, dash=[4, 16])
                hot = int(adv * 2.2) >= j; cv.circ(x, y, 40, GOLD if hot else "#FFFFFF", q if hot else 0.35 * q, stroke="#FFFFFF", lw=3); person(cv, x, y + 4, 44, INK, q)
        elif k == "dna":
            for sgn in (0, math.pi):
                pts = [(490 + 200 * math.sin(yv / 105 + t * 2.4 + sgn), 580 + yv) for yv in range(0, 620, 12)]
                cv.line(pts, GOLD if sgn else "#7FE3FF", 15, a)
            for yv in range(12, 620, 44):
                x = 200 * math.sin(yv / 105 + t * 2.4); cv.line([(490 + x, 580 + yv), (490 - x, 580 + yv)], "#FFFFFF", 5, 0.55 * a)
                cv.circ(490 + x, 580 + yv, 15, "#7FE3FF", a); cv.circ(490 - x, 580 + yv, 15, GOLD, a)
        elif k == "dots":                                    # 215 men; share lit; then gathered to one
            cols, rows = 15, 15; N = 215; rng = np.random.default_rng(11); lit = set(rng.permutation(N)[:64].tolist())
            n = int(N * eout(u / 1.6)); f = seg(t, s["a1"], s["a1"] + 0.9) if s.get("a1") else 0; g = ease((t - s["a2"]) / 1.6) if s.get("a2") else 0; o = seg(t, s["a3"], s["a3"] + 0.5) if s.get("a3") else 0
            for j in range(n):
                r, c = divmod(j, cols); x, y = 98 + 52 * c + 28, 572 + 40 * r + 12
                L_ = j in lit; al = 0.75
                if L_: x += (490 - x) * g * (1 - o * 0); y += (880 - y) * g; al = 0.75 + 0.25 * f
                else: al = 0.75 - 0.5 * f + 0.6 * o
                if L_ and g > 0.98: continue
                if o > 0 and not L_: cv.circ(x, y, 15, "#7FE3FF", a * al); continue
                cv.circ(x, y, 15 + 3 * f * L_, GOLD if L_ and f > 0.3 else "#FFFFFF", a * al)
            if g > 0.5 and o < 1:
                r = 130 * back(min(1, (g - 0.5) * 2)); cv.circ(490, 880, r, GOLD, a * (1 - o), stroke="#FFFFFF", lw=6); person(cv, 490, 892, 150, INK, a * (1 - o))
        elif k == "people":                                  # 1 in 85
            for j in range(85):
                r, c = divmod(j, 17); x, y = 490 + (c - 8) * 50, 640 + r * 128; q = a * seg(t, s["t0"] + 0.006 * j, s["t0"] + 0.006 * j + 0.15)
                on = j == 42 and t > s["a1"]; person(cv, x, y, 84 * (1.0 + (0.5 * back(seg(t, s["a1"], s["a1"] + 0.35, lambda z: z)) if on else 0)) if on else 62, GOLD if on else "#FFFFFF", q if on else 0.6 * q)
        elif k == "ranks":                                   # who is called up to the Torah
            WG.emo(cv, "\U0001F4DC", 490, 640, 190, a)
            for j, (lab, col) in enumerate((("?", "#FFFFFF"), ("LEVI", GOLD), ("", "#FFFFFF"))):
                x = 180 + 310 * j; q = a * seg(t, s["t0"] + 0.12 * j, s["t0"] + 0.12 * j + 0.25); hh = (330, 260, 200)[j]; on = (j == 1 and t >= s["a1"]) or (j == 0 and s.get("a2") and t >= s["a2"])
                cv.rrect(x - 130, 1230 - hh, 260, hh, 28, GOLD if on else "#FFFFFF", q if on else 0.22 * q)
                with LAY.role("rank"):
                    cv.text(str(j + 1), x, 1230 - hh / 2, 120, INK if on else WHITE, q, shadow=False)
                    if lab and on: cv.text(lab if j else "?", x, 1230 - hh - 64, 84 if j else 130, WHITE if not j else GOLD, q)
        elif k == "band":                                    # 4,000 musicians
            em = ["\U0001F3BA", "\U0001F3B6", "\U0001F941", "\U0001F3BB"]
            for j in range(20):
                r, c = divmod(j, 5); q = a * seg(t, s["t0"] + j * 0.04, s["t0"] + j * 0.04 + 0.15)
                WG.emo(cv, em[(j * 3 + r) % 4], 130 + 180 * c, 640 + 165 * r + 16 * math.sin(t * 7 + j), 104, q)
        elif k == "hands":                                   # the priestly hands: two mirrored hands with parted fingers
            im = emoji("\U0001F596"); fl = im[:, ::-1]; q = back(seg(t, s["t0"] - 0.05, s["t0"] + 0.4, lambda z: z)); b = 8 * math.sin(t * 2)
            for img, x in ((im, 300), (fl, 680)): cv.image(img, x, 900 + b, 3.3 * max(0.05, q), a)
        elif k == "stars":
            rng = np.random.default_rng(21)
            for j in range(110):
                an, z = rng.uniform(0, 6.283), (rng.uniform(0, 1) + u * 0.22) % 1.0; rr = 60 + 1100 * z ** 2; x, y = 490 + rr * math.cos(an), 900 + rr * math.sin(an)
                cv.line([(x, y), (x + 30 * z * math.cos(an), y + 30 * z * math.sin(an))], "#FFFFFF", 1.5 + 4 * z, a * (0.2 + 0.7 * z))
            WG.emo(cv, "\U0001F596", 490, 890 + 6 * math.sin(t * 2), 430, a)
        elif k == "words":                                   # one name through the ages
            rows = s["rows"]; gap = s.get("gap", 175); y0 = s.get("y", 900) - gap * (len(rows) - 1) / 2; cur = max([j for j, r in enumerate(rows) if t >= A(r["at"])] or [-1])
            for j, r in enumerate(rows):
                q = a * seg(t, A(r["at"]) - 0.05, A(r["at"]) + 0.2); y = y0 + j * gap
                if q <= 0.01: continue
                on = j == cur; sz = r.get("size", 124)
                with LAY.role("word"):
                    if r.get("who"): cv.text(r["who"], 80, y, 48, "#DDE8F6", q, align="l", maxw=290); cv.text(r["w"], 905, y, sz, GOLD if on else WHITE, q, align="r", maxw=500)
                    else: cv.text(r["w"], 490, y, sz, GOLD if on else WHITE, q, maxw=840)
        elif k == "coin":
            im = PH[s["photo"]]; r = 330; q = back(seg(t, s["t0"] - 0.05, s["t0"] + 0.45, lambda z: z), 1.0); flip = abs(math.cos(min(1, u / 0.5) * math.pi)) if u < 0.5 else 1.0
            z = (2 * r) / im.shape[1] * q * (1 + 0.02 * u); cv.c.save(); cv.c.translate(490, 895); cv.c.scale(max(0.03, flip), 1)
            rgba = COIN[0]; cv.c.translate(-490, -895); cv.image(rgba, 490, 895, z, a); cv.c.restore()
        elif k == "card":                                    # a real object on a white card
            im = PH[s["photo"]]; ih, iw = im.shape[:2]; h_ = 684.0; w_ = min(840.0, h_ * iw / ih); h_ = w_ * ih / iw; z = (0.94 + 0.06 * eout(u / 0.3)) * (1 + 0.012 * u)
            if s["photo"] not in CARD: CARD[s["photo"]] = np.dstack([cv2.resize(im, (int(w_ * 1.3), int(h_ * 1.3)), interpolation=cv2.INTER_AREA)[..., ::-1], np.full((int(h_ * 1.3), int(w_ * 1.3)), 255, np.uint8)])
            cv.c.save(); cv.c.translate(490, 885); cv.c.scale(z, z); cv.c.translate(-490, -885); X, Y = 490 - w_ / 2, 885 - h_ / 2
            cv.rrect(X + 8, Y + 14, w_, h_, 34, "#000000", 0.3 * a); c = cv.c; c.new_sub_path()
            for ax, ay, b0 in ((X + w_ - 34, Y + 34, -0.5), (X + w_ - 34, Y + h_ - 34, 0), (X + 34, Y + h_ - 34, 0.5), (X + 34, Y + 34, 1)): c.arc(ax, ay, 34, b0 * math.pi, (b0 + 0.5) * math.pi)
            c.close_path(); c.clip(); cv.image(CARD[s["photo"]], 490, 885, 1 / 1.3, a); c.restore()
        elif k == "pocket":                                  # a denim pocket; the copper rivets land on a1 (and its twin just after)
            c = cv.c; X0, X1, Y0, Y1 = 190, 790, 590, 1210
            def path(d):
                c.new_path(); c.move_to(X0 + d, Y0 + d); c.line_to(X1 - d, Y0 + d); c.line_to(X1 - d - 14, Y1 - 130 - d * 0.4); c.line_to(490, Y1 - d * 1.15); c.line_to(X0 + d + 14, Y1 - 130 - d * 0.4); c.close_path()
            path(-12); cv.col("#0B1B3C", 0.45 * a); c.fill(); path(0); cv.col("#2F5F9E", a); c.fill_preserve(); c.save(); c.clip()
            for j in range(-60, 70): cv.line([(490 + j * 13, 560), (490 + j * 13 + 330, 1230)], "#5B8AC6" if j % 2 else "#264F88", 3, 0.35 * a)
            c.restore(); c.new_path()
            c.save(); c.rectangle(0, 0, 60 + 1000 * min(1, u / 1.8), H); c.clip()          # the stitching runs across
            for d in (22, 40): path(d); cv.col("#F0A64B", a); c.set_line_width(5); c.set_dash([16, 9]); c.stroke()
            c.set_dash([]); c.restore()
            for j, x in enumerate((X0 + 46, X1 - 46)):
                q = back(seg(t, s["a1"] + 0.16 * j, s["a1"] + 0.16 * j + 0.3, lambda z: z), 2.6)
                if q > 0.02:
                    cv.circ(x + 3, Y0 + 52, 46 * q, "#000000", 0.35 * a); cv.circ(x, Y0 + 46, 44 * q, "#C46A2E", a); cv.circ(x, Y0 + 46, 33 * q, "#E8955A", a); cv.circ(x, Y0 + 46, 13 * q, "#8E431A", a); cv.circ(x - 14 * q, Y0 + 32, 7 * q, "#FFE1C2", 0.9 * a)
        elif k == "cta":
            y = 880 + 6 * math.sin(t * 2.2); q = 0.94 + 0.06 * back(seg(t, s["t0"], s["t0"] + 0.35, lambda z: z))
            cv.c.save(); cv.c.translate(490, y); cv.c.scale(q, q); cv.c.translate(-490, -y)
            cv.rrect(90, y - 210, 800, 380, 70, "#FFFFFF", a); cv.c.move_to(200, y + 160); cv.c.line_to(180, y + 260); cv.c.line_to(330, y + 160); cv.col("#FFFFFF", a); cv.c.fill()
            with LAY.role("cta"): cv.text("Comment", 490, y - 110, 72, "#4A5B78", a, bold=False, shadow=False); cv.text(s["word"], 490, y + 32, 170, "#14213D", a, shadow=False, maxw=720)
            cv.c.restore()
    COIN = [None]; CARD = {}
    for s in SC:
        if s["kind"] == "coin":
            im = PH[s["photo"]]; h, w = im.shape[:2]; yy_, xx_ = np.mgrid[0:h, 0:w]; d = np.hypot((xx_ - w / 2) / (w / 2 - 2), (yy_ - h / 2) / (h / 2 - 2))
            dist = 255 - im.min(2).astype(int); body = cv2.morphologyEx((dist > 28).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            cs, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); c = max(cs, key=cv2.contourArea); al = np.zeros((h, w), np.uint8); cv2.drawContours(al, [c], -1, 255, -1, cv2.LINE_AA)
            al = cv2.erode(al, np.ones((3, 3), np.uint8)); COIN[0] = np.dstack([im[..., ::-1], al])
            COIN[0] = np.clip(COIN[0].astype(np.float32) * np.array([1.22, 1.08, 0.80, 1]), 0, 255).astype(np.uint8)
    pop_s = WG.pop_s

    def paint(s, t, texts=True):
        if s["kind"] == "map": base, M = map_scene(s, t)
        elif s["kind"] == "photo": base, M = photo_base(s, t), None
        else: base, M = grad(*BGS[s.get("bg", "blue")]), None
        cv = Canvas(base)
        if M is not None: map_fore(cv, s, t, 1.0, M)
        elif s["kind"] != "photo": fore(cv, s, t, 1.0)
        ha = 1 - seg(t, HOOK_END + 0.05, HOOK_END + 0.35) if (s["i"] == 0) else 0.0
        if not (s["i"] == 0 and D.get("hook_solo", True)):
            tt = s.get("titles") or ([dict(at=None, title=s.get("title"), he=s.get("he"), col=s.get("col"), size=s.get("size"))] if s.get("title") else [])
            for j, q in enumerate(tt):
                a0 = A(q["at"]) if q.get("at") else s["t0"]; a1 = (A(tt[j + 1]["at"]) if j + 1 < len(tt) else s["t1"] + 9)
                if not (a0 - 0.02 <= t < a1): continue
                p = seg(t, a0, a0 + 0.18, eout); pop = 0.86 + 0.14 * back(seg(t, a0, a0 + 0.3, lambda z: z))
                with LAY.role("title"):
                    cv.c.save(); cv.c.translate(490, 372); cv.c.scale(pop, pop); cv.c.translate(-490, -372)
                    WG.title(cv, q["title"], 372, p, q.get("size") or 128, q.get("col") or WHITE, maxw=850); cv.c.restore()
                    if q.get("he"): hebrew(cv, q["he"], 490, 480, 62, (255, 255, 255), p)
        if s.get("src") and not s["i"] == 0: WG.src(cv, s["src"], 1.0, 1290)
        elif s.get("credit") and not (s["i"] == 0 and t < HOOK_END): WG.src(cv, "Photo: " + s["credit"], 1.0, 1290)
        return cv.out()

    FD = 0.14
    def frame(t):
        cur = max([s for s in SC if t >= s["t0"]] or [SC[0]], key=lambda s: s["i"])
        if cur["i"] and t < cur["t0"] + FD and not (cur["kind"] == "map" and SC[cur["i"] - 1]["kind"] == "map"):
            on = LAY.on; LAY.on = False; prev = paint(SC[cur["i"] - 1], t); LAY.on = on      # the layout recorder reads the new scene only
            u = (t - cur["t0"]) / FD; out = cv2.addWeighted(paint(cur, t), u, prev, 1 - u, 0)
        else: out = paint(cur, t)
        if t < HOOK_END + 0.6: out = paste_hook(out.astype(np.float32), hook_img, t + 0.25, HOOK_END + 0.1, HY)
        c2 = Canvas(out)
        with LAY.role("subtitle"):
            CM._draw_subs(c2, CH, t, 1374, 56)
            for txt, h0, h1 in HE:
                if h0 - 0.05 <= t <= h1:
                    al = min(1, (t - (h0 - 0.05)) / 0.1) * min(1, (h1 - t) / 0.1 + 1e-4); s2 = 42; im = hebrew_img(txt, s2, HEG)
                    while im.shape[1] > 800 and s2 > 36: s2 -= 2; im = hebrew_img(txt, s2, HEG)
                    w_ = im.shape[1] + 40; c2.rrect(490 - w_ / 2, 1425, w_, 56, 24, INK, 0.85 * al); c2.image(im, 490, 1453, 1.0, al); lay_img(im, 490, 1453, 1.0, al, txt); break
        return c2.out()

    if os.environ.get("TPL_SNAPS"):
        if os.environ["TPL_SNAPS"] == "scenes": os.environ["TPL_SNAPS"] = ",".join(f"{min(s['t1'], T.END) - 0.2:.2f}" for s in SC)
        for s in SC: log(f"{s['t0']:.2f} {s['kind']} {s.get('title') or ''}")
        log("END", T.END); ts = [float(x) for x in os.environ["TPL_SNAPS"].split(",")]; from multiprocessing.dummy import Pool as TP
        tl = [cv2.resize(frame(x), (360, 640), interpolation=cv2.INTER_AREA) for x in ts]
        while len(tl) % 6: tl.append(np.zeros_like(tl[0]))
        cv2.imwrite(f"{work}/snaps.png", np.vstack([np.hstack(tl[i:i + 6]) for i in range(0, len(tl), 6)])); print("snaps", f"{work}/snaps.png"); return {}
    ev = [(s["t0"] - 0.12, "whoosh", -31) for s in SC[1:]] + [(x, "pop", -27) for s in MS for _, x in s["lit"]] + [(p["t"], "tick", -26) for s in SC for p in s["pins"]]
    for s in SC:
        ev += [(s[k], "ding" if s["kind"] == "people" else "pop", -29) for k in ("a1", "a2", "a3") if k in s and not s.get("towns")]
        if s.get("towns"): ev += [(x, "tick", -30) for x in np.linspace(s["a1"], s["a2"], 16)]
        if s["kind"] == "coin": ev.append((s["t0"], "ding", -26))
        if s["kind"] == "words": ev += [(A(r["at"]), "pop", -27) for r in s["rows"]]
    au = build_mix(S, T, work, ev)
    encode(frame, T.END, f"{work}/mix.m4a", os.path.join(REPO, "out", f"{S['id']}.mp4"), loop=True)
    return dict(audio_mix=au, voice=J["voice"], timing=[(round(l["t0"], 2), l["text"][:50]) for l in T.L])
