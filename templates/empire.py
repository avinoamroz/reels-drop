"""empire: one reel per empire that ruled the land of Israel ("Comment ROME" series, 27 Dec 2026).

It is the journey template (satellite style map, gold paths, stops, year counter, Hebrew + English subtitles, safe layout)
with three more layers, all under the text:
  territory   the empire's land spreads over the map like a tide from its capital, with a bright front, and can drain away
  photos      real photos and paintings, full width, slow push, credit line
  coins       a coin or medal cut out as a disc on a dark ground, that can flip to its other side

data keys on top of journey's:
  territory {name, color, from: [lon, lat], keys: [[at, share 0..1], ...]}   name = a key of LANDS below; borders are approximate
  photos    [{at, until, file, fit: "band"|"cover", focus: [x, y] 0..1, zoom: [from, to], credit, marks: [{at, x, y, r, text}]}]
            file = photos/<file>.jpg; focus = the point of the photo held at the centre; marks x, y, r in photo shares
  coins     [{at, until, file, box: [x, y, r], back: [x, y, r], flips: [at, ...], cy, size, credit}]
            box / back = centre and radius of the two sides in the photo, in pixels
Stops under a photo or a coin need "labels": false. Everything else is described in journey.py.
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
import common as CM
import journey as J

# rough outlines (lon, lat), one ring or a list of rings, at the empire's height, clipped by the real coastline when drawn
LANDS = {
    "rome": [(-6, 49.6), (-5.6, 54.6), (-3.2, 55.0), (-1.3, 55.1), (2.2, 52.8), (4.2, 52.1), (6.1, 51.9), (7.1, 50.8), (8.4, 50.1), (9.6, 49.0),
             (11.3, 48.95), (13.4, 48.6), (16.5, 48.15), (19.0, 47.7), (19.1, 45.6), (21.2, 45.6), (22.4, 47.3), (25.0, 47.6), (26.6, 46.0),
             (28.2, 45.4), (30.0, 45.2), (32.0, 43.2), (36.0, 42.4), (41.5, 41.8), (40.3, 39.6), (38.8, 38.2), (38.6, 36.4), (40.4, 35.1),
             (38.6, 33.6), (37.2, 31.6), (37.4, 29.4), (35.7, 27.8), (34.6, 27.6), (36.0, 24.0), (33.0, 23.9), (31.2, 25.0), (29.6, 27.2),
             (28.6, 29.4), (25.0, 30.2), (20.0, 30.2), (15.0, 30.6), (10.6, 32.0), (8.0, 33.8), (3.0, 34.9), (-2.0, 34.8), (-5.0, 33.8),
             (-7.6, 33.6), (-11.5, 37.0), (-10.8, 44.0), (-5.6, 48.8)],
    "babylon": [(48.6, 29.6), (49.4, 31.0), (47.6, 32.6), (46.0, 33.6), (45.0, 35.0), (43.8, 36.8), (42.0, 37.6), (40.0, 37.8), (37.6, 37.7),
                (36.0, 37.4), (34.6, 37.0), (34.6, 35.6), (33.6, 33.4), (33.6, 31.6), (34.2, 31.25), (34.55, 30.4), (34.9, 29.4), (35.4, 28.2),
                (37.0, 27.2), (38.8, 26.9), (41.0, 28.4), (43.6, 29.4), (46.2, 29.4)],
    "persia": [(58, 25.4), (54, 26.4), (50.5, 28.6), (48.4, 29.6), (46.5, 29.6), (43.0, 30.6), (40.0, 32.0), (37.6, 31.0), (36.0, 29.2), (34.9, 29.2),
               (34.0, 27.2), (35.6, 23.9), (33.0, 23.6), (30.8, 24.6), (29.4, 27.6), (27.6, 29.2), (22.0, 31.0), (20.0, 32.6), (23.0, 33.2),
               (30.0, 32.2), (33.6, 33.6), (32.0, 34.4), (32.0, 35.6), (30.0, 35.8), (26.4, 36.4), (25.8, 39.0), (23.6, 40.6), (22.8, 41.4),
               (25.0, 42.2), (28.2, 43.4), (29.4, 41.4), (33.0, 42.4), (38.0, 41.4), (41.6, 41.8), (45.0, 41.8), (49.6, 41.2), (50.0, 37.4),
               (54.0, 37.6), (58, 40.0)],
    "ottoman": [(16.4, 47.6), (18.6, 48.5), (21.0, 48.5), (23.0, 47.8), (26.6, 48.2), (29.8, 46.6), (34.0, 46.8), (38.6, 47.2), (39.6, 45.2), (41.6, 43.6),
                (43.6, 42.4), (45.0, 40.8), (44.4, 39.2), (45.2, 37.0), (46.0, 34.8), (47.8, 31.6), (48.6, 29.8), (50.4, 26.4), (49.0, 25.4), (47.4, 28.6),
                (44.0, 30.6), (40.6, 31.6), (38.0, 28.4), (40.2, 24.4), (41.8, 20.6), (43.6, 17.6), (45.4, 13.6), (43.0, 12.4), (40.6, 17.0),
                (37.8, 19.4), (36.6, 22.4), (32.0, 22.0), (28.6, 24.4), (24.0, 29.0), (18.0, 28.6), (11.0, 29.8), (8.6, 32.4), (4.0, 33.8),
                (-1.8, 33.8), (-1.8, 35.6), (5.0, 37.4), (11.6, 37.6), (12.4, 34.4), (20.0, 33.4), (30.0, 32.4), (33.2, 33.8), (31.8, 35.0),
                (28.4, 35.6), (23.0, 34.6), (20.4, 37.2), (19.0, 40.6), (18.4, 42.4), (16.0, 43.8), (15.6, 45.6)],
    "assyria": [(48.4, 30.2), (48.6, 31.6), (46.6, 33.6), (46.4, 35.4), (45.0, 36.8), (43.4, 37.8), (40.6, 38.4), (38.0, 38.6), (35.6, 38.2), (33.4, 37.6),
                (32.6, 36.2), (32.2, 35.4), (32.4, 34.4), (33.8, 34.4), (33.8, 32.4), (34.0, 31.4), (34.3, 31.0), (35.3, 30.9), (36.2, 31.2), (36.8, 32.8),
                (38.6, 34.0), (41.0, 34.0), (43.6, 32.0), (46.0, 30.2)],
    "greece": [(19.4, 41.6), (22.6, 42.6), (28.2, 43.8), (30.0, 41.6), (35.0, 41.9), (38.6, 40.2), (42.0, 39.6), (45.6, 39.8), (49.0, 38.0), (52.0, 36.8),
               (58, 38.4), (58, 25.4), (54, 26.4), (50.5, 28.6), (48.2, 29.8), (44.6, 30.6), (41.0, 33.2), (38.2, 32.4), (36.4, 29.6), (34.9, 28.6),
               (34.0, 26.8), (33.0, 23.8), (31.2, 24.6), (29.6, 27.8), (25.0, 29.4), (25.0, 32.2), (30.0, 32.2), (33.2, 33.8), (31.8, 35.0), (28.4, 35.4),
               (23.0, 34.6), (20.6, 37.2)],
    "caliphate": [(-9.8, 38.8), (-9.4, 42.0), (-4.0, 42.6), (0.6, 42.6), (3.2, 43.4), (3.6, 41.8), (0.4, 38.8), (-1.8, 36.6), (5.0, 37.6), (11.6, 37.8),
                  (12.0, 34.0), (20.0, 33.2), (30.0, 32.2), (33.6, 33.8), (35.0, 36.4), (37.4, 37.6), (41.0, 39.4), (44.0, 41.4), (48.0, 42.4), (50.0, 38.0),
                  (54.0, 37.8), (58, 39.6), (58, 16.0), (52.0, 14.6), (43.4, 12.2), (39.0, 20.6), (35.4, 27.0), (36.0, 23.6), (32.0, 23.6), (28.0, 27.6),
                  (18.0, 29.4), (8.0, 32.6), (-2.0, 32.6), (-9.0, 29.4), (-10.6, 31.8)],
    # about 565 CE, after Justinian: Balkans, Anatolia, Levant, Egypt, North Africa, Italy
    "byzantium": [(13.0, 45.8), (15.0, 44.6), (19.0, 44.8), (24.0, 43.8), (28.4, 44.6), (32.0, 43.0), (36.0, 42.4), (41.4, 41.6), (41.0, 39.6), (41.4, 37.4),
                  (39.6, 36.2), (38.6, 34.6), (36.8, 33.2), (36.6, 31.2), (35.4, 29.4), (34.2, 27.6), (35.6, 24.0), (33.0, 24.0), (30.6, 25.0), (29.0, 29.0),
                  (24.0, 30.6), (19.0, 30.0), (14.0, 31.8), (10.0, 33.4), (4.0, 35.2), (4.4, 37.4), (8.0, 41.6), (8.6, 44.6), (11.0, 45.6)],
    # about 1300: Egypt, the Levant, Hejaz
    "mamluk": [(24.9, 32.2), (30.0, 32.2), (33.4, 32.2), (34.6, 34.6), (35.4, 36.4), (37.0, 37.4), (38.8, 37.0), (39.6, 35.2), (37.8, 32.6), (36.8, 30.0),
               (37.6, 27.6), (40.0, 24.0), (40.8, 21.0), (39.0, 20.6), (36.6, 24.6), (34.8, 27.4), (35.6, 23.4), (32.6, 22.6), (29.6, 24.0), (28.0, 28.4), (25.0, 29.2)],
    # Kingdom of Jerusalem at its widest, about 1170
    "crusader": [(34.2, 31.2), (34.9, 32.6), (35.0, 33.4), (35.4, 34.0), (35.75, 33.7), (35.75, 33.1), (35.85, 32.6), (35.75, 32.0), (35.95, 31.2), (35.8, 30.4),
                 (35.3, 29.5), (34.9, 29.5), (34.7, 30.3), (34.3, 30.9)],
    # Britain and the lands around it that it held or ran in the 1920s: British Isles; Gibraltar and Malta; Cyprus, Egypt, Sudan, the Mandate lands, Iraq, the Gulf
    "britain": [[(-9.0, 50.0), (-5.8, 49.7), (1.9, 50.8), (2.2, 53.0), (-1.0, 56.0), (-0.6, 61.0), (-4.0, 59.4), (-8.6, 58.0), (-11.0, 53.0)],
                [(14.0, 35.7), (14.7, 35.7), (14.7, 35.7), (14.4, 36.2), (14.1, 36.1)],
                [(24.9, 31.9), (25.0, 22.0), (24.0, 19.6), (23.8, 15.6), (22.0, 13.0), (24.0, 8.6), (31.0, 3.6), (34.6, 4.6), (34.0, 9.6), (36.4, 14.0),
                 (38.6, 18.0), (36.4, 22.2), (34.9, 27.6), (35.0, 29.3), (36.2, 29.2), (38.0, 30.6), (39.2, 32.2), (44.6, 29.3), (48.6, 28.6),
                 (48.7, 30.2), (47.6, 32.0), (45.6, 34.4), (46.2, 35.6), (44.8, 37.2), (42.4, 37.1), (41.2, 34.6), (38.8, 33.4), (36.8, 32.4),
                 (35.75, 32.75), (35.65, 33.25), (35.1, 33.1), (34.6, 33.4), (34.8, 35.8), (32.0, 35.3), (32.0, 34.3), (33.6, 33.0), (30.0, 32.0)]],
}
CFG = {}


class EmpireGeo(J.Geo):
    def __init__(s):
        super().__init__(); s.t = 0.0
        T = CFG.get("territory")
        if T: s.make_land(T)

    def make_land(s, T):
        """on journey's geo texture grid: the empire's area (land only) and each texel's share of the way from the capital"""
        h, w = J.TEX.shape[:2]
        def px(p): return np.round(np.stack([(p[:, 0] - J.TX0) / J.TRES, (J.TY1 - p[:, 1]) / J.TRES], 1) * 16).astype(np.int32)
        land = np.zeros((h, w), np.uint8)
        for code, rings in s.m.world.items():
            src = rings if code in ("ISR", "PSE") else s.shape[code]
            cv2.fillPoly(land, [px(r) for r, _ in src], 255, cv2.LINE_8, 4)
        for rr in (s.m.sinai, s.m.golan, s.m.isr, s.m.terr): cv2.fillPoly(land, [px(r) for r, _ in rr], 255, cv2.LINE_8, 4)
        area = np.zeros((h, w), np.uint8); rings = LANDS[T["name"]]; rings = rings if isinstance(rings[0], list) else [rings]
        cv2.fillPoly(area, [px(np.array(r, float)) for r in rings], 255, cv2.LINE_AA, 4)
        area = cv2.bitwise_and(cv2.GaussianBlur(area, (0, 0), 5), land)
        lat = J.TY1 - (np.arange(h, dtype=np.float32)[:, None] + 0.5) * J.TRES; lon = J.TX0 + (np.arange(w, dtype=np.float32)[None, :] + 0.5) * J.TRES
        c = math.cos(math.radians(T["from"][1]))
        d = np.sqrt(((lon - T["from"][0]) * c) ** 2 + (lat - T["from"][1]) ** 2)
        d = d + J._fbm(h, w, 33, 260, 4) * 2.2                                     # an uneven, living front
        lim = d[area > 128]; d = (d - lim.min()) / (lim.max() - lim.min() + 1e-6)
        s.area, s.dist = area, np.clip(d * 200 + 20, 0, 255).astype(np.uint8)       # share u -> 20 + 200 u
        s.keys = [(CFG["A"](a), float(v)) for a, v in T["keys"]]; s.color = np.array(mt.hexc(T["color"]), np.float32)

    def share(s, t):
        k = s.keys
        if t <= k[0][0]: return k[0][1]
        for (a0, v0), (a1, v1) in zip(k, k[1:]):
            if t < a1: return v0 + (v1 - v0) * ease((t - a0) / max(0.05, a1 - a0))
        return k[-1][1]

    def territory(s, img, M):
        u = s.share(s.t)
        if u <= 0: return img
        Tg = np.array([[J.TRES, 0, J.TX0], [0, -J.TRES, J.TY1], [0, 0, 1.0]]); A = (M @ Tg)[:2].astype(np.float32)
        ar = cv2.warpAffine(s.area, A, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255
        di = (cv2.warpAffine(s.dist, A, (W, H), flags=cv2.INTER_LINEAR, borderValue=255).astype(np.float32) - 20) / 200
        reach = u * 1.12 - 0.04
        on = np.clip((reach - di) / 0.03, 0, 1) * ar
        front = np.exp(-((reach - di) / 0.022) ** 2) * ar * (1.0 if 0.01 < u < 0.99 else 0.0)
        edge = np.abs(cv2.Sobel(ar, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(cv2.Sobel(ar, cv2.CV_32F, 0, 1, ksize=3))
        a = (0.52 * on)[..., None]
        shade = SHADE_OF()
        out = img * (1 - a) + (s.color * 0.72 + img * 0.55) * a
        lit = np.clip(front * 0.95 + np.clip(edge, 0, 1) * 0.55 * on, 0, 1)[..., None]
        return np.clip(out + (s.color * 0.6 + 100) * lit * shade, 0, 255)

    def render(s, cam):
        t = s.t; full = max([layer_a(p, t) for p in CFG["photos"] + CFG["coins"]] or [0.0])
        if full < 0.999:
            img, M = super().render(cam)
            if CFG.get("territory"): img = s.territory(img, M)
        else: img, M = np.zeros((H, W, 3), np.float32), s.view(cam)
        for p in CFG["photos"]:
            a = layer_a(p, t)
            if a > 0.003: img = img * (1 - a) + photo_frame(p, t) * a
        for p in CFG["coins"]:
            a = layer_a(p, t)
            if a > 0.003: img = img * (1 - a) + coin_frame(p, t) * a
        if full > 0.4: M = M.copy(); M[0, 2] -= 9000                                  # pins and paths belong to the map only
        return img, M


def SHADE_OF(): return J.SHADE


def layer_a(p, t):
    if p["t0"] <= 0.01: return 1.0 - seg(t, p["t1"] - 0.3, p["t1"])
    if p["t1"] >= CFG["END"] - 0.01: return seg(t, p["t0"] - 0.15, p["t0"] + 0.2)
    return min(seg(t, p["t0"] - 0.15, p["t0"] + 0.2), 1 - seg(t, p["t1"] - 0.15, p["t1"] + 0.2))


_IM = {}
def load(name):
    if name not in _IM:
        im = cv2.imread(os.path.join(REPO, "photos", name + ".jpg"))
        if im is None: raise SystemExit(f"photo missing: photos/{name}.jpg")
        _IM[name] = im
    return _IM[name]


def backdrop(name):
    """the photo itself, blurred and dark, as the ground behind a band or a coin (cached)"""
    k = ("bg", name)
    if k not in _IM:
        im = load(name); h, w = im.shape[:2]; sc = max(270 / w, 480 / h); sm = cv2.resize(im, (int(w * sc) + 1, int(h * sc) + 1), interpolation=cv2.INTER_AREA)
        y, x = (sm.shape[0] - 480) // 2, (sm.shape[1] - 270) // 2; sm = cv2.GaussianBlur(sm[y:y + 480, x:x + 270], (0, 0), 14)
        bg = cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        _IM[k] = bg * 0.30 + np.array([48, 23, 11], np.float32) * 0.45
    return _IM[k]


def photo_frame(p, t):
    im = load(p["file"]); h, w = im.shape[:2]; band = p.get("fit", "band") == "band"
    bw, bh = W, (p.get("h", 640) if band else H); cy = p.get("cy", 890) if band else H / 2
    u = np.clip((t - p["t0"]) / max(0.1, p["t1"] - p["t0"]), 0, 1); z0, z1 = p.get("zoom", [1.0, 1.08])
    sc = max(bw / w, bh / h) * (z0 + (z1 - z0) * u)
    fx, fy = p.get("focus", [0.5, 0.5]); f1 = p.get("focus_to", [fx, fy]); e = ease(u); fx, fy = fx + (f1[0] - fx) * e, fy + (f1[1] - fy) * e
    cx = min(max(fx * w, bw / 2 / sc), w - bw / 2 / sc); cyy = min(max(fy * h, bh / 2 / sc), h - bh / 2 / sc)
    A = np.array([[sc, 0, W / 2 - cx * sc], [0, sc, cy - cyy * sc]], np.float32)
    lay = cv2.warpAffine(im, A, (W, H), flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    if band:
        yy = np.arange(H, dtype=np.float32)[:, None, None]; m = np.clip((bh / 2 - np.abs(yy - cy)) / 46 + 0.5, 0, 1)      # soft top and bottom
        out = backdrop(p["file"]) * (1 - m) + lay * m
    else:                                                                            # darker behind the title
        yy = np.arange(H, dtype=np.float32)[:, None, None]; out = lay * J.SHADE * (1 - 0.5 * np.exp(-((yy - 490) / 150) ** 2))
        if p.get("credit"): out = out * (1 - 0.55 * np.exp(-((yy - p.get("credit_y", 1262) + 8) / 46) ** 2))      # and behind the credit
    c = Canvas(out)
    for m_ in p.get("marks", []):
        a = win(t, m_["t0"], m_.get("t1", p["t1"]), 0.25, 0.25)
        if a <= 0.01: continue
        x, y = m_["x"] * w * sc + A[0, 2], m_["y"] * h * sc + A[1, 2]; r = m_["r"] * w * sc * (1.25 - 0.25 * eout((t - m_["t0"]) / 0.4))
        c.c.new_path(); c.c.arc(x, y, r, 0, 2 * math.pi); c.col(m_.get("color", J.GOLD), a); c.c.set_line_width(9); c.c.stroke()
    if p.get("credit"):
        with LAY.role("credit"): c.text(p["credit"], CXS(), p.get("credit_y", 1262), 36, "#DDE3EC", layer_a(p, t), bold=False, maxw=840)
    return c.out().astype(np.float32)


def disc(name, box):
    k = ("disc", name, tuple(box))
    if k not in _IM:
        im = load(name); x, y, r = box; n = 860; sc = n / (2.0 * r)
        A = np.array([[sc, 0, n / 2 - x * sc], [0, sc, n / 2 - y * sc]], np.float32)
        d = cv2.warpAffine(im, A, (n, n), flags=cv2.INTER_LANCZOS4 if sc > 1 else cv2.INTER_AREA).astype(np.float32)
        d = np.clip(d + (d - cv2.GaussianBlur(d, (0, 0), 3)) * 0.5, 0, 255)
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float32); rr = np.hypot(xx - n / 2, yy - n / 2)
        _IM[k] = (d, np.clip((n / 2 - 5 - rr) / 3, 0, 1))
    return _IM[k]


def coin_ground():
    """a deep glow in the empire's own colour, so the metal stands out (cached)"""
    if "ground" not in _IM:
        c = mt.hexc(CFG["territory"]["color"]) if CFG.get("territory") else np.array([60, 110, 170], np.float32)
        y, x = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4; d = np.clip(np.hypot(x - CXS(), (y - 912) * 0.8) / 980, 0, 1)[..., None]
        _IM["ground"] = cv2.resize(np.asarray(c, np.float32) * (0.62 * (1 - d) ** 1.4 + 0.07) + np.array([14, 6, 4], np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    return _IM["ground"]


def coin_frame(p, t):
    out = coin_ground().copy(); cy, size = p.get("cy", 916), p.get("size", 616)
    n = sum(1 for f in p["fl"] if t >= f + 0.25); sq = 1.0
    for f in p["fl"]:
        if f <= t < f + 0.5: sq = max(0.03, abs(math.cos(math.pi * (t - f) / 0.5)))
    d, m = disc(p["file"], p["box"] if n % 2 == 0 else p.get("back", p["box"]))
    sz = size * (1 + 0.012 * max(0.0, t - p["t0"])); s0 = sz / 860
    A = np.array([[s0 * sq, 0, CXS() - 430 * s0 * sq], [0, s0, cy - 430 * s0]], np.float32)
    lay = cv2.warpAffine(d, A, (W, H), flags=cv2.INTER_AREA); al = cv2.warpAffine(m, A, (W, H))[..., None]
    q = cv2.resize(al, (W // 4, H // 4)); sh = cv2.resize(cv2.GaussianBlur(np.roll(q, 9, 0), (0, 0), 12), (W, H))[..., None]
    out *= 1 - 0.65 * sh
    gx = np.arange(W, dtype=np.float32)[None, :, None] + np.arange(H, dtype=np.float32)[:, None, None] * 0.35               # a light passing over the metal
    pos = -200 + ((t - p["t0"]) * 520) % 2600
    lay = lay * (1 + 0.45 * np.exp(-((gx - pos) / 90) ** 2))
    out = out * (1 - al) + np.clip(lay, 0, 255) * al
    if p.get("credit"):
        c = Canvas(out)
        with LAY.role("credit"): c.text(p["credit"], CXS(), p.get("credit_y", 1268), 36, "#C9D6EA", layer_a(p, t), bold=False, maxw=840)
        out = c.out().astype(np.float32)
    return out


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S)
    T = Timing(build_voice(S, work), D.get("tail", 0.75)); A = T.at
    CFG.clear(); CFG.update(A=A, END=T.END, territory=D.get("territory"), photos=[], coins=[])
    for key in ("photos", "coins"):
        for p in D.get(key, []):
            p = dict(p, t0=A(p["at"]), t1=A(p["until"]))
            p["marks"] = [dict(m, t0=A(m["at"]), **({"t1": A(m["until"])} if m.get("until") else {})) for m in p.get("marks", [])]
            p["fl"] = [A(f) for f in p.get("flips", [])]; CFG[key].append(p)
    J.Geo = EmpireGeo
    return J.run(S)
