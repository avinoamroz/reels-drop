"""journey: cinematic map journey, the look of "History of Israel since Genesis, Part 1" (Noam's best reel by average
watch time, 17 Oct 2026; remade 16 Dec 2026 as genesis_p1_v2, sibling jewish_journey_exile).

Look: dark satellite style map (procedural relief texture anchored to the ground, dark sea with a coastal glow, rivers,
faint modern borders), the whole land of Israel tinted gold with Judea and Samaria (West Bank) and Gaza a slightly
different gold and the Green Line in green. A glowing gold path flies from stop to stop while the camera follows (zoom
out on long flights). Each stop: pin, icon (emoji) at the spot, big gold title + Hebrew under it (top), English caption
+ gold Hebrew line + a reference pill (verse or source) at the bottom. Year counter top right (CE/BCE, rolls between
stops) with the Hebrew year under it. Optional top-left note pill ("According to the Bible"), optional series progress
bar (Part 1 of 3), time-jump banners, full-screen dated cards (dim map, no imagery), end cards from the lines' "screen"
fields, burned-in subtitles, hook card at frame 0 with the voice from 0.0 s, loop back to frame 0.
Modern map labels (Israel, Gaza, Judea and Samaria (West Bank), Egypt, Jordan, Lebanon, Syria, Mediterranean Sea ...)
are placed automatically at each stop: 40 px, white with a shadow, inside the map band (y 640 to 1030), never on another
label, the title, the caption or the pin; a label that cannot sit on its spot gets a short leader line.

Safe layout (14 Dec rules) is on: all text inside x 60 to 920, y 250 to 1500, layout check enforced.

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  cam0      [lon, lat, k]  frame-0 view (k = px per degree of latitude); slow drift until the first flight
  map_style "holo" (dark blue, cyan glow) | "parchment" (antique paper map, ink text, crimson route); default: dark satellite
  focus     [x, y] screen point the camera centres on (default [490, 860])
  stops     [{at, lon, lat, title, he, icon, flag, cap, cap_he, ref, ref_he, cam, via, from, fly, until, silent,
              branches, icon_dx, icon_dy, labels}]
            at       when the stop's title/caption appear (the camera lands about then)
            fly      anchor where the flight + path draw starts (default at - 1.3); it ends at `at` + 0.15
            cam      [lon, lat, k] view for the stop (default [lon, lat, 90]); null with silent keeps the camera
            via      waypoints [[lon, lat], ...] between the previous stop (or `from`) and this one (smoothed)
            from     [lon, lat] start of this stop's path (default: the previous stop with a path)
            branches [[[lon, lat], ...], ...] extra gold paths drawn during the flight (a people scattering)
            silent   true: path/camera only, the previous stop's title and caption stay
            nopath   true: no path to this stop (same place, new title)
            labels   false: no modern map labels at this stop
            flag     ISO2 code drawn as the icon instead of an emoji
  years     [{at, year, he, label}]  year counter (year < 0 = BCE); he = Hebrew year text (shown under it)
  years_until anchor where the year counter fades out (default: first end card)
  note      {text, he, at, until}  small gold pill top left (e.g. "According to the Bible" / "לפי התנ\"ך")
  progress  {steps: [[en, he], ...], lit: 1, part, of, he, show: [[at, until], ...], next_at}  series bar at the top
  banners   [{at, until, text, he}]  time-jump ribbon in the map band ("Two generations later")
  cards     [{at, until, title, he, lines: [{text, he, size}], src}]  full-screen dated card over a dimmed map
  labels    [{text, lon, lat, kmin, kmax, prio}]  replaces the default modern labels ("|" = two lines)
  photos    [{at, until, src, credit, focus: [fx, fy]}]  real photo card in the map band (y 640 to 1190, slow push in), credit
            on the photo; the map dims behind it and its labels, pins and icons hide
  fires     [{at, lon, lat, until, fake, size}]  a flame that lights at `at` and keeps burning (fake: red ring)
  end_cams  [{at, cam, dur}]  extra camera moves (e.g. back to cam0 for the loop)
  golan     true: the Golan is tinted like the rest of the land of Israel, the Dead Sea and the Sea of Galilee stay blue (default false)
  old_paths {at, a}  paths and branches that started before `at` dim to alpha a, so the new ones stand out
  path_fade [at, until]  the gold path fades out (for the loop back to frame 0)
  (spec)    "layout": {"center": true} puts all text and photos on the true middle of the canvas (x 160 to 920)
  hook_y    hook card centre (default 800)
lines[i].screen / screen_he   end cards (part 2, follow line, DEBUNK / IDEA): dark panel at y 800, map labels hidden
"""
import os, sys, math, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import common as CM

GOLD, GOLD_D, GOLD_HE = "#FFCD50", "#C99A2E", "#F2C14E"
LABC = "#E6EAF0"
FOCUS = (490.0, 860.0)
BAND = (640.0, 1030.0)                      # map label band (between the title block and the caption block)

# ------------------------------------------------------------------ terrain texture (geo anchored)
TX0, TX1, TY0, TY1, TRES = -18.0, 58.0, 2.0, 62.0, 0.015     # lon0, lon1, lat0, lat1, degrees per texel
DRES = 0.0028                                                   # fine detail tile, degrees per texel (wraps)
RIVERS = {
    "nile": [(32.90, 24.10), (32.85, 25.10), (32.65, 25.70), (32.75, 26.15), (32.20, 26.55), (31.75, 26.95), (31.20, 27.20), (30.85, 27.80),
             (30.75, 28.10), (30.90, 28.70), (31.10, 29.20), (31.25, 30.05)],
    "rosetta": [(31.25, 30.05), (31.00, 30.55), (30.70, 30.95), (30.42, 31.45)],
    "damietta": [(31.25, 30.05), (31.30, 30.55), (31.45, 30.95), (31.82, 31.50)],
    "euphrates": [(38.75, 38.80), (38.60, 38.20), (38.10, 37.60), (37.98, 37.03), (38.05, 36.45), (39.00, 35.95), (40.14, 35.33), (40.92, 34.45),
                  (41.95, 34.35), (42.35, 34.13), (43.30, 33.42), (43.78, 33.35), (44.30, 32.80), (44.42, 32.54), (44.90, 31.95),
                  (45.80, 31.30), (46.26, 31.05), (47.43, 31.00), (47.80, 30.50), (48.50, 29.95)],
    "tigris": [(40.22, 37.91), (41.20, 37.80), (42.18, 37.33), (43.13, 36.34), (43.40, 35.50), (43.68, 34.60), (43.87, 34.20), (44.37, 33.31),
               (45.00, 32.95), (45.82, 32.50), (46.60, 32.10), (47.15, 31.84), (47.43, 31.00)],
    "jordan": [(35.62, 33.20), (35.60, 32.90), (35.57, 32.70), (35.57, 32.45), (35.55, 32.20), (35.55, 31.95), (35.55, 31.78)],
}
LAKES = [[(35.48, 31.77), (35.58, 31.76), (35.61, 31.50), (35.55, 31.30), (35.47, 31.08), (35.40, 31.20), (35.43, 31.50)],      # Dead Sea
         [(35.52, 32.89), (35.62, 32.88), (35.65, 32.76), (35.60, 32.70), (35.55, 32.72), (35.50, 32.81)]]                         # Sea of Galilee

DEF_LABELS = [
    dict(text="ISRAEL", lon=34.85, lat=30.95, kmin=60, prio=1),
    dict(text="GAZA", lon=34.40, lat=31.45, kmin=70, prio=2),
    dict(text="JUDEA AND|SAMARIA|(WEST BANK)", lon=35.27, lat=32.05, kmin=70, prio=0, dirs=[0, -30, 30, -60, 60, 180, -150, 150, -90, 90], radii=(85, 135, 190, 250)),
    dict(text="JORDAN", lon=36.55, lat=31.00, kmin=45, prio=4),
    dict(text="EGYPT", lon=33.60, lat=30.20, kmin=85, prio=5),
    dict(text="EGYPT", lon=30.40, lat=27.00, kmin=20, kmax=85, prio=5),
    dict(text="LEBANON", lon=35.90, lat=33.85, kmin=60, prio=6),
    dict(text="SYRIA", lon=36.90, lat=33.20, kmin=95, prio=7),
    dict(text="SYRIA", lon=38.30, lat=35.00, kmin=30, kmax=95, prio=7),
    dict(text="MEDITERRANEAN|SEA", lon=32.65, lat=32.90, kmin=85, prio=3),
    dict(text="MEDITERRANEAN SEA", lon=18.00, lat=35.00, kmin=15, kmax=85, prio=8),
    dict(text="IRAQ", lon=43.60, lat=33.00, kmin=30, kmax=140, prio=9),
    dict(text="TURKEY", lon=35.00, lat=39.00, kmin=25, kmax=110, prio=10),
    dict(text="SPAIN", lon=-3.70, lat=40.20, kmin=15, prio=11),
    dict(text="ITALY", lon=12.80, lat=42.60, kmin=15, prio=12),
    dict(text="GREECE", lon=22.00, lat=39.40, kmin=20, prio=13),
    dict(text="POLAND", lon=19.40, lat=52.10, kmin=20, prio=14),
    dict(text="UKRAINE", lon=31.50, lat=49.20, kmin=20, prio=15),
    dict(text="MOROCCO", lon=-6.20, lat=31.80, kmin=20, prio=16),
]


def he_sync_times(words, parts, line_no=0):
    """start time of every Hebrew subtitle part, matched to the English words sentence by sentence
    (both sides must have the same number of sentences; a part that starts mid-sentence is placed by its share of the letters)"""
    end = re.compile(r"[.?!:]$")
    en = [[]]                                                # English sentences, as lists of words
    for w in words:
        en[-1].append(w)
        if end.search(w["w"]): en.append([])
    en = [x for x in en if x]
    he = [[]]                                                # Hebrew sentences, as lists of (part index, word)
    for j, p_ in enumerate(parts):
        for w in p_.split():
            he[-1].append((j, w))
            if end.search(w): he.append([])
    he = [x for x in he if x]
    if len(en) != len(he): raise ValueError(f"he_sync, line {line_no}: {len(en)} English sentences, {len(he)} Hebrew: {parts}")
    out = {}
    for es, hs in zip(en, he):
        tot = sum(len(w) for _, w in hs); pos = 0
        for j, w in hs:
            if j not in out: out[j] = es[min(len(es) - 1, round(pos / tot * len(es)))]["t0"]
            pos += len(w)
    return [out[j] for j in range(len(parts))]


def _fbm(h, w, seed, base, octaves=6, gain=0.55):
    rng = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = max(3, int(h / base * 2 ** o)), max(3, int(w / base * 2 ** o))
        n = rng.standard_normal((gh, gw)).astype(np.float32)
        acc += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp; tot += amp; amp *= gain
    return acc / tot


def _hexf(h): return mt.hexc(h).astype(np.float32)


def build_texture():
    """dark 'satellite' land colour (BGR float32) on the geo grid: relief shading, deserts, green river valleys"""
    w, h = int((TX1 - TX0) / TRES), int((TY1 - TY0) / TRES)
    lat = TY1 - (np.arange(h, dtype=np.float32)[:, None] + 0.5) * TRES
    lon = TX0 + (np.arange(w, dtype=np.float32)[None, :] + 0.5) * TRES
    mtn = np.clip((_fbm(h, w, 15, 40, 3) - 0.05) * 2.2, 0, 1) ** 1.5          # mountain belts, plains elsewhere
    hgt = _fbm(h, w, 11, 160, 7) * (0.25 + 0.75 * mtn) + 0.5 * np.abs(_fbm(h, w, 12, 70, 5)) * mtn
    gx = cv2.Sobel(hgt, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(hgt, cv2.CV_32F, 0, 1, ksize=3)
    shade = np.clip(0.86 + (-gx * 0.7 + gy * 0.7) * 3.2, 0.45, 1.25)
    moist = _fbm(h, w, 13, 160, 5) * 0.35
    arid = np.clip((37.5 - lat) / 6.0, 0, 1) * np.clip((lon + 10) / 14.0, 0.35, 1)      # dry south and east, greener Europe
    arid = np.clip(arid - moist + 0.1 * (lon > 34) * (lat < 33.5) * (lat > 31.0) * (lon < 36.0) * -1.0, 0, 1)
    veg = np.zeros((h, w), np.uint8)
    for pts in RIVERS.values():
        p = np.array([[(x - TX0) / TRES, (TY1 - y) / TRES] for x, y in pts], np.int32)
        cv2.polylines(veg, [p], False, 255, max(2, int(0.22 / TRES)), cv2.LINE_AA)
    veg = cv2.GaussianBlur(veg.astype(np.float32) / 255, (0, 0), 0.12 / TRES)
    arid = np.clip(arid - veg * 1.4, 0, 1)
    sand, rock, green = _hexf("8A7253"), _hexf("5E5A52"), _hexf("47553C")
    rockmix = np.clip(0.5 + _fbm(h, w, 14, 120, 4) * 0.9, 0, 1)
    dry = sand * (1 - rockmix[..., None] * 0.55) + rock * (rockmix[..., None] * 0.55)
    col = dry * arid[..., None] + green * (1 - arid[..., None])
    col = col * shade[..., None] * (0.50 + 0.08 * mtn[..., None])
    return np.clip(col, 0, 255).astype(np.uint8)


def build_detail():
    d = _fbm(1024, 1024, 21, 64, 5)
    d = (d - d.mean()) / (d.std() + 1e-6)
    return np.clip(128 + d * 40, 0, 255).astype(np.uint8)


TEX = build_texture(); DET = build_detail()
TEX_AVG = tuple(float(x) for x in TEX[::40, ::40].reshape(-1, 3).mean(0))
SEA_DEEP, SEA_SHALLOW = _hexf("07101C"), _hexf("16304A")
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - 0.5 * np.clip(((_xx - W / 2) / (W * 0.75)) ** 2 + ((_yy - H * 0.47) / (H * 0.66)) ** 2, 0, 1))[..., None].astype(np.float32)
SHADE = (1 - 0.45 * np.clip(1 - _yy / 620, 0, 1) ** 1.4 - 0.55 * np.clip((_yy - 1020) / 520, 0, 1) ** 1.2)[..., None].astype(np.float32)
SEAN = (cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, (H // 4, W // 4)).astype(np.float32), (0, 0), 3) * 6)
SEAN = cv2.resize(SEAN, (W, H))[..., None]
del _yy, _xx


class Geo:
    def __init__(s):
        s.m = MapR()
        def bb(rs): return (min(b[0] for _, b in rs), min(b[1] for _, b in rs), max(b[2] for _, b in rs), max(b[3] for _, b in rs))
        s.shape = {}
        for code, w_ in s.m.world.items():          # the "local" detail shapes are clipped at a box (Italy, Libya ...): use them only when whole
            l_ = s.m.local.get(code)
            s.shape[code] = l_ if l_ and max(abs(a - b) for a, b in zip(bb(l_), bb(w_))) < 0.3 else w_
    def view(s, cam):
        lon, lat, k = cam
        return mt.View((lon, lat), FOCUS, k, 0.0, math.cos(math.radians(lat))).M()
    def render(s, cam):
        """cam (lon, lat, k) -> (float32 BGR frame, M)"""
        M = s.view(cam); inv = np.linalg.inv(M)
        c = mt.apply(inv, np.array([[-40, -40], [W + 40, -40], [-40, H + 40], [W + 40, H + 40]], float))
        vb = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
        k = cam[2]
        # land colour: the geo texture through the view (texel -> geo -> screen)
        Tg = np.array([[TRES, 0, TX0], [0, -TRES, TY1], [0, 0, 1.0]])
        land = cv2.warpAffine(TEX, (M @ Tg)[:2].astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=TEX_AVG).astype(np.float32)
        Td = np.array([[DRES, 0, 0], [0, -DRES, 0], [0, 0, 1.0]])
        det = cv2.warpAffine(DET, (M @ Td)[:2].astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
        damp = min(1.0, max(0.0, (k - 25) / 90))                     # fine relief only when close
        land *= (1 + (det[..., None] - 128) / 128 * 0.22 * damp)
        mask = np.zeros((H, W), np.uint8); one = np.array([255.0])
        for code, rings in s.m.world.items():
            if code in ("ISR", "PSE"): continue
            mt.fill(mask, M, s.shape[code], one, 1.0, vb)
        for r in (s.m.sinai, s.m.golan, s.m.isr, s.m.terr): mt.fill(mask, M, r, one, 1.0, vb)
        lakes = [(np.array(p, float), (min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p))) for p in LAKES]
        mt.fill(mask, M, lakes, np.array([0.0]), 1.0, vb)
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
        glow = np.exp(-dist / 55.0)[..., None]
        sea = SEA_DEEP * (1 - glow * 0.75) + SEA_SHALLOW * glow * 0.75 + SEAN
        m = (mask.astype(np.float32) / 255)[..., None]
        img = sea * (1 - m) + land * m
        cv = np.clip(img, 0, 255).astype(np.uint8)
        lw = max(1.0, min(k / 80, 2.0))
        # coast + faint modern borders
        polys = []
        for code in s.m.world:
            if code in ("ISR", "PSE"): continue
            for r, (x0, y0, x1, y1) in s.shape[code]:
                if x1 < vb[0] or x0 > vb[2] or y1 < vb[1] or y0 > vb[3]: continue
                p = mt.apply(M, r)
                if np.ptp(p[:, 0]) < 2 and np.ptp(p[:, 1]) < 2: continue
                polys.append(np.round(p * mt.SC).astype(np.int32))
        if polys:
            lay = cv.copy(); cv2.polylines(lay, polys, True, (207, 194, 185), max(1, int(round(lw))), cv2.LINE_AA, mt.SS)
            cv2.addWeighted(lay, 0.18, cv, 0.82, 0, cv)
        # rivers
        for name, pts in RIVERS.items():
            p = np.round(mt.apply(M, np.array(pts, float)) * mt.SC).astype(np.int32)
            cv2.polylines(cv, [p], False, (150, 120, 80), max(1, int(round(min(4.0, k / 45)))), cv2.LINE_AA, mt.SS)
        # the whole land of Israel: gold tint, Judea and Samaria (West Bank) + Gaza a different gold, Green Line green
        if getattr(s, "gol", False): mt.fill(cv, M, s.m.golan, _hexf("E2B13E"), 0.42, vb, outline=_hexf("FFD877"), lw=max(1.5, min(k / 60, 3)), oalpha=0.75)
        mt.fill(cv, M, s.m.isr, _hexf("E2B13E"), 0.42, vb, outline=_hexf("FFD877"), lw=max(1.5, min(k / 60, 3)), oalpha=0.75)
        mt.fill(cv, M, s.m.terr, _hexf("A8803A"), 0.36, vb, outline=_hexf("3FBF7F"), lw=max(2.0, min(k / 40, 4.5)), oalpha=0.95)
        if getattr(s, "gol", False): mt.fill(cv, M, lakes, _hexf("2E7FB0"), 0.9, vb)
        out = cv.astype(np.float32) * VIG * SHADE
        return out, M


class HoloGeo(Geo):
    """map_style "holo" (16 Dec 2026, bible_map_p1): the core/holo.py look (dark blue ocean, lon/lat grid, navy land, cyan glow,
    scanlines) for ancient journeys: the COAST glows full, modern borders only faintly (D["borders"], default 0.3), ancient
    rivers and the Dead Sea / Sea of Galilee in dim cyan, the whole land of Israel in the holo sky shade with Judea and
    Samaria (West Bank) and Gaza a slightly different shade and the Green Line in green."""
    def __init__(s, borders=0.3):
        super().__init__()
        import holo as HO
        s.HO = HO; s.borders = float(borders); s.t = 0.0
    def render(s, cam):
        HO = s.HO
        lon, lat, k = cam
        v = mt.View((lon, lat), FOCUS, k, 0.0, math.cos(math.radians(lat))); M = v.M(); inv = np.linalg.inv(M)
        c = mt.apply(inv, np.array([[-60, -60], [W + 60, -60], [-60, H + 60], [W + 60, H + 60]], float))
        vb = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
        g = (np.arange(H, dtype=np.float32) / H)[:, None, None]
        cv = (HO.OCEAN0 * (1 - g) + HO.OCEAN1 * g).repeat(W, 1).astype(np.uint8)
        grid = np.zeros_like(cv)
        for gl in range(-180, 181, 5):
            x = int(round(mt.apply(M, np.array([[gl, 0.0]]))[0, 0] * mt.SC))
            cv2.line(grid, (x, -10), (x, (H + 10) * mt.SC), HO.CYAN.tolist(), 1, cv2.LINE_AA, mt.SS)
        for gl in range(-80, 81, 5):
            y = int(round(mt.apply(M, np.array([[0.0, gl]]))[0, 1] * mt.SC))
            cv2.line(grid, (-10, y), ((W + 10) * mt.SC, y), HO.CYAN.tolist(), 1, cv2.LINE_AA, mt.SS)
        cv = cv2.add(cv, (grid * 0.07).astype(np.uint8))
        lw = max(1.0, min(k / 45, 2.2))
        mask = np.zeros((H, W), np.uint8); one = np.array([255.0]); bord = np.zeros_like(cv)
        for code, rings in s.m.world.items():
            if code in ("ISR", "PSE"): continue
            mt.fill(cv, M, s.shape[code], HO.LANDC, 1.0, vb)
            mt.fill(mask, M, s.shape[code], one, 1.0, vb)
            mt.fill(bord, M, s.shape[code], np.zeros(3, np.float32), 1.0, vb, outline=HO.CYAN, lw=lw)
        for r in (s.m.sinai, s.m.golan): mt.fill(cv, M, r, HO.LANDC, 1.0, vb)
        for r in (s.m.sinai, s.m.golan, s.m.isr, s.m.terr): mt.fill(mask, M, r, one, 1.0, vb)
        lakes = [(np.array(p, float), (min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p))) for p in LAKES]
        mt.fill(mask, M, lakes, np.array([0.0]), 1.0, vb)
        # coast = edge of the land mask (full glow); borders = country outlines (faint)
        er = max(1, int(round(lw)))
        coast = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1)))
        glow = (coast.astype(np.float32)[..., None] / 255.0) * HO.CYAN[None, None, :] * 0.9
        # the land of Israel: holo sky shade, territories a slightly different shade
        if getattr(s, "gol", False): mt.fill(cv, M, s.m.golan, HO.ISR_FILL, 0.62, vb)
        mt.fill(cv, M, s.m.isr, HO.ISR_FILL, 0.62, vb)
        mt.fill(cv, M, s.m.terr, HO.TERR_FILL, 0.62, vb)
        isr_o = np.zeros_like(cv); mt.fill(isr_o, M, s.m.isr, np.zeros(3, np.float32), 1.0, vb, outline=HO.CYAN, lw=lw)
        mt.fill(cv, M, lakes, HO.OCEAN1 * 1.5, 1.0, vb)
        glow = np.maximum(glow, bord.astype(np.float32) * s.borders * 0.75)
        glow = np.maximum(glow, isr_o.astype(np.float32) * max(s.borders, 0.45) * 0.75)
        gb = cv2.GaussianBlur(glow, (0, 0), 5)
        out = cv.astype(np.float32) + gb * 0.9 + glow * 0.55
        out = np.clip(out, 0, 255).astype(np.uint8)
        # rivers (ancient routes follow them): dim cyan
        for name, pts in RIVERS.items():
            p = np.round(mt.apply(M, np.array(pts, float)) * mt.SC).astype(np.int32)
            lay = out.copy(); cv2.polylines(lay, [p], False, (200, 170, 90), max(1, int(round(min(3.0, k / 50)))), cv2.LINE_AA, mt.SS)
            cv2.addWeighted(lay, 0.55, out, 0.45, 0, out)
        mt.fill(out, M, s.m.terr, np.zeros(3, np.float32), 0.0, vb, outline=HO.GREEN_LINE, lw=max(2, min(k / 40, 4)), oalpha=0.95)
        out = HO.scanlines(out, s.t)
        return out.astype(np.float32) * SHADE, M


class ParchmentGeo(Geo):
    """map_style "parchment" (26 Dec 2026, torah_map_scroll): an antique engraved map. Warm paper anchored to the ground, a faded
    blue-green sea with engraved coast lines, ink borders, the whole land of Israel in gold with Judea and Samaria (West Bank) and
    Gaza a slightly different gold and the Green Line in green. The light palette (ink text, crimson route) is PARCH_MAP."""
    def __init__(s, borders=0.3):
        super().__init__(); s.borders = float(borders); s.t = 0.0
        n = 1024; rng = np.random.default_rng(33); f = np.zeros((n, n), np.float32); amp = 1.0
        for g in (6, 12, 24, 48, 96, 192):                       # periodic noise: the tile wraps without a seam
            q = np.pad(rng.standard_normal((g, g)).astype(np.float32), 2, mode="wrap"); k = n // g + 1
            big = cv2.resize(q, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[2 * k:-2 * k, 2 * k:-2 * k]
            f += cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA) * amp; amp *= 0.62
        s.paper = np.clip(128 + (f - f.mean()) / f.std() * 38, 0, 255).astype(np.uint8)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d = np.sqrt((np.abs(xx - W / 2) / (W / 2)) ** 4 + (np.abs(yy - H / 2) / (H / 2)) ** 4)
        s.edge = (1 - 0.30 * np.clip((d - 0.55) / 0.86, 0, 1) ** 1.7)[..., None]
    def render(s, cam):
        lon, lat, k = cam; M = s.view(cam); inv = np.linalg.inv(M)
        c = mt.apply(inv, np.array([[-60, -60], [W + 60, -60], [-60, H + 60], [W + 60, H + 60]], float))
        vb = (c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max())
        T0 = np.array([[0.022, 0, 0], [0, -0.022, 0], [0, 0, 1.0]])
        pap = cv2.warpAffine(s.paper, (M @ T0)[:2].astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP).astype(np.float32)
        pap = ((pap - 128) / 128)[..., None]
        mask = np.zeros((H, W), np.uint8); one = np.array([255.0])
        for code in s.m.world:
            if code not in ("ISR", "PSE"): mt.fill(mask, M, s.shape[code], one, 1.0, vb)
        for r in (s.m.sinai, s.m.golan, s.m.isr, s.m.terr): mt.fill(mask, M, r, one, 1.0, vb)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))        # hairline gaps between neighbours are not coast
        lakes = [(np.array(p, float), (min(x for x, _ in p), min(y for _, y in p), max(x for x, _ in p), max(y for _, y in p))) for p in LAKES]
        mt.fill(mask, M, lakes, np.array([0.0]), 1.0, vb)
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5)
        m = (mask.astype(np.float32) / 255)[..., None]
        land = _hexf("EFDDB4") * (1 + 0.075 * pap); sea = _hexf("B9C6B4") * (1 + 0.06 * pap)
        for d0, a_ in ((7, .5), (16, .36), (27, .25), (40, .16), (55, .09)):      # engraved water lines along the coast
            ln = np.clip(1.6 - np.abs(dist - d0), 0, 1)[..., None] * a_
            sea = sea * (1 - ln) + _hexf("4F6B66") * ln
        out = np.clip(sea * (1 - m) + land * m, 0, 255).astype(np.uint8)
        lw = max(1.0, min(k / 45, 2.2))
        bord = out.copy()
        for code in s.m.world:
            if code not in ("ISR", "PSE"): mt.fill(bord, M, s.shape[code], np.zeros(3, np.float32), 0.0, vb, outline=_hexf("5B4022"), lw=lw)
        cv2.addWeighted(bord, s.borders, out, 1 - s.borders, 0, out)
        for pts in RIVERS.values():
            p = np.round(mt.apply(M, np.array(pts, float)) * mt.SC).astype(np.int32)
            cv2.polylines(out, [p], False, (138, 132, 92), max(1, int(round(min(4.0, k / 42)))), cv2.LINE_AA, mt.SS)
        mt.fill(out, M, s.m.isr, _hexf("E0A32E"), 0.62, vb); mt.fill(out, M, s.m.terr, _hexf("C98F2C"), 0.68, vb)
        mt.fill(out, M, lakes, _hexf("8FA9A0"), 1.0, vb)
        er = max(1, int(round(lw))); coast = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1, 2 * er + 1)))
        ca = cv2.GaussianBlur(coast, (0, 0), 0.8).astype(np.float32)[..., None] / 255 * 0.85
        out = np.clip(out * (1 - ca) + _hexf("3B2817") * ca, 0, 255).astype(np.uint8)
        mt.fill(out, M, s.m.terr, np.zeros(3, np.float32), 0.0, vb, outline=_hexf("2E8B57"), lw=max(2, min(k / 40, 4)), oalpha=0.95)
        return out.astype(np.float32) * s.edge, M


INK, CRIM, CREAM = "#2A1B0E", "#A3271C", "#FFF7E4"
PARCH_MAP = {**{h: CRIM for h in ("#FFCD50", "#F2C14E", "#FFD23F", "#FFD93D", "#FFC94D", "#F2A93B")},
             **{h: "#8E1B12" for h in ("#FFE7A8", "#FFF3D0")},
             **{h: INK for h in ("#FFFFFF", "#F5F5F7", "#DDE3EC")},
             "#E6EAF0": "#4A3420", "#BFE9FF": "#5A4028", "#56607A": "#B79F78", "#AEB6C6": "#6B5236",
             "#0B1730": CREAM, "#000000": "#FFF3D6"}
PARCH_RGB = {(255, 255, 255): (42, 27, 14), (242, 193, 78): (150, 36, 24), (174, 182, 198): (107, 82, 54)}


def parchment_on():
    """light palette for the whole reel: the literal colours are remapped where they are drawn (base.SKIN), Hebrew too"""
    global hebrew_img
    SKIN.update(on=True, family=None, map=dict(PARCH_MAP)); plain = hebrew_img
    def ink(txt, sz, col=(255, 255, 255)): return plain(txt, sz, PARCH_RGB.get(tuple(col), col))
    CM.hebrew_img = hebrew_img = ink


def smooth(pts, n=14):
    """Catmull-Rom through geo waypoints -> dense polyline"""
    P = [np.array(p, float) for p in pts]
    if len(P) < 3:
        return [tuple(P[0] + (P[-1] - P[0]) * u) for u in np.linspace(0, 1, n * 2)] if len(P) == 2 else [tuple(P[0])]
    out = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = P[max(0, i - 1)], P[i], P[i + 1], P[min(len(P) - 1, i + 2)]
        for u in np.linspace(0, 1, n, endpoint=False):
            u2, u3 = u * u, u * u * u
            out.append(tuple(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)))
    out.append(tuple(P[-1]))
    return out


def cut(pts, frac):
    if frac >= 1: return pts
    L = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    tot = sum(L) or 1; want = tot * max(0.0, frac); acc = 0.0; out = [pts[0]]
    for i, l in enumerate(L):
        if acc + l >= want:
            u = (want - acc) / (l or 1); out.append((pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u)); break
        out.append(pts[i + 1]); acc += l
    return out


def yr_txt(y):
    y = int(round(y))
    if y == 0: y = 1
    return f"{-y} BCE" if y < 0 else f"{y} CE"


def he_w(txt, sz):
    return hebrew_img(txt, sz).shape[1] - 20


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S)
    global FOCUS
    CEN = bool((S.get("layout") or {}).get("center")); TW = 760 if CEN else 840       # centred layout: text and photos x 160 to 920
    if CEN: FOCUS = (540.0, 860.0)
    if D.get("focus"): FOCUS = tuple(float(x) for x in D["focus"])
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    HOLO = D.get("map_style") == "holo"
    PARCH = D.get("map_style") == "parchment"
    if PARCH: parchment_on()
    G = HoloGeo(D.get("borders", 0.3)) if HOLO else ParchmentGeo(D.get("borders", 0.3)) if PARCH else Geo()
    G.gol = bool(D.get("golan"))
    OLD = D.get("old_paths"); OLD_T = A(OLD["at"]) if OLD else None
    # ---------------------------------------------------------------- stops, camera keys, paths
    cam0 = list(D.get("cam0", [38.0, 33.0, 55.0]))
    ST = []
    last_pt = None
    for i, s in enumerate(D["stops"]):
        s = dict(s); s["t"] = A(s["at"]); s["f0"] = A(s["fly"]) if s.get("fly") is not None else s["t"] - 1.3
        s["f1"] = s["t"] + 0.15
        if "cam" in s and s["cam"] is None: s["cam"] = None
        else: s["cam"] = list(s.get("cam") or [s["lon"], s["lat"], 90.0])
        start = s.get("from") or last_pt
        if start is not None and not s.get("nopath"):
            s["path"] = smooth([tuple(start)] + [tuple(v) for v in s.get("via", [])] + [(s["lon"], s["lat"])])
        else: s["path"] = None
        s["branch_paths"] = [smooth([tuple(p) for p in b]) for b in s.get("branches", [])]
        if not s.get("nopath") or last_pt is None: last_pt = (s["lon"], s["lat"])
        ST.append(s)
    INFO = [s for s in ST if not s.get("silent")]
    for k, s in enumerate(INFO):
        nxt = INFO[k + 1] if k + 1 < len(INFO) else None
        s["i0"] = s["t"]; s["i1"] = A(s["until"]) if s.get("until") else (nxt["f0"] + 0.25 if nxt else None)
    # end cards (lines' screen fields)
    CARDS_S = []
    for i, L in enumerate(S["lines"]):
        if L.get("screen"):
            CARDS_S.append(dict(text=L["screen"], he=L.get("screen_he"), t0=A(L.get("at"), T.S(i)), t1=A(L.get("until")) if L.get("until") else None))
    for i, L in enumerate([L for L in S["lines"] if L.get("screen")]):
        pass
    li = [i for i, L in enumerate(S["lines"]) if L.get("screen")]
    for j, c in enumerate(CARDS_S):
        if c["t1"] is None:
            c["t1"] = min(CARDS_S[j + 1]["t0"] if j + 1 < len(CARDS_S) else T.END - 0.45, T.E(li[j]) + 0.4 if li[j] + 1 < len(T.L) else T.END - 0.45)
    END0 = CARDS_S[0]["t0"] if CARDS_S else T.END
    for b in D.get("banners", []):
        bt = A(b["at"])
        for s_ in INFO:
            if s_["i1"] is not None and s_["i0"] < bt < s_["i1"]: s_["i1"] = bt + 0.05
    for s in INFO:
        if s["i1"] is None or s["i1"] > END0 + 0.05: s["i1"] = END0 + 0.05
    BIG = [dict(c, t0=A(c["at"]), t1=A(c["until"])) for c in D.get("cards", [])]
    BAN = [dict(b, t0=A(b["at"]), t1=A(b["until"])) for b in D.get("banners", [])]
    YR = sorted([dict(y, t0=A(y["at"])) for y in D.get("years", [])], key=lambda y: y["t0"])
    Y_END = A(D["years_until"]) if D.get("years_until") else END0
    NOTE = D.get("note"); PROG = D.get("progress")
    ECAM = [dict(c, t0=A(c["at"])) for c in D.get("end_cams", [])]
    PF = [A(x) for x in D["path_fade"]] if D.get("path_fade") else None
    PHO = []
    for p in D.get("photos", []):
        im = cv2.imread(os.path.join(REPO, p["src"]), cv2.IMREAD_COLOR)
        if im is None: raise SystemExit(f"journey: cannot read photo {p['src']}")
        fx, fy = p.get("focus", [0.5, 0.5]); ih, iw = im.shape[:2]; pw, ph = 840 * 1.12, 540 * 1.12
        sc = max(pw / iw, ph / ih); cw, ch = pw / sc, ph / sc
        x0 = min(max(fx * iw - cw / 2, 0), iw - cw); y0 = min(max(fy * ih - ch / 2, 0), ih - ch)
        im = cv2.resize(im[int(y0):int(y0 + ch), int(x0):int(x0 + cw)], (int(pw), int(ph)), interpolation=cv2.INTER_AREA)
        PHO.append(dict(p, t0=A(p["at"]), t1=A(p["until"]), img=np.dstack([im[:, :, ::-1], np.full(im.shape[:2], 255, np.uint8)])))
    FIRES = [dict(f, t0=A(f["at"]), t1=A(f["until"]) if f.get("until") else None) for f in D.get("fires", [])]
    hook_img = hook_make(S, size=118, **(dict(col=(42, 27, 14), gold=(163, 39, 28)) if PARCH else {})); HY = D.get("hook_y", 800); HOOK_END = T.E(0)

    # camera timeline: [(t0, t1, cam_from_fn, cam_to)] flights; hold = slow push
    KEYS = []                                      # (fly start, fly end, target cam)
    for s in ST:
        if s["cam"] is not None: KEYS.append((s["f0"], s["f1"], s["cam"]))
    for c in ECAM: KEYS.append((c["t0"], c["t0"] + float(c.get("dur", 1.6)), list(c["cam"])))
    KEYS.sort(key=lambda x: x[0])

    def hold(c, dt): return [c[0], c[1], c[2] * (1 + 0.012 * max(0.0, dt))]

    def cam_at(t):
        cur, since = cam0, 0.0
        for (f0, f1, tgt) in KEYS:
            if t < f0: break
            c0 = hold(cur, f0 - since)
            if t < f1:
                u = ease((t - f0) / max(0.05, f1 - f0))
                lon = c0[0] + (tgt[0] - c0[0]) * u; lat = c0[1] + (tgt[1] - c0[1]) * u
                lk = math.log(c0[2]) + (math.log(tgt[2]) - math.log(c0[2])) * u
                dpx = math.hypot((tgt[0] - c0[0]) * math.cos(math.radians(lat)), tgt[1] - c0[1]) * min(c0[2], tgt[2])
                arc = min(0.55, dpx / 2600.0)
                return [lon, lat, math.exp(lk) * (1 - arc * math.sin(math.pi * u))]
            cur, since = tgt, f1
        return hold(cur, t - since)

    def landed(t):
        """alpha for map labels: 1 while the camera holds still at a stop, 0 during flights"""
        a = 1.0
        for (f0, f1, _) in KEYS:
            a = min(a, 1 - win(t, f0 - 0.05, f1 + 0.35, 0.25, 0.4))
        return max(0.0, a)

    # ---------------------------------------------------------------- labels (placed once per hold)
    LBL = D.get("labels") or DEF_LABELS
    MEAS = Canvas(np.zeros((H, W, 3), np.float32))
    PLACE = {}

    def hold_idx(t):
        h = -1
        for idx, (f0, f1, _) in enumerate(KEYS):
            if t >= f1: h = idx
        return h

    def place_labels(t):
        """label placement for the current camera hold, computed at a fixed moment of the hold (same in every worker)"""
        hk = hold_idx(t)
        if hk in PLACE: return PLACE[hk]
        tc = (KEYS[hk][1] + 0.4) if hk >= 0 else 0.0
        cam = cam_at(tc); M = G.view(cam); k = cam[2]
        cur = stop_at(tc); boxes = []; skip = set(x.upper() for x in ((cur or {}).get("skip_labels") or []))
        if cur is not None:
            px, py = geo2px(M, cur["lon"], cur["lat"]); boxes.append((px - 60, py - 72, px + 60, py + 60))
            if (cur.get("icon") or cur.get("flag")) and cur.get("icon_hold") is None:
                ix, iy = px + cur.get("icon_dx", 0), py + cur.get("icon_dy", -100); boxes.append((ix - 76, iy - 76, ix + 76, iy + 76))
        out = []
        lbl = list(LBL)
        if cur is not None and cur.get("place"):
            lbl.append(dict(text=cur["place"], lon=cur["lon"], lat=cur["lat"], prio=-1, place=True, size=46, sizes=[46, 40],
                            cols=[GOLD, "#BFE9FF"], dirs=cur.get("place_dirs")))
        for L in sorted(lbl, key=lambda l: l.get("prio", 50)):
            if k < L.get("kmin", 0) or k >= L.get("kmax", 1e9): continue
            if L["text"].replace("|", " ").upper() in skip: continue
            ax, ay = geo2px(M, L["lon"], L["lat"])
            if not (BAND[0] - 140 < ay < BAND[1] + 140 and 0 < ax < 1000): continue
            lines = L["text"].split("|"); sz = L.get("size", 40)
            szs = L.get("sizes") or [sz] * len(lines); szs = (szs + [szs[-1]] * len(lines))[:len(lines)]
            bw, bh = max(MEAS.tw(x, z) for x, z in zip(lines, szs)), sum(z * 1.12 for z in szs)
            dirs = [math.radians(d) for d in L["dirs"]] if L.get("dirs") else \
                [math.pi, 0, -math.pi / 2, math.pi / 2] + [j * math.pi / 6 for j in range(12) if j % 3]
            rad = L.get("radii", (60, 100, 140, 180))
            if L.get("place"):            # the stop's own name: beside the pin (edge anchored), nearest side first
                cands = [(math.cos(math.radians(d)) * (r + bw / 2), math.sin(math.radians(d)) * (r + bh / 2))
                         for r in (66, 92, 125) for d in (L.get("dirs") or [0, 180, 30, -30, 150, -150, 90, -90])]
                for dx, dy in cands:
                    cx, cy = ax + dx, ay + dy
                    b = (cx - bw / 2 - 8, cy - bh / 2 - 8, cx + bw / 2 + 8, cy + bh / 2 + 8)
                    if b[0] < SAFE["x0"] + 8 or b[2] > SAFE["x1"] - 8 or b[1] < BAND[0] - 60 or b[3] > BAND[1] + 40: continue
                    if any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] for q in boxes): continue
                    boxes.append(b); out.append(dict(L=L, lines=lines, sz=sz, szs=szs, cx0=dx, cy0=dy, place=True)); break
                continue
            cands = [(0, 0)] + ([(r * math.cos(a), r * math.sin(a)) for a in dirs for r in rad] if L.get("dirs") else
                                [(r * math.cos(a), r * math.sin(a)) for r in rad for a in dirs])
            for dx, dy in cands:
                cx, cy = ax + dx, ay + dy
                b = (cx - bw / 2 - 8, cy - bh / 2 - 8, cx + bw / 2 + 8, cy + bh / 2 + 8)
                if b[0] < SAFE["x0"] + 8 or b[2] > SAFE["x1"] - 8 or b[1] < BAND[0] or b[3] > BAND[1]: continue
                if any(b[0] < q[2] and q[0] < b[2] and b[1] < q[3] and q[1] < b[3] for q in boxes): continue
                boxes.append(b); out.append(dict(L=L, lines=lines, sz=sz, szs=szs, cx0=dx, cy0=dy, place=bool(L.get("place")))); break
        PLACE[hk] = out
        return out

    # ---------------------------------------------------------------- subtitles
    CH = sub_chunks(T, S.get("subs_replace"))
    CH = [c for c in CH if c[1] >= HOOK_END - 0.05]          # the hook card shows the first line
    # Hebrew subtitle line under the English one (line "sub_he", "|" splits it over the line's English chunks)
    SAYL = [L for L in S["lines"] if L.get("say", "").strip()]
    HE = []
    for i, L in enumerate(SAYL):
        if not L.get("sub_he") or i >= len(T.L) or T.S(i) < HOOK_END - 0.05: continue
        parts = [p_.strip() for p_ in L["sub_he"].split("|") if p_.strip()]
        ch = [c for c in CH if T.S(i) - 0.08 <= c[1] <= T.E(i) + 0.08] or [[None, T.S(i), T.E(i)]]
        n, m = len(ch), len(parts)
        if D.get("he_sync"):                                 # each Hebrew part starts with the English sentence it translates
            ts_ = he_sync_times(T.L[i]["words"], parts, i)
            for j, ptxt in enumerate(parts): HE.append([ptxt, ts_[j], ts_[j + 1] if j + 1 < m else ch[-1][2]])
            continue
        for j, ptxt in enumerate(parts):
            k0 = min(n - 1, (j * n) // m); k1 = min(n - 1, max(k0, ((j + 1) * n) // m - 1))
            HE.append([ptxt, ch[k0][1], ch[k1][2]])
    for j in range(len(HE) - 1): HE[j][2] = min(HE[j][2], HE[j + 1][1] - 0.02)
    BOOKS = [dict(b_, t0=A(b_["at"]), t1=A(b_["until"]) if b_.get("until") else None) for b_ in D.get("books", [])]

    def stop_at(t):
        cur = None
        for s in INFO:
            if s["i0"] - 0.1 <= t < s["i1"]: cur = s
        return cur

    def draw_pill(cv, en, he, cx, cy, a, left=None, sz=36, hesz=36, bg="#0B1730", stroke=GOLD):
        we = cv.tw(en, sz) if en else 0; wh = he_w(he, hesz) if he else 0; gap = 34 if (en and he) else 0
        tot = we + gap + wh; pw = tot + 56
        x0 = left if left is not None else cx - pw / 2
        cv.rrect(x0, cy - sz * 0.95, pw, sz * 1.9, sz * 0.95, bg, 0.82 * a, stroke=stroke, lw=2.2, sa=0.9 * a)
        x = x0 + 28
        if en: cv.text(en, x, cy, sz, GOLD, a, align="l", shadow=False, maxw=2000); x += we
        if en and he: cv.line([(x + gap / 2, cy - sz * 0.5), (x + gap / 2, cy + sz * 0.5)], GOLD, 2, 0.7 * a); x += gap
        if he: hebrew(cv, he, x + wh / 2, cy, hesz, (242, 193, 78), a)
        return pw

    def frame(t):
        cam = cam_at(t)
        G.t = t
        base, M = G.render(cam)
        dimk = 0.0
        for c in BIG: dimk = max(dimk, win(t, c["t0"] - 0.2, c["t1"], 0.45, 0.45))
        endk = max([win(t, c["t0"] - 0.1, c["t1"], 0.35, 0.3) for c in CARDS_S] or [0.0])
        phk = max([win(t, p["t0"] - 0.1, p["t1"], 0.25, 0.25) for p in PHO] or [0.0])
        if phk > 0: base = base * (1 - 0.55 * phk)
        if dimk > 0: base = base * (1 - 0.8 * dimk)
        if endk > 0: base = base * (1 - 0.35 * endk)
        cv = Canvas(base)
        pfa = (1.0 if not PF else 1 - seg(t, PF[0], PF[1])) * (1 - 0.85 * dimk) * (1 - 0.5 * endk) * (1 - 0.9 * phk)
        # ---------------- paths (gold, glowing), drawn in order
        for s in ST:
            if t < s["f0"]: continue
            u = ease((t - s["f0"]) / max(0.05, s["f1"] - s["f0"]))
            for pth, w0 in ([(s["path"], 1.0)] if s["path"] else []) + [(b, 0.8) for b in s["branch_paths"]]:
                sub = cut(pth, u)
                if len(sub) < 2: continue
                pts = [geo2px(M, x, y) for x, y in sub]
                age = 1.0 - 0.6 * seg(t, s["f1"] + 1.0, s["f1"] + 4.0)
                if OLD and s["f0"] < OLD_T - 0.05: age = min(age, 1 - (1 - OLD.get("a", 0.3)) * seg(t, OLD_T - 0.3, OLD_T + 0.3))
                cv.line(pts, GOLD, 20 * w0, 0.10 * pfa * age); cv.line(pts, GOLD, 9 * w0, 0.35 * pfa * age)
                cv.line(pts, "#FFE7A8", 3.6 * w0, 0.95 * pfa * age)
                if u < 1:
                    hx, hy = pts[-1]
                    cv.circ(hx, hy, 26, GOLD, 0.18 * pfa); cv.circ(hx, hy, 12, "#FFF3D0", 0.95 * pfa)
        # ---------------- pins + icons
        cur = stop_at(t)
        for s in ST:
            if s.get("silent") or t < s["t"] - 0.2: continue
            x, y = geo2px(M, s["lon"], s["lat"])
            if not (-100 < x < W + 100 and -100 < y < H + 100): continue
            act = cur is s
            pa = (1.0 if act else 0.6) * pfa * (1 - dimk)
            if pa < 0.02: continue
            if act:
                pr = ((t - s["t"]) * 0.8) % 1.0
                cv.circ(x, y, 14 + 34 * pr, None, 1, stroke=GOLD, lw=3); cv.c.new_path()
            cv.circ(x, y, 11 if act else 7, GOLD, pa, stroke="#FFFFFF", lw=2.5)
            if act and (s.get("icon") or s.get("flag")):
                ia = win(t, s["t"] - 0.05, s["i1"], 0.25, 0.3) * (1 - endk) * (1 - dimk) * (1 - phk)
                if s.get("icon_hold") is not None: ia *= 1 - seg(t, s["t"] + s["icon_hold"], s["t"] + s["icon_hold"] + 0.4)
                pop = back(seg(t, s["t"] - 0.05, s["t"] + 0.4, lambda q: q)) if t < s["t"] + 0.4 else 1.0
                bob = 6 * math.sin((t - s["t"]) * 2.2)
                ix, iy = x + s.get("icon_dx", 0), y + s.get("icon_dy", -100) + bob
                if ia > 0.01:
                    cv.circ(ix, iy, 64 * max(0.05, pop), "#0B1730", 0.55 * ia, stroke=GOLD, lw=2.5)
                    if s.get("flag"): WG.flag(cv, s["flag"], ix, iy, 84 * max(0.05, pop), ia)
                    else: WG.emo(cv, s["icon"], ix, iy, 84 * max(0.05, pop), ia)
        # ---------------- fires that keep burning
        for j, f in enumerate(FIRES):
            fa = win(t, f["t0"], f["t1"] if f["t1"] is not None else END0, 0.12, 0.4) * pfa * (1 - dimk) * (1 - endk)
            if fa <= 0.01: continue
            x, y = geo2px(M, f["lon"], f["lat"])
            if not (-60 < x < W + 60 and -60 < y < H + 60): continue
            fl = 1 + 0.07 * math.sin(t * 9 + j * 2.1) + 0.05 * math.sin(t * 17 + j); z = f.get("size", 74) * fl * back(seg(t, f["t0"], f["t0"] + 0.35, lambda q: q))
            col = "#FF4A4A" if f.get("fake") else "#FF9A2E"
            for r_, a_ in ((1.5, 0.10), (1.0, 0.16), (0.62, 0.22)): cv.circ(x, y - z * 0.3, max(1, z * r_), col, a_ * fa)
            WG.emo(cv, "🔥", x, y - z * 0.42, max(2, z), fa)
            if f.get("fake"): cv.c.new_path(); WG.mark(cv, "N", x + z * 0.42, y - z * 0.05, 20, fa)
        # ---------------- modern map labels
        hook_a = 1 - seg(t, HOOK_END + 0.15, HOOK_END + 0.55)
        ban_a = max([win(t, b["t0"] - 0.1, b["t1"], 0.3, 0.3) for b in BAN] or [0.0])
        la = landed(t) * ((1 - hook_a) * (1 - ban_a) * (1 - endk) * (1 - dimk) * (1 - phk)) ** 2 * pfa
        if cur is not None and cur.get("labels") is False: la = 0.0
        if cur is not None and cur.get("icon_hold") is not None: la *= seg(t, cur["t"] + cur["icon_hold"] + 0.2, cur["t"] + cur["icon_hold"] + 0.6)
        if la > 0.01:
            PL = place_labels(t)
            with LAY.role("map label"):
                for p in PL:
                    ax, ay = geo2px(M, p["L"]["lon"], p["L"]["lat"])
                    cx, cy = ax + p["cx0"], ay + p["cy0"]
                    if (abs(p["cx0"]) > 1 or abs(p["cy0"]) > 1) and not p.get("place"):
                        cv.line([(ax, ay), (cx - p["cx0"] * 0.35, cy - p["cy0"] * 0.35)], LABC, 2, 0.55 * la)
                        cv.circ(ax, ay, 4, LABC, 0.8 * la)
                    szs = p.get("szs") or [p["sz"]] * len(p["lines"]); cols = p["L"].get("cols") or [LABC] * len(p["lines"])
                    hh = sum(z * 1.12 for z in szs); yy = cy - hh / 2
                    with LAY.group():
                        for j, ln in enumerate(p["lines"]):
                            z = szs[j]; yy += z * 0.56
                            cv.text(ln, cx, yy, z, cols[min(j, len(cols) - 1)], 0.95 * la, maxw=900, minsz=36); yy += z * 0.56
        # ---------------- real photos
        for p in PHO:
            a = win(t, p["t0"] - 0.1, p["t1"], 0.25, 0.25)
            if a <= 0.01: continue
            z = (1 + 0.10 * seg(t, p["t0"] - 0.1, p["t1"], lambda q: q)) / 1.12
            c_ = cv.c; c_.save(); x0, y0, w_, h_, r_ = (160 if CEN else 70), 650, TW, 540, 30
            c_.new_sub_path(); c_.arc(x0 + w_ - r_, y0 + r_, r_, -math.pi / 2, 0); c_.arc(x0 + w_ - r_, y0 + h_ - r_, r_, 0, math.pi / 2)
            c_.arc(x0 + r_, y0 + h_ - r_, r_, math.pi / 2, math.pi); c_.arc(x0 + r_, y0 + r_, r_, math.pi, 1.5 * math.pi); c_.close_path(); c_.clip()
            cv.image(p["img"], x0 + w_ / 2, y0 + h_ / 2, z, a); c_.restore(); c_.new_path()
            cv.rrect(x0, y0, w_, h_, r_, None, 0, stroke=GOLD, lw=3, sa=0.9 * a)
            if p.get("credit"):
                with LAY.role("credit"):
                    tw_ = min(TW - 60, cv.tw(p["credit"], 36)); cv.rrect(x0 + 14, y0 + h_ - 62, tw_ + 36, 50, 22, "#0B1730", 0.72 * a)
                    cv.text(p["credit"], x0 + 32, y0 + h_ - 37, 36, "#FFFFFF", 0.95 * a, align="l", shadow=False, maxw=TW - 60, minsz=36)
        # ---------------- progress bar (series)
        if PROG:
            pa = 0.0
            for w_ in PROG.get("show", [[0, "L1"]]): pa = max(pa, win(t, A(w_[0]) - (0.0 if w_[0] == 0 else 0.1), A(w_[1]), 0.0 if w_[0] == 0 else 0.3, 0.35))
            if pa > 0.01:
                with LAY.role("progress"):
                    steps = PROG["steps"]; xs = PROG.get("xs", [120, 390, 650, 880]); yb = PROG.get("y", 340); lit = int(PROG.get("lit", 1))
                    pe = f"PART {PROG.get('part', 1)} OF {PROG.get('of', 3)}"; hw = he_w(PROG["he"], 36) if PROG.get("he") else 0
                    cv.text(pe, 905 - (hw + 26 if hw else 0), 282, 36, GOLD, pa, align="r", shadow=True, maxw=400)
                    if PROG.get("he"): hebrew(cv, PROG["he"], 905 - hw / 2, 282, 36, (242, 193, 78), pa)
                    cv.line([(xs[0], yb), (xs[-1], yb)], "#FFFFFF", 4, 0.28 * pa)
                    cv.line([(xs[0], yb), (xs[lit], yb)], GOLD, 6, pa)
                    nxt = PROG.get("next_at")
                    for j, x in enumerate(xs):
                        on = j <= lit
                        cv.circ(x, yb, 13, GOLD if on else "#56607A", pa, stroke="#FFFFFF" if on else None, lw=2)
                        if nxt is not None and j == lit + 1 and t >= A(nxt):
                            pr = ((t - A(nxt)) * 0.9) % 1.0; cv.circ(x, yb, 15 + 26 * pr, None, 1, stroke=GOLD, lw=3); cv.c.new_path()
                        en, he = steps[j]
                        al = "l" if j == 0 else ("r" if j == len(xs) - 1 else "c")
                        ax_ = 70 if j == 0 else (905 if j == len(xs) - 1 else x)
                        cv.text(en, ax_, yb + 46, 36, "#FFFFFF" if on else "#AEB6C6", pa, align=al, shadow=True, maxw=320)
                        if he and he != en:
                            w_ = he_w(he, 36); hx = ax_ + w_ / 2 if al == "l" else (ax_ - w_ / 2 if al == "r" else ax_)
                            hebrew(cv, he, hx, yb + 92, 36, (242, 193, 78) if on else (174, 182, 198), pa)
        # ---------------- brand mark
        with LAY.role("brand"): cv.text("ISRAEL FACTS", 540 if CEN else 70, 282, 36, "#DDE3EC", 0.85, align="c" if CEN else "l", shadow=True, maxw=300)
        # ---------------- note pill (top left) and year counter (top right)
        top_a = 1.0
        if PROG:
            for w_ in PROG.get("show", [[0, "L1"]]):
                top_a = min(top_a, 1 - win(t, (A(w_[0]) - 0.1) if w_[0] != 0 else -1.0, A(w_[1]) + 0.25, 0.3, 0.3))
        top_a *= 1 - dimk
        if NOTE and top_a > 0.01:
            na = win(t, A(NOTE.get("at", "L1")) - 0.1, A(NOTE.get("until")) if NOTE.get("until") else END0, 0.3, 0.3) * top_a
            if na > 0.01:
                with LAY.role("note"): draw_pill(cv, NOTE.get("text"), NOTE.get("he"), 540, 350, na, left=None if CEN else 62)
        if YR and top_a > 0.01:
            ya = win(t, YR[0]["t0"] - 0.1, Y_END, 0.3, 0.3) * top_a * (1 - dimk)
            i = max([k for k, y in enumerate(YR) if t >= y["t0"]] or [0]); y = YR[i]
            y0v = YR[i - 1]["year"] if i else y["year"]; u = eout((t - y["t0"]) / 0.8) if i and t >= y["t0"] else 1.0
            v = y0v + (y["year"] - y0v) * u
            if y0v < 0 < y["year"] and abs(v) < 0.5: v = 1
            if ya > 0.01:
                with LAY.role("year"):
                    lab = y.get("label") if (u >= 1 and y.get("label")) else yr_txt(v)
                    if CEN: cv.text(lab, 540, 352, 60, "#FFFFFF", ya, align="c", shadow=True, maxw=420)
                    else: cv.text(lab, 905, 300, 60, "#FFFFFF", ya, align="r", shadow=True, maxw=420)
                    if y.get("he") and u >= 1 and not CEN:
                        hea = ya * seg(t, y["t0"] + 0.7, y["t0"] + 1.0) if i else ya
                        w_ = he_w(y["he"], 40)
                        if D.get("year_he_below"): hebrew(cv, y["he"], 905 - w_ / 2, 360, 40, (242, 193, 78), hea)
                        else: hebrew(cv, y["he"], 905 - cv.tw(lab, 60) - 26 - w_ / 2, 302, 40, (242, 193, 78), hea)
        # ---------------- stop info: title + Hebrew (top), caption + Hebrew + pill (bottom)
        info_mult = ((1 - endk) * (1 - dimk) * (1 - ban_a)) ** 2
        for k_, bk in enumerate(BOOKS):
            b1 = bk["t1"] if bk["t1"] is not None else (BOOKS[k_ + 1]["t0"] if k_ + 1 < len(BOOKS) else END0 + 0.05)
            a = win(t, bk["t0"] - 0.1, b1, 0.3, 0.3) * (1 - endk) ** 2 * (1 - dimk) ** 2
            if a <= 0.01: continue
            pop = 0.88 + 0.12 * back(seg(t, bk["t0"] - 0.1, bk["t0"] + 0.35, lambda q: q))
            with LAY.role("title"):
                cv.c.save(); cv.c.translate(CXS(), 470); cv.c.scale(pop, pop); cv.c.translate(-CXS(), -470)
                cv.text(bk["en"], CXS(), 470, bk.get("size", 110), GOLD, a, maxw=TW - 10 if CEN else TW, shadow=True, minsz=54 if CEN else 60)
                cv.c.restore()
                if bk.get("he"): hebrew(cv, bk["he"], CXS(), 560, 60, (255, 255, 255), a * seg(t, bk["t0"] + 0.05, bk["t0"] + 0.35))
        for s in INFO:
            a = win(t, s["i0"] - 0.1, s["i1"], 0.3, 0.3) * info_mult
            if a <= 0.01: continue
            pop = 0.92 + 0.08 * eout((t - s["i0"] + 0.1) / 0.35)
            with LAY.role("title"):
                if s.get("title"):
                    cv.c.save(); cv.c.translate(CXS(), 480); cv.c.scale(pop, pop); cv.c.translate(-CXS(), -480)
                    cv.text(s["title"], CXS(), 480, s.get("title_size", 118), GOLD, a, maxw=TW, shadow=True, minsz=60)
                    cv.c.restore()
                if s.get("he"): hebrew(cv, s["he"], CXS(), 568, 60, (255, 255, 255), a * seg(t, s["i0"] + 0.1, s["i0"] + 0.4))
            ca = a * seg(t, s["i0"] + 0.2, s["i0"] + 0.5)
            if ca > 0.01:
                with LAY.role("caption"):
                    if s.get("cap"): cv.text(s["cap"], CXS(), 1092, 54, "#FFFFFF", ca, maxw=TW, shadow=True, minsz=38)
                    if s.get("cap_he"):
                        im = hebrew_img(s["cap_he"], 46, (242, 193, 78)); sc_ = min(1.0, TW / im.shape[1])
                        cv.image(im, CXS(), 1162, sc_, ca); lay_img(im, CXS(), 1162, sc_, ca, s["cap_he"])
                ra = a * seg(t, s["i0"] + 0.35, s["i0"] + 0.65)
                if (s.get("ref") or s.get("ref_he")) and ra > 0.01:
                    with LAY.role("ref"): draw_pill(cv, s.get("ref"), s.get("ref_he"), CXS(), 1246, ra)
        # ---------------- banners (time jumps)
        for b in BAN:
            ba = win(t, b["t0"] - 0.1, b["t1"], 0.3, 0.3)
            if ba <= 0.01: continue
            with LAY.role("banner"):
                ww = max(cv.tw(b["text"], 64), he_w(b.get("he", ""), 46) if b.get("he") else 0) + 90
                cv.rrect(CXS() - ww / 2, 700, ww, 190, 30, "#0B1730", 0.86 * ba, stroke=GOLD, lw=3, sa=0.9 * ba)
                cv.text(b["text"], CXS(), 760, 64, GOLD, ba, maxw=820)
                if b.get("he"): hebrew(cv, b["he"], CXS(), 834, 46, (255, 255, 255), ba)
        # ---------------- full-screen dated cards (no imagery)
        for c in BIG:
            a = win(t, c["t0"] - 0.1, c["t1"], 0.4, 0.4)
            if a <= 0.01: continue
            with LAY.role("card"):
                y = c.get("y", 560)
                if c.get("title"): cv.text(c["title"], CXS(), y, c.get("title_size", 96), GOLD, a, maxw=TW); y += 92
                if c.get("he"): hebrew(cv, c["he"], CXS(), y, 60, (255, 255, 255), a); y += 120
                for ln in c.get("lines", []):
                    la_ = a * seg(t, c["t0"] + ln.get("delay", 0.3), c["t0"] + ln.get("delay", 0.3) + 0.4)
                    if ln.get("text"):
                        sz_ = ln.get("size", 70); n_ = 2 if cv.tw(ln["text"].replace("*", ""), sz_) > 830 else 1
                        WG.title(cv, ln["text"], y + (n_ - 1) * sz_ * 1.18 / 2, la_, sz_, maxw=830); y += n_ * sz_ * 1.18 + 24
                    if ln.get("he"):
                        im = hebrew_img(ln["he"], ln.get("he_size", 48), (242, 193, 78)); sc_ = min(1.0, TW / im.shape[1])
                        cv.image(im, CXS(), y, sc_, la_); lay_img(im, CXS(), y, sc_, la_, ln["he"]); y += ln.get("he_size", 48) * 1.5 + 22
                if c.get("src"):
                    sa = a * seg(t, c["t0"] + 0.8, c["t0"] + 1.2)
                    with LAY.role("ref"): draw_pill(cv, c["src"], c.get("src_he"), CXS(), c.get("src_y", 1246), sa)
        # ---------------- end cards (part 2, follow, DEBUNK / IDEA)
        for c in CARDS_S:
            a = win(t, c["t0"] - 0.1, c["t1"], 0.3, 0.3)
            if a <= 0.01: continue
            with LAY.role("end card"):
                two = cv.tw(c["text"].replace("*", "").replace("|", " "), 60) > 790
                hh = (150 if not two else 230) + (80 if c.get("he") else 0)
                WG.panel(cv, 70, 800 - hh / 2, 840, hh, a)
                ty = 800 - (40 if c.get("he") else 0)
                WG.title(cv, c["text"].replace("|", " "), ty, a, 60, maxw=790)
                if c.get("he"): hebrew(cv, c["he"], CXS(), ty + (118 if two else 82), 46, (242, 193, 78), a)
        out = cv.out().astype(np.float32)
        out = paste_hook(out, hook_img, t, HOOK_END, HY, halo="light" if PARCH else "dark")
        c2 = Canvas(out)
        if HE:
            with LAY.role("subtitle"):
                CM._draw_subs(c2, CH, t, 1374, 56)
                for txt, h0, h1 in HE:
                    if h0 - 0.05 <= t <= h1:
                        al = min(1, (t - (h0 - 0.05)) / 0.1) * min(1, (h1 - t) / 0.1 + 1e-4)
                        s2 = 40; im = hebrew_img(txt, s2, (242, 193, 78))
                        while im.shape[1] > TW - 40 and s2 > 36: s2 -= 2; im = hebrew_img(txt, s2, (242, 193, 78))
                        sc_ = min(1.0, (TW - 40) / im.shape[1]); w_ = im.shape[1] * sc_ + 40
                        c2.rrect(CXS() - w_ / 2, 1424, w_, 56, 24, "#0B1730", 0.78 * al)
                        c2.image(im, CXS(), 1452, sc_, al); lay_img(im, CXS(), 1452, sc_, al, txt)
                        break
        else: draw_subs(c2, CH, t)
        return c2.out()

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(s["f0"], "whoosh", -30) for s in ST if s.get("cam") is not None and s["f0"] > 0.5]
    ev += [(y["t0"], "tick", -26) for y in YR[1:]]
    ev += [(s["t"], "pop", -30) for s in INFO]
    M_ = S.get("music") or {}
    if BIG: M_.setdefault("mute", [dict(at=c["at"], until=c["until"], fade=0.5, db=-14) for c in D.get("cards", [])]); S["music"] = M_
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud, stops=[s.get("title") for s in INFO])
