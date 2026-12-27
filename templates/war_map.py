"""war_map: journey.py plus what a war reel needs (27 Dec 2026, "Israel's wars" series on @noamroz__).

Everything in journey.py's docstring below still works. Added:
  stops[].photo   {src, at, until, credit, fx, fy, zoom}  real photo band, edge to edge (y 610 to 1310); the caption hides while it shows
  stops[].toll    [[label, value], [label, value]]  killed on both sides, in place of the caption
  stops[].branches items may be {"pts": [[lon, lat], ...], "col": "#FF7A66", "at": "L3:word"}  attack arrows with a head
  stops[].tag     small gold pill at the top left ("WAR 3 OF 8")
  fills           [{at, until, region: sinai|golan|terr|isr, col, a}]  areas taken or held
  intro           [{"pts": [[lon, lat], ...], "col"}]  arrows moving during the hook, from frame 0
  map_gain        map brightness (default 1.45)
Years show without "CE". Arrows fade when their stop ends.

journey: cinematic map journey, the look of "History of Israel since Genesis, Part 1" (Noam's best reel by average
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
  end_cams  [{at, cam, dur}]  extra camera moves (e.g. back to cam0 for the loop)
  path_fade [at, until]  the gold path fades out (for the loop back to frame 0)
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
    dict(text="ISRAEL", lon=34.85, lat=30.95, kmin=60, prio=1, dirs=[10, 0, 25, 40, 55], radii=(90, 120, 150, 185)),
    dict(text="GAZA", lon=34.40, lat=31.45, kmin=70, prio=2, dirs=[195, 180, 205, 215], radii=(90, 120, 150, 180)),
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
        mt.fill(cv, M, s.m.isr, _hexf("E2B13E"), 0.42, vb, outline=_hexf("FFD877"), lw=max(1.5, min(k / 60, 3)), oalpha=0.75)
        mt.fill(cv, M, s.m.terr, _hexf("A8803A"), 0.36, vb, outline=_hexf("3FBF7F"), lw=max(2.0, min(k / 40, 4.5)), oalpha=0.95)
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
    return str(int(round(y)))


PY0, PY1 = 610, 1310          # photo band
_py = np.arange(PY0, PY1, dtype=np.float32)
PMASK = (np.clip((_py - PY0) / 46, 0, 1) * np.clip((PY1 - _py) / 46, 0, 1))[:, None, None]


_yy = np.arange(H, dtype=np.float32)
TXT_SHADE = np.interp(_yy, [0, 260, 450, 580, 690, 1000, 1080, 1210, 1340, H], [1, 1, .42, .42, 1, 1, .46, .46, .85, 1]).astype(np.float32)[:, None, None]


def paste_photo(img, src, ph, t, a):
    """slow push in on the photo, feathered into the map above and below"""
    u = (t - ph["t0"]) / max(0.1, ph["t1"] - ph["t0"]); z = 1.0 + 0.055 * u
    bh = PY1 - PY0; h, w = src.shape[:2]
    cx = min(max(w * ph.get("fx", 0.5), W / 2 / z), w - W / 2 / z); cy = min(max(h * ph.get("fy", 0.5), bh / 2 / z), h - bh / 2 / z)
    M = np.array([[z, 0, W / 2 - cx * z], [0, z, bh / 2 - cy * z]], np.float32)
    p = cv2.warpAffine(src, M, (W, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    m = PMASK * a
    img[PY0:PY1] = img[PY0:PY1] * (1 - m) + p * 0.94 * m
    return img


def draw_arrow(cv, M, path, col, u, a):
    """attack arrow with a head, u = how much of it is drawn"""
    pts = [geo2px(M, x, y) for x, y in cut(path, u)]
    if len(pts) < 2: return
    cv.line(pts, col, 34, 0.14 * a); cv.line(pts, col, 14, 0.95 * a)
    (hx, hy) = pts[-1]; j = len(pts) - 2
    while j > 0 and math.hypot(hx - pts[j][0], hy - pts[j][1]) < 26: j -= 1
    an = math.atan2(hy - pts[j][1], hx - pts[j][0])
    for da in (2.45, -2.45): cv.line([(hx, hy), (hx + 40 * math.cos(an + da), hy + 40 * math.sin(an + da))], col, 14, 0.95 * a)


def he_w(txt, sz):
    return hebrew_img(txt, sz).shape[1] - 20


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S)
    global FOCUS
    if D.get("focus"): FOCUS = tuple(float(x) for x in D["focus"])
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    HOLO = D.get("map_style") == "holo"
    G = HoloGeo(D.get("borders", 0.3)) if HOLO else Geo()
    PHL = []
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
        s["branch_paths"] = []
        for b in s.get("branches", []):
            b = b if isinstance(b, dict) else {"pts": b}
            b0 = A(b["at"]) if b.get("at") else s["f0"]
            s["branch_paths"].append((smooth([tuple(p) for p in b["pts"]]), b.get("col", GOLD), b0, float(b.get("dur", 1.1))))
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
    PH = {}
    for s in INFO:
        for ph in ([s["photo"]] if isinstance(s.get("photo"), dict) else s.get("photo") or []):
            im = cv2.imread(os.path.join(REPO, ph["src"])); bh_ = PY1 - PY0
            if im is None: raise SystemExit("missing photo " + ph["src"])
            k_ = max(W * 1.09 / im.shape[1], bh_ * 1.09 / im.shape[0]) * float(ph.get("zoom", 1.0))
            im = cv2.resize(im, None, fx=k_, fy=k_, interpolation=cv2.INTER_AREA if k_ < 1 else cv2.INTER_CUBIC)
            PH[ph["src"]] = im; ph["t0"], ph["t1"] = A(ph["at"]), A(ph["until"]); PHL.append(ph)
    FL = [dict(f, t0=A(f["at"]), t1=A(f["until"])) for f in D.get("fills", [])]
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
    INTRO = [dict(b, path=smooth([tuple(p) for p in b["pts"]])) for b in D.get("intro", [])]
    hook_img = hook_make(S, size=118); HY = D.get("hook_y", 800); HOOK_END = T.E(0)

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
                if b[0] < SAFE["x0"] + 8 or b[2] > SAFE["x1"] - 26 or b[1] < BAND[0] or b[3] > BAND[1]: continue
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
        base = np.clip(base * D.get("map_gain", 1.45), 0, 255)
        if dimk > 0: base = base * (1 - 0.8 * dimk)
        if endk > 0: base = base * (1 - 0.35 * endk)
        fl = [(f, win(t, f["t0"], f["t1"], 0.6, 0.4)) for f in FL]; fl = [x for x in fl if x[1] > 0.01]
        if fl:
            c_ = mt.apply(np.linalg.inv(M), np.array([[-40, -40], [W + 40, H + 40]], float))
            vb_ = (c_[:, 0].min(), c_[:, 1].min(), c_[:, 0].max(), c_[:, 1].max()); b8 = np.clip(base, 0, 255).astype(np.uint8)
            for f, fa in fl:
                mt.fill(b8, M, getattr(G.m, f["region"]), _hexf(f.get("col", "FFB84A").lstrip("#")), f.get("a", 0.42) * fa, vb_,
                        outline=_hexf(f.get("col", "FFB84A").lstrip("#")), lw=3, oalpha=0.8 * fa)
            base = b8.astype(np.float32)
        if HOOK_END < t < END0 + 0.4:             # darker behind the titles and captions, so gold text reads on the gold land
            base = base * (1 - (1 - TXT_SHADE) * seg(t, HOOK_END, HOOK_END + 0.5) * (1 - seg(t, END0, END0 + 0.4)))
        pk = max([win(t, p["t0"], p["t1"], 0.22, 0.22) for p in PHL] or [0.0])
        cv = Canvas(base)
        pfa = (1.0 if not PF else 1 - seg(t, PF[0], PF[1])) * (1 - 0.85 * dimk) * (1 - 0.5 * endk)
        # ---------------- hook arrows: already moving at frame 0, gone when the first line ends
        for j, b in enumerate(INTRO):
            aa = 1 - seg(t, HOOK_END + 0.1, HOOK_END + 0.5)
            if aa < 0.02: break
            draw_arrow(cv, M, b["path"], b.get("col", "#FF7A66"), 0.45 + 0.55 * ease(t / max(0.4, HOOK_END - 0.2)), aa)
        # ---------------- paths (gold, glowing), drawn in order
        for s in ST:
            if t < s["f0"]: continue
            u = ease((t - s["f0"]) / max(0.05, s["f1"] - s["f0"]))
            gone = 1.0 if s.get("i1") is None else 1 - seg(t, s["i1"] - 0.1, s["i1"] + 0.35)
            for pth, bcol, b0, bd in s["branch_paths"]:
                ub = ease((t - b0) / bd); aa = pfa * gone
                if ub <= 0.02 or aa < 0.02: continue
                draw_arrow(cv, M, pth, bcol, ub, aa)
            for pth, w0 in ([(s["path"], 1.0)] if s["path"] else []):
                sub = cut(pth, u)
                if len(sub) < 2: continue
                pts = [geo2px(M, x, y) for x, y in sub]
                age = 1.0 - 0.6 * seg(t, s["f1"] + 1.0, s["f1"] + 4.0)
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
                ia = win(t, s["t"] - 0.05, s["i1"], 0.25, 0.3) * (1 - endk) * (1 - dimk)
                if s.get("icon_hold") is not None: ia *= 1 - seg(t, s["t"] + s["icon_hold"], s["t"] + s["icon_hold"] + 0.4)
                pop = back(seg(t, s["t"] - 0.05, s["t"] + 0.4, lambda q: q)) if t < s["t"] + 0.4 else 1.0
                bob = 6 * math.sin((t - s["t"]) * 2.2)
                ix, iy = x + s.get("icon_dx", 0), y + s.get("icon_dy", -100) + bob
                if ia > 0.01:
                    cv.circ(ix, iy, 64 * max(0.05, pop), "#0B1730", 0.55 * ia, stroke=GOLD, lw=2.5)
                    if s.get("flag"): WG.flag(cv, s["flag"], ix, iy, 84 * max(0.05, pop), ia)
                    else: WG.emo(cv, s["icon"], ix, iy, 84 * max(0.05, pop), ia)
        # ---------------- modern map labels
        hook_a = 1 - seg(t, HOOK_END + 0.15, HOOK_END + 0.55)
        ban_a = max([win(t, b["t0"] - 0.1, b["t1"], 0.3, 0.3) for b in BAN] or [0.0])
        la = (1 - pk) * landed(t) * ((1 - hook_a) * (1 - ban_a) * (1 - endk) * (1 - dimk)) ** 2 * pfa
        if cur is not None and cur.get("labels") is False: la = 0.0
        if cur is not None and cur.get("icon_hold") is not None: la *= seg(t, cur["t"] + cur["icon_hold"] + 0.2, cur["t"] + cur["icon_hold"] + 0.6)
        if t >= END0: la = 0.0                    # no labels behind the end card or in the loop back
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
        # ---------------- real photos (band), above the map, under the titles
        if pk > 0.01:
            img = cv.out().astype(np.float32); cred = None
            for p in PHL:
                pa_ = win(t, p["t0"], p["t1"], 0.22, 0.22)
                if pa_ > 0.01: img = paste_photo(img, PH[p["src"]], p, t, pa_); cred = (p.get("credit"), pa_)
            cv = Canvas(img)
            if cred and cred[0]:
                with LAY.role("ref"):
                    ww = cv.tw(cred[0], 36) + 36
                    cv.rrect(CXS() - ww / 2, 1244, ww, 52, 22, "#0B1730", 0.72 * cred[1]); cv.text(cred[0], CXS(), 1270, 36, "#E6EAF0", cred[1], shadow=False, maxw=820)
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
        with LAY.role("brand"): cv.text("ISRAEL FACTS", 70, 282, 36, "#DDE3EC", 0.85, align="l", shadow=True, maxw=300)
        # ---------------- note pill (top left) and year counter (top right)
        top_a = 1.0
        if PROG:
            for w_ in PROG.get("show", [[0, "L1"]]):
                top_a = min(top_a, 1 - win(t, (A(w_[0]) - 0.1) if w_[0] != 0 else -1.0, A(w_[1]) + 0.25, 0.3, 0.3))
        top_a *= 1 - dimk
        if NOTE and top_a > 0.01:
            na = win(t, A(NOTE.get("at", "L1")) - 0.1, A(NOTE.get("until")) if NOTE.get("until") else END0, 0.3, 0.3) * top_a
            if na > 0.01:
                with LAY.role("note"): draw_pill(cv, NOTE.get("text"), NOTE.get("he"), 0, 350, na, left=62)
        if YR and top_a > 0.01:
            ya = win(t, YR[0]["t0"] - 0.1, Y_END, 0.3, 0.3) * top_a * (1 - dimk)
            i = max([k for k, y in enumerate(YR) if t >= y["t0"]] or [0]); y = YR[i]
            y0v = YR[i - 1]["year"] if i else y["year"]; u = eout((t - y["t0"]) / 0.8) if i and t >= y["t0"] else 1.0
            v = y0v + (y["year"] - y0v) * u
            if y0v < 0 < y["year"] and abs(v) < 0.5: v = 1
            if ya > 0.01:
                with LAY.role("year"):
                    lab = y.get("label") if (u >= 1 and y.get("label")) else yr_txt(v)
                    cv.text(lab, 905, 300, 60, "#FFFFFF", ya, align="r", shadow=True, maxw=420)
                    if y.get("he") and u >= 1:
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
                cv.text(bk["en"], CXS(), 470, bk.get("size", 110), GOLD, a, maxw=840, shadow=True, minsz=60)
                cv.c.restore()
                if bk.get("he"): hebrew(cv, bk["he"], CXS(), 560, 60, (255, 255, 255), a * seg(t, bk["t0"] + 0.05, bk["t0"] + 0.35))
        for s in INFO:
            ga = win(t, s["i0"] - 0.1, s["i1"], 0.3, 0.3) * (1 - endk)
            if s.get("tag") and ga > 0.01:
                with LAY.role("note"): draw_pill(cv, s["tag"], None, 0, 350, ga, left=62)
            a = win(t, s["i0"] - 0.1, s["i1"], 0.3, 0.3) * info_mult
            if a <= 0.01: continue
            pop = 0.92 + 0.08 * eout((t - s["i0"] + 0.1) / 0.35)
            with LAY.role("title"):
                if s.get("title"):
                    cv.c.save(); cv.c.translate(CXS(), 480); cv.c.scale(pop, pop); cv.c.translate(-CXS(), -480)
                    cv.text(s["title"], CXS(), 480, s.get("title_size", 118), GOLD, a, maxw=840, shadow=True, minsz=60)
                    cv.c.restore()
                if s.get("he"): hebrew(cv, s["he"], CXS(), 568, 60, (255, 255, 255), a * seg(t, s["i0"] + 0.1, s["i0"] + 0.4))
            ca = a * seg(t, s["i0"] + 0.2, s["i0"] + 0.5) * (1 - pk) ** 2
            if s.get("toll") and ca > 0.01:
                with LAY.role("caption"):
                    n_ = len(s["toll"]); gw = 24; cw_ = (850 - gw * (n_ - 1)) / n_
                    for j, (lb, vl) in enumerate(s["toll"]):
                        x0 = CXS() - 425 + j * (cw_ + gw)
                        cv.rrect(x0, 1040, cw_, 148, 26, "#0B1730", 0.86 * ca, stroke=GOLD, lw=2.2, sa=0.8 * ca)
                        with LAY.group():
                            cv.text(lb, x0 + cw_ / 2, 1076, 36, "#DDE3EC", ca, shadow=False, maxw=cw_ - 24)
                            cv.text(vl, x0 + cw_ / 2, 1138, 64, "#FFFFFF", ca, shadow=False, maxw=cw_ - 28, minsz=44)
            if ca > 0.01:
                with LAY.role("caption"):
                    if s.get("cap"): cv.text(s["cap"], CXS(), 1092, 54, "#FFFFFF", ca, maxw=840, shadow=True, minsz=38)
                    if s.get("cap_he"):
                        im = hebrew_img(s["cap_he"], 46, (242, 193, 78)); sc_ = min(1.0, 840 / im.shape[1])
                        cv.image(im, CXS(), 1162, sc_, ca); lay_img(im, CXS(), 1162, sc_, ca, s["cap_he"])
                ra = a * seg(t, s["i0"] + 0.35, s["i0"] + 0.65) * (1 - pk) ** 2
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
                if c.get("title"): cv.text(c["title"], CXS(), y, c.get("title_size", 96), GOLD, a, maxw=840); y += 92
                if c.get("he"): hebrew(cv, c["he"], CXS(), y, 60, (255, 255, 255), a); y += 120
                for ln in c.get("lines", []):
                    la_ = a * seg(t, c["t0"] + ln.get("delay", 0.3), c["t0"] + ln.get("delay", 0.3) + 0.4)
                    if ln.get("text"):
                        sz_ = ln.get("size", 70); n_ = 2 if cv.tw(ln["text"].replace("*", ""), sz_) > 830 else 1
                        WG.title(cv, ln["text"], y + (n_ - 1) * sz_ * 1.18 / 2, la_, sz_, maxw=830); y += n_ * sz_ * 1.18 + 24
                    if ln.get("he"):
                        im = hebrew_img(ln["he"], ln.get("he_size", 48), (242, 193, 78)); sc_ = min(1.0, 840 / im.shape[1])
                        cv.image(im, CXS(), y, sc_, la_); lay_img(im, CXS(), y, sc_, la_, ln["he"]); y += ln.get("he_size", 48) * 1.5 + 22
                if c.get("src"):
                    sa = a * seg(t, c["t0"] + 0.8, c["t0"] + 1.2)
                    with LAY.role("ref"): draw_pill(cv, c["src"], c.get("src_he"), CXS(), c.get("src_y", 1246), sa)
        # ---------------- end cards (part 2, follow, DEBUNK / IDEA)
        for c in CARDS_S:
            a = win(t, c["t0"] - 0.1, c["t1"], 0.3, 0.3)
            if a <= 0.01: continue
            if "|" in c["text"]:                       # two lines: the ask, then the word to comment, as big as fits
                l1, l2 = c["text"].split("|", 1); s2_ = 84
                while cv.tw(l2.replace("*", ""), s2_) > 760: s2_ -= 2
                with LAY.role("end card"):
                    WG.panel(cv, 70, 800 - 155, 840, 310, a)
                    WG.title(cv, l1, 712, a, 56, maxw=790); WG.title(cv, l2, 796, a, s2_, maxw=790)
                    if c.get("he"): hebrew(cv, c["he"], CXS(), 892, 48, (242, 193, 78), a)
                continue
            with LAY.role("end card"):
                two = cv.tw(c["text"].replace("*", "").replace("|", " "), 60) > 790
                hh = (150 if not two else 230) + (80 if c.get("he") else 0)
                WG.panel(cv, 70, 800 - hh / 2, 840, hh, a)
                ty = 800 - (40 if c.get("he") else 0)
                WG.title(cv, c["text"].replace("|", " "), ty, a, 60, maxw=790)
                if c.get("he"): hebrew(cv, c["he"], CXS(), ty + (118 if two else 82), 46, (242, 193, 78), a)
        out = cv.out().astype(np.float32)
        out = paste_hook(out, hook_img, t, HOOK_END, HY)
        c2 = Canvas(out)
        if HE:
            with LAY.role("subtitle"):
                CM._draw_subs(c2, CH, t, 1374, 56)
                for txt, h0, h1 in HE:
                    if h0 - 0.05 <= t <= h1:
                        al = min(1, (t - (h0 - 0.05)) / 0.1) * min(1, (h1 - t) / 0.1 + 1e-4)
                        s2 = 40; im = hebrew_img(txt, s2, (242, 193, 78))
                        while im.shape[1] > 800 and s2 > 36: s2 -= 2; im = hebrew_img(txt, s2, (242, 193, 78))
                        sc_ = min(1.0, 800 / im.shape[1]); w_ = im.shape[1] * sc_ + 40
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
