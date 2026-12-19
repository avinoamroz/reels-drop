"""star_story (@noamroz__, 19 Dec 2026, built for magen_david_origin): the life story of one symbol, told beat by beat.

Look (v2): the holo map behind everything flies to where each beat happened (lit country), a glass stage in the visual
zone holds either the geometric symbol (a clean hexagram that DRAWS itself line by line, glowing) in a variant, or a
real photo with a credit line. Brand strip at y 276, a big rolling yellow year (y 372) and one kicker line (y 462) in
the title zone, a thin timeline track with a playhead and beat dots at the bottom of the stage (no text on it), source
label 1290, subtitles in their own band (1378). Hook from frame 0 over the star being drawn (motion from frame 0);
on `loop_at` the stage, the hook and the opening map come back (circular ending, last 0.5 s dissolves into frame 0).

Star variants (beat kind "star", key `v`):
  draw    the star draws itself (sky lines, glow); default
  shield  a shield outline grows around the star (legend)
  seal    a small bronze oval seal stone with the star cut in
  many    the star repeats as a soft ornament pattern (decoration everywhere)
  badge   a plain yellow star patch on dark cloth (no words, no people)
  flag    a waving white flag with two blue stripes and the blue star (Israel)

data keys (anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  brand    {topic, year}                     "ISRAEL FACTS · NOAM ROZ · <TOPIC> <YEAR>"
  span     [-700, 2026]                      timeline track ends (year < 0 = BCE)
  cam0     [lon, lat, width_deg]             opening map
  beats    [{at, kind: star|photo, v, file, credit, kb, year, title, cam: [lon, lat, width_deg], lit: ISO3, dot: true}]
           each beat runs until the next one; `year` rolls the yellow year + moves the playhead; `title` = kicker
           (*word* = sky); photo: file (repo path), credit (36 px line), kb [cx0, cy0, z0, cx1, cy1, z1]
  loop_at  anchor: hook, star and opening map come back
"""
import os, sys, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import holo as HO

GOLD = "#FFC94D"; GLASS = "#071430"; EDGE = "#9FD8F0"; BLUE = "#0038B8"; BRONZE = "#B08A5A"
PX0, PX1, PY0, PY1 = 60, 920, 540, 1250
SCX, SCY = 490, 860                       # stage centre
TRACK_Y = 1214; TX0, TX1 = 110, 870


def _photo(path):
    p = path if os.path.isabs(path) else os.path.join(REPO, path)
    if not os.path.exists(p):
        subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + path], check=False, capture_output=True)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: raise SystemExit(f"star_story: cannot read photo {path}")
    return im


def _kb(im, w, h, cx, cy, z):
    ih, iw = im.shape[:2]; s = max(w / iw, h / ih) * max(1.0, z); cw, ch = w / s, h / s
    x0 = min(max(cx * iw - cw / 2, 0), iw - cw); y0 = min(max(cy * ih - ch / 2, 0), ih - ch)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)


def _rich(cv, txt, cx, cy, sz, a, hl=SKY, maxw=840):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:;").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    cv.rich(parts, cx, cy, sz, a, maxw)


def _tri(cx, cy, r, rot, up):
    ph = (-math.pi / 2 if up else math.pi / 2) + rot
    return [(cx + r * math.cos(ph + i * 2 * math.pi / 3), cy + r * math.sin(ph + i * 2 * math.pi / 3)) for i in range(3)]


def _partial(pts, u):
    """closed polygon pts drawn to fraction u of its perimeter -> polyline"""
    P = pts + [pts[0]]; L = [math.dist(P[i], P[i + 1]) for i in range(len(P) - 1)]; tot = sum(L); d = u * tot; out = [P[0]]
    for i, l in enumerate(L):
        if d >= l: out.append(P[i + 1]); d -= l
        else:
            f = d / l if l else 0; out.append((P[i][0] + (P[i + 1][0] - P[i][0]) * f, P[i][1] + (P[i + 1][1] - P[i][1]) * f)); break
    return out


def hexagram(cv, cx, cy, r, u, rot, col, a, lw=10, glow=True, fill=None, fa=0.0):
    """two interlaced triangles drawn to fraction u (first the up triangle, then the down one)"""
    if a <= 0.01: return
    t1, t2 = _tri(cx, cy, r, rot, True), _tri(cx, cy, r, rot, False)
    if fill and fa > 0.01:
        c = cv.c
        for tri in (t1, t2):
            c.new_path(); c.move_to(*tri[0]); c.line_to(*tri[1]); c.line_to(*tri[2]); c.close_path(); cv.col(fill, fa * a); c.fill()
    for tri, uu in ((t1, min(1, u * 2)), (t2, max(0, u * 2 - 1))):
        if uu <= 0: continue
        pl = _partial(tri, uu)
        if len(pl) < 2: continue
        if glow:
            cv.line(pl, col, lw * 3.2, 0.12 * a); cv.line(pl, col, lw * 1.8, 0.22 * a)
        cv.line(pl, col, lw, a)
        if uu < 1: cv.circ(pl[-1][0], pl[-1][1], lw * 0.9, WHITE, a)


def run(S):
    import cairo as _c; globals()["cairo"] = _c
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at
    R = HO.Holo(); END = T.END
    Y0, Y1 = D.get("span", [-700, 2026])
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None

    def camv(lon, lat, wd, sy=860.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return np.array([lon, lat, math.log(W / (wd * cosf)), cosf, sy], float)

    BEATS = [dict(b, t0=A(b["at"])) for b in D["beats"]]
    for k, b in enumerate(BEATS):
        b["t1"] = BEATS[k + 1]["t0"] if k + 1 < len(BEATS) else (LOOP if LOOP else END)
        if b.get("kind") == "photo": b["im"] = _photo(b["file"])
    K0 = camv(*D["cam0"])
    keys = [(0.0, 5.0, camv(D["cam0"][0], D["cam0"][1], D["cam0"][2] * 0.85))]
    for b in BEATS:
        if b.get("cam"): keys.append((b["t0"] - 0.2, 1.3, camv(*b["cam"])))
    if LOOP is not None: keys.append((LOOP - 0.2, 0.9, K0))

    def cam_at(t):
        cur = K0
        for i, (t0, d, k) in enumerate(keys):
            if t < t0: break
            prev = cur; u = ease((t - t0) / d) if i else eout((t - t0) / d); cur = prev + (k - prev) * min(1, u)
        return cur

    def beat_at(t):
        cur = None
        for b in BEATS:
            if t >= b["t0"] - 0.001: cur = b
        return cur

    def xof(y): return TX0 + (float(y) - Y0) / (Y1 - Y0) * (TX1 - TX0)
    YEARS = [(b["t0"], b["year"]) for b in BEATS if b.get("year") is not None]
    DOTS = [(b["t0"], b["year"]) for b in BEATS if b.get("year") is not None and b.get("dot", True)]

    def year_at(t):
        cur, prev, t0 = None, None, 0
        for tt, y in YEARS:
            if t >= tt: prev, cur, t0 = cur, y, tt
        if cur is None: return None
        if prev is None or prev < 0 or cur < 0: return cur     # no roll across eras (a frame must never show a year that is not a beat)
        u = ease(seg(t, t0, t0 + 0.8, lambda v: v)); return prev + (cur - prev) * u

    def ytxt(y):
        y = int(round(y))
        if y < 0: return f"c. {-y} BCE"
        return str(y)

    BRAND = " ".join(x for x in ["ISRAEL FACTS · NOAM ROZ · " + D.get("brand", {}).get("topic", "FACTS").upper(), str(D.get("brand", {}).get("year", 2026) or "")] if x)
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    hook_img = hook_make(S, size=D.get("hook_size", 100)); HY = D.get("hook_y", 400)
    CH = sub_chunks(T, S.get("subs_replace"))
    gw, gh = PX1 - PX0, PY1 - PY0
    yv = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - yv / 520, 0, 1) ** 1.6 * 0.5, np.clip((yv - 1250) / 670, 0, 1) ** 1.2 * 0.55))[..., None]
    FLAGW, FLAGH = 700, 500
    _ys, _xs = np.mgrid[0:FLAGH, 0:FLAGW].astype(np.float32)

    def flag_img(t):
        sf = cairo.ImageSurface(cairo.FORMAT_ARGB32, FLAGW, FLAGH); c = cairo.Context(sf)
        c.set_source_rgb(1, 1, 1); c.paint(); c.set_source_rgb(*rgb(BLUE))
        c.rectangle(0, FLAGH * 0.10, FLAGW, FLAGH * 0.15); c.fill(); c.rectangle(0, FLAGH * 0.75, FLAGW, FLAGH * 0.15); c.fill()
        r = FLAGH * 0.21; cx, cy = FLAGW / 2, FLAGH / 2; c.set_line_width(FLAGH * 0.035); c.set_line_join(cairo.LINE_JOIN_MITER)
        for up in (True, False):
            p = _tri(cx, cy, r, 0, up); c.move_to(*p[0]); c.line_to(*p[1]); c.line_to(*p[2]); c.close_path(); c.stroke()
        arr = np.ndarray((FLAGH, FLAGW, 4), np.uint8, sf.get_data()).copy()
        dy = 16 * np.sin(_xs / FLAGW * 2 * math.pi * 1.2 - t * 3.0) * (_xs / FLAGW)
        sh = 1 + 0.10 * np.cos(_xs / FLAGW * 2 * math.pi * 1.2 - t * 3.0) * (_xs / FLAGW)
        out = cv2.remap(arr, _xs, (_ys + dy).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        out[..., :3] = np.clip(out[..., :3].astype(np.float32) * sh[..., None], 0, 255).astype(np.uint8)
        rgba = out[..., [2, 1, 0, 3]]                     # cairo BGRA -> RGBA for Canvas.image
        return rgba

    def stage_star(cv, b, t, a):
        v = b.get("v", "draw"); t0 = b["t0"] if b is not None else 0.0
        rot = math.radians(6 * math.sin(t * 0.5))
        if v == "draw":
            u = 0.18 + 0.82 * eout(seg(t, 0, 1.3, lambda x: x)) if t < 1.4 else 1.0
            if t0 > 0.5: u = eout(seg(t, t0, t0 + 1.2, lambda x: x))
            hexagram(cv, SCX, SCY, 250, u, rot, SKY, a, lw=11, fill=SKY, fa=0.06)
        elif v == "shield":
            u = eout(seg(t, t0, t0 + 1.0, lambda x: x))
            pts = [(SCX - 270, SCY - 290), (SCX + 270, SCY - 290), (SCX + 270, SCY + 20), (SCX, SCY + 320), (SCX - 270, SCY + 20)]
            cv.line(_partial(pts, u), GOLD, 9, 0.9 * a); hexagram(cv, SCX, SCY - 20, 190, 1.0, rot, SKY, a, lw=9)
        elif v == "seal":
            sc = 0.6 + 0.4 * eout(seg(t, t0, t0 + 0.8, lambda x: x)); c = cv.c
            c.save(); c.translate(SCX, SCY); c.scale(sc, sc * 1.25); c.arc(0, 0, 210, 0, 2 * math.pi); c.restore()
            cv.col(BRONZE, 0.85 * a); c.fill_preserve(); cv.col("#E8D2A8", 0.9 * a); c.set_line_width(6); c.stroke()
            hexagram(cv, SCX, SCY, 150 * sc, eout(seg(t, t0 + 0.3, t0 + 1.3, lambda x: x)), 0, "#3B2A16", a, lw=8, glow=False)
        elif v == "many":
            for j in range(-2, 3):
                for i in range(-2, 3):
                    x = SCX + i * 170 + (85 if j % 2 else 0); y = SCY + j * 150
                    if abs(x - SCX) > 400 or abs(y - SCY) > 320: continue
                    pa = seg(t, t0 + 0.1 * (abs(i) + abs(j)), t0 + 0.1 * (abs(i) + abs(j)) + 0.5)
                    hexagram(cv, x, y, 62, 1.0, rot * 2, SKY if (i, j) == (0, 0) else EDGE, a * pa * (1 if (i, j) == (0, 0) else 0.45), lw=5, glow=(i, j) == (0, 0))
        elif v == "badge":
            sc = 0.9 + 0.1 * eout(seg(t, t0, t0 + 0.6, lambda x: x))
            cv.rrect(SCX - 330, SCY - 300, 660, 600, 18, "#1A1A22", 0.9 * a)
            hexagram(cv, SCX, SCY, 210 * sc, 1.0, 0, "#2A2410", a, lw=6, glow=False, fill="#E8C330", fa=1.0)
        elif v == "flag":
            im = flag_img(t); sc = 0.9 + 0.1 * eout(seg(t, t0, t0 + 0.8, lambda x: x))
            cv.image(im, SCX, SCY, 1.12 * sc, a)

    def frame(t):
        b = beat_at(t)
        v = cam_at(t)
        lit = {}
        for bb in BEATS:
            if bb.get("lit"):
                la = win(t, bb["t0"], bb["t1"] + 0.2, 0.4, 0.4)
                if la > 0.01: lit[bb["lit"]] = max(lit.get(bb["lit"], 0), la)
        isr = 0.0
        for bb in BEATS:
            if bb.get("isr_flag"): isr = max(isr, win(t, bb["t0"], bb["t1"] + 0.2, 0.6, 0.4))
        img, M = R.render(R.MR.view(v[0], v[1], math.exp(v[2]), v[3], v[4]), H, t, lit, {}, {}, isr)
        base = img.astype(np.float32) * VIG * 0.92
        reg = base[PY0:PY1, PX0:PX1]; base[PY0:PY1, PX0:PX1] = reg * 0.55 + cv2.GaussianBlur(reg, (0, 0), 12) * 0.25
        looping = LOOP is not None and t >= LOOP
        # photo stage (drawn into the base before the vector layers)
        if b is not None and b.get("kind") == "photo" and not looping:
            pa = win(t, b["t0"], b["t1"] + 0.15, 0.3, 0.25)
            kb = b.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]; u = seg(t, b["t0"], b["t1"], lambda x: x)
            pw, ph = gw - 40, 620
            im = _kb(b["im"], pw, ph, kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
            y0 = PY0 + 20; x0 = PX0 + 20
            base[y0:y0 + ph, x0:x0 + pw] = base[y0:y0 + ph, x0:x0 + pw] * (1 - pa) + im * pa
        cv = Canvas(base)
        cv.rrect(PX0, PY0, gw, gh, 34, GLASS, 0.35, stroke=EDGE, lw=2, sa=0.35)
        # star stage
        if looping:
            sa = seg(t, LOOP, LOOP + 0.4)
            hexagram(cv, SCX, SCY, 250, 0.18 + 0.82 * seg(t, LOOP, END), math.radians(6 * math.sin(t * 0.5)), SKY, sa, lw=11, fill=SKY, fa=0.06)
        elif b is None or b.get("kind", "star") == "star":
            sa = win(t, b["t0"] if b else 0, (b["t1"] if b else END) + 0.15, 0.25 if (b and b["t0"] > 0.5) else 0.0, 0.25)
            stage_star(cv, b or dict(t0=0.0), t, sa)
        if b is not None and b.get("kind") == "photo" and b.get("credit") and not looping:
            with LAY.role("credit"): cv.text(b["credit"], CX, 1180, 36, "#C9D6EA", win(t, b["t0"], b["t1"], 0.3, 0.25), bold=False, maxw=820)
        # timeline track (graphics only)
        ta = 1 - (seg(t, LOOP - 0.3, LOOP) if LOOP is not None else 0)
        if not (b is not None and b.get("kind") == "photo" and b.get("credit")):
            cv.line([(TX0, TRACK_Y), (TX1, TRACK_Y)], "#FFFFFF", 2, 0.25 * ta)
            for d0, dy in DOTS:
                if t >= d0: cv.circ(xof(dy), TRACK_Y, 7, YEL, 0.9 * ta)
                else: cv.circ(xof(dy), TRACK_Y, 5, "#FFFFFF", 0.3 * ta)
            yy = year_at(t)
            if yy is not None:
                x = xof(yy); cv.line([(x, TRACK_Y - 18), (x, TRACK_Y + 18)], YEL, 3, ta); cv.circ(x, TRACK_Y, 11, YEL, 0.35 * ta)
        # title zone: hook (frame 0 and loop) or brand + year + kicker
        hook_on = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        ba_ = 1 - hook_on
        if ba_ > 0.01:
            with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#9FD8F0", ba_, 1.0, cols=BRAND_COLS, maxw=SAFE["w"] - 40)
            yy = year_at(t)
            if yy is not None:
                with LAY.role("year"): cv.text(ytxt(yy), CX, 372, 104, YEL, ba_ * seg(t, YEARS[0][0], YEARS[0][0] + 0.3), maxw=820)
            if b is not None and b.get("title"):
                with LAY.role("title"): _rich(cv, b["title"], CX, 470, 54, ba_ * win(t, b["t0"], b["t1"] + 0.1, 0.3, 0.2))
        draw_sources(cv, S, T, t)
        out = cv.out().astype(np.float32)
        if hook_on > 0.01:
            pop = 0.94 + 0.06 * eout(t / 0.2) if t < 1 else 1.0
            lay_img(hook_img, CX, HY, pop, hook_on, "hook", role="hook"); out = HK.paste(out, hook_img, CX, HY, pop, hook_on)
        cv2_ = Canvas(out); _subs(cv2_, t)
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    def _subs(cv, t):
        if t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1): return
        with LAY.role("subtitle"):
            for txt, a, b in CH:
                if a - 0.05 <= t <= b:
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 56
                    ws = txt.split(); lines = [txt]
                    while cv.tw(txt, sz) > 800 and sz > 46: sz -= 2
                    if cv.tw(txt, sz) > 800 and len(ws) > 1:
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = 40 + 64 * len(lines); yc = 1390
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.78 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * 64, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    ev = [(0.05, "whoosh", -30)] + [(b["t0"], "tick" if b.get("kind") == "star" else "whoosh", -30) for b in BEATS if b["t0"] > 0.5]
    if LOOP is not None: ev.append((LOOP, "whoosh", -30))
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
