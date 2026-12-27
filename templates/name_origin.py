"""name_origin (@noamroz__, 15 Dec 2026, Hebrew names series: name_michael, name_gabriel, name_daniel, name_hannah,
name_john; Noam 15 Dec: "Is your name Michael? Your name might be Hebrew ... If your name is not Michael, tag a Michael").
One spec shape for the whole series: only the name, letters, meaning, verse, versions and photos change.

Beats (anchors as everywhere: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  frame 0   the hook card (title zone) over the English name in huge letters (visual zone); voice from frame 0
  morph     the English letters drop away one by one while the Hebrew name is written in, right to left (yellow)
  parts     the Hebrew word sits on top, each part lights up yellow when its row lands: Hebrew part, transliteration (sky),
            English gloss (yellow); then the rows give way to the meaning card ("Who is like God?")
  verse     full-bleed real photo (codex / scroll), verse card: reference big in yellow + a short line under it
  versions  full-bleed photo (dimmed), 2 x 3 chips: flag + the name in that language + the language
  age       full-bleed photo, big yellow number card (counts up), e.g. "2,000+" / "years old"
  tag       "Not a Michael?" / "Tag one" + pointing emoji
  follow    "Follow @noamroz__" / "for your name next"
  hook_back the English name and the hook come back on the loop line; the last 0.5 s dissolves into frame 0

Safe layout (core/base.py SAFE, enforced): text inside x 60 to 920, y 250 to 1500, centred on x 490; titles y 400,
main visual 540 to 1260, photo credit 1236, source label 1290, subtitles 1405. One card at a time in the visual zone.

data keys:
  name       "Michael"            he: "מיכאל"   tr: "Mikha'el" (small sky line under the Hebrew name)
  morph      {at, dur}            default at "L0e-0.1", dur 0.9
  word_parts [[he, row_index], ...]   the Hebrew word split in logical order; a part lights up when its row lands
             (omit: the whole word lights up with the first row)
  parts      {at, until, rows: [{he, tr, en, at}]}   up to 3 rows
  meaning    {at, until, text, sub}
  verse      {at, until, ref, sub}
  versions   {at, until, items: [{flag, name, lang, at}]}   up to 6 (2 columns); items without "at" pop 0.18 s apart
  age        {at, until, value, from, prefix, suffix, sub}
  tag        {at, until, top, big, emoji}
  follow     {at, until, text, sub}
  photos     [{file, at, until, credit, kb: [cx0, cy0, z0, cx1, cy1, z1], dim}]   repo paths (photos/x.jpg or
             templates/photos/...); a missing file is pulled into the sparse CI checkout
  hook_back  anchor (default start of the last line)
  name_y (900), name_size (230), he_y (640 during parts, 900 otherwise), title_y (400), hook_y (400)
"""
import os, sys, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *

SOFT = "#C9D6EA"; INK = "#0B1730"


def _load(path):
    p = path if os.path.isabs(path) else os.path.join(REPO, path)
    if not os.path.exists(p):                          # the CI checkout is sparse (templates/ only): pull the photo in
        subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + path], check=False, capture_output=True)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: raise SystemExit(f"name_origin: cannot read photo {path}")
    return im


def _kb(im, cx, cy, z):
    h, w = im.shape[:2]; s = max(W / w, H / h) * max(1.0, z)
    cw, ch = W / s, H / s
    x0 = min(max(cx * w - cw / 2, 0), w - cw); y0 = min(max(cy * h - ch / 2, 0), h - ch)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)


_HE = {}
def he_img(txt, sz, col):
    k = (txt, int(sz), tuple(col))
    if k not in _HE: _HE[k] = hebrew_img(txt, sz, col)
    return _HE[k]


def he_parts(cv, parts, cx, cy, sz, a, lit):
    """Hebrew parts (logical order) laid out right to left; part k yellow when lit[k]"""
    ims = [he_img(p, sz, (255, 210, 63) if lit[k] else (255, 255, 255)) for k, p in enumerate(parts)]
    ws = [im.shape[1] - 20 for im in ims]; tot = sum(ws); x = cx + tot / 2
    with LAY.group():
        for im, w in zip(ims, ws):
            cv.image(im, x - w / 2, cy, 1.0, a); lay_img(im, x - w / 2, cy, 1.0, a, "he part"); x -= w
    return tot


def run(S):
    D = S["data"]; work = workdir(S)
    use_safe(S); CX = CXS()
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.7)); A = T.at
    NL = len(T.L)
    win2 = lambda t, a, b, fi=0.3, fo=0.3: win(t, a, b, fi, fo)

    P = [dict(p, t0=A(p["at"]), im=_load(p["file"])) for p in D.get("photos", [])]
    for k, p in enumerate(P): p["t1"] = A(p.get("until"), P[k + 1]["t0"] if k + 1 < len(P) else T.END - 0.6)
    XF = 0.3

    MO = D.get("morph", {}); M0 = A(MO.get("at"), T.E(0) - 0.1); MD = float(MO.get("dur", 0.9))
    HB = A(D.get("hook_back"), T.S(NL - 1))
    PR = D.get("parts") or {}; ROWS = [dict(r, t0=A(r["at"])) for r in PR.get("rows", [])]
    PR_T0 = A(PR.get("at"), ROWS[0]["t0"] - 0.3 if ROWS else 0); PR_T1 = A(PR.get("until"), T.END)
    MN = D.get("meaning") or {}; MN_T0 = A(MN.get("at"), T.END); MN_T1 = A(MN.get("until"), T.END)
    VS = D.get("verse") or {}; VS_T0 = A(VS.get("at"), T.END); VS_T1 = A(VS.get("until"), T.END)
    VR = D.get("versions") or {}; VR_T0 = A(VR.get("at"), T.END); VR_T1 = A(VR.get("until"), T.END)
    ITEMS = []
    VMAP = bool(VR.get("map"))                      # v2 (Noam 15 Dec): world map, countries light up one by one, one big card at a time
    for k, it in enumerate(VR.get("items", [])[:12 if VMAP else 6]):
        t_ = A(it["at"]) if it.get("at") is not None else (ITEMS[-1]["t0"] + 0.18 if ITEMS else VR_T0 + 0.3)
        ITEMS.append(dict(it, t0=t_))
    AG = D.get("age") or {}; AG_T0 = A(AG.get("at"), T.END); AG_T1 = A(AG.get("until"), T.END)
    TG = D.get("tag") or {}; TG_T0 = A(TG.get("at"), T.END); TG_T1 = A(TG.get("until"), T.END)
    FL = D.get("follow") or {}; FL_T0 = A(FL.get("at"), T.END); FL_T1 = A(FL.get("until"), T.END)
    WP = D.get("word_parts") or [[D["he"], 0]]

    cards = screen_cards(S, T); CH = sub_chunks(T, S.get("subs_replace")); hook_img = hook_make(S)
    HY = D.get("hook_y", 400); TY = D.get("title_y", 400)
    NY = D.get("name_y", 900); NSZ = D.get("name_size", 230)
    y_ = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - y_ / 560, 0, 1) ** 1.5 * 0.62, np.clip((y_ - 1150) / 770, 0, 1) ** 1.1 * 0.7))[..., None]
    NAVY = np.array([97, 50, 22], np.float32)
    EN = D["name"].upper()

    MR = MapR() if VMAP else None; MV = VR.get("view", [25.0, 30.0, 3.3, 720.0]); _mc = {}
    def map_bg(lit):
        k = tuple(lit)
        if k not in _mc:
            if len(_mc) > 14: _mc.clear()
            lon, lat, kk, sy = MV
            img, M = MR.render(MR.view(lon, lat, kk, 1.0, sy), H, hi=[c for c in lit], hi_a={c: 0.92 for c in lit}, hi_c={c: SKY for c in lit})
            _mc[k] = (img.astype(np.float32), M)
        return _mc[k]

    def base_at(t):
        out = bars_moving_bg(t, 14.0)
        if VMAP:
            ma_ = win(t, VR_T0 - 0.3, VR_T1 + 0.3, 0.3, 0.3)
            if ma_ > 0.001:
                lit = [it["code"] for it in ITEMS if it.get("code") and t >= it["t0"]]
                img, M = map_bg(lit)
                lay = img * VIG
                for it in ITEMS:                                   # yellow pin pulse where each version lives
                    if it.get("lon") is None or t < it["t0"]: continue
                    x, y = geo2px(M, it["lon"], it["lat"]); u = min(1.0, (t - it["t0"]) / 0.4)
                    r = 9 + 10 * (1 - u) * (t - it["t0"] < 0.4)
                    cv2.circle(lay, (int(x), int(y)), int(r + 4), (20, 23, 11), -1, cv2.LINE_AA)
                    cv2.circle(lay, (int(x), int(y)), int(r), (63, 210, 255), -1, cv2.LINE_AA)
                out = out * (1 - ma_) + lay * ma_
        for p in P:
            a = win(t, p["t0"] - XF, p["t1"] + XF, XF, XF)
            if a <= 0.001: continue
            kb = p.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]
            u = ease((t - p["t0"]) / max(0.5, p["t1"] - p["t0"]))
            img = _kb(p["im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
            dim = p.get("dim", 0.45); lay = img * (1 - dim) * VIG + NAVY * dim * 0.35
            out = out * (1 - a) + lay * a
        return out

    def en_name(cv, t, a, out_u):
        """the English name, letter by letter; out_u 0..1 drops the letters away left to right"""
        sz = NSZ
        while cv.tw(EN, sz) > SAFE["w"] - 120 and sz > 80: sz -= 4      # room for the letters to tilt as they fall
        x = CX - cv.tw(EN, sz) / 2; n = len(EN)
        with LAY.group("name"):
            for k, ch in enumerate(EN):
                w_ = cv.tw(ch, sz); u = min(1.0, max(0.0, (out_u - 0.45 * k / max(1, n - 1)) / 0.3))   # letter k gone by 0.3 + 0.45 k/(n-1)
                la = a * (1 - u)
                if la > 0.01:
                    c = cv.c; c.save(); c.translate(x + w_ / 2, NY + 140 * u * u); c.rotate(0.5 * u * (1 if k % 2 else -1)); c.translate(-(x + w_ / 2), -NY)
                    cv.text(ch, x + w_ / 2, NY, sz, WHITE, la, maxw=2000)
                    c.restore()
                x += w_

    def he_name(cv, t, cy, sz, a, wipe=1.0, lit=None, col_all=None):
        if a <= 0.01: return
        if wipe >= 0.999:
            parts = [p for p, _ in WP]; lit_ = lit if lit is not None else [col_all is not None] * len(parts)
            he_parts(cv, parts, CX, cy, sz, a, lit_); return
        im = he_img(D["he"], sz, (255, 210, 63)); w = im.shape[1]; k = int(w * (1 - wipe))
        if k < w - 2:
            cut = im.copy(); cut[:, :k, 3] = 0
            cv.image(cut, CX, cy, 1.0, a)
            if wipe > 0.5: lay_img(im, CX, cy, 1.0, a, D["he"], role="name")

    def frame(t):
        cv = Canvas(base_at(t))
        mu = seg(t, M0, M0 + MD, lambda u: u)
        # ---- frame 0 / loop: English name, morphing into Hebrew
        back = seg(t, HB, HB + 0.35)
        if t < M0 + MD or back > 0:
            pop = 0.96 + 0.04 * eout(t / 0.25)
            ea = (1.0 if t < HB else back)
            c = cv.c; c.save(); c.translate(CX, NY); c.scale(pop, pop); c.translate(-CX, -NY)
            en_name(cv, t, ea, mu if t < HB else 0.0)
            c.restore()
        he_a = 0.0
        p_on = win2(t, PR_T0, PR_T1)
        if M0 <= t < HB:
            he_a = 1 - seg(t, PR_T1 - 0.3, PR_T1)                  # the Hebrew name stays until the parts/meaning beat ends
            ny = NY + (D.get("he_y", 640) - NY) * ease(seg(t, PR_T0 - 0.2, PR_T0 + 0.4, lambda u: u))
            sz = 200 - 50 * ease(seg(t, PR_T0 - 0.2, PR_T0 + 0.4, lambda u: u))
            lit = [t >= ROWS[r]["t0"] if r < len(ROWS) else False for _, r in WP] if ROWS and t >= PR_T0 else None
            wipe = ease(seg(t, M0 + 0.35 * MD, M0 + 1.05 * MD, lambda u: u))     # Hebrew is written in as the last English letters fall
            he_name(cv, t, ny, sz, he_a, wipe, lit=lit if t >= PR_T0 else [True] * len(WP))
            ta = he_a * seg(t, M0 + MD, M0 + MD + 0.3) * (1 - seg(t, PR_T0 - 0.3, PR_T0))
            if ta > 0.01 and D.get("tr"):
                with LAY.role("translit"): cv.text(D["tr"], CX, NY + 175, 64, SKY, ta, maxw=SAFE["w"])
        # ---- parts rows
        ra_all = p_on * (1 - seg(t, MN_T0 - 0.3, MN_T0))
        if ra_all > 0.01:
            for k, r in enumerate(ROWS[:3]):
                ra = ra_all * seg(t, r["t0"] - 0.05, r["t0"] + 0.25)
                if ra <= 0.01: continue
                y = 820 + 150 * k; dy = 30 * (1 - eout(seg(t, r["t0"] - 0.05, r["t0"] + 0.3, lambda u: u)))
                cv.rrect(60, y - 62 + dy, 860, 124, 26, INK, 0.92 * ra, stroke=SKY, lw=2, sa=0.5 * ra)
                with LAY.role("part"):
                    im = he_img(r["he"], 92, (255, 255, 255)); s_ = min(1.0, 220 / max(1, im.shape[1] - 20))
                    cv.image(im, 790, y + dy, s_, ra); lay_img(im, 790, y + dy, s_, ra, r["he"])
                    cv.text(r.get("tr", ""), 610, y + dy, 56, SKY, ra, maxw=170, shadow=False)
                    cv.text("= " + r["en"], 300, y + dy, 64, YEL, ra, maxw=420, shadow=False)
        # ---- meaning card
        ma = win2(t, MN_T0 - 0.1, MN_T1)
        if ma > 0.01:
            y = 980; WG.panel(cv, 60, y - 190, 860, 380, ma, stroke=YEL)
            with LAY.role("meaning"):
                k_ = 1 + 0.25 * (1 - eout(seg(t, MN_T0 - 0.1, MN_T0 + 0.25, lambda u: u)))
                c = cv.c; c.save(); c.translate(CX, y - 20); c.scale(k_, k_); c.translate(-CX, -(y - 20))
                WG.title(cv, "*" + MN["text"] + "*", y - 20 - (30 if MN.get("sub") else 0), ma, MN.get("size", 96), maxw=780)
                c.restore()
                if MN.get("sub"): cv.text(MN["sub"], CX, y + 110, 48, SOFT, ma, bold=False, maxw=760)
        # ---- verse card
        va = win2(t, VS_T0, VS_T1)
        if va > 0.01:
            y = 900; WG.panel(cv, 60, y - 180, 860, 360, va, stroke=YEL)
            with LAY.role("verse"):
                cv.text(VS["ref"], CX, y - 50, VS.get("size", 120), YEL, va, maxw=780)
                if VS.get("sub"): cv.text(VS["sub"], CX, y + 85, 56, WHITE, va, maxw=780)
        # ---- versions chips
        ca_all = win2(t, VR_T0, VR_T1)
        if ca_all > 0.01 and VMAP:                                  # one big card at a time, low in the visual zone
            cur = [k for k, it in enumerate(ITEMS) if t >= it["t0"] - 0.05]
            if cur:
                k = cur[-1]; it = ITEMS[k]; u = seg(t, it["t0"] - 0.05, it["t0"] + 0.25, lambda x: x)
                ca = ca_all; s_ = 0.9 + 0.1 * back_(u); cy = 1075; cx_ = CX
                c = cv.c; c.save(); c.translate(cx_, cy); c.scale(s_, s_); c.translate(-cx_, -cy)
                cv.rrect(60, cy - 150, 860, 300, 34, INK, 0.95 * ca, stroke=YEL, lw=3, sa=0.9 * ca)
                if it.get("flag"): WG.flag(cv, it["flag"], 170, cy - 20, 120, ca)
                elif it.get("emo"): WG.emo(cv, it["emo"], 170, cy - 20, 110, ca)
                with LAY.role("version"):
                    cv.text(it["name"], 590, cy - 62, 92, WHITE, ca, maxw=600, shadow=False)
                    if it.get("native"): cv.text(it["native"], 590, cy + 30, 60, SKY, ca, bold=False, maxw=600, shadow=False)
                    if it.get("lang"): cv.text(it["lang"], 590, cy + 100, 40, SOFT, ca, bold=False, maxw=600, shadow=False)
                    cv.text(f"{k + 1} / {len(ITEMS)}", 170, cy + 100, 40, YEL, ca, maxw=200, shadow=False)
                c.restore()
        elif ca_all > 0.01:
            for k, it in enumerate(ITEMS):
                u = seg(t, it["t0"], it["t0"] + 0.35, lambda x: x)
                if u <= 0: continue
                ca = ca_all * min(1.0, u * 3); s_ = 0.85 + 0.15 * back_(u)
                col, row = k % 2, k // 2; x0 = 60 + col * 440; cy = 660 + row * 175; w = 420; cx_ = x0 + w / 2
                c = cv.c; c.save(); c.translate(cx_, cy); c.scale(s_, s_); c.translate(-cx_, -cy)
                cv.rrect(x0, cy - 75, w, 150, 28, INK, 0.94 * ca, stroke=YEL if it.get("hl") else SKY, lw=3, sa=0.8 * ca)
                if it.get("flag"): WG.flag(cv, it["flag"], x0 + 62, cy, 74, ca)
                elif it.get("emo"): WG.emo(cv, it["emo"], x0 + 62, cy, 70, ca)
                with LAY.role("version"):
                    cv.text(it["name"], x0 + 118, cy - 20, 62, WHITE, ca, align="l", maxw=w - 140, shadow=False)
                    if it.get("lang"): cv.text(it["lang"], x0 + 118, cy + 38, 38, SOFT, ca, bold=False, align="l", maxw=w - 140, shadow=False)
                c.restore()
        # ---- age card
        aa = win2(t, AG_T0 - 0.1, AG_T1)
        if aa > 0.01:
            y = 900; cv.rrect(100, y - 175, 780, 350, 40, INK, 0.96 * aa, stroke=YEL, lw=3, sa=aa)
            with LAY.role("big number"):
                v = WG.roll(t, AG_T0, float(AG.get("from", 0)), float(AG["value"]), 1.1)
                cv.text(WG.fmtn(v, 0, AG.get("prefix", ""), AG.get("suffix", "")), CX, y - 35, 170, YEL, aa, maxw=700)
                if AG.get("sub"): cv.text(AG["sub"], CX, y + 105, 56, WHITE, aa, maxw=700)
        # ---- tag card
        ga = win2(t, TG_T0 - 0.05, TG_T1, 0.2, 0.3)
        if ga > 0.01:
            k_ = 1 + 0.3 * (1 - eout(seg(t, TG_T0 - 0.05, TG_T0 + 0.25, lambda u: u)))
            with LAY.role("tag"):
                if TG.get("top"): cv.text(TG["top"], CX, 680, 84, WHITE, ga, maxw=SAFE["w"])
                c = cv.c; c.save(); c.translate(CX, 860); c.scale(k_, k_); c.translate(-CX, -860)
                cv.text(TG["big"], CX, 860, 150, YEL, ga, maxw=SAFE["w"] - 40)
                c.restore()
            if TG.get("emoji"):
                bob = 18 * math.sin(max(0.0, t - TG_T0) * 9)
                WG.emo(cv, TG["emoji"], CX, 1080 + bob, 150, ga)
        # ---- follow card
        fa = win2(t, FL_T0 - 0.05, FL_T1, 0.25, 0.3)
        if fa > 0.01:
            WG.panel(cv, 60, 740, 860, 320, fa, stroke=SKY)
            with LAY.role("follow"):
                WG.title(cv, FL.get("text", "Follow *@noamroz__*"), 850, fa, 76, maxw=780)
                if FL.get("sub"): cv.text(FL["sub"], CX, 970, 60, WHITE, fa, maxw=780)
        # ---- photo credits, titles, sources, subtitles
        for p in P:
            ca = win(t, p["t0"], p["t1"], 0.25, 0.25)
            if ca > 0.01 and p.get("credit"):
                with LAY.role("photo credit"): WG.small(cv, "Photo: " + p["credit"], CX, 1236, 0.85 * ca)
        draw_screen(cv, [c_ for c_ in cards if c_[1] > T.E(0) - 0.05], t, TY, 76)
        draw_sources(cv, S, T, t, 1290)
        out = cv.out().astype(np.float32)
        out = paste_hook(out, hook_img, t, T.E(0), HY, 1.0)
        if back > 0.01:
            lay_img(hook_img, CX, HY, 1.0, back, "hook", role="hook")
            out = HK.paste(out, hook_img, CX, HY, 1.0, back)
        c2 = Canvas(out); draw_subs(c2, CH, t, 1405); return np.clip(c2.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(M0, "whoosh", -28)] + [(r["t0"], "pop", -26) for r in ROWS] + [(MN_T0, "ding", -26)]
    ev += [(p["t0"], "whoosh", -32) for p in P] + [(it["t0"], "tick", -30) for it in ITEMS]
    if AG: ev += [(AG_T0, "roll", AG_T0 + 1.1), (AG_T0 + 1.1, "ding", -26)]
    if TG: ev += [(TG_T0, "pop", -24)]
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud, photos=[dict(file=p["file"], credit=p.get("credit")) for p in P])


def back_(u, c=1.7):
    return back(u, c)
