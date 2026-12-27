"""clip_story (15 Dec 2026, ori_israel_tour_v2): photo_story plus REAL VIDEO CLIPS with their own audio, a staggered list
card and a link pill. Everything photo_story does still works; the additions:
  photos[] entry with "clip": repo mp4 (any size, cover-cropped like a photo) instead of "file"; "ss" start offset in the
           clip (s); "kb" optional slow push (default none); "dim" (default 0.12); clip audio: "aud" dB gain where the
           voice is silent (omit = muted), "aud_duck" dB gain under the voice (default -32); 0.12 s audio fades at the
           shot edges. A clip shorter than its window holds its last frame (no ping-pong, no reverse).
  lists    [{at, until, title, rows: [{text, at}], y, size}]   panel card, rows pop in on their own anchors (64 px)
  pills    [{at, until, text, y, size}]                         sky pill (e.g. the link), *word* yellow
-- photo_story docs follow --
photo_story: a photo-led story reel. Full-bleed real photos (slow Ken Burns, quick cuts or a crossfade), each beat a photo
plus a real number: big yellow number cards, a rubber stamp, a sourced quote card, an arithmetic card, screen titles,
source chips, a credit line per photo, end card, burned-in subtitles, hook from frame 0, circular ending (loops to frame 0).

Photos live in the repo under templates/photos/<id>/ (the spec-render checkout only has /templates/). Freely licensed or
official-release only; put every photo's author + licence in `credit` (shown on screen, 36 px) and in the caption.

data keys (all times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  photos   [{file, at, until, credit, kb: [cx0, cy0, z0, cx1, cy1, z1], dim, gray}]
           file: repo path. Shows from `at` until the next photo's `at` (or `until`). kb: Ken Burns from (cx0, cy0) at zoom
           z0 to (cx1, cy1) at z1 over the photo's window (centre as 0..1 of the image, zoom 1 = cover crop). dim: 0..1
           extra darkening (default 0.25). gray: true = desaturate (for the "blockade" irony beats).
  cut      crossfade seconds between photos (default 0.25; 0 = hard cut)
  big      [{at, until, value, from, prefix, suffix, dec, sub, y}]          counting number card (yellow)
  stamp    [{at, until, text, color: red|green|yellow, y, angle, size}]     rubber stamp that slams on
  quote    [{at, until, text, who, y}]                                       sourced quote card (*word* = gold)
  math     [{at, until, title, rows: [text, ...], result, y}]                arithmetic card (rows 52 px, result yellow)
  hook_y   default 900;  title_y default 300;  subs_y default 1612;  src_y default 1488;  credit_y default 1712
  stamp    optional per stamp: mark "Y" (green tick) | "N" (red cross) drawn inside the stamp after the text
  board    optional two-column scoreboard in the lower third (cards that chips drop into):
           {at, until, y (top, default 1050), pitch (row pitch, default 72), rows (default 4),
            cols: [{label: "NOT ETHNIC|CLEANSING", color: "sky"|"red"|hex}, {...}],
            chips: [{col, row, label, emoji, at}]}   a chip drops from above into its slot at `at`, then its tick pops
"""
import os, sys, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *

STAMP_COL = dict(red=RED, green=GREEN, yellow=YEL, sky=SKY)


def _load(path, gray=False):
    p = path if os.path.isabs(path) else os.path.join(REPO, path)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: raise SystemExit(f"photo_story: cannot read photo {path}")
    if gray:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); im = cv2.merge([g, g, g])
    return im


def _kb(im, cx, cy, z):
    """cover crop of im to 1080x1920 at zoom z centred at (cx, cy) in 0..1 image coords -> float32 BGR"""
    h, w = im.shape[:2]; s = max(W / w, H / h) * max(1.0, z)
    cw, ch = W / s, H / s                                  # crop size in source px
    x0 = min(max(cx * w - cw / 2, 0), w - cw); y0 = min(max(cy * h - ch / 2, 0), h - ch)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32)


def _wrapped(cv, txt, cy, a, sz, maxw):
    """any number of centred lines, *span* in yellow even across line breaks"""
    toks, hl = [], False
    for w in txt.split():
        on = w.startswith("*"); off = w.rstrip(".,!?:;").endswith("*")
        toks.append((w.replace("*", ""), hl or on)); hl = (hl or on) and not off
    lines = [[]]
    for tk in toks:
        if lines[-1] and cv.tw(" ".join(x[0] for x in lines[-1] + [tk]), sz) > maxw: lines.append([tk])
        else: lines[-1].append(tk)
    lh = sz * 1.2; y0 = cy - lh * (len(lines) - 1) / 2
    for i, ln in enumerate(lines):
        parts = [(w + (" " if k < len(ln) - 1 else ""), YEL if h else WHITE) for k, (w, h) in enumerate(ln)]
        cv.rich(parts, CXS(), y0 + i * lh, sz, a, maxw + (0 if SAFE["on"] else 60))


def _frames(clip, work, k):
    """clip -> list of 1080x1920 JPEG frame paths at 30 fps (work/clip_<k>/)"""
    import glob
    p = clip if os.path.isabs(clip) else os.path.join(REPO, clip)
    if not os.path.exists(p): subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + clip], check=False)
    if not os.path.exists(p): raise SystemExit(f"clip_story: cannot read clip {clip}")
    d = os.path.join(work, f"clip_{k}"); os.makedirs(d, exist_ok=True)
    if not glob.glob(d + "/*.jpg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", p, "-vf", f"fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}",
                        "-q:v", "2", d + "/%05d.jpg"], check=True)
    fr = sorted(glob.glob(d + "/*.jpg"))
    if not fr: raise SystemExit(f"clip_story: no frames from {clip}")
    return fr


def _clip_audio(P, T, work):
    """voice + the clips' own audio (gain "aud" where the voice is silent, "aud_duck" under it) -> work/vo_clips.wav (mono)"""
    import soundfile as sf
    vo, sr = sf.read(f"{work}/vo.wav"); n = max(len(vo), int(T.END * SR) + SR); vo = np.pad(vo, (0, n - len(vo)))
    sp = np.zeros(n)
    for l_ in T.L: sp[max(0, int((l_["t0"] - 0.1) * SR)):int((l_["t1"] + 0.15) * SR)] = 1
    k = int(0.15 * SR); sp = np.convolve(sp, np.ones(k) / k, "same")
    add = np.zeros(n)
    for p in P:
        if not p.get("clip") or p.get("aud") is None: continue
        src = p["clip"] if os.path.isabs(p["clip"]) else os.path.join(REPO, p["clip"])
        L = p["t1"] - p["t0"] + 0.15
        y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{float(p.get('ss', 0)):.3f}", "-i", src, "-t", f"{L:.3f}", "-vn",
                                          "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True).stdout, np.float32).astype(np.float64)
        if not len(y): continue
        i0 = int(p["t0"] * SR); y = y[:max(0, min(len(y), n - i0))]
        f = int(0.12 * SR)
        if len(y) > 2 * f: y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
        g_on, g_off = 10 ** (float(p.get("aud_duck", -32)) / 20), 10 ** (float(p["aud"]) / 20)
        m = sp[i0:i0 + len(y)]; add[i0:i0 + len(y)] += y * (g_off * (1 - m) + g_on * m)
    out = f"{work}/vo_clips.wav"; sf.write(out, (vo + add * 0.5).astype(np.float32), SR)
    return out


def run(S):
    D = S["data"]; work = workdir(S)
    SF = use_safe(S); CX = CXS()           # safe layout (14 Dec 2026): text inside x 60 to 920, y 250 to 1500 (core/base.py SAFE)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    P = []
    for k, p in enumerate(D["photos"]):
        if p.get("clip"): P.append(dict(p, t0=A(p["at"]), im=None, fr=_frames(p["clip"], work, k)))
        else: P.append(dict(p, t0=A(p["at"]), im=_load(p["file"], p.get("gray", False))))
    for k, p in enumerate(P):
        p["t1"] = A(p["until"]) if p.get("until") else (P[k + 1]["t0"] if k + 1 < len(P) else T.END)
    XF = float(D.get("cut", 0.25))
    BIG = [dict(g, t0=A(g["at"]), t1=A(g.get("until"), T.END - 0.6)) for g in D.get("big", [])]
    STM = [dict(s_, t0=A(s_["at"]), t1=A(s_.get("until"), T.END - 0.6)) for s_ in D.get("stamp", [])]
    QT = [dict(q, t0=A(q["at"]), t1=A(q.get("until"), T.END - 0.6)) for q in D.get("quote", [])]
    MT = [dict(m, t0=A(m["at"]), t1=A(m.get("until"), T.END - 0.6)) for m in D.get("math", [])]
    LS = [dict(l_, t0=A(l_["at"]), t1=A(l_.get("until"), T.END - 0.6), rows=[dict(r, t0=A(r.get("at"), A(l_["at"]) + 0.3 * j)) for j, r in enumerate(l_.get("rows", []))]) for l_ in D.get("lists", [])]
    PL = [dict(q, t0=A(q["at"]), t1=A(q.get("until"), T.END - 0.6)) for q in D.get("pills", [])]
    BD = dict(D["board"]) if D.get("board") else None
    if BD:
        BD["t0"] = A(BD.get("at"), 0.0); BD["t1"] = A(BD.get("until"), T.END + 1)
        BD["chips"] = [dict(c, t0=A(c["at"])) for c in BD.get("chips", [])]
    END_AT = A((S.get("end") or {}).get("at"), T.S(len(T.L) - 2)) if S.get("end") else None
    cards = screen_cards(S, T); CH = sub_chunks(T, S.get("subs_replace")); hook_img = hook_make(S); HY = zy(D, "hook_y", 900, 880)
    y_ = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - y_ / 560, 0, 1) ** 1.5 * 0.62, np.clip((y_ - 1150) / 770, 0, 1) ** 1.1 * 0.7))[..., None]
    NAVY = np.array([97, 50, 22], np.float32)

    def photo_layer(p, t):
        if p.get("clip"):
            fr = p["fr"]; i = int((max(0.0, t - p["t0"]) + float(p.get("ss", 0))) * FPS); i = min(max(0, i), len(fr) - 1)
            im = cv2.imread(fr[i], cv2.IMREAD_COLOR); kb = p.get("kb")
            if kb:
                u = ease((t - p["t0"]) / max(0.5, p["t1"] - p["t0"] + XF))
                img = _kb(im, kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
            else: img = _kb(im, 0.5, 0.5, 1.0)
            dim = p.get("dim", 0.12)
            return img * (1 - dim) * VIG + NAVY * dim * 0.35
        kb = p.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]
        u = ease((t - p["t0"]) / max(0.5, p["t1"] - p["t0"] + XF))
        img = _kb(p["im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
        dim = p.get("dim", 0.25)
        return img * (1 - dim) * VIG + NAVY * dim * 0.35

    def base_at(t):
        lin = lambda x: min(1.0, max(0.0, x))
        out = BG.copy()
        for k, p in enumerate(P):                              # later photos fade in over earlier ones
            nxt = P[k + 1]["t0"] if k + 1 < len(P) else None
            gap = nxt is None or nxt > p["t1"] + 0.01           # nothing follows straight away: fade out to the brand bg
            if t < p["t0"] - XF or t >= p["t1"] + (XF if gap else 0): continue
            a = 1.0 if (p["t0"] <= 0.01 or not XF) else seg(t, p["t0"] - XF, p["t0"], lin)
            if gap and t >= p["t1"]: a *= 1.0 - (seg(t, p["t1"], p["t1"] + XF, lin) if XF else 1.0)
            if a <= 0.001: continue
            lay = photo_layer(p, t); out = lay if a >= 0.999 else out * (1 - a) + lay * a
        return out

    BCOL = dict(sky=SKY, red=RED, green=GREEN, yellow=YEL)
    BFILL = {SKY: "#123C66", RED: "#5E1E2A", GREEN: "#14492F", YEL: "#4D4214"}

    def draw_board(cv, t):
        a = (1.0 if BD["t0"] <= 0.01 else seg(t, BD["t0"], BD["t0"] + 0.3)) * (1 - seg(t, BD["t1"] - 0.3, BD["t1"]))
        if a <= 0.01: return
        y0 = BD.get("y", 820 if SF else 1050); P_ = BD.get("pitch", 72); nr = BD.get("rows", 4); cw, xs = (418, (72, 490)) if SF else (476, (52, 552))
        hh = 108 + P_ * nr + 8
        cv.rrect(*((60, y0, 860) if SF else (40, y0, 1000)), hh, 30, "#0B1730", (0.98 if SF else 0.9) * a, stroke=SKY, lw=2, sa=0.35 * a)
        cv.rrect(CX - 1, y0 + 18, 2, hh - 36, 1, "#C9D6EA", 0.25 * a); LAY.roles.append("board")
        for k, c in enumerate(BD["cols"][:2]):
            col = BCOL.get(c.get("color", "sky"), c.get("color", SKY)); ls = c["label"].split("|")
            for j, l in enumerate(ls): cv.text(l, xs[k] + cw / 2, y0 + 54 - 21 * (len(ls) - 1) + 42 * j, 40, col, a, maxw=cw - 30, shadow=False)
            for r in range(nr): cv.rrect(xs[k] + 8, y0 + 108 + r * P_, cw - 16, P_ - 12, 16, "#FFFFFF", 0.06 * a)
        for ch in BD["chips"]:
            if t < ch["t0"]: continue
            k = ch.get("col", 0); col = BCOL.get(BD["cols"][k].get("color", "sky"), SKY); fill = BFILL.get(col, "#123C66")
            x = xs[k] + 8; y = y0 + 108 + ch["row"] * P_; w = cw - 16; h = P_ - 12; cx_, cy_ = x + w / 2, y + h / 2
            u = (t - ch["t0"]) / 0.42; p = back(min(1.0, u), 1.2); s_ = 1 + 0.35 * (1 - eout(min(1.0, u)))
            ca = a * min(1.0, u * 4); c = cv.c; c.save()
            c.translate(cx_, cy_ - 260 * (1 - p)); c.scale(s_, s_); c.translate(-cx_, -cy_)
            cv.rrect(x, y, w, h, 16, fill, 0.97 * ca, stroke=col, lw=3, sa=ca)
            if ch.get("emoji"): WG.emo(cv, ch["emoji"], x + 38, cy_, 42, ca)
            cv.text(ch["label"], x + 72, cy_, 44, WHITE, ca, align="l", maxw=w - 140, shadow=False)
            c.restore()
            land = ch["t0"] + 0.42
            if t >= land:                                      # yellow "sorted" tick
                r_ = 21 * WG.pop_s(t, land); mx = x + w - 34
                if r_ > 0.5:
                    cv.circ(mx, cy_, r_, YEL, a)
                    cv.line([(mx - r_ * 0.45, cy_ + r_ * 0.02), (mx - r_ * 0.12, cy_ + r_ * 0.36), (mx + r_ * 0.5, cy_ - r_ * 0.34)], "#0B1730", r_ * 0.24, a)
        LAY.roles.pop()

    def frame(t):
        base = base_at(t)
        over = max([win(t, b["t0"] - 0.2, b["t1"], 0.3, 0.3) for b in BIG + QT + MT + LS] +
                   ([seg(t, END_AT - 0.1, END_AT + 0.3)] if END_AT else []) + [0])
        if over > 0: base = base * (1 - 0.45 * over)
        cv = Canvas(base)
        if BD: draw_board(cv, t)
        for p in P:                                            # credit line of the photo on screen
            ca = win(t, p["t0"], p["t1"], 0.25, 0.25)
            if ca > 0.01 and p.get("credit"):
                with LAY.role("photo credit"): WG.small(cv, ("Video: " if p.get("clip") else "Photo: ") + p["credit"], CX, zy(D, "credit_y", 1712, 1236), 0.85 * ca)
        for g in BIG:
            ga = win(t, g["t0"] - 0.1, g["t1"], 0.35, 0.35)
            if ga > 0.01:
                y = g.get("y", 900 if SF else 960); cv.rrect(*((100, y - 175, 780) if SF else (110, y - 175, 860)), 350, 40, "#0B1730", (0.98 if SF else 0.9) * ga, stroke=YEL, lw=3, sa=ga)
                LAY.roles.append("big number")
                v = WG.roll(t, g["t0"], float(g.get("from", 0)), float(g["value"]), g.get("roll", 1.1))
                cv.text(WG.fmtn(v, g.get("dec", 0), g.get("prefix", ""), g.get("suffix", "")), CX, y - 35, g.get("size", 170), YEL, ga, maxw=700 if SF else 800)
                if g.get("sub"): cv.text(g["sub"], CX, y + 105, 56, WHITE, ga, maxw=700 if SF else 800)
                LAY.roles.pop()
        for m in MT:
            ma = win(t, m["t0"] - 0.1, m["t1"], 0.35, 0.35)
            if ma > 0.01:
                rows = m.get("rows", []); y = m.get("y", 930); hh = 150 + 78 * len(rows) + (150 if m.get("result") else 0)
                top = y - hh / 2; WG.panel(cv, 60, top, 860 if SF else 960, hh, ma, stroke=YEL); LAY.roles.append("math card")
                yy = top + 80
                if m.get("title"): WG.title(cv, m["title"], yy, ma, 60, col="#C9D6EA"); yy += 90
                for k, r in enumerate(rows):
                    ra = ma * seg(t, m["t0"] + 0.25 * k, m["t0"] + 0.25 * k + 0.3)
                    WG.title(cv, r, yy, ra, 56); yy += 78
                if m.get("result"):
                    ra = ma * seg(t, m["t0"] + 0.25 * len(rows) + 0.2, m["t0"] + 0.25 * len(rows) + 0.6)
                    cv.rrect(*((140, yy - 10, 700) if SF else (120, yy - 10, 840)), 2, 1, "#C9D6EA", 0.5 * ra)
                    WG.title(cv, m["result"], yy + 70, ra, 84, col=YEL)
                LAY.roles.pop()
        for q in QT:
            qa = win(t, q["t0"] - 0.1, q["t1"], 0.35, 0.35)
            if qa > 0.01:
                y = q.get("y", 900 if SF else 920); WG.panel(cv, 60, y - 260, 860 if SF else 960, 520, qa, stroke=YEL); LAY.roles.append("quote")
                cv.text("“", 140, y - 190, 150, YEL, qa, align="l", shadow=False)
                with LAY.group(): _wrapped(cv, q["text"], y - 30, qa, q.get("size", 66), 760 if SF else 860)
                if q.get("who"): cv.text(q["who"], CX, y + 175, 44, "#C9D6EA", qa, bold=False, maxw=760 if SF else 900, minsz=36)
                LAY.roles.pop()
        for s_ in STM:
            sa = win(t, s_["t0"] - 0.05, s_["t1"], 0.08, 0.3)
            if sa > 0.01:
                k = 1.0 + 0.9 * (1 - eout((t - s_["t0"]) / 0.18)) if t < s_["t0"] + 0.18 else 1.0
                col = STAMP_COL.get(s_.get("color", "red"), s_.get("color", RED)); sz = s_.get("size", 128) * k
                y = s_.get("y", 1180); ang = math.radians(s_.get("angle", -9)); txt = s_["text"]
                c = cv.c; c.save(); c.translate(540, y); c.rotate(ang); c.translate(-540, -y)
                mk = s_.get("mark"); mr = sz * 0.38 if mk else 0
                tw = min(cv.tw(txt, sz), (760 if SF else 940) - 2.6 * mr) + 80 + 2.6 * mr
                cv.rrect(CX - tw / 2, y - sz * 0.72, tw, sz * 1.44, 18, "#0B1730", 0.35 * sa, stroke=col, lw=10 * k, sa=sa)
                with LAY.role("stamp"): cv.text(txt, CX - 1.3 * mr, y, sz, col, sa, maxw=(760 if SF else 900) - 2.6 * mr, shadow=False, minsz=36)
                if mk: WG.mark(cv, mk, CX + tw / 2 - 40 - mr, y, mr, sa)
                c.restore()
        for l_ in LS:
            la = win(t, l_["t0"] - 0.1, l_["t1"], 0.35, 0.35)
            if la <= 0.01: continue
            sz = l_.get("size", 64); n = len(l_["rows"]); hh = (110 if l_.get("title") else 40) + (sz + 26) * n + 70
            y = l_.get("y", 900); top = y - hh / 2; WG.panel(cv, 60, top, 860 if SF else 960, hh, la, stroke=SKY); LAY.roles.append("list card")
            yy = top + 70
            if l_.get("title"): WG.title(cv, l_["title"], yy, la, 52, col="#C9D6EA"); yy += 100
            else: yy += 10
            for r in l_["rows"]:
                ra = la * seg(t, r["t0"], r["t0"] + 0.25)
                if ra > 0.01:
                    k_ = 1.0 + 0.25 * (1 - eout(min(1.0, (t - r["t0"]) / 0.3)))
                    WG.title(cv, r["text"], yy + sz / 2, ra, sz * k_ if k_ < 1.24 else sz)
                yy += sz + 26
            LAY.roles.pop()
        for q in PL:
            qa = win(t, q["t0"] - 0.1, q["t1"], 0.3, 0.3)
            if qa <= 0.01: continue
            sz = q.get("size", 56); y = q.get("y", 1180); tw = min(cv.tw(q["text"].replace("*", ""), sz) + 90, 860 if SF else 960)
            cv.rrect(CX - tw / 2, y - sz * 0.95, tw, sz * 1.9, sz * 0.95, SKY, 0.95 * qa)
            with LAY.role("pill"): WG.title(cv, q["text"], y, qa, sz, col="#0B1730")
        draw_screen(cv, [c_ for c_ in cards if c_[1] > T.E(0) - 0.05], t, zy(D, "title_y", 300, 400), 76)
        draw_sources(cv, S, T, t, zy(D, "src_y", 1488, 1290)); draw_end(cv, S, T, t)
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, T.E(0), HY, 1.0)
        c2 = Canvas(out); draw_subs(c2, CH, t, D.get("subs_y", 1612)); return np.clip(c2.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(p["t0"], "whoosh", -30) for p in P[1:]]
    ev += [(s_["t0"], "thud", -18) for s_ in STM]
    ev += [(g["t0"], "roll", g["t0"] + 1.1) for g in BIG] + [(g["t0"] + 1.1, "ding", -26) for g in BIG]
    ev += [(q["t0"], "pop", -26) for q in QT] + [(m["t0"], "pop", -26) for m in MT]
    if BD: ev += [(c["t0"] + 0.42, "check", -28) for c in BD["chips"]]
    ev += [(l_["rows"][j]["t0"], "pop", -30) for l_ in LS for j in range(len(l_["rows"]))]
    aud = build_mix(S, T, work, ev, vo_path=_clip_audio(P, T, work))
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud, photos=[dict(file=p.get("file") or p.get("clip"), credit=p.get("credit")) for p in P])
