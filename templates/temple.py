"""temple: a lost building told in 3D. Frames rendered by templates/temple3d (three.js in headless Chromium) are cut against
real photos; labels follow points of the 3D model, small source labels sit under the picture. First pair: the First and
the Second Temple in Jerusalem (Dec 2026).

Two steps:
  python3 templates/temple.py specs/<id>.json --plan        writes /tmp/tpl_<id>/3d/<reel>.json (shot lengths and word marks)
  THREE_DIR=.../three node templates/temple3d/render.js <reel> /tmp/tpl_<id>/3d/<reel>.json /tmp/tpl_<id>/3d [--part i/n]
  python3 templates/render.py specs/<id>.json               puts text, photos, subtitles and sound on the frames

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  shots  [{at, shot, reel, marks: {name: anchor}}]          a 3D shot; reel = which temple3d/shots_<reel>.js (default the spec id)
         [{at, photo, kb: [cx0, cy0, z0, cx1, cy1, z1], pad, dim}]   a photo; pad = black added below, as a share of its height
         any shot: src = its source label (or credit), src_until
  labels [{at, until, text, pt | pts | xy | ph, dx, dy, size, color}]
         pt: tag on a model point. pts: a measure line between two model points. xy: tag at a fixed place. ph: tag on a photo point
  marksq [{at, until, box: [x0, y0, x1, y1]}]                a highlight drawn round a part of the photo (shares of the photo)
  plans  {at, until}                                          the two floor plans drawn over the photo
  years  {at, until, from, to, stops: [[at, year], ...], roll}  a year counter that rolls from stop to stop, with a time line under it (BCE = negative; "c" as 3rd item = about)
  cta    {at, until, word, sub}
cover.shot: a clean 3D frame for the cover, e.g. "open/0000"
"""
import os, sys, math, glob
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
from common import _draw_subs

HE_Y, SUB_Y, SRC_Y = 1467, 1385, 1304
CYAN = "#7FD4FF"


def timeline(S):
    work = workdir(S); J = build_voice(S, work); T = Timing(J, S["data"].get("tail", 0.1)); A = T.at
    SH = [dict(s_, t0=A(s_["at"])) for s_ in S["data"]["shots"]]
    for k, s_ in enumerate(SH): s_["t1"] = SH[k + 1]["t0"] if k + 1 < len(SH) else T.END
    return work, J, T, SH


def plan(S):
    work, J, T, SH = timeline(S); by = {}
    for s_ in SH:
        if s_.get("shot"):
            by.setdefault(s_.get("reel", S["id"]), []).append(dict(name=s_["shot"], dur=round(s_["t1"] - s_["t0"], 3),
                marks={k: round(T.at(v) - s_["t0"], 3) for k, v in s_.get("marks", {}).items()}))
    os.makedirs(f"{work}/3d", exist_ok=True)
    for reel, shots in by.items():
        p = f"{work}/3d/{reel}.json"; json.dump(dict(shots=shots), open(p, "w"), indent=1); print(p, sum(int(x["dur"] * 30) + 9 for x in shots), "frames")
    for s_ in SH: print(f"{s_['t0']:6.2f} {s_['t1'] - s_['t0']:5.2f}", s_.get("shot") or s_["photo"])


def run(S):
    D = S["data"]; use_safe(S); CX = CXS(); work, J, T, SH = timeline(S); A = T.at
    for s_ in SH:
        if s_.get("photo"):
            im = cv2.imread(os.path.join(REPO, s_["photo"]))
            if s_.get("pad"): im = cv2.copyMakeBorder(im, 0, int(im.shape[0] * s_["pad"]), 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            s_["im"] = im
        else:
            s_["dir"] = f"{work}/3d/{s_['shot']}"; s_["n"] = len(glob.glob(s_["dir"] + "/*.jpg"))
            need = math.ceil((s_["t1"] - s_["t0"]) * 30)
            if s_["n"] < need and not os.environ.get("TPL_SNAPS"): raise SystemExit(f"3D shot {s_['shot']}: {s_['n']} frames, needs {need}. Run temple.py --plan and temple3d/render.js first")
    LB = [dict(l, t0=A(l["at"]), t1=A(l["until"])) for l in D.get("labels", [])]
    MQ = [dict(m, t0=A(m["at"]), t1=A(m["until"])) for m in D.get("marksq", [])]
    PL = dict(D["plans"], t0=A(D["plans"]["at"]), t1=A(D["plans"]["until"])) if D.get("plans") else None
    CTA = dict(D["cta"], t0=A(D["cta"]["at"]), t1=A(D["cta"]["until"])) if D.get("cta") else None
    YR = dict(D["years"], t0=A(D["years"]["at"]), t1=A(D["years"]["until"]), stops=[[A(q[0]), q[1], *q[2:]] for q in D["years"]["stops"]]) if D.get("years") else None
    CH = sub_chunks(T, S.get("subs_replace")); hook_img = hook_make(S); HY = D.get("hook_y", 385)
    HE = [(l["t0"], T.L[k + 1]["t0"] if k + 1 < len(T.L) else T.END, S["lines"][k].get("he")) for k, l in enumerate(T.L)]
    y_ = np.arange(H, dtype=np.float32)[:, None]; VIG = np.repeat(1 - np.clip((y_ - 1120) / 420, 0, 1) ** 1.1 * 0.5, W, 1)
    VIG = np.repeat((VIG * 255).astype(np.uint8)[..., None], 3, 2)

    def photo_M(s_, u):
        kb = s_.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.08]; h, w = s_["im"].shape[:2]
        cx, cy, z = (kb[j] + (kb[j + 3] - kb[j]) * u for j in range(3)); k = max(W / w, H / h) * z
        x = min(max(cx * w * k, W / 2), w * k - W / 2); y = min(max(cy * h * k, H / 2), h * k - H / 2)
        return np.array([[k, 0, W / 2 - x], [0, k, H / 2 - y]], np.float64)

    def shot(s_, t):
        """-> picture, model points of that frame, photo transform"""
        u = min(1.0, max(0.0, (t - s_["t0"]) / (s_["t1"] - s_["t0"])))
        if s_.get("photo"):
            M = photo_M(s_, u); im = cv2.warpAffine(s_["im"], M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 0.8 else cv2.INTER_LINEAR)
            return im, {}, M
        i = min(s_["n"] - 1, max(0, int(round((t - s_["t0"]) * 30)))); p = f"{s_['dir']}/{i:04d}"
        im = cv2.imread(p + ".jpg") if s_["n"] else np.full((H, W, 3), 90, np.uint8); pts = json.load(open(p + ".json")) if os.path.exists(p + ".json") else {}
        return im if im.shape[1] == W else cv2.resize(im, (W, H)), pts, None

    def tag(cv, txt, x, y, a, col=WHITE, sz=52):
        w = cv.tw(txt, sz) + 44; x = min(max(x, SAFE["x0"] + w / 2), SAFE["x1"] - w / 2); y = min(max(y, 300), 1230); h = sz + 30
        cv.rrect(x - w / 2, y - h / 2, w, h, 20, "#0B1730", 0.86 * a)
        with LAY.role("map label"): cv.text(txt, x, y, sz, col, a, shadow=False)

    def labels(cv, s_, pts, M, t):
        for l in LB:
            a = win(t, l["t0"], l["t1"], 0.2, 0.18)
            if a <= 0.01 or not (s_["t0"] - 0.01 <= t < s_["t1"]): continue
            col, sz = l.get("color", WHITE), l.get("size", 52)
            if l.get("pts"):
                p, q = (pts.get(n) for n in l["pts"])
                if not p or not q: continue
                u = ease(seg(t, l["t0"], l["t0"] + 0.45)); dx, dy = l.get("off", [0, 0]); P = (p[0] + dx, p[1] + dy); Q = (P[0] + (q[0] - p[0]) * u, P[1] + (q[1] - p[1]) * u)
                cv.line([P, Q], "#0B1730", 14, 0.7 * a); cv.line([P, Q], YEL, 8, a)
                for e in (P, Q): cv.circ(e[0], e[1], 11, YEL, a, stroke="#0B1730", lw=3)
                tag(cv, l["text"], (p[0] + q[0]) / 2 + dx + l.get("dx", 0), (p[1] + q[1]) / 2 + dy + l.get("dy", 0), a, YEL, sz)
            elif l.get("pt"):
                p = pts.get(l["pt"])
                if p: tag(cv, l["text"], p[0] + l.get("dx", 0), p[1] + l.get("dy", 0), a, col, sz)
            elif l.get("ph"):
                h, w = s_["im"].shape[:2]; q = M @ np.array([l["ph"][0] * w, l["ph"][1] * h, 1]); tag(cv, l["text"], q[0], q[1], a, col, sz)
            else: tag(cv, l["text"], *l["xy"], a, col, sz)

    def highlight(cv, s_, M, t):
        for m in MQ:
            a = win(t, m["t0"], m["t1"], 0.12, 0.2)
            if a <= 0.01 or M is None or not (s_["t0"] - 0.01 <= t < s_["t1"]): continue
            h, w = s_["im"].shape[:2]; b = m["box"]; p = M @ np.array([b[0] * w, b[1] * h, 1]); q = M @ np.array([b[2] * w, b[3] * h, 1])
            x0, y0 = p; x1 = p[0] + (q[0] - p[0]); u = ease(seg(t, m["t0"], m["t0"] + m.get("draw", 0.4)))
            cv.rrect(x0, y0, max(2, (x1 - x0) * u), q[1] - y0, 18, YEL, 0.20 * a, stroke=YEL, lw=8, sa=a)

    def years(cv, t):
        a = win(t, YR["t0"], YR["t1"], 0.2, 0.2)
        if a <= 0.01: return
        st_ = YR["stops"]; k = max([i for i, q in enumerate(st_) if t >= q[0]] or [0]); q = st_[k]; v0 = st_[k - 1][1] if k else q[1]; roll = q[3] if len(q) > 3 else YR.get("roll", 0.5)
        u = ease(seg(t, q[0], q[0] + roll)); y = v0 + (q[1] - v0) * u; n = int(round(y)) or 1
        txt = ("c. " if len(q) > 2 and q[2] == "c" else "") + (f"{-n} BCE" if n < 0 else f"{n} CE" if n < 1000 else str(n))
        tag(cv, txt, CX, 372, a, YEL, 96); x0, x1 = SAFE["x0"] + 40, SAFE["x1"] - 40; X = lambda z: x0 + (x1 - x0) * (z - YR["from"]) / (YR["to"] - YR["from"])
        cv.line([(x0, 478), (x1, 478)], "#0B1730", 20, 0.7 * a); cv.line([(x0, 478), (x1, 478)], WHITE, 6, 0.55 * a); cv.line([(x0, 478), (max(x0 + 1, X(y)), 478)], YEL, 10, a)
        for i, z in enumerate(st_):
            if i <= k: cv.circ(X(z[1]), 478, 9, YEL, a, stroke="#0B1730", lw=3)
        cv.circ(X(y), 478, 16, YEL, a, stroke="#0B1730", lw=4)

    def plans(cv, t):
        """Solomon's Temple as 1 Kings 6 gives it, and Motza at about two thirds of the size. Simplified, doors down."""
        a = win(t, PL["t0"], PL["t1"], 0.25, 0.2)
        if a <= 0.01: return
        u = ease(seg(t, PL["t0"] + 0.05, PL["t0"] + 1.0)); cv.rrect(60, 545, 860, 700, 36, "#0B1730", 0.9 * a)
        for cx, k, name, col, d0 in ((285, 1.0, "Motza", YEL, 0.0), (690, 1.0, "First Temple", CYAN, 0.15)):
            f = (2 / 3 if name == "Motza" else 1.0) * 7.3; w, L = 20 * f + 26, 70 * f; yb = 1135; x0, x1, yt = cx - w / 2, cx + w / 2, yb - L
            v = ease(seg(t, PL["t0"] + d0, PL["t0"] + d0 + 0.9)); per = [(x0, yb), (x0, yt), (x1, yt), (x1, yb)]; tot = 2 * L + w; s = v * tot; out = [per[0]]
            for p, q in zip(per, per[1:]):
                n = math.hypot(q[0] - p[0], q[1] - p[1]); r = min(1, max(0, s / n)); out.append((p[0] + (q[0] - p[0]) * r, p[1] + (q[1] - p[1]) * r)); s -= n
                if s <= 0: break
            cv.line(out, col, 12, a); b = a * seg(t, PL["t0"] + d0 + 0.7, PL["t0"] + d0 + 1.0); yp = yb - 10 * f
            for yy in ((yp, yb - 50 * f) if name != "Motza" else (yp,)):
                cv.line([(x0, yy), (cx - w * 0.2, yy)], col, 9, b); cv.line([(cx + w * 0.2, yy), (x1, yy)], col, 9, b)
            for q in (-1, 1): cv.circ(cx + q * w * 0.2, yb - 3 * f, 9, col, b)
            with LAY.role("map label"): cv.text(name, cx, 1194, 50, col, a, maxw=390, shadow=False)

    def frame(t):
        XF = 0.18; k = max(i for i, s_ in enumerate(SH) if t >= s_["t0"] or i == 0); s_ = SH[k]; base, pts, M = shot(s_, t)
        if k and t < s_["t0"] + XF:
            u = ease((t - s_["t0"]) / XF); base = cv2.addWeighted(shot(SH[k - 1], t)[0], 1 - u, base, u, 0)
        dim = s_.get("dim", 0)
        if CTA: dim = max(dim, 0.45 * win(t, CTA["t0"], CTA["t1"], 0.2, 0.2))
        base = cv2.multiply(base, VIG, scale=(1 - dim) / 255)
        cv = Canvas(base); highlight(cv, s_, M, t); labels(cv, s_, pts, M, t)
        if PL: plans(cv, t)
        if YR: years(cv, t)
        if CTA:
            a = win(t, CTA["t0"], CTA["t1"], 0.2, 0.2)
            if a > 0.01:
                with LAY.role("cta"):
                    cv.text("Comment", CX, 640, 96, WHITE, a); p = 0.9 + 0.1 * WG.pop_s(t, CTA["t0"] + 0.1); w = min(850, cv.tw(CTA["word"], 134) + 120)
                    cv.rrect(CX - w / 2 * p, 810 - 105 * p, w * p, 210 * p, 54, YEL, a); cv.text(CTA["word"], CX, 810, 134, NAVY0, a, maxw=w - 80, shadow=False)
                    cv.text(CTA["sub"], CX, 990, 62, WHITE, a, maxw=850)
        if s_.get("src") and not (CTA and CTA["t0"] < t < CTA["t1"]):
            a = win(t, s_["t0"], s_["t1"], 0.2, 0.15) if k else 1 - seg(t, s_["t1"] - 0.15, s_["t1"])
            sz = 36; w = min(SAFE["w"], cv.tw(s_["src"], sz) + 36); cv.rrect(CX - w / 2, SRC_Y - 27, w, 54, 16, "#0B1730", 0.62 * a)
            with LAY.role("source"): cv.text(s_["src"], CX, SRC_Y, sz, "#DCE6F5", a, bold=False, maxw=w - 24, shadow=False)
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, T.E(0) - 0.2, HY, 1.0); c2 = Canvas(out)
        with LAY.role("subtitle"):
            _draw_subs(c2, CH, t, SUB_Y, 56)
            for a0, a1, he in HE:
                if he and a0 - 0.05 <= t < a1 - 0.05:
                    p = he.split("|"); i = min(len(p) - 1, int((t - a0) / max(0.1, a1 - a0) * len(p))); im = hebrew_img(p[i], 44, (255, 210, 63))
                    sc = min(1.0, SAFE["w"] / im.shape[1]); hw = im.shape[1] * sc; c2.rrect(CX - hw / 2 - 8, HE_Y - 28, hw + 16, 56, 16, "#0B1730", 0.55); c2.image(im, CX, HE_Y, sc, 1.0); lay_img(im, CX, HE_Y, sc, 1.0, p[i])
        return c2.out()

    if (S.get("cover") or {}).get("shot"): S["_cover_bg"] = f"{work}/3d/{S['cover']['shot']}.jpg"      # a clean 3D frame, e.g. "open/0000"
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(s_["t0"], "whoosh", -32) for s_ in SH[1:]] + [(A(x["at"]), x["kind"], x.get("db", -24)) for x in D.get("sfx", [])]
    if CTA: ev += [(CTA["t0"] + 0.1, "pop", -24)]
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True, crf=19)
    return dict(voice=J["voice"], mix=aud, line_times=[[round(l["t0"], 2), l["text"]] for l in T.L])


if __name__ == "__main__": plan(load_spec(sys.argv[1]))
