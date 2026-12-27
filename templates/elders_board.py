"""elders_board: whiteboard_math with two flat cartoon characters standing in front of the board (Noam 9 Dec 2026,
specs/protocols_secret_plan.json: two deadpan "elders" mock the Protocols forgery).

Everything in whiteboard_math works the same (pages, photos, stickies, scrawls, dots, speakers pills, loop). This module
wraps its frame function and draws on top:
  data.figures  [{voice: "<voice_id>" | "default", x, y (feet line, default 1446), s (scale, default 1.0),
                  body, accent, hair, glasses (bool), tag (name tag text, e.g. "ELDER 1"), face (1 right, -1 left)}]
                Neutral, friendly flat figures: round head, dot eyes, no nose, short grey hair, plain jacket, name tag.
                The mouth moves on the figure's own words (line voice_id = figure voice; "default" = the spec voice).
  data.poses    [{fig: 0 | 1, at, until, pose}] pose = "whisper" (hand at the mouth), "list" (holds a paper up),
                "facepalm", "shrug", "point" (arm towards the other figure), "hands_up"
  data.clock    [{at, until, x, y, r, turns}] a wall clock whose hands spin (e.g. "4 hours later")
Keep board text rows above y ~1050 and away from the figures (x < 330 and x > 750 below y 1050).
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import whiteboard_math as WB

_CAP = {}
_TimingOrig = WB.Timing


class _T(_TimingOrig):
    def __init__(s, *a, **k):
        super().__init__(*a, **k); _CAP["T"] = s


def _arm(cv, sh, el, ha, col, lw, a):
    cv.line([sh, el, ha], col, lw, a)
    cv.circ(ha[0], ha[1], lw * 0.62, "#F1C9A0", a)


def draw_fig(cv, F, t, talk, pose, look, a=1.0):
    s = float(F.get("s", 1.0)); x = float(F["x"]); y = float(F.get("y", 1446))
    body = F.get("body", "#45A4DD"); acc = F.get("accent", "#FFD23F"); hair = F.get("hair", "#C9CED6")
    skin = "#F1C9A0"; ink = "#163261"
    bob = 3 * s * math.sin(t * 2.1 + x)                      # idle breathing
    # legs
    hip_y = y - 105 * s
    for sg in (-1, 1):
        cv.line([(x + sg * 30 * s, hip_y), (x + sg * 34 * s, y - 14 * s)], "#2C3E5C", 26 * s, a)
        cv.rrect(x + sg * 34 * s - 28 * s + sg * 8 * s, y - 24 * s, 56 * s, 24 * s, 12 * s, "#1B2433", a)
    # body (jacket)
    by0 = y - 300 * s + bob; bw = 210 * s
    cv.rrect(x - bw / 2, by0, bw, 210 * s, 70 * s, body, a, stroke=ink, lw=5 * s, sa=a)
    cv.line([(x, by0 + 18 * s), (x, by0 + 200 * s)], ink, 3 * s, 0.35 * a)
    # tie / scarf accent
    c = cv.c; cv.col(acc, a); c.new_path(); c.move_to(x - 14 * s, by0 + 10 * s); c.line_to(x + 14 * s, by0 + 10 * s)
    c.line_to(x + 10 * s, by0 + 90 * s); c.line_to(x, by0 + 104 * s); c.line_to(x - 10 * s, by0 + 90 * s); c.close_path(); c.fill()
    # name tag
    if F.get("tag"):
        tw_ = max(cv.tw(F["tag"], 36) + 26, 150); tx = x - tw_ / 2; ty = by0 + 120 * s
        cv.rrect(tx, ty, tw_, 54, 10, "#FFFFFF", a, stroke="#D63031", lw=3, sa=a)
        cv.text(F["tag"], x, ty + 27, 36, "#163261", a, shadow=False, maxw=tw_ - 10)
    # head
    hx = x + 4 * s * look; hy = by0 - 62 * s; hr = 66 * s
    if pose == "facepalm": hy += 10 * s
    cv.circ(hx, hy, hr, skin, a, stroke=ink, lw=5 * s)
    # short grey hair (sides + a little tuft)
    c.set_line_width(16 * s); cv.col(hair, a)
    c.new_path(); c.arc(hx, hy, hr - 4 * s, math.pi * 1.05, math.pi * 1.35); c.stroke()
    c.new_path(); c.arc(hx, hy, hr - 4 * s, math.pi * 1.65, math.pi * 1.95); c.stroke()
    c.new_path(); c.arc(hx - 6 * s, hy - hr + 4 * s, 12 * s, math.pi, 2 * math.pi); c.stroke()
    # eyes (look at the other one)
    ex = 6 * s * look
    for sg in (-1, 1):
        cv.circ(hx + sg * 24 * s + ex, hy - 6 * s, 7.5 * s, ink, a)
    if F.get("glasses"):
        for sg in (-1, 1):
            c.new_path(); c.arc(hx + sg * 24 * s + ex * 0.5, hy - 6 * s, 19 * s, 0, 2 * math.pi); cv.col(ink, a); c.set_line_width(4 * s); c.stroke()
        cv.line([(hx - 5 * s + ex * 0.5, hy - 8 * s), (hx + 5 * s + ex * 0.5, hy - 8 * s)], ink, 4 * s, a)
    # mouth: talking = open oval, else a calm smile
    mx = hx + ex; my = hy + 30 * s
    if talk > 0.02:
        c.save(); c.translate(mx, my); c.scale(1.0, max(0.25, talk)); c.new_path(); c.arc(0, 0, 14 * s, 0, 2 * math.pi); c.restore()
        cv.col("#7A2E2E", a); c.fill()
    else:
        c.new_path(); c.arc(mx, my - 10 * s, 18 * s, math.pi * 0.2, math.pi * 0.8); cv.col(ink, a); c.set_line_width(5 * s); c.stroke()
    # arms
    lw = 22 * s; shL = (x - bw / 2 + 18 * s, by0 + 40 * s); shR = (x + bw / 2 - 18 * s, by0 + 40 * s)
    dn = lambda sh, sg: ((sh[0] + sg * 18 * s, sh[1] + 70 * s), (sh[0] + sg * 14 * s, sh[1] + 140 * s))
    face = float(F.get("face", 1))
    near = shR if face > 0 else shL; far = shL if face > 0 else shR; sgn = 1 if face > 0 else -1
    if pose == "whisper":
        _arm(cv, far, *dn(far, -sgn), body, lw, a)
        _arm(cv, near, (near[0] + sgn * 40 * s, near[1] + 30 * s), (mx + sgn * 34 * s, my - 4 * s), body, lw, a)
    elif pose == "list":
        _arm(cv, far, *dn(far, -sgn), body, lw, a)
        px, py = near[0] + sgn * 70 * s, near[1] - 120 * s
        _arm(cv, near, (near[0] + sgn * 50 * s, near[1] - 30 * s), (px, py + 60 * s), body, lw, a)
        cv.rrect(px - 55 * s, py - 70 * s, 110 * s, 140 * s, 6 * s, "#FFFFFF", a, stroke=ink, lw=3 * s, sa=a)
        for k in range(5): cv.line([(px - 38 * s, py - 44 * s + k * 24 * s), (px + 38 * s - (k % 2) * 18 * s, py - 44 * s + k * 24 * s)], "#9AA6B8", 5 * s, a)
    elif pose == "facepalm":
        _arm(cv, far, *dn(far, -sgn), body, lw, a)
        _arm(cv, near, (near[0] + sgn * 30 * s, near[1] + 20 * s), (hx + sgn * 10 * s, hy - 12 * s), body, lw, a)
    elif pose == "shrug":
        for sh, sg in ((shL, -1), (shR, 1)):
            _arm(cv, sh, (sh[0] + sg * 60 * s, sh[1] + 30 * s), (sh[0] + sg * 92 * s, sh[1] - 34 * s), body, lw, a)
    elif pose == "hands_up":
        for sh, sg in ((shL, -1), (shR, 1)):
            _arm(cv, sh, (sh[0] + sg * 46 * s, sh[1] - 50 * s), (sh[0] + sg * 60 * s, sh[1] - 130 * s), body, lw, a)
    elif pose == "point":
        _arm(cv, far, *dn(far, -sgn), body, lw, a)
        _arm(cv, near, (near[0] + sgn * 60 * s, near[1] + 4 * s), (near[0] + sgn * 125 * s, near[1] - 24 * s), body, lw, a)
    else:
        _arm(cv, shL, *dn(shL, -1), body, lw, a); _arm(cv, shR, *dn(shR, 1), body, lw, a)


def draw_clock(cv, C, t, A):
    t0, t1 = A(C["at"]), A(C["until"])
    if not (t0 - 0.05 <= t <= t1 + 0.3): return
    a = seg(t, t0, t0 + 0.2) * (1 - seg(t, t1, t1 + 0.3)); x, y, r = float(C.get("x", 540)), float(C.get("y", 1130)), float(C.get("r", 110))
    sc = back(seg(t, t0, t0 + 0.35, lambda u: min(1, max(0, u))))
    r *= max(0.05, sc)
    cv.circ(x + 8, y + 10, r, "#000000", 0.25 * a)
    cv.circ(x, y, r, "#FFFFFF", a, stroke="#163261", lw=8)
    for k in range(12):
        ang = k * math.pi / 6; cv.line([(x + 0.8 * r * math.cos(ang), y + 0.8 * r * math.sin(ang)), (x + 0.9 * r * math.cos(ang), y + 0.9 * r * math.sin(ang))], "#163261", 5, a)
    u = max(0.0, t - t0) / max(0.4, t1 - t0); turns = float(C.get("turns", 4))
    mang = -math.pi / 2 + 2 * math.pi * turns * ease(min(1, u)); hang = -math.pi / 2 + 2 * math.pi * turns / 12 * ease(min(1, u))
    cv.line([(x, y), (x + 0.5 * r * math.cos(hang), y + 0.5 * r * math.sin(hang))], "#163261", 10, a)
    cv.line([(x, y), (x + 0.78 * r * math.cos(mang), y + 0.78 * r * math.sin(mang))], "#D63031", 7, a)
    cv.circ(x, y, 9, "#163261", a)


def run(S):
    D = S["data"]; FIG = D.get("figures") or []; POS = D.get("poses") or []; CLK = D.get("clock") or []
    SAYL = [L for L in S["lines"] if L.get("say", "").strip()]
    st = {}

    def overlay(frame):
        def fr(t):
            img = frame(t)
            T = _CAP.get("T")
            if T is None or not FIG: return img
            if "spans" not in st:
                A = T.at; st["A"] = A
                st["spans"] = [(L.get("voice_id") or "default", [(w["t0"], w["t1"]) for w in T.L[i]["words"]], T.S(i), T.E(i)) for i, L in enumerate(SAYL)]
                st["poses"] = [(int(p["fig"]), A(p["at"]), A(p["until"]), p["pose"]) for p in POS]
            A = st["A"]; cv = Canvas(img.astype(np.float32))
            for C in CLK: draw_clock(cv, C, t, A)
            spk = None
            for v, ws, s0, s1 in st["spans"]:
                if s0 - 0.05 <= t <= s1 + 0.1: spk = v
            for k, F in enumerate(FIG):
                v = F.get("voice", "default"); talk = 0.0
                for vv, ws, s0, s1 in st["spans"]:
                    if vv != v or not (s0 - 0.05 <= t <= s1): continue
                    for w0, w1 in ws:
                        if w0 <= t <= w1: talk = 0.35 + 0.65 * abs(math.sin((t - w0) * 17)); break
                pose = None
                for fi, p0, p1, pz in st["poses"]:
                    if fi == k and p0 <= t <= p1: pose = pz
                look = float(F.get("face", 1)) if (spk is not None and spk != v) else float(F.get("face", 1)) * 0.4
                draw_fig(cv, F, t, talk, pose, look)
            return np.clip(cv.out(), 0, 255).astype(np.uint8)
        return fr

    enc0, snp0 = WB.encode, WB.snaps
    WB.Timing = _T
    WB.encode = lambda frame, *a, **k: enc0(overlay(frame), *a, **k)
    WB.snaps = lambda frame, *a, **k: snp0(overlay(frame), *a, **k)
    try:
        return WB.run(S)
    finally:
        WB.encode, WB.snaps, WB.Timing = enc0, snp0, _TimingOrig
