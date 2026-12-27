"""Rotating end-card CTAs (Noam, 18 Dec 2026: stop ending every reel with "comment debunk").

cards [{at, until, kind: "share"}]                       "Send this to the next person who asks." + paper plane
cards [{at, until, kind: "ask", q: "Which number surprised you?"}]   a topic question + "Tell me in the comments"
(kind "debunk" / "idea" / "follow" stay in each template.) Drawn inside the end-card zone, y 700 to 1160.
"""
import math

WHITE = "#FFFFFF"; YEL = "#FFD93D"; SKY = "#45A4DD"; GOLD = "#FFC94D"; SOFT = "#C9D6EA"
KINDS = ("share", "ask")


def _wrap(cv, txt, sz, maxw):
    lines = [[]]
    for w in txt.split():
        if lines[-1] and cv.tw(" ".join(lines[-1] + [w]), sz) > maxw: lines.append([w])
        else: lines[-1].append(w)
    return [" ".join(l) for l in lines]


def _plane(cv, cx, cy, r, col, a):
    c = cv.c; c.new_path()
    pts = [(cx - r, cy - 0.1 * r), (cx + r, cy - 0.75 * r), (cx + 0.35 * r, cy + 0.8 * r), (cx - 0.05 * r, cy + 0.2 * r)]
    c.move_to(*pts[0])
    for p in pts[1:]: c.line_to(*p)
    c.close_path(); cv.col(col, a); c.fill()
    cv.line([(cx - 0.05 * r, cy + 0.2 * r), (cx + r, cy - 0.75 * r)], "#06122B", max(3, r * 0.08), a)


def _bubble(cv, cx, cy, r, col, a):
    cv.rrect(cx - r, cy - 0.62 * r, 2 * r, 1.24 * r, 0.4 * r, None, a, stroke=col, lw=6, sa=a)
    cv.line([(cx - 0.35 * r, cy + 0.62 * r), (cx - 0.55 * r, cy + 1.0 * r), (cx - 0.05 * r, cy + 0.62 * r)], col, 6, a)
    for k in (-1, 0, 1): cv.circ(cx + k * 0.45 * r, cy, 0.11 * r, col, a)


def draw(cv, cd, ca, x0, w, cx):
    """one end card of kind share / ask, centred on cx, panel from x0 with width w"""
    if cd["kind"] == "share":
        cv.rrect(x0, 700, w, 440, 36, "#06122B", 0.94 * ca, stroke=SKY, lw=3, sa=0.9 * ca)
        _plane(cv, cx, 800, 62, YEL, ca)
        cv.text(cd.get("l1", "Send this to the next"), cx, 935, 58, WHITE, ca, maxw=min(800, w - 60))
        cv.text(cd.get("l2", "person who asks."), cx, 1020, 64, YEL, ca, maxw=min(800, w - 60))
    else:
        cv.rrect(x0, 700, w, 440, 36, "#06122B", 0.94 * ca, stroke=GOLD, lw=3, sa=0.9 * ca)
        ls = _wrap(cv, cd.get("q", "Which number surprised you?"), 64, min(780, w - 80))[:2]
        y0 = 815 if len(ls) == 2 else 850
        for k, ln in enumerate(ls): cv.text(ln, cx, y0 + k * 78, 64, WHITE, ca, maxw=min(800, w - 60))
        cv.text("Tell me in the comments", cx, 985, 50, SOFT, ca, bold=False, maxw=min(800, w - 60))
        _bubble(cv, cx, 1075, 38, YEL, ca)
