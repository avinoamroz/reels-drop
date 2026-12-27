"""grounded (@noamroz__, 12 Dec 2026, built for grounded_v1 to grounded_v7): how to stay calm when people scream or curse at
you online. Opt-in template; nothing else uses it. Stylised pictograms only (no faces, no real people, no violence).

data.scenes [{kind, at, ...}] in order; a scene shows from its `at` until the next scene's `at` (slanted sky wipe, or
"cut": true). Times are anchors (12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2").
  inside  David (small sky pictogram) vs Goliath (huge dark silhouette, tag "ONLINE HATE"); hate comment bubbles fly from
          Goliath to David. xray_at: an x-ray scan shows a small warm figure inside Goliath; every bubble in `hits` that lands
          shrinks it ("Actual size" tag) and grows David's inner light (a huge calm figure behind him); grow_at..grow_end
          grows it further.
  roots   David stands like a tree on a ground cutaway; golden roots grow to labelled tips (roots [{label, at, end: [x, y]}]);
          a rootless shouting crowd on the left sends comment bubbles on the wind; leaves_at: bubbles and crowd turn into
          leaves and blow away; calm_at: the wind stops, David glows.
  storm   a phone with a scrolling storm of comments (speed px/s); slow_at: time slows, the feed stops and dims; type_at to
          type_end a calm sky thumb types `reply` ("|" = line break); send_at: it posts with a heart; shrink: true makes the
          shouting rows shrink and fade while the reply is typed; watch: pile-on badge text; pull_at: the camera pulls back,
          a figure holds the phone, a big warm crowd stands behind; fight_at..fight_end: two angry thumbs shake.
  thread  a phone with one comment thread: data.thread [{at, who: them|me, handle, text, type_at}] (me posts are typed in
          the input box first), drafts [{type_at, strike_at, del_at, text}] (an angry draft typed, struck and deleted),
          toasts [{at, text, icon}]; cumulative over every thread scene.
  room    a set ("kindergarten", "kitchen", "living", "bedroom", "supermarket") with actors [{id, role: adult|child|stranger,
          x, h, col, flip, label, meter, cart, ev: [{at, x, dur, pose, arms, say, shout, toy, carry, fade, appear, vol,
          eyes, wait}]}]. pose: stand | kneel | tantrum | floor | listen | throw. carry: id of the adult who carries this
          child. vol: meter level 0..1 (meter: label).
  card    title, sub, emo, tag, steps [{n | icon, text, at}] (the tip card, the bridge)
  dots    the connect-the-dots ending: dots [{label, at}], text, text_at, follow, follow_at
  loop    replays scene 0 from its start with the hook (circular ending)
Shared: hook at frame 0 until hook_until (default L1) and again in the loop scene (hook_y per scene kind), titles [{at,
until, text, y}] on a dark pill panel, badge {text} per scene (top right), comments [[handle, text], ...] (invented
handles, profanity asterisked), brand "Israel Facts", source chips (src_y), burned-in subtitles (subs_y 1650, size 64).
"""
import os, sys, math, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np, cairo
from common import *
from map_counter import draw_brand
from claim_split import _bgr, _grad, _grid, _poly_mask

LAB = "#C9D6EA"; DARK = "#0B1A3C"; HATE = "#E5484D"; ORG = "#FF9F43"; CIV = "#F4F7FB"
NV0, NV1 = "#061229", "#163261"
G_REC = _grad(NV1, NV0)
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
GLOW = np.exp(-(((_xx - 540) / 620) ** 2 + ((_yy - 1150) / 520) ** 2))[..., None].astype(np.float32)
del _yy, _xx
KIDS = ["#FFD23F", "#FF9F43", "#7FD1AE", "#F28AB2", "#B9A6FF"]


def rnd(i, k=0): return int(hashlib.md5(f"{i}:{k}".encode()).hexdigest()[:8], 16) / 2 ** 32


# ================================================================== drawing helpers
def glow(cv, x, y, r, col, a):
    if a <= 0.01 or r <= 1: return
    rr, gg, bb = rgb(col); g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, rr, gg, bb, a); g.add_color_stop_rgba(1, rr, gg, bb, 0)
    c = cv.c; c.new_path(); c.set_source(g); c.arc(x, y, r, 0, 2 * math.pi); c.fill()


def picto(cv, x, feet, h, col, a=1.0, pose="stand", arms="down", t=0.0, child=False, flip=1, heavy=1.0, outline=None, hand_to=None):
    """flat pictogram (restroom-sign style, no face). Returns dict(head=(x, y), hand=(x, y), chest=(x, y))."""
    if a <= 0.01 or h < 4: return dict(head=(x, feet - h), hand=(x, feet - h / 2), chest=(x, feet - h / 2))
    c = cv.c
    if pose == "floor":                      # lying on the floor, kicking (tantrum): rotate a standing figure about its feet
        c.save(); c.translate(x, feet - 0.13 * h); c.rotate(-flip * math.pi / 2 * 0.96)
        k = 0.10 * h * math.sin(t * 15)
        r = picto(cv, 0, 0.13 * h, h, col, a, "kick", "flail", t, child, 1, heavy, outline)
        c.restore(); return dict(head=(x - flip * 0.85 * h, feet - 0.2 * h), hand=(x, feet - 0.3 * h), chest=(x - flip * 0.6 * h, feet - 0.2 * h))
    hr = (0.15 if child else 0.105) * h
    bob = abs(math.sin(t * 9)) * 0.08 * h if pose == "tantrum" else 0.0
    feet_ = feet - bob
    hip = feet_ - (0.36 if child else 0.44) * h
    drop = 0.0
    if pose == "kneel": drop = 0.20 * h
    hip_k = hip + drop
    head = (x + (flip * 0.04 * h if pose == "listen" else 0), feet_ - h + hr + drop)
    neck_y = head[1] + hr + 0.02 * h
    tw_ = (0.26 if child else 0.24) * h * heavy
    sh = (x, neck_y + tw_ / 2)
    lwl = 0.10 * h * heavy; lwa = 0.078 * h * heavy; sx = 0.11 * h * heavy
    ch = (x, (sh[1] + hip_k) / 2)
    # arms
    def ang(deg, L=0.30): return (x + math.cos(math.radians(deg)) * L * h, sh[1] - math.sin(math.radians(deg)) * L * h)
    if arms == "up": hands = [ang(120, 0.33), ang(60, 0.33)]
    elif arms == "flail":
        w1 = 25 * math.sin(t * 13); w2 = 25 * math.sin(t * 11 + 1.3)
        hands = [ang(135 + w1, 0.30), ang(45 + w2, 0.30)]
    elif arms == "open": hands = [ang(200, 0.30), ang(-20, 0.30)]
    elif arms == "hug": hands = [(x + flip * 0.30 * h, sh[1] + 0.06 * h), (x + flip * 0.34 * h, sh[1] + 0.14 * h)]
    elif arms == "carry": hands = [(x + flip * 0.22 * h, sh[1] + 0.16 * h), (x + flip * 0.26 * h, sh[1] + 0.06 * h)]
    elif arms == "hold": hands = [(x - 0.05 * h, sh[1] - 0.12 * h), (x + 0.05 * h, sh[1] - 0.12 * h)]
    elif arms == "stop": hands = [(x - 0.17 * h, hip_k + 0.02 * h), (x + flip * 0.33 * h, sh[1] - 0.04 * h)]
    elif arms == "ear": hands = [(x - 0.17 * h, hip_k + 0.02 * h), (head[0] + flip * (hr + 0.03 * h), head[1])]
    elif arms == "throw":
        ph = min(1.0, max(0.0, t)); a1 = 150 - 120 * ph
        hands = [(x - flip * 0.17 * h, hip_k + 0.02 * h), ang(a1 if flip > 0 else 180 - a1, 0.32)]
    else: hands = [(x - 0.16 * h, hip_k + 0.03 * h), (x + 0.16 * h, hip_k + 0.03 * h)]
    if hand_to: hands[1] = hand_to
    def legs(colr, ex):
        if pose == "kneel":
            knee = (x + flip * 0.15 * h, feet_ - 0.05 * h)
            cv.line([(x, hip_k), knee], colr, lwl + ex); cv.line([(x - flip * 0.02 * h, hip_k), (x - flip * 0.16 * h, feet_ - 0.03 * h)], colr, lwl + ex)
        elif pose == "kick":
            k1 = 0.08 * h * math.sin(t * 15); k2 = 0.08 * h * math.sin(t * 15 + 2.2)
            cv.line([(x - 0.05 * h, hip_k), (x - 0.12 * h + k1, feet_ - 0.04 * h)], colr, lwl + ex)
            cv.line([(x + 0.05 * h, hip_k), (x + 0.12 * h + k2, feet_ - 0.04 * h)], colr, lwl + ex)
        else:
            sp = 0.11 if pose == "tantrum" else 0.075
            for s_ in (-1, 1): cv.line([(x + s_ * 0.05 * h * heavy, hip_k), (x + s_ * sp * h * heavy, feet_ - 0.04 * h)], colr, lwl + ex)
    def body(colr, ex):
        legs(colr, ex)
        cv.line([sh, (x, hip_k)], colr, tw_ + ex)
        for s_, hd in zip((-1, 1), hands): cv.line([(x + s_ * sx, sh[1] + 0.01 * h), hd], colr, lwa + ex)
        cv.circ(head[0], head[1], hr + ex / 2, colr)
    c.push_group()
    if outline: body(outline, 0.028 * h)
    body(col, 0)
    c.pop_group_to_source(); c.paint_with_alpha(a)
    return dict(head=head, hand=hands[1], chest=ch, hr=hr)


def shout_marks(cv, x, y, r, t, a=1.0, side=1, col=HATE):
    if a <= 0.01: return
    for j in range(3):
        ph = (t * 3 + j * 0.33) % 1.0
        ang = math.radians(-35 + 35 * j)
        r0 = r + 10 + 30 * ph; r1 = r0 + 40
        p0 = (x + side * math.cos(ang) * r0, y + math.sin(ang) * r0); p1 = (x + side * math.cos(ang) * r1, y + math.sin(ang) * r1)
        cv.line([p0, p1], col, 8, a * (1 - ph * 0.6))


def bubble(cv, txt, x, y, a=1.0, kind="shout", handle=None, sz=64, tail=1, sc=1.0, maxw=900):
    """kind shout (white, red text), calm (navy, sky stroke), comment (white, dark text, small handle on top)"""
    if a <= 0.01 or sc <= 0.02: return
    c = cv.c; c.save(); c.translate(x, y); c.scale(sc, sc)
    tw_ = min(maxw - 60, cv.tw(txt, sz)); w = max(tw_, cv.tw(handle, 36, False) if handle else 0) + 64
    h = 118 if not handle else 160
    fill, stroke, tc = {"shout": (WHITE, HATE, HATE), "calm": ("#0E2250", SKY, WHITE), "comment": (WHITE, HATE, DARK),
                        "me": ("#0E2250", YEL, WHITE)}[kind]
    cv.rrect(-w / 2, -h / 2, w, h, 34, fill, 0.96 * a, stroke=stroke, lw=5, sa=a)
    c.new_path(); c.move_to(tail * 30 - 22, h / 2 - 3); c.line_to(tail * 50, h / 2 + 42); c.line_to(tail * 30 + 22, h / 2 - 3); c.close_path()
    cv.col(fill, 0.96 * a); c.fill()
    if handle:
        cv.text(handle, -w / 2 + 32, -h / 2 + 38, 36, "#5B6B86" if kind in ("shout", "comment") else LAB, a, bold=False, align="l", shadow=False, maxw=w)
        cv.text(txt, 0, 22, sz, tc, a, maxw=maxw - 60, shadow=False, minsz=40)
    else: cv.text(txt, 0, 0, sz, tc, a, maxw=maxw - 60, shadow=False, minsz=40)
    c.restore()


def pill(cv, txt, x, y, col, a, fg=DARK, sz=40, clamp=True):
    if a <= 0.01: return
    w = cv.tw(txt, sz) + 50
    if clamp: x = min(max(x, w / 2 + 16), W - w / 2 - 16)
    cv.rrect(x - w / 2, y - 31, w, 62, 31, col, a); cv.text(txt, x, y, sz, fg, a, maxw=w, shadow=False, minsz=36)


def wrapped(cv, txt, cy, a, sz, maxw=960, col=WHITE, cx=540, measure=False):
    toks, hl = [], False
    for w in txt.replace("|", " | ").split():
        if w == "|": toks.append(("|", False)); continue
        on = w.startswith("*"); off = w.rstrip(".,!?:;)").endswith("*")
        toks.append((w.replace("*", ""), hl or on)); hl = (hl or on) and not off
    lines = [[]]
    for tk in toks:
        if tk[0] == "|": lines.append([]); continue
        if lines[-1] and cv.tw(" ".join(x[0] for x in lines[-1] + [tk]), sz) > maxw: lines.append([tk])
        else: lines[-1].append(tk)
    lines = [l for l in lines if l]
    lh = sz * 1.18
    if measure: return len(lines) * lh
    y0 = cy - lh * (len(lines) - 1) / 2
    for i, ln in enumerate(lines):
        parts = [(w + (" " if k < len(ln) - 1 else ""), YEL if h_ else col) for k, (w, h_) in enumerate(ln)]
        cv.rich(parts, cx, y0 + i * lh, sz, a, maxw + 40)
    return len(lines) * lh


def leaf(cv, x, y, r, ang, col, a):
    if a <= 0.01: return
    c = cv.c; c.save(); c.translate(x, y); c.rotate(ang); c.scale(1.0, 0.45); c.new_path(); c.arc(0, 0, r, 0, 2 * math.pi)
    c.restore(); cv.col(col, a); c.fill()
    cv.line([(x - math.cos(ang) * r, y - math.sin(ang) * r), (x + math.cos(ang) * r, y + math.sin(ang) * r)], "#2E5A3A", 3, a * 0.7)


def thumb(cv, x, y, ang, a=1.0, col=SKY, sc=1.0):
    """a stylised thumb (no detail): rounded bar from off screen to the tip at (x, y)"""
    if a <= 0.01: return
    L = 420 * sc; bx, by = x + math.cos(ang) * L, y + math.sin(ang) * L
    cv.line([(bx, by), (x, y)], col, 120 * sc, a)
    cv.circ(x + math.cos(ang) * 34 * sc, y + math.sin(ang) * 34 * sc, 30 * sc, "#BFE3F7", a * 0.9)


# ================================================================== room sets (static backgrounds, cached)
_SETS = {}


def room_bg(kind):
    if kind in _SETS: return _SETS[kind]
    FL = 1380
    pal = {"kindergarten": ("#1F4372", "#0F2346", "#3A2F55"), "kitchen": ("#17434C", "#0C2730", "#2C3E44"),
           "living": ("#3A2A52", "#1E1630", "#3B2B3A"), "bedroom": ("#1E2B5E", "#10183A", "#2B2747"),
           "supermarket": ("#E9EEF4", "#D5DEE9", "#B9C6D6")}[kind]
    base = _grad(pal[0], pal[1]); base[FL:] = _bgr(pal[2])
    cv = Canvas(base); c = cv.c
    light = kind == "supermarket"
    cv.line([(0, FL), (W, FL)], "#0B1730" if light else LAB, 4, 0.35)
    if kind == "kindergarten":
        for i in range(12):                                 # bunting
            x0 = -20 + i * 95; cols = KIDS
            c.new_path(); c.move_to(x0, 600 + 12 * math.sin(i)); c.line_to(x0 + 90, 600 + 12 * math.sin(i + 1)); c.line_to(x0 + 45, 680); c.close_path()
            cv.col(cols[i % len(cols)], 0.85); c.fill()
        cv.line([(-20, 600), (1100, 600)], LAB, 3, 0.6)
        cv.rrect(90, 760, 330, 210, 18, "#123B2E", 1.0, stroke="#8B6B3E", lw=10)
        cv.text("A B C", 255, 865, 70, "#F4F7FB", 0.9, maxw=300, shadow=False)
        for j, (bx, col) in enumerate(((620, KIDS[0]), (700, KIDS[2]), (660, KIDS[3]), (960, KIDS[1]))):
            by = FL + 20 if j != 2 else FL - 52
            cv.rrect(bx, by - 64 if j != 2 else by, 64, 64, 8, col, 0.95)
        cv.circ(140, 1180, 70, KIDS[4], 0.0)
    elif kind == "kitchen":
        cv.rrect(600, 1080, 470, FL - 1080, 10, "#2C5A63", 1.0, stroke="#7FB3BD", lw=4, sa=0.6)
        cv.rrect(590, 1060, 490, 34, 8, "#C9D6EA", 0.9)
        for k in range(3): cv.rrect(620 + k * 150, 700, 130, 200, 10, "#1F4F58", 1.0, stroke="#7FB3BD", lw=3, sa=0.5)
        cv.rrect(40, 820, 220, FL - 820, 14, "#DCE6EE", 0.95); cv.line([(70, 1000), (70, 1100)], "#7A8AA0", 8, 1)
    elif kind == "living":
        cv.rrect(560, 1150, 470, 230, 40, "#6B4E7A", 1.0); cv.rrect(560, 1040, 470, 150, 40, "#7D5D8C", 1.0)
        cv.rrect(140, 700, 300, 300, 10, "#2D4A78", 1.0, stroke="#C9D6EA", lw=8, sa=0.7)
        cv.line([(290, 700), (290, 1000)], "#C9D6EA", 6, 0.7); cv.line([(140, 850), (440, 850)], "#C9D6EA", 6, 0.7)
        glow(cv, 980, 860, 160, YEL, 0.35); cv.line([(980, 900), (980, 1040)], "#C9D6EA", 8, 0.8)
        c.new_path(); c.move_to(920, 900); c.line_to(1040, 900); c.line_to(1010, 820); c.line_to(950, 820); c.close_path(); cv.col("#FFE08A", 0.9); c.fill()
    elif kind == "bedroom":
        cv.rrect(110, 900, 240, FL - 900, 10, "#5A4632", 1.0, stroke="#C9A877", lw=6, sa=0.8); cv.circ(320, 1150, 12, YEL, 1)
        cv.rrect(620, 1180, 420, 200, 20, "#3E5FA8", 1.0); cv.rrect(620, 1120, 120, 90, 20, "#E9EEF4", 0.95)
        cv.rrect(600, 1060, 40, 320, 10, "#5A4632", 1.0)
        for k in range(9): cv.star(480 + rnd(k) * 540, 640 + rnd(k, 1) * 300, 14 + 10 * rnd(k, 2), YEL, 0.5)
    elif kind == "supermarket":
        for r_ in range(4):
            y0 = 640 + r_ * 175
            cv.rrect(0, y0 + 140, W, 22, 4, "#8C9BB0", 1.0)
            x = 10
            k = 0
            while x < W:
                w_ = 60 + 50 * rnd(r_, k); h_ = 80 + 55 * rnd(r_, k + 50)
                col = ["#E5484D", "#45A4DD", "#FFD23F", "#3FBF7F", "#FF9F43", "#B9A6FF", "#163261"][int(rnd(r_, k + 9) * 7)]
                cv.rrect(x, y0 + 140 - h_, w_ - 8, h_, 6, col, 0.9); x += w_; k += 1
        cv.rrect(380, 520, 320, 84, 20, "#163261", 1.0); cv.text("AISLE 5", 540, 562, 52, WHITE, 1.0, maxw=300, shadow=False)
        cv.line([(460, 470), (460, 520)], "#163261", 5, 1); cv.line([(620, 470), (620, 520)], "#163261", 5, 1)
    _SETS[kind] = cv.out().astype(np.float32)
    return _SETS[kind]


# ================================================================== template
def run(S):
    D = S["data"]; work = workdir(S)
    M = S.get("music") or {}
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    if M.get("lift") is not None: S["music"]["_lift"] = A(M["lift"])
    BRAND = D.get("brand", "Israel Facts")
    COM = D.get("comments") or [["@user123", "F*** Israel!"], ["@anon_4471", "Go back to Europe!"], ["@xx_rage_xx", "You're NOTHING"],
                                 ["@troll_007", "#@%&!!"], ["@user_99", "Shut up!!!"], ["@rage_bot", "LOL losers"]]
    SC = [dict(s) for s in D["scenes"]]
    for s in SC: s["t0"] = A(s.get("at", 0.0))
    for i, s in enumerate(SC): s["t1"] = SC[i + 1]["t0"] if i + 1 < len(SC) else T.END + 1
    def AA(x, d=None): return A(x) if x is not None else d
    for s in SC:
        for k in ("xray_at", "grow_at", "grow_end", "leaves_at", "calm_at", "slow_at", "type_at", "type_end", "send_at", "pull_at",
                  "fight_at", "fight_end", "text_at", "follow_at"):
            if s.get(k) is not None: s["_" + k] = A(s[k])
        if s["kind"] == "inside": s["_hits"] = [A(h) for h in s.get("hits", [])]
        if s["kind"] == "roots":
            for r in s["roots"]: r["_t"] = A(r["at"])
        if s["kind"] == "room":
            for ac in s["actors"]:
                for e in ac.get("ev", []): e["_t"] = A(e["at"])
                ac["ev"] = sorted(ac.get("ev", []), key=lambda e: e["_t"])
        if s["kind"] == "card":
            for j, st in enumerate(s.get("steps", [])): st["_t"] = A(st.get("at"), s["t0"] + 0.3 + 0.4 * j)
        if s["kind"] == "dots":
            for j, d in enumerate(s["dots"]): d["t"] = A(d["at"]) if d.get("at") is not None else s["t0"] + 0.25 + 0.28 * j
            s["tt"] = A(s.get("text_at"), s["dots"][-1]["t"] + 0.4)
            s["ft"] = A(s.get("follow_at"), s["tt"] + 0.5)
    TH = [dict(p, _t=A(p["at"]), _ty=AA(p.get("type_at"))) for p in D.get("thread", [])]
    DR = [dict(p, _ty=A(p["type_at"]), _st=A(p["strike_at"]), _dl=A(p["del_at"])) for p in D.get("drafts", [])]
    TO = [dict(p, _t=A(p["at"])) for p in D.get("toasts", [])]
    TI = [dict(x, _t0=A(x["at"]), _t1=A(x.get("until"), None)) for x in D.get("titles", [])]
    for j, x in enumerate(TI):
        if x["_t1"] is None: x["_t1"] = TI[j + 1]["_t0"] if j + 1 < len(TI) else T.END - 0.6
    HOOK_UNTIL = A(D.get("hook_until", "L1"))
    hook_img = HK.make(S["_hook"], size=int(D.get("hook_size", 112)), maxw=940)
    CH = sub_chunks(T, S.get("subs_replace")); SUBY = D.get("subs_y", 1650); SUBS = D.get("subs_size", 64)
    LOOP = [s for s in SC if s["kind"] == "loop"]

    def base_bg(t, tint=SKY, k=0.08): return G_REC + _grid(t) + GLOW * _bgr(tint) * k

    # ------------------------------------------------------------------ inside (v1)
    def sc_inside(s, t):
        cv = Canvas(base_bg(t)); GX, GF, GH = 745, 1440, 900; DX, DH = 250, 290
        cv.line([(30, GF), (1050, GF)], LAB, 4, 0.45)
        xa = s.get("_xray_at"); xr = seg(t, xa, xa + 0.6) if xa is not None else 0.0
        arr = s["_hits"]; N = max(1, len(arr))
        nh = sum(seg(t, a_, a_ + 0.35) for a_ in arr)
        kg = 1 - 0.84 * nh / N
        kd = 1.15 + 1.2 * nh / N + (0.95 * seg(t, s["_grow_at"], s.get("_grow_end", s["_grow_at"] + 1.5)) if s.get("_grow_at") else 0)
        if xr > 0:
            glow(cv, DX, GF - DH * kd * 0.5, DH * kd * 0.8, YEL, 0.30 * xr)
            picto(cv, DX, GF, DH * kd, YEL, 0.22 * xr, outline=SKY)
        last = max(arr) if arr else (xa or 0)
        storm = 1.0 if (xa is None or t < xa) else (1.0 - seg(t, last, last + 0.6))
        g = picto(cv, GX, GF, GH, "#2A3550", 1 - 0.6 * xr, heavy=1.22, outline="#4A5F8A")
        shout_marks(cv, g["head"][0] - 50, g["head"][1] + 10, g["hr"], t, 0.9 * storm, -1)
        if xr > 0:
            top = GF - GH; ys = top + ((t - xa) * 520) % GH
            cv.line([(GX - 250, ys), (GX + 250, ys)], SKY, 6, 0.55 * xr)
            pill(cv, "X-RAY", GX + 170, top + 40, SKY, xr, DARK, 40)
            fi = GF - 0.40 * GH; ih = 230 * kg
            glow(cv, GX, fi - ih * 0.5, ih * 0.9 + 20, YEL, 0.35 * xr)
            picto(cv, GX, fi, ih, YEL, xr)
            if arr:
                ta = seg(t, last + 0.3, last + 0.6)
                if ta > 0:
                    cv.line([(GX + 30, fi - ih * 0.6), (GX + 140, fi - 170)], YEL, 4, ta)
                    pill(cv, "Actual size", GX + 160, fi - 200, YEL, ta, DARK, 44)
            if kd > 1.9:
                pill(cv, "Inside: HUGE", DX + 20, max(640, GF - DH * kd - 20), SKY, seg(kd, 1.9, 2.3), DARK, 44)
        picto(cv, DX, GF, DH, SKY, 1.0)
        pill(cv, "YOU", DX, GF + 52, SKY, 1.0, DARK, 40); pill(cv, "ONLINE HATE", GX, GF + 52, "#4A5F8A", 1.0, WHITE, 40)
        sp = [k * 0.8 - 1.0 for k in range(60) if k * 0.8 - 1.0 < (xa if xa is not None else 1e9) - 1.0] + [a_ - 1.0 for a_ in arr]
        for i, t0 in enumerate(sp):
            u = (t - t0) / 1.0
            if u < 0 or u > 1.3: continue
            sx, sy = 690 + 60 * rnd(i, 1), 620 + 180 * rnd(i, 2); ex, ey = DX + 40, GF - DH - 60
            uu = eout(min(1, u)); x = sx + (ex - sx) * uu; y = sy + (ey - sy) * uu - 120 * math.sin(math.pi * min(1, u))
            sc_ = 1.0 if u <= 1 else 1 - (u - 1) / 0.3; al = 1.0 if u <= 1 else sc_
            hd, tx = COM[i % len(COM)]
            bubble(cv, tx, x, y, al, "comment", hd, 60, -1, max(0.05, sc_), 560)
            if u > 1: glow(cv, ex, ey, 90, YEL, 0.5 * (1 - (u - 1) / 0.3))
        return cv

    # ------------------------------------------------------------------ roots (v2)
    def sc_roots(s, t):
        GY = 1010; cv0 = base_bg(t, SKY, 0.06)
        soil = np.linspace(0, 1, 1560 - GY, dtype=np.float32)[:, None, None]
        cv0[GY:1560] = _bgr("#1A2238") * (1 - soil) + _bgr("#0C1222") * soil
        cv = Canvas(cv0); DX, DH = 690, 340
        la = s.get("_leaves_at", 1e9); ca = s.get("_calm_at", 1e9)
        wind = 1 - seg(t, ca - 0.8, ca)
        for k in range(16):                                  # wind streaks
            sp_ = 900 + 300 * rnd(k, 3); L = 120 + 120 * rnd(k, 4); y = 270 + 680 * rnd(k, 5)
            x = ((t * sp_ + 1300 * rnd(k, 6)) % 1500) - 250
            cv.line([(x, y), (x + L, y)], WHITE, 4, 0.30 * wind)
        cv.line([(0, GY), (W, GY)], "#7FB069", 8, 0.8)
        for r in s["roots"]:                                  # golden roots
            u = seg(t, r["_t"] - 0.1, r["_t"] + 0.7, eout)
            if u <= 0: continue
            ex, ey = r["end"]; n = 30
            pts = []
            for j in range(n + 1):
                v = j / n; bx = DX + (ex - DX) * (v ** 0.8) + 30 * math.sin(v * 7 + ex) * v; by = GY + (ey - GY) * v
                pts.append((bx, by))
            m = max(2, int(n * u))
            for j in range(m - 1):
                lw = 20 - 13 * j / n
                cv.line([pts[j], pts[j + 1]], YEL, lw + 14, 0.12); cv.line([pts[j], pts[j + 1]], "#F2C14E", lw, 0.95)
            for f in (0.4, 0.7):
                if u > f + 0.15:
                    p = pts[int(n * f)]; q = (p[0] + (60 if ex > DX else -60), p[1] + 70)
                    cv.line([p, q], "#F2C14E", 6, 0.8)
            if u > 0.85:
                la_ = seg(t, r["_t"] + 0.5, r["_t"] + 0.8)
                glow(cv, ex, ey, 60, YEL, 0.4 * la_)
                pill(cv, r["label"], ex, ey + 46, YEL, la_, DARK, 44)
        cg = seg(t, ca, ca + 0.8)
        if cg > 0: glow(cv, DX, GY - DH / 2, 420, YEL, 0.28 * cg)
        picto(cv, DX, GY, DH, SKY, 1.0, arms="up")
        pill(cv, "YOU", DX, GY + 50, SKY, 1 - seg(t, s["roots"][0]["_t"], s["roots"][0]["_t"] + 0.3) if s["roots"] else 1, DARK, 40)
        cf = 1 - seg(t, la, la + 0.6)                         # rootless shouting crowd, wobbling
        for k in range(4):
            x = 90 + k * 85; wob = 0.10 * math.sin(t * 6 + k) * wind
            c = cv.c; c.save(); c.translate(x, GY - 12); c.rotate(wob); c.translate(-x, -(GY - 12))
            gg = picto(cv, x, GY - 12, 170 + 12 * (k % 2), "#8A97AE", cf, arms="up", t=t)
            c.restore()
            if k == 1: shout_marks(cv, gg["head"][0] + 20, gg["head"][1], 20, t, cf * wind)
        if cf > 0.01 and cf < 0.99 or (t >= la and t < la + 2.5):
            for k in range(12):                               # crowd and shouts become leaves
                u = (t - la) / 2.2
                if u < 0 or u > 1: continue
                x0 = 90 + (k % 4) * 85; y0 = GY - 60 - 120 * rnd(k, 7)
                x = x0 + 1300 * (u ** 1.4) * (0.7 + 0.5 * rnd(k, 8)); y = y0 - 600 * u * (0.4 + rnd(k, 9)) + 40 * math.sin(u * 9 + k)
                leaf(cv, x, y, 26 + 10 * rnd(k, 10), u * 9 + k, ["#7FB069", "#A3B18A", "#C9D6EA"][k % 3], min(1, u * 6) * (1 - u * 0.3))
        sp = [k * 0.85 - 1.2 for k in range(60) if k * 0.85 - 1.2 < la - 0.2]
        for i, t0 in enumerate(sp):
            u = (t - t0) / 1.9
            if u < 0 or u > 1: continue
            gone = t > la
            x = 200 + 1100 * u; y = 580 + 230 * rnd(i, 2) - 50 * math.sin(u * 6)
            if gone:
                v = min(1, (t - la) / 0.4)
                bubble(cv, COM[i % len(COM)][1], x, y, 1 - v, "comment", COM[i % len(COM)][0], 60, 1, 1 - 0.6 * v, 520)
                leaf(cv, x + 300 * (t - la), y - 300 * (t - la), 34, t * 8 + i, "#A3B18A", v * (1 - seg(t, la + 1.0, la + 1.6)))
            else:
                bubble(cv, COM[i % len(COM)][1], x, y, min(1, u * 8), "comment", COM[i % len(COM)][0], 60, 1, 1.0, 520)
        return cv

    # ------------------------------------------------------------------ phone (storm and thread)
    PX0, PY0, PW, PH = 100, 340, 880, 1240
    FEED0 = PY0 + 150; ROWH = 170

    def phone_frame(cv, header, badge=None, watch=None, a=1.0):
        cv.rrect(PX0, PY0, PW, PH, 72, "#070B16", a, stroke="#3B4F78", lw=8, sa=a)
        cv.rrect(PX0 + 22, PY0 + 22, PW - 44, PH - 44, 54, "#0F1A30", a)
        cv.rrect(470, PY0 + 34, 140, 26, 13, "#070B16", a)
        cv.text(header, PX0 + 70, PY0 + 100, 48, WHITE, a, align="l", shadow=False, maxw=500)
        if badge: pill(cv, badge, PX0 + PW - 130, PY0 + 100, HATE, a, WHITE, 40, clamp=False)
        if watch: pill(cv, watch, PX0 + PW - 250, PY0 + 100, "#24324F", a, WHITE, 38, clamp=False)
        cv.line([(PX0 + 40, FEED0 - 10), (PX0 + PW - 40, FEED0 - 10)], "#24324F", 3, a)

    def row(cv, y, handle, txt, a=1.0, col=WHITE, sc=1.0, me=False):
        x0 = PX0 + 60
        c = cv.c; c.save(); c.translate(x0, y); c.scale(sc, sc)
        cv.circ(40, 0, 40, "#3A4660" if not me else SKY, a)
        cv.circ(40, -10, 14, "#6C7A96" if not me else "#0E2250", a); cv.circ(40, 22, 22, "#6C7A96" if not me else "#0E2250", a)
        cv.text(handle, 108, -36, 36, "#8E9BB4", a, bold=False, align="l", shadow=False, maxw=600)
        lines = [txt]
        if cv.tw(txt, 64) > 680 and " " in txt:
            w = txt.split(); best = min(range(1, len(w)), key=lambda k: max(cv.tw(" ".join(w[:k]), 64), cv.tw(" ".join(w[k:]), 64)))
            lines = [" ".join(w[:best]), " ".join(w[best:])]
        for i, l in enumerate(lines): cv.text(l, 108, 22 + 74 * i, 64, col, a, align="l", shadow=False, maxw=680, minsz=44)
        c.restore()
        return 170 + 74 * (len(lines) - 1)

    def input_box(cv, txt_full, prog, t, a=1.0, col=WHITE, h=220):
        y0 = PY0 + PH - 40 - h
        cv.rrect(PX0 + 40, y0, PW - 80, h, 40, "#1A2742", a, stroke=SKY if prog > 0 else "#2C3B5C", lw=4, sa=a)
        if "|" not in txt_full and cv.tw(txt_full, 64) > PW - 170 and " " in txt_full:
            w_ = txt_full.split(); k_ = min(range(1, len(w_)), key=lambda k: max(cv.tw(" ".join(w_[:k]), 64), cv.tw(" ".join(w_[k:]), 64)))
            txt_full = " ".join(w_[:k_]) + "|" + " ".join(w_[k_:])
        lines = txt_full.split("|"); n = int(round(sum(len(l) for l in lines) * prog)); out = []
        for l in lines: out.append(l[:max(0, n)]); n -= len(l)
        shown = [l for l in out]
        if prog <= 0: cv.text("Add a comment...", PX0 + 80, y0 + h / 2, 44, "#6C7A96", a, bold=False, align="l", shadow=False); return y0
        yy = y0 + h / 2 - (len(lines) - 1) * 40
        for i, l in enumerate(shown):
            if l: cv.text(l, PX0 + 80, yy + i * 80, 64, col, a, align="l", shadow=False, maxw=PW - 160, minsz=44)
        last = max([i for i, l in enumerate(shown) if l] or [0])
        if int(t * 2.5) % 2 == 0 or prog < 1:
            cx = PX0 + 80 + cv.tw(shown[last], 64) + 8; cv.line([(cx, yy + last * 80 - 34), (cx, yy + last * 80 + 30)], SKY, 5, a)
        return y0

    def storm_off(s, t):
        v = s.get("speed", 650); t0 = s["t0"] if not s.get("_virt") else 0.0
        sl = s.get("_slow_at")
        if sl is None or t <= sl: return v * max(0, t - t0)
        o = v * max(0, sl - t0); x = min(t - sl, 1.4); n = 40
        o += v * sum((1 - ease((j + 0.5) / n * x / 1.4)) for j in range(n)) * x / n
        return o

    def sc_storm(s, t):
        cv = Canvas(base_bg(t, SKY, 0.06)); c = cv.c
        pa = s.get("_pull_at"); z = 1.0; cy = 960.0
        if pa is not None:
            u = seg(t, pa, pa + 1.6); z = 1 - 0.66 * u; cy = 960 - 240 * u
            if u > 0:
                glow(cv, 540, 1250, 700, YEL, 0.30 * u)
                rows_ = [(1180, 170, 9), (1310, 215, 7), (1450, 255, 6)]
                for r_, (fy, hh, n) in enumerate(rows_):
                    for k in range(n):
                        x = (k + 0.5) * W / n + (40 if r_ % 2 else -20)
                        if abs(x - 540) < 120 and r_ == 2: continue
                        col = [SKY, CIV, "#FFE08A", "#7FD1AE"][int(rnd(r_, k) * 4)]
                        aa = seg(t, pa + 0.3 + 0.12 * r_ + 0.05 * k, pa + 0.9 + 0.12 * r_ + 0.05 * k)
                        picto(cv, x, fy + 6 * math.sin(t * 2 + k), hh, col, aa * 0.95, arms="up" if rnd(r_, k, ) > 0.7 else "down")
                picto(cv, 540, 1490, 560, SKY, u, arms="hold", outline="#0E2250")
        storm = 1.0 if s.get("_slow_at") is None else 1 - seg(t, s["_slow_at"], s["_slow_at"] + 1.2)
        sh = 7 * storm * math.sin(t * 41) if s.get("speed", 650) > 0 else 0
        c.save(); c.translate(540 + sh, cy); c.scale(z, z); c.translate(-540, -960)
        cnt = int(99 + 900 * min(1, max(0, t - s["t0"]) / 6))
        phone_frame(cv, s.get("header", "Comments"), f"{cnt}+" if s.get("count", True) else None, s.get("watch"))
        c.save(); c.rectangle(PX0 + 22, FEED0, PW - 44, PH - 190 - 260); c.clip()
        off = storm_off(s, t)
        k0 = int(off // ROWH)
        ty, te = s.get("_type_at"), s.get("_type_end")
        prog = seg(t, ty, te, lambda u: u) if ty is not None else 0
        dim = 1 - 0.65 * (1 - storm) if s.get("_slow_at") is not None else 1.0
        shr = prog if s.get("shrink") else 0.0
        sa_ = s.get("_send_at")
        if sa_ is not None and t >= sa_: dim *= 1 - 0.5 * seg(t, sa_, sa_ + 0.4)
        for k in range(k0, k0 + 9):
            y = FEED0 + 90 + k * ROWH - off
            hd, tx = COM[k % len(COM)]
            row(cv, y, hd, tx, dim * (1 - 0.55 * shr), WHITE if storm > 0.5 else "#AEB8CC", 1 - 0.4 * shr)
        c.restore()
        if sa_ is not None and t >= sa_:
            u = seg(t, sa_, sa_ + 0.4, eout); yy = 820 + 200 * (1 - u)
            rp = s["reply"].split("|")
            cv.rrect(PX0 + 40, yy - 120, PW - 80, 240, 36, "#0E2250", u, stroke=YEL, lw=5, sa=u)
            cv.text("@you", PX0 + 80, yy - 80, 38, YEL, u, bold=False, align="l", shadow=False)
            for i, l in enumerate(rp): cv.text(l, PX0 + 80, yy - 15 + i * 78, 64, WHITE, u, align="l", shadow=False, maxw=PW - 200, minsz=44)
            hs = WG.pop_s(t, sa_ + 0.3)
            if hs > 0: WG.emo(cv, "❤️", PX0 + PW - 110, yy + 70, 80 * hs, 1.0)
        input_box(cv, s.get("reply", ""), prog if (sa_ is None or t < sa_) else 0.0, t)
        c.restore()
        fa = s.get("_fight_at")
        if fa is not None and fa <= t < s["_fight_end"] + 0.3:
            a = seg(t, fa, fa + 0.2) * (1 - seg(t, s["_fight_end"], s["_fight_end"] + 0.3))
            thumb(cv, 330 + 18 * math.sin(t * 40), 1120 + 10 * math.sin(t * 33), math.radians(160), a, ORG)
            thumb(cv, 750 + 18 * math.sin(t * 37 + 1), 1120 + 10 * math.sin(t * 29), math.radians(20), a, ORG)
            for j in range(4): cv.text("!", 400 + 90 * j, 1000 - 25 * (j % 2), 90, HATE, a * (0.5 + 0.5 * math.sin(t * 20 + j)), maxw=60)
        if ty is not None and (pa is None or t < pa) and t >= ty - 0.6:
            a = seg(t, ty - 0.6, ty - 0.1) * (1 - (seg(t, sa_, sa_ + 0.5) if sa_ else 0))
            tap = 10 * abs(math.sin(t * 14)) if ty <= t <= te else 0
            thumb(cv, 820, 1400 + tap, math.radians(18), a)
        return cv

    def sc_thread(s, t):
        cv = Canvas(base_bg(t, SKY, 0.06)); c = cv.c
        phone_frame(cv, s.get("header", "Comments"))
        y = FEED0 + 100
        for p in TH:
            if t < p["_t"]: continue
            u = seg(t, p["_t"], p["_t"] + 0.3, eout); me = p.get("who") == "me"
            x_off = 60 if me else 0
            two = cv.tw(p["text"], 64) > 680
            c.save(); c.translate(x_off + 30 * (1 - u), 0)
            if me: cv.rrect(PX0 + 40, y - 76, PW - 80 - x_off, 160 + (74 if two else 0), 30, "#0E2250", u, stroke=YEL, lw=3, sa=u)
            hh = row(cv, y, p["handle"], p["text"], u, WHITE, 0.92 if me else 1.0, me)
            c.restore(); y += hh + 10
        prog, col, txt = 0.0, WHITE, ""
        for p in TH:
            if p.get("_ty") is not None and p["_ty"] <= t < p["_t"]:
                prog = seg(t, p["_ty"], p["_t"] - 0.15, lambda u: u); txt = p["text"]
        for d in DR:
            if d["_ty"] <= t < d["_dl"] + 0.6:
                txt = d["text"]; col = HATE
                prog = seg(t, d["_ty"], d["_st"] - 0.1, lambda u: u) * (1 - seg(t, d["_dl"], d["_dl"] + 0.5, lambda u: u))
        y0 = input_box(cv, txt, prog, t, 1.0, col)
        for d in DR:
            if d["_st"] <= t < d["_dl"]:
                u = seg(t, d["_st"], d["_st"] + 0.3)
                cv.line([(PX0 + 70, y0 + 110), (PX0 + 70 + (cv.tw(d["text"], 64) + 20) * u, y0 + 110)], YEL, 8, 1.0)
                pill(cv, "Don't send it", 540, y0 - 50, YEL, u, DARK, 44)
        for p in TO:
            a = win(t, p["_t"], p["_t"] + p.get("dur", 2.0), 0.2, 0.3)
            if a > 0.01:
                w = cv.tw(p["text"], 52) + 150
                cv.rrect(540 - w / 2, 1060, w, 110, 55, "#24324F", a, stroke=SKY, lw=3, sa=a)
                if p.get("icon"): WG.emo(cv, p["icon"], 540 - w / 2 + 62, 1115, 60, a)
                cv.text(p["text"], 540 + 30, 1115, 52, WHITE, a, maxw=w, shadow=False)
        return cv

    # ------------------------------------------------------------------ room (parent series)
    def actor_state(ac, t):
        st = dict(x=ac["x"], pose="stand", arms=ac.get("arms", "down"), a=1.0, say=None, shout=None, carry=None, vol=ac.get("vol", 0.0),
                  eyes=False, wait=False, toy=None)
        px = ac["x"]
        for e in ac["ev"]:
            if t < e["_t"]: break
            if "x" in e:
                u = seg(t, e["_t"], e["_t"] + e.get("dur", 0.9)); st["x"] = px + (e["x"] - px) * u; px = e["x"]
            for k in ("pose", "arms", "carry", "eyes", "wait"):
                if k in e: st[k] = e[k]
            if "say" in e: st["say"] = (e["say"], e["_t"], e.get("hold", 2.6))
            if "shout" in e: st["shout"] = (e["shout"], e["_t"])
            if "vol" in e: st["_v0"] = st["vol"]; st["vol_to"] = (e["vol"], e["_t"])
            if e.get("fade"): st["a"] = 1 - seg(t, e["_t"], e["_t"] + 0.6)
            if e.get("appear"): st["a"] = seg(t, e["_t"], e["_t"] + 0.5)
            if e.get("toy"): st["toy"] = (e["_t"], e["toy"])
        if ac["ev"] and t < ac["ev"][0]["_t"] and any(e.get("appear") for e in ac["ev"][:1]): st["a"] = 0.0
        if st.get("vol_to"):
            v1, tv = st["vol_to"]; st["vol"] = st["_v0"] + (v1 - st["_v0"]) * seg(t, tv, tv + 0.6)
        return st

    def sc_room(s, t):
        FL = 1380; light = s["set"] == "supermarket"
        cv = Canvas(room_bg(s["set"]).copy()); c = cv.c
        acts = s["actors"]; S_ = {ac["id"]: actor_state(ac, t) for ac in acts}; P = {}
        order = sorted(acts, key=lambda ac: 1 if S_[ac["id"]]["carry"] else 0)
        for ac in order:
            st = S_[ac["id"]]; role = ac.get("role", "adult"); h = ac.get("h", {"adult": 540, "child": 270, "stranger": 470}[role])
            col = ac.get("col", {"adult": SKY if not light else "#163261", "child": KIDS[0], "stranger": "#8A97AE"}[role])
            x, feet, pose, arms = st["x"], FL + ac.get("dy", 0), st["pose"], st["arms"]
            flip = ac.get("flip", 1)
            if st["carry"] and st["carry"] in P:
                ad = P[st["carry"]]; x = ad["x"] + ad["flip"] * 0.18 * ad["h"]; feet = FL - 0.38 * ad["h"]; pose = "stand"; arms = "hug"; flip = -ad["flip"]
            if pose == "tantrum": arms = "flail"
            if pose == "throw":
                tt0 = st["toy"][0] if st["toy"] else t
                g = picto(cv, x, feet, h, col, st["a"], "stand", "throw", (t - tt0) / 0.35, role == "child", flip)
            else:
                g = picto(cv, x, feet, h, col, st["a"], pose, arms, t, role == "child", flip,
                          outline="#0B1730" if light else None)
            P[ac["id"]] = dict(x=x, flip=flip, h=h, g=g)
            if ac.get("cart"):
                cx_ = x + flip * 0.55 * h; cv.rrect(cx_ - 110, FL - 230, 220, 150, 12, None, 1, stroke="#0B1730" if light else LAB, lw=8, sa=st["a"])
                for k in range(4): cv.line([(cx_ - 110 + 55 * k, FL - 230), (cx_ - 110 + 55 * k, FL - 80)], "#0B1730" if light else LAB, 4, st["a"] * 0.6)
                cv.circ(cx_ - 80, FL - 40, 26, "#0B1730" if light else LAB, st["a"]); cv.circ(cx_ + 80, FL - 40, 26, "#0B1730" if light else LAB, st["a"])
            if pose in ("tantrum", "floor"): shout_marks(cv, g["head"][0], g["head"][1], g.get("hr", 30), t, st["a"], -flip)
            if st["eyes"]: WG.emo(cv, "\U0001f440", g["head"][0], g["head"][1] - 110, 76, st["a"])
            if st["wait"]: WG.emo(cv, "⏳", g["head"][0] + flip * 110, g["head"][1] - 60, 72, st["a"])
            if ac.get("label"): pill(cv, ac["label"], x, FL + 60 + ac.get("label_dy", 0), col if not light else "#163261", st["a"] * ac.get("label_a", 1.0), DARK if not light else WHITE, 40)
            if ac.get("meter"):
                v = max(0.0, min(1.0, st["vol"])); mx, my = x - 120, g["head"][1] - 210 if pose != "floor" else FL - 420
                cv.rrect(mx - 14, my - 50, 268, 100, 20, "#0B1730", 0.85 * st["a"])
                cv.text(ac["meter"], mx + 120, my - 20, 36, LAB, st["a"], bold=False, shadow=False, maxw=240)
                for k in range(10):
                    on = k < v * 10 + 0.01
                    colk = "#3FBF7F" if k < 4 else ("#FFD23F" if k < 7 else HATE)
                    cv.rrect(mx + 6 + k * 24, my + 8, 18, 30, 4, colk if on else "#24324F", st["a"])
            if st["toy"]:
                t0_, tx_ = st["toy"]; u = (t - t0_ - 0.25) / 0.7
                if u > 0:
                    u = min(1, u); x0, y0 = g["hand"]; x1 = tx_; y1 = FL - 32
                    xx = x0 + (x1 - x0) * u; yy = y0 + (y1 - y0) * u - 260 * math.sin(math.pi * u)
                    c.save(); c.translate(xx, yy); c.rotate(u * 7); cv.rrect(-32, -32, 64, 64, 8, "#E5484D", 1.0); c.restore()
        for ac in acts:                                       # bubbles on top
            st = S_[ac["id"]]; g = P[ac["id"]]["g"]; hx, hy = g["head"]
            if st["shout"] and st["pose"] in ("tantrum", "floor", "throw", "stand") and st["a"] > 0.3:
                txt, ts = st["shout"]
                if st["pose"] in ("tantrum", "floor") or t - ts < 1.6:
                    pul = 1 + 0.05 * math.sin(t * 16)
                    bw = cv.tw(txt, 64) + 64; bx = min(max(hx, bw / 2 + 24), W - bw / 2 - 24)
                    bubble(cv, txt, bx, hy - 150 + ac.get("bub_dy", 0), st["a"] * seg(t, ts, ts + 0.2), "shout", None, 64, 1 if hx < bx else -1, pul)
            if st["say"]:
                txt, ts, hold = st["say"]
                a = win(t, ts, ts + hold, 0.2, 0.3) * st["a"]
                if a > 0.01:
                    sz = 64 if not ac.get("soft") else 64
                    bw = cv.tw(txt, sz) + 64; bx = min(max(hx, bw / 2 + 24), W - bw / 2 - 24)
                    bubble(cv, txt, bx, hy - 140 + ac.get("bub_dy", 0), a, "calm", None, sz, 1 if hx > bx else -1, 1.0)
        return cv

    # ------------------------------------------------------------------ cards and dots
    def sc_card(s, t):
        lt = t - s["t0"]
        cv = Canvas(base_bg(t, YEL if s.get("warm") else SKY, 0.10))
        if s.get("emo"): WG.emo(cv, s["emo"], 540, s.get("emo_y", 560), 150, seg(lt, 0.05, 0.3))
        stp = s.get("steps", [])
        if stp:
            hgt = 200 + 170 * len(stp); y0 = 960 - hgt / 2
            WG.panel(cv, 50, y0, 980, hgt, seg(lt, 0.0, 0.3), stroke=YEL)
            if s.get("tag"): pill(cv, s["tag"], 540, y0, YEL, seg(lt, 0.05, 0.3), DARK, 44)
            if s.get("title"): wrapped(cv, s["title"], y0 + 100, seg(lt, 0.1, 0.4), 70, 900)
            for j, st in enumerate(stp):
                a = seg(t, st["_t"] - 0.05, st["_t"] + 0.25); yy = y0 + 230 + 170 * j
                if a <= 0.01: continue
                if st.get("icon"): WG.emo(cv, st["icon"], 150, yy, 90, a)
                else:
                    cv.circ(150, yy, 50, YEL, a); cv.text(str(st.get("n", j + 1)), 150, yy, 64, DARK, a, shadow=False, maxw=90)
                wrapped(cv, st["text"], yy, a, 64, 760, WHITE, cx=610)
        else:
            WG.panel(cv, 60, 700, 960, 520, seg(lt, 0.0, 0.3), stroke=YEL if s.get("tag") else SKY)
            if s.get("tag"): pill(cv, s["tag"], 540, 700, YEL, seg(lt, 0.05, 0.3), DARK, 44)
            wrapped(cv, s.get("title", ""), 930 if s.get("sub") else 960, seg(lt, 0.1, 0.4), s.get("size", 92), 880)
            if s.get("sub"): wrapped(cv, s["sub"], 1120, seg(lt, 0.35, 0.65), 60, 880, LAB)
        return cv

    DOTP = [(180, 760), (430, 600), (720, 700), (900, 560), (820, 920), (520, 1010), (270, 1100)]
    def sc_dots(s, t):
        cv = Canvas(base_bg(t, YEL, 0.05))
        ds = s["dots"]; pts = DOTP[:len(ds)]
        for j in range(1, len(ds)):
            u = seg(t, ds[j]["t"] - 0.05, ds[j]["t"] + 0.25)
            if u <= 0: continue
            (ax, ay), (bx, by) = pts[j - 1], pts[j]
            cv.line([(ax, ay), (ax + (bx - ax) * u, ay + (by - ay) * u)], SKY, 9, 0.9)
        for j, d in enumerate(ds):
            if t < d["t"]: continue
            r = 26 * WG.pop_s(t, d["t"]); x, y = pts[j]
            cv.circ(x, y, r + 16, YEL, 0.18); cv.circ(x, y, r, YEL, 1.0)
            la = seg(t, d["t"] + 0.05, d["t"] + 0.3)
            tw_ = cv.tw(d["label"], 42) + 36; lx = min(max(x, tw_ / 2 + 16), W - tw_ / 2 - 16); ly = y - 66
            cv.rrect(lx - tw_ / 2, ly - 31, tw_, 62, 31, DARK, 0.85 * la, stroke=YEL, lw=2, sa=0.6 * la)
            cv.text(d["label"], lx, ly, 42, WHITE, la, maxw=tw_, shadow=False)
        wrapped(cv, s.get("text", "We connect the *dots.*"), 400, seg(t, s["tt"], s["tt"] + 0.35), 84, 960)
        fa = seg(t, s["ft"], s["ft"] + 0.35)
        if fa > 0:
            txt = s.get("follow", "Follow *@noamroz__*"); w = min(980, cv.tw(txt.replace("*", ""), 66) + 110)
            cv.rrect(540 - w / 2, 1290, w, 120, 60, SKY, fa); WG.title(cv, txt, 1350, fa, 66, col=DARK)
        return cv

    DRAW = dict(inside=sc_inside, roots=sc_roots, storm=sc_storm, thread=sc_thread, room=sc_room, card=sc_card, dots=sc_dots)
    HOOKY = dict(inside=400, roots=400, storm=880, thread=880, room=420, card=400, dots=400)

    def titles(cv, t):
        for x in TI:
            a = win(t, x["_t0"] - 0.05, x["_t1"], 0.25, 0.25) * seg(t, HOOK_UNTIL + 0.3, HOOK_UNTIL + 0.6)
            if a <= 0.01: continue
            y = x.get("y", 400); sz = x.get("size", 78)
            hgt = wrapped(cv, x["text"], y, a, sz, 900, measure=True)
            cv.rrect(60, y - hgt / 2 - 30, 960, hgt + 60, 36, "#0B1730", 0.82 * a, stroke=YEL if x.get("tip") else SKY, lw=3, sa=0.7 * a)
            wrapped(cv, x["text"], y, a, sz, 900)

    hb_h = hook_img.shape[0] - 40
    def hook_back(out, y, a):
        if a <= 0.01: return out
        cv = Canvas(out); cv.rrect(50, y - hb_h / 2, 980, hb_h, 44, "#0B1730", 0.80 * a, stroke=SKY, lw=3, sa=0.6 * a)
        return cv.out().astype(np.float32)

    def scene_img(i, t):
        s = SC[i]
        if s["kind"] == "loop":
            s0 = SC[0]; vt = s0["t0"] + (t - s["t0"])
            cv = DRAW[s0["kind"]](s0, vt)
            out = hook_back(cv.out().astype(np.float32), D.get("hook_y", HOOKY[s0["kind"]]), 1.0)
            return HK.paste(out, hook_img, 540, D.get("hook_y", HOOKY[s0["kind"]]), 0.96 + 0.04 * eout((t - s["t0"]) / 0.25), 1.0)
        cv = DRAW[s["kind"]](s, t)
        if isinstance(s.get("badge"), str): pill(cv, s["badge"], 880, 228, YEL, seg(t, s["t0"], s["t0"] + 0.2), DARK, 44)
        if s["kind"] not in ("dots", "card"): titles(cv, t)
        out = cv.out().astype(np.float32)
        if i == 0 and t < HOOK_UNTIL + 0.6:
            out = hook_back(out, D.get("hook_y", HOOKY[s["kind"]]), 1 - seg(t, HOOK_UNTIL + 0.15, HOOK_UNTIL + 0.55))
            out = paste_hook(out, hook_img, t, HOOK_UNTIL, D.get("hook_y", HOOKY[s["kind"]]))
        return out

    def frame(t):
        cur = 0
        for i, s in enumerate(SC):
            if t >= s["t0"] - 1e-6: cur = i
        img = scene_img(cur, t)
        s = SC[cur]; wd = 0.34
        if cur > 0 and t < s["t0"] + wd and not s.get("cut"):
            u = ease((t - s["t0"]) / wd); edge = W + 220 - (W + 440) * u
            prev = scene_img(cur - 1, t)
            m = _poly_mask([(edge + 110, 0), (W + 400, 0), (W + 400, H), (edge - 110, H)])
            img = img * m + prev * (1 - m)
            cvw = Canvas(img); cvw.line([(edge + 110, 0), (edge - 110, H)], SKY, 16, 0.9); cvw.line([(edge + 110, 0), (edge - 110, H)], "#FFFFFF", 4, 1.0)
            img = cvw.out().astype(np.float32)
        cv = Canvas(img)
        if BRAND: draw_brand(cv, BRAND, 1.0)
        draw_sources(cv, S, T, t, D.get("src_y", 1545))
        draw_subs(cv, CH, t, SUBY, SUBS)
        return np.clip(cv.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = []
    for i, s in enumerate(SC):
        if i > 0 and not s.get("cut"): ev.append((s["t0"] - 0.05, "whoosh", -28))
        k = s["kind"]
        if k == "inside":
            for a_ in s["_hits"]: ev += [(a_ - 1.0, "whoosh", -36), (a_, "pop", -30)]
            if s.get("_xray_at") is not None: ev.append((s["_xray_at"], "ding", -26))
            if s.get("_grow_at") is not None: ev.append((s["_grow_at"], "ding", -30))
        if k == "roots":
            ev += [(r["_t"] + 0.5, "tick", -24) for r in s["roots"]]
            if s.get("_leaves_at"): ev.append((s["_leaves_at"], "whoosh", -22))
            if s.get("_calm_at"): ev.append((s["_calm_at"], "ding", -28))
        if k == "storm":
            end = s.get("_slow_at", s["t1"])
            if s.get("speed", 650) > 0: ev.append((s["t0"], "roll", min(end, s["t1"])))
            if s.get("_type_at") is not None: ev.append((s["_type_at"], "roll", s["_type_end"]))
            if s.get("_send_at") is not None: ev.append((s["_send_at"], "pop", -24))
            if s.get("_pull_at") is not None: ev.append((s["_pull_at"], "ding", -28))
        if k == "room":
            for ac in s["actors"]:
                for e in ac["ev"]:
                    if e.get("shout"): ev.append((e["_t"], "buzz", -34))
                    if e.get("say"): ev.append((e["_t"], "pop", -32))
                    if e.get("toy"): ev.append((e["_t"] + 0.95, "thud", -24))
        if k == "card": ev += [(st["_t"], "tick", -26) for st in s.get("steps", [])]
        if k == "dots": ev += [(d["t"], "tick", -26) for d in s["dots"]]
    for p in TH: ev.append((p["_t"], "pop", -30))
    for p in TO: ev.append((p["_t"], "ding", -30))
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], scenes=len(SC), mix=aud)
