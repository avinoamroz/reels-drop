"""name_rain (@noamroz__, 5 Dec 2026, hebrew_names_30): "1 in 4 names is Hebrew" and a fast name montage.

Frame 0: a slow rain of real top baby names (the Hebrew ones lit yellow) behind the hook; by about 0.6 s a 200-chip grid
(top 100 boys + top 100 girls, rank order, real data) fills in and the Hebrew chips flip yellow with a live count. Then the
same idea on the viewer's own circle: 150 people icons (Dunbar's number), N lit yellow, "(est.)". Then the montage: one
name per beat (about 0.8 s), the English name huge (the God part highlighted in yellow, e.g. Micha*el*), the Hebrew
original under it in Hebrew letters (right to left, the God part in yellow), the meaning in quotes, a yellow counter
1..N, a group pill (e.g. "-EL = God  אל"). Then the close: real photos full-bleed (Ken Burns, credit), screen titles,
a balance card (shared forms: Mikhail, Jibril, Dawud ...), a comment question card, the connect-the-dots ending
(yellow dots joined by sky lines), and the loop line brings the rain and the hook back (last 0.5 s dissolves into frame 0).

AVATAR SLOT: data.slot (default x 20, y 1480, w 430, h 440) is kept free during data.slot_phases (default: the hook line
and the close), and subtitles move right in those phases, so a HeyGen avatar of Noam can be composited there later.

data keys (anchors as everywhere: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  mark        top-left mark (default "Israel Facts")
  top         {"boys": [[name, 0|1], ...], "girls": [...]}   rank order; 1 = Hebrew (drives the rain and the grid)
  grid        {at, flip_at, until, label, boys_label, girls_label}
  people      {at, until, n, hl, label}
  montage     {at, until, counter_label}
  cards       [{en, he: [[part, hl], ...], mean, sub, at}]   en: "Micha*el*" (yellow part); he parts in logical order;
              cards without "at" are spread evenly between their anchored neighbours
  groups      [{from, to, text, he}]   card index range (inclusive) for the group pill
  photos      [{file, at, until | cards: [i0, i1], credit, kb: [cx0, cy0, z0, cx1, cy1, z1], dim}]  (cards: behind cards i0..i1)
  balance     {at, until, title, rows: [[from, to, anchor], ...]}
  ask         {at, until, text, pill}
  dots        {at, until, nodes: [[label, anchor], ...], text, text_at, sub, sub_at}
  hook_back   anchor where the rain and the hook return (loop line)
  slot, slot_phases [[a, b], ...], show_slot
  hook_y (330), title_y (1290), src_y (1435), subs_y (1640), tail (0.6)
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
from photo_story import _load, _kb

SOFT = "#C9D6EA"; INK = "#0E2250"; CHIP0 = "#22406F"


def parts_of(s):
    """'Micha*el*' -> [('Micha', False), ('el', True)]"""
    out, hl = [], False
    for k, p in enumerate(s.split("*")):
        if p: out.append((p, hl))
        hl = not hl
    return out


def he_row(cv, parts, cx, cy, sz, a, base=(255, 255, 255), hlc=(255, 210, 63)):
    """Hebrew parts (logical order) laid out right to left, each part its own colour"""
    ims = [hebrew_img(p, sz, hlc if h else base) for p, h in parts]
    ws = [im.shape[1] - 20 for im in ims]; tot = sum(ws); x = cx + tot / 2
    for im, w in zip(ims, ws):
        cv.image(im, x - w / 2, cy, 1.0, a); x -= w
    return tot


def subs_at(cv, CH, t, y, cx=540, maxw=1000, sz=56):
    for txt, a, b in CH:
        if a - 0.05 <= t <= b:
            al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4)
            s2 = sz
            while cv.tw(txt, s2) > maxw - 56 and s2 > 40: s2 -= 2
            w = min(maxw, cv.tw(txt, s2) + 56)
            cv.rrect(cx - w / 2, y - 48, w, 96, 28, "#0B1730", 0.82 * al, stroke=YEL, lw=2, sa=0.5 * al)
            cv.text(txt, cx, y, s2, WHITE, al, maxw=maxw - 40, shadow=False, minsz=40)
            return


def person(cv, x, y, col, a, s=1.0):
    cv.circ(x, y - 14 * s, 9 * s, col, a)
    cv.rrect(x - 13 * s, y - 2 * s, 26 * s, 22 * s, 9 * s, col, a)


def run(S):
    D = S["data"]; work = workdir(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at
    hook_img = HK.make(S["_hook"]); HY = D.get("hook_y", 330)
    TY = D.get("title_y", 1290); SRY = D.get("src_y", 1435); SUBY = D.get("subs_y", 1640)
    CH = sub_chunks(T, S.get("subs_replace"))
    TOP = D["top"]; BOYS, GIRLS = TOP["boys"], TOP["girls"]
    nb, ng = sum(h for _, h in BOYS), sum(h for _, h in GIRLS)

    # ---- rain: 6 columns of real names scrolling down, Hebrew ones yellow
    allnames = [x for pair in zip(BOYS, GIRLS) for x in pair]
    COLS = 6; RAIN = []
    for c in range(COLS):
        seq = allnames[c::COLS]; RAIN.append((90 + c * 180, seq, 37 * c % 110 + c * 55, 70 + 12 * (c % 3)))

    def rain(cv, t, a):
        if a <= 0.01: return
        for x, seq, off, sp in RAIN:
            L = len(seq) * 112
            for k, (nm, h) in enumerate(seq):
                y = (k * 112 + off + t * sp) % L - 60
                if -40 < y < H + 40:
                    cv.text(nm, x, y, 44, YEL if h else WHITE, a * (0.5 if h else 0.09), shadow=False, maxw=176, minsz=36)

    # ---- intro grid (200 chips) and people (150 icons)
    G = D.get("grid", {}); g_at = A(G.get("at"), 0.6); g_flip = A(G.get("flip_at"), T.S(1)); g_until = A(G.get("until"), T.S(2))
    P = D.get("people", {}); p_at = A(P.get("at"), T.S(2)); p_until = A(P.get("until"), T.S(3) - 0.2)
    PN, PH_ = int(P.get("n", 150)), int(P.get("hl", 40))
    rng = np.random.default_rng(7); lit = set(rng.choice(PN, PH_, replace=False).tolist())

    def grid(cv, t, a):
        if a <= 0.01: return
        cs, gp = 40, 6; bw = 10 * (cs + gp) - gp; y0 = 700
        cnt = 0
        for b, (lst, x0, lab) in enumerate(((BOYS, 540 - bw - 30, G.get("boys_label", "Boys")), (GIRLS, 570, G.get("girls_label", "Girls")))):
            cv.text(lab, x0 + bw / 2, y0 - 46, 52, SOFT, a, shadow=False)
            nh = 0
            for r, (nm, h) in enumerate(lst):
                ta = g_at + r * 0.012; ca = a * seg(t, ta, ta + 0.15)
                if ca <= 0.01: continue
                tf = g_flip + r * 0.018; on = h and t >= tf
                x = x0 + (r % 10) * (cs + gp); y = y0 + (r // 10) * (cs + gp)
                cv.rrect(x, y, cs, cs, 8, YEL if on else CHIP0, ca)
                if on: nh += 1; cnt += 1
            cv.text(f"{nh} / {len(lst)}", x0 + bw / 2, y0 + 10 * (cs + gp) + 40, 64, YEL, a * seg(t, g_flip, g_flip + 0.3), shadow=False)
        la = a * seg(t, g_flip + 0.4, g_flip + 0.8)
        if la > 0.01: WG.title(cv, G.get("label", f"*{nb + ng}* of the top *{len(BOYS) + len(GIRLS)}* are Hebrew"), TY, la, 76)

    def people(cv, t, a):
        if a <= 0.01: return
        cols = 15; cw, chh = 64, 52; x0 = 540 - cols * cw / 2 + cw / 2; y0 = 715
        flip = p_at + 0.9
        for k in range(PN):
            ta = p_at + (k // cols) * 0.05; ca = a * seg(t, ta, ta + 0.2)
            if ca <= 0.01: continue
            on = k in lit and t >= flip + (k % 17) * 0.03
            person(cv, x0 + (k % cols) * cw, y0 + (k // cols) * chh, YEL if on else "#3A5C8F", ca, 1.25)
        la = a * seg(t, flip + 0.2, flip + 0.6)
        if la > 0.01: WG.title(cv, P.get("label", f"About *{PH_}* of the {PN} people you know (est.)"), TY - 10, la, 68)

    # ---- montage cards
    M = D["montage"]; m_at = A(M["at"]); m_until = A(M["until"])
    CARDS = [dict(c) for c in D["cards"]]
    for c in CARDS: c["t0"] = A(c["at"]) if c.get("at") is not None else None
    if CARDS[0]["t0"] is None: CARDS[0]["t0"] = m_at
    idx = [k for k, c in enumerate(CARDS) if c["t0"] is not None]
    for i0, i1 in zip(idx, idx[1:] + [None]):
        ta = CARDS[i0]["t0"]
        if i1 is None:
            n = len(CARDS) - i0; tb = ta + 0.85 * n
            tb = min(tb, m_until - 0.6) if n > 1 else tb
        else: n = i1 - i0; tb = CARDS[i1]["t0"]
        for j in range(1, n): CARDS[i0 + j]["t0"] = ta + (tb - ta) * j / n
    for k, c in enumerate(CARDS): c["t1"] = CARDS[k + 1]["t0"] if k + 1 < len(CARDS) else m_until
    for c in CARDS:
        c["_en"] = parts_of(c["en"]); c["_he"] = [(p, bool(h)) for p, h in c.get("he", [])]
    GROUPS = D.get("groups", [])
    for g in GROUPS: g["t0"] = CARDS[g["from"]]["t0"] - 0.05; g["t1"] = CARDS[g["to"]]["t1"]
    durs = [round(c["t1"] - c["t0"], 2) for c in CARDS]

    def card(cv, c, t, k):
        t0, t1 = c["t0"], c["t1"]
        if t < t0 - 0.02 or t > t1 + 0.12: return
        u = seg(t, t0 - 0.02, t0 + 0.16, lambda x: back(x, 1.4)); out = seg(t, t1 - 0.02, t1 + 0.12)
        a = min(1.0, seg(t, t0 - 0.02, t0 + 0.1)) * (1 - out)
        if a <= 0.01: return
        dy = 60 * (1 - u) - 70 * out; sc = 0.82 + 0.18 * u
        sz = int(176 * sc); cv.rich([(p, YEL if h else WHITE) for p, h in c["_en"]], 540, 870 + dy, sz, a, 1000)
        if c.get("sub"): cv.text(c["sub"], 540, 975 + dy, 48, SOFT, a, shadow=False, maxw=980)
        if c["_he"]: he_row(cv, c["_he"], 540, 1085 + dy, int(118 * sc), a, (159, 207, 239))
        if c.get("mean"): cv.text(f"“{c['mean']}”", 540, 1240 + dy, 76, WHITE, a, maxw=1000, minsz=48)

    def counter(cv, t, a):
        if a <= 0.01: return
        n = sum(1 for c in CARDS if t >= c["t0"])
        if n <= 0: return
        c = CARDS[n - 1]; q = 1 + 0.12 * (1 - seg(t, c["t0"], c["t0"] + 0.2))
        cv.text(str(n), 540, 560, int(190 * q), YEL, a, shadow=True)
        cv.text(M.get("counter_label", "Hebrew names you know"), 540, 680, 44, SOFT, a, shadow=False, bold=False)

    def group_pill(cv, t):
        for g in GROUPS:
            a = win(t, g["t0"], g["t1"], 0.2, 0.15)
            if a <= 0.01: continue
            q = WG.pop_s(t, g["t0"]) if t < g["t0"] + 0.4 else 1.0
            tw_ = cv.tw(g["text"].replace("*", ""), 60) + (150 if g.get("he") else 0) + 90
            c = cv.c; c.save(); c.translate(540, 330); c.scale(q, q)
            cv.rrect(-tw_ / 2, -58, tw_, 116, 58, "#0B1730", 0.92 * a, stroke=YEL, lw=4, sa=a)
            c.restore()
            x0 = 540 - tw_ / 2 * q + 45 * q
            parts = []; hl = False
            for p, h in parts_of(g["text"]): parts.append((p, YEL if h else WHITE))
            w_txt = sum(cv.tw(p, 60) for p, _ in parts)
            cv.rich(parts, x0 + w_txt / 2 * q, 330, int(60 * q), a, 1000)
            if g.get("he"):
                im = hebrew_img(g["he"], int(66 * q), (255, 210, 63)); cv.image(im, x0 + (w_txt + 30) * q + (im.shape[1] - 20) / 2, 330, 1.0, a)

    # ---- photos (loaded once, before the frame workers fork)
    PHOTOS = []
    for p in D.get("photos", []):
        im = _load(p["file"]); kb = p.get("kb", [0.5, 0.5, 1.0, 0.5, 0.5, 1.12])
        if p.get("cards"): t0_, t1_ = CARDS[p["cards"][0]]["t0"], CARDS[p["cards"][1]]["t1"]   # photo behind a run of cards
        else: t0_, t1_ = A(p["at"]), A(p.get("until"), T.END)
        PHOTOS.append(dict(im=im, t0=t0_, t1=t1_, kb=kb, dim=p.get("dim", 0.32), credit=p.get("credit")))

    def photo_bg(t):
        outs = []
        for p in PHOTOS:
            a = win(t, p["t0"] - 0.2, p["t1"] + 0.2, 0.35, 0.35)
            if a <= 0.01: continue
            u = (t - p["t0"]) / max(0.5, p["t1"] - p["t0"]); k = p["kb"]
            cx = k[0] + (k[3] - k[0]) * u; cy = k[1] + (k[4] - k[1]) * u; z = k[2] + (k[5] - k[2]) * u
            outs.append((a, _kb(p["im"], cx, cy, z) * p["dim"], p))
        return outs

    # ---- close overlays
    BAL = D.get("balance"); ASK = D.get("ask"); DOT = D.get("dots")
    if BAL:
        BAL["t0"] = A(BAL["at"]); BAL["t1"] = A(BAL.get("until"), BAL["t0"] + 4)
        BAL["_rows"] = [(r[0], r[1], A(r[2])) for r in BAL["rows"]]
    if ASK: ASK["t0"] = A(ASK["at"]); ASK["t1"] = A(ASK.get("until"), ASK["t0"] + 3)
    if DOT:
        DOT["t0"] = A(DOT["at"]); DOT["t1"] = A(DOT.get("until"), T.END - 1)
        DOT["_n"] = [(n[0], A(n[1])) for n in DOT["nodes"]]
        DOT["_tt"] = A(DOT.get("text_at"), DOT["t0"] + 1.5); DOT["_st"] = A(DOT.get("sub_at"), DOT["_tt"] + 1.0)
    NODE_XY = [(300, 640), (780, 560), (850, 960), (420, 1060), (640, 800), (240, 900)]

    def balance(cv, t):
        a = win(t, BAL["t0"] - 0.1, BAL["t1"], 0.3, 0.3)
        if a <= 0.01: return
        WG.panel(cv, 50, 470, 980, 800, a)
        WG.title(cv, BAL["title"], 580, a, 70)
        for k, (fr, to, ta) in enumerate(BAL["_rows"]):
            q = WG.pop_s(t, ta)
            if q < 0.02: continue
            y = 760 + k * 125
            cv.text(fr, 330, y, 70, WHITE, a, maxw=420)
            cv.text(">", 540, y, 64, SKY, a, shadow=False)
            c = cv.c; c.save(); c.translate(760, y); c.scale(q, q)
            cv.rrect(-190, -50, 380, 100, 50, YEL, a); cv.text(to, 0, 0, 64, INK, a, shadow=False, maxw=360)
            c.restore()

    def ask(cv, t):
        a = win(t, ASK["t0"] - 0.1, ASK["t1"], 0.3, 0.3)
        if a <= 0.01: return
        q = WG.pop_s(t, ASK["t0"]) if t < ASK["t0"] + 0.4 else 1.0
        WG.panel(cv, 60, 600, 960, 520, a)
        WG.title(cv, ASK["text"], 800, a, int(100 * max(0.6, q)))
        if ASK.get("pill"):
            tw_ = cv.tw(ASK["pill"], 60) + 90
            cv.rrect(540 - tw_ / 2, 940, tw_, 120, 60, SKY, a * seg(t, ASK["t0"] + 0.5, ASK["t0"] + 0.8))
            cv.text(ASK["pill"], 540, 1000, 60, WHITE, a * seg(t, ASK["t0"] + 0.5, ASK["t0"] + 0.8), shadow=False)

    def dots(cv, t):
        a = win(t, DOT["t0"] - 0.1, DOT["t1"], 0.3, 0.3)
        if a <= 0.01: return
        shown = [(lab, ta, NODE_XY[k % len(NODE_XY)]) for k, (lab, ta) in enumerate(DOT["_n"])]
        for k in range(1, len(shown)):
            (l0, t0_, p0), (l1, t1_, p1) = shown[k - 1], shown[k]
            u = seg(t, t1_, t1_ + 0.45)
            if u <= 0.01: continue
            cv.line([p0, (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)], SKY, 8, a)
        for lab, ta, (x, y) in shown:
            q = WG.pop_s(t, ta)
            if q < 0.02: continue
            cv.circ(x, y, 30 * q + 6 * math.sin(t * 3 + x) * q, YEL, a, stroke="#FFFFFF", lw=4)
            cv.text(lab, x, y - 78, 58, WHITE, a, maxw=440)
        ta = a * seg(t, DOT["_tt"], DOT["_tt"] + 0.35)
        if ta > 0.01: WG.title(cv, DOT.get("text", "We connect the dots."), 1210, ta, 84)
        sa = a * seg(t, DOT["_st"], DOT["_st"] + 0.3)
        if sa > 0.01:
            txt = DOT.get("sub", "Follow *@noamroz__*"); tw_ = min(940, cv.tw(txt.replace("*", ""), 64) + 100)
            cv.rrect(540 - tw_ / 2, 1290, tw_, 120, 60, SKY, sa); WG.title(cv, txt, 1350, sa, 64)

    # ---- phases
    HB = A(D.get("hook_back"), T.END + 9)
    close0 = m_until
    cards_scr = [c for c in screen_cards(S, T) if c[1] >= m_at]
    SL = D.get("slot") or dict(x=20, y=1480, w=430, h=440)
    SPH = [(A(a), A(b)) for a, b in (D.get("slot_phases") or [[0, "L1"], ["L12", "END"]])]
    MARK = D.get("mark", "Israel Facts")

    def frame(t):
        base = BG.copy(); ph = photo_bg(t)
        for a, im, p in ph: base = base * (1 - a) + im * a
        cv = Canvas(base)
        # rain: full at the hook and the loop, faint in the montage, gone under photos
        ra = 1.0 if (t < m_at - 0.3 or t >= HB) else 0.35
        ra *= 1 - max([a for a, _, _ in ph] + [0])
        if t >= HB: ra = max(ra, seg(t, HB, HB + 0.4))
        rain(cv, t, ra)
        if t < m_at + 0.2:
            pa = win(t, g_at - 0.1, p_until, 0.3, 0.3)
            if pa > 0.01: WG.panel(cv, 30, 590, 1020, 790, pa)
            ga = win(t, 0, g_until + 0.15, 0.01, 0.3); grid(cv, t, ga if t < g_until + 0.2 else 0)
            people(cv, t, win(t, p_at - 0.1, p_until, 0.3, 0.3))
        ma = win(t, m_at - 0.15, m_until + 0.2, 0.15, 0.25)
        if ma > 0.01:
            counter(cv, t, ma); group_pill(cv, t)
            for k, c in enumerate(CARDS): card(cv, c, t, k)
        if t >= close0 - 0.1 and t < HB:
            draw_screen(cv, cards_scr, t, TY, 80)
            if BAL: balance(cv, t)
            if ASK: ask(cv, t)
            if DOT: dots(cv, t)
        draw_sources(cv, S, T, t, SRY)
        for a, _, p in ph:
            if p.get("credit"): cv.text(p["credit"], 1050, 1880, 36, SOFT, a * 0.95, bold=False, align="r", maxw=640, shadow=True)
        cv.circ(62, 92, 8, YEL); cv.text(MARK, 80, 92, 38, SOFT, 1.0, align="l", shadow=True, bold=True)
        if D.get("show_slot") and any(a <= t <= b for a, b in SPH):
            cv.rrect(SL["x"], SL["y"], SL["w"], SL["h"], 20, None, 1, stroke="#FF4FD8", lw=4, sa=0.9)
        out = paste_hook(cv.out().astype(np.float32), hook_img, t, T.E(0), HY, 1.0)
        if t >= HB: out = HK.paste(out, hook_img, 540, HY, 1.0, seg(t, HB, HB + 0.4))
        c2 = Canvas(out)
        if any(a <= t <= b for a, b in SPH): subs_at(c2, CH, t, SUBY, 750, 600, 52)
        else: subs_at(c2, CH, t, SUBY)
        return np.clip(c2.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(c["t0"], "tick", -20) for c in CARDS] + [(g["t0"], "pop", -22) for g in GROUPS]
    ev += [(g_flip + 0.4, "ding", -28), (p_at + 0.9, "pop", -26), (m_until - 0.1, "ding", -26)]
    ev += [(p["t0"] - 0.25, "whoosh", -30) for p in PHOTOS]
    if BAL: ev += [(r[2], "pop", -24) for r in BAL["_rows"]]
    if DOT: ev += [(ta, "pop", -24) for _, ta in DOT["_n"]]
    ev += [(HB - 0.2, "whoosh", -28)]
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud, avatar_slot=dict(SL, phases=[[round(a, 2), round(b, 2)] for a, b in SPH]),
                card_secs=durs, n_cards=len(CARDS), montage=[round(m_at, 2), round(m_until, 2)])
