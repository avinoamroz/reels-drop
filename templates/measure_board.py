"""measure_board: one measure at a time, full screen (16 Dec 2026, lib_kids_rights_v2; Noam: "remake in an organized and
clear way" after a 7 column table with rotated headers and popups covering it).

The holo map and the hook open the reel. Then each measure gets the whole screen on its own: a "TEST 1 OF 6" mono line,
the measure title big and horizontal (English) with a small Hebrew line under it, and one glass board of horizontal
country rows (flag + name + value pill or tick/cross), sorted best first, Israel's row outlined in gold, "no data"
pills at the bottom. Boards slide in from the left and out to the left, rows cascade in best first. After the last
measure a final board shows each country's score out of N as N slots (a tick in the slot of every test it leads) and
"x/N", sorted best first; its rows cascade in from the bottom so the leader lands last on its own anchor. Note cards
(fair notes), DEBUNK / IDEA and follow end cards, and the loop back to the hook (circular ending) as in scorecard_panel.
No rotated text, no card over a table (the board fades out under any card), max 2 text layers.

Screen (safe layout, text inside x 60 to 920, y 250 to 1500):
  brand strip y 276 | "TEST 1 OF 6" y 330 | title y 398 (64 px, one line) | Hebrew y 462 |
  board 506 to 1250 (10 rows, pitch 72, name 64 px) | source y 1290 | subtitles 1320 to 1440

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  brand      {topic, year}                         brand strip "ISRAEL FACTS · NOAM ROZ · <TOPIC> <YEAR>"
  cam0       [lon, lat, width_deg, screen_y]       holo map at frame 0 (drifts in by 1.5 s)
  hook_lit   [ISO3 ...]                            countries lit one by one under the hook (and on the loop)
  hook_y     y of the hook card (default 900)
  intro      {at, until, text}                     mono line under the hook map before the first board (e.g. "10 COUNTRIES · 6 TESTS")
  countries  {ISO3: {name, flag: "IL", he}}
  hl         "ISR"                                 the highlighted row (gold outline)
  measures   [{at, until, n: "TEST 1 OF 6", title, he, rows: [{c, v: "16", col: "G"|"Y"|"R"|"N"} | {c, mark: "Y"|"N"|"P"}],
               src: "source label", focus: [ISO3 ...] (rows that glow sky at focus_at), focus_at}]
               rows in display order (best first); col: G green, Y amber, R red, N grey ("no data")
  final      {at, until, n, title, he, max: 6, rows: [{c, led: [3, 4, 5, 6], at}], src}   rows in display order (best first);
               each row pops at its own `at` (default: a bottom-up cascade from final.at)
  notes      [{at, until, head, lines: ["...", "*16*"]}]   card with a gold head and 1 to 3 lines (*x* yellow)
  cards      [{at, until, kind: "debunk" | "follow"}]
  loop_at    anchor: board and cards fade, the hook card and lit map come back
  tail       seconds after the last word
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *
import common as CM
import holo as HO

GOLD = "#FFC94D"; GLASS = "#071430"; EDGE = "#9FD8F0"
BX0, BX1, BY0, BY1 = 60, 920, 506, 1250
PITCH = 72
PILL = {"G": ("#1E7F5C", "#5BE0A6"), "Y": ("#7A5A18", "#F2C14E"), "R": ("#7A2430", "#FF7B86"), "N": ("#34425C", "#7F8FAA")}


def _rich(cv, txt, cx, cy, sz, a, hl=YEL, maxw=860, minsz=36):
    parts, on = [], False
    for w in txt.split():
        st = w.startswith("*"); en = w.rstrip(".,!?:;").endswith("*")
        parts.append((w.replace("*", "") + " ", hl if (st or on) else WHITE)); on = (on or st) and not en
    parts[-1] = (parts[-1][0].rstrip(), parts[-1][1])
    tot = lambda z: sum(cv.tw(p, z) for p, _ in parts)
    while tot(sz) > maxw and sz > minsz: sz -= 2
    x = cx - tot(sz) / 2
    with LAY.group():
        for p, c in parts: cv.text(p, x, cy, sz, c, a, align="l", maxw=4000, minsz=minsz); x += cv.tw(p, sz)


def _wrap(cv, txt, sz, maxw):
    lines = [[]]
    for w in txt.split():
        if lines[-1] and cv.tw(" ".join(x.replace("*", "") for x in lines[-1] + [w]), sz) > maxw: lines.append([w])
        else: lines[-1].append(w)
    return [" ".join(l) for l in lines]


def run(S):
    import cairo as _c; globals()["cairo"] = _c
    D = S["data"]; work = workdir(S); use_safe(S); CX = SAFE["cx"]
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6)); A = T.at
    R = HO.Holo(); END = T.END
    CO = D["countries"]; HL = D.get("hl", "ISR")
    LOOP = A(D["loop_at"]) if D.get("loop_at") is not None else None

    def camv(lon, lat, wd, sy=560.0):
        cosf = max(0.6, math.cos(math.radians(min(62, abs(lat))))); return np.array([lon, lat, math.log(W / (wd * cosf)), cosf, sy], float)
    K0 = camv(*D["cam0"]); K0b = K0.copy(); K0b[2] += 0.14
    def cam_at(t):
        u = ease(min(1.0, t / 1.6)); k = K0 + (K0b - K0) * u
        return k

    # ------------------------------------------------------------ boards (measures + final), each with its window
    BOARDS = []
    MS = D.get("measures", [])
    FI = D.get("final")
    seq = MS + ([dict(FI, _final=True)] if FI else [])
    for k, m in enumerate(seq):
        t0 = A(m["at"])
        t1 = A(m["until"]) if m.get("until") else (A(seq[k + 1]["at"]) if k + 1 < len(seq) else (LOOP if LOOP is not None else END - 0.4))
        rows = []
        n = len(m["rows"])
        for j, r in enumerate(m["rows"]):
            if m.get("_final"): rt = A(r["at"]) if r.get("at") else t0 + 0.35 + 0.16 * (n - 1 - j)
            else: rt = t0 + 0.35 + 0.07 * j
            rows.append(dict(r, t=rt))
        BOARDS.append(dict(m, t0=t0, t1=t1, _rows=rows, _focus_t=A(m.get("focus_at")) if m.get("focus_at") else None))
    NOTES = [dict(x, t0=A(x["at"]), t1=A(x.get("until"), END - 0.6)) for x in D.get("notes", [])]
    CARDS = [dict(c, t0=A(c["at"]), t1=A(c.get("until"), END - 0.6)) for c in D.get("cards", [])]
    INTRO = D.get("intro")
    if INTRO: INTRO = dict(INTRO, t0=A(INTRO["at"]), t1=A(INTRO.get("until"), BOARDS[0]["t0"] if BOARDS else END))
    BRAND = "ISRAEL FACTS · NOAM ROZ · {} {}".format(D.get("brand", {}).get("topic", "FACTS").upper(), D.get("brand", {}).get("year", 2026))
    BRAND_COLS = {i: YEL for i, ch in enumerate(BRAND) if ch == "·"}
    HOOK_LIT = D.get("hook_lit", [])
    hook_img = hook_make(S, size=D.get("hook_size", 116)); HY = D.get("hook_y", 900)
    CH = sub_chunks(T, S.get("subs_replace"))
    HEIMG = {}
    yv = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - yv / 520, 0, 1) ** 1.6 * 0.5, np.clip((yv - 1250) / 670, 0, 1) ** 1.2 * 0.55))[..., None]

    def heb(cv, txt, y, sz, col, a, role="hebrew"):
        if a <= 0.01 or not txt: return
        key = (txt, sz, col); im = HEIMG.get(key)
        if im is None:
            s_ = sz; im = hebrew_img(txt, s_, col)
            while im.shape[1] > SAFE["w"] - 20 and s_ > 36: s_ -= 1; im = hebrew_img(txt, s_, col)
            HEIMG[key] = im
        with LAY.role(role):
            cv.image(im, CX, y, 1.0, a); lay_img(im, CX, y, 1.0, a, txt)

    def board_alpha(t, b):
        """(alpha, x offset): slide in from and out to the left (40 px); fades under note and end cards"""
        a_in = seg(t, b["t0"] - 0.05, b["t0"] + 0.35); a_out = seg(t, b["t1"] - 0.3, b["t1"])
        dx = -(1 - eout(a_in)) * 40 - ease(a_out) * 40
        return min(a_in, 1 - a_out), dx

    def cover_a(t):
        return max([win(t, x["t0"] - 0.1, x["t1"], 0.3, 0.3) for x in NOTES + CARDS] or [0.0])

    def draw_board(cv, t, b, a, dx):
        fin = b.get("_final"); rows = b["_rows"]; n = len(rows)
        cv.rrect(BX0 + dx, BY0, BX1 - BX0, BY1 - BY0, 34, GLASS, 0.82 * a, stroke=EDGE, lw=2, sa=0.38 * a)
        top = BY0 + 40 + (44 if fin else 0); pitch = min(PITCH, (BY1 - 30 - top) / max(1, n))
        if fin:          # slot header: test numbers
            mx = b.get("max", 6)
            for k in range(mx):
                with LAY.role("slot head"): HO.mono(cv, str(k + 1), 548 + dx + k * 48, BY0 + 42, 36, "#9FD8F0", a, 0)
        for j, r in enumerate(rows):
            ra = a * seg(t, r["t"] - 0.05, r["t"] + 0.2)
            if ra <= 0.01: continue
            y = top + pitch * (j + 0.5); s_ = WG.pop_s(t, r["t"]); x = dx - 30 * (1 - eout(seg(t, r["t"] - 0.05, r["t"] + 0.3)))
            c = r["c"]; me = c == HL
            if j % 2 == 0: cv.rrect(BX0 + 14 + x, y - pitch / 2 + 3, BX1 - BX0 - 28, pitch - 6, 14, "#FFFFFF", 0.04 * ra)
            foc = b.get("focus") and c in b["focus"] and b["_focus_t"] is not None
            if foc:
                fa = win(t, b["_focus_t"] - 0.1, b["t1"], 0.2, 0.3)
                if fa > 0.01: cv.rrect(BX0 + 14 + x, y - pitch / 2 + 3, BX1 - BX0 - 28, pitch - 6, 14, SKY, 0.22 * fa * ra)
            if me: cv.rrect(BX0 + 12 + x, y - pitch / 2 + 2, BX1 - BX0 - 24, pitch - 4, 14, GOLD, 0.13 * ra, stroke=GOLD, lw=3, sa=0.95 * ra)
            WG.flag(cv, CO[c]["flag"], BX0 + 56 + x, y, 50, ra)
            name_w = (520 - 110 - 30) if fin else (650 - 110 - 30)
            with LAY.role("row name"): cv.text(CO[c]["name"], BX0 + 104 + x, y, 64 if not fin else 60, GOLD if me else WHITE, ra, align="l", maxw=name_w, minsz=50, shadow=False)
            if fin:
                led = set(r.get("led", [])); mx = b.get("max", 6)
                for k in range(mx):
                    sx = 548 + x + k * 48
                    if (k + 1) in led: WG.mark(cv, "Y", sx, y, 20, ra, max(0.001, s_))
                    else: cv.circ(sx, y, 19, None, 0, stroke="#5C6E8E", lw=2.5) if ra > 0.5 else None
                sc = len(led)
                with LAY.role("score"): cv.text(f"{sc}/{mx}", 866 + x, y, 56, GOLD if me else (WHITE if sc else "#9FB0C8"), ra, maxw=100, minsz=44, shadow=False)
            elif r.get("mark"):
                WG.mark(cv, r["mark"], 810 + x, y, 25, ra, max(0.001, s_))
            else:
                fill, stroke = PILL[r.get("col", "N")]
                txt = r.get("v") or "no data"
                pw = 210; sz = 58 if r.get("col") != "N" else 48
                sc_ = 0.85 + 0.15 * min(1.0, s_)
                cv.rrect(800 + x - pw / 2 * sc_, y - 27 * sc_, pw * sc_, 54 * sc_, 14, fill, 0.95 * ra, stroke=stroke, lw=2.5, sa=ra)
                with LAY.role("value"): cv.text(txt, 800 + x, y, sz * sc_, WHITE if r.get("col") != "N" else "#D5DEEC", ra, maxw=pw - 24, minsz=36, shadow=False, bold=r.get("col") != "N")

    def frame(t):
        lit = {}
        if t < 2.2 and HOOK_LIT:
            for k, c in enumerate(HOOK_LIT): lit[c] = seg(t, 0.1 + 0.08 * k, 0.4 + 0.08 * k)
        if INTRO and t < INTRO["t1"] + 0.3:
            for c in HOOK_LIT: lit[c] = max(lit.get(c, 0), 1 - seg(t, INTRO["t1"] - 0.1, INTRO["t1"] + 0.3))
        if LOOP is not None and t >= LOOP - 0.3:
            for k, c in enumerate(HOOK_LIT): lit[c] = seg(t, LOOP - 0.3 + 0.05 * k, LOOP + 0.05 * k)
        img, M = R.render(R.MR.view(*(lambda v: (v[0], v[1], math.exp(v[2]), v[3], v[4]))(cam_at(t))), H, t, lit, {}, {}, 0.0)
        bon = max([win(t, b["t0"] - 0.1, b["t1"], 0.35, 0.35) for b in BOARDS] + [cover_a(t)] + [0.0])
        if LOOP is not None: bon *= 1 - seg(t, LOOP - 0.35, LOOP)
        base = img.astype(np.float32) * VIG * (0.92 - 0.6 * bon)          # the map dims behind boards and cards
        cv = Canvas(base)
        ca = cover_a(t)
        # -------------------------------------------- intro line (under the hook map)
        if INTRO:
            ia = win(t, INTRO["t0"], INTRO["t1"], 0.3, 0.3)
            if ia > 0.01:
                with LAY.role("intro"): HO.chip(cv, INTRO["text"], CX, 1150, 44, ia, col=WHITE, border=GOLD, maxw=760)
        # -------------------------------------------- boards
        for b in BOARDS:
            a, dx = board_alpha(t, b)
            a *= 1 - ca
            if a <= 0.01: continue
            draw_board(cv, t, b, a, dx)
            ha = a
            with LAY.role("test n"): HO.mono(cv, b.get("n", ""), CX, 332, 38, "#9FD8F0", ha, 3)
            with LAY.role("title"): _rich(cv, b["title"], CX, 398, 64, ha, maxw=860, minsz=56)
            heb(cv, b.get("he"), 462, 40, (242, 193, 78), ha, role="title he")
            if b.get("src"):
                with LAY.role("source"): WG.src(cv, b["src"], ha, 1290)
        # -------------------------------------------- note cards (fair notes)
        for nt in NOTES:
            na = win(t, nt["t0"] - 0.1, nt["t1"], 0.3, 0.3)
            if na <= 0.01: continue
            sc = 0.95 + 0.05 * eout(seg(t, nt["t0"] - 0.1, nt["t0"] + 0.25))
            c = cv.c; yc = 880; c.save(); c.translate(CX, yc); c.scale(sc, sc); c.translate(-CX, -yc)
            body = []
            for ln in nt["lines"]: body += _wrap(cv, ln, 60, 780) + [""]
            body = body[:-1]
            hh = 150 + sum(74 if l else 26 for l in body) + 40
            y0 = yc - hh / 2
            cv.rrect(BX0, y0, BX1 - BX0, hh, 34, "#06122B", 0.94 * na, stroke=GOLD, lw=3, sa=0.9 * na)
            with LAY.role("note head"): cv.text(nt["head"], CX, y0 + 80, 68, GOLD, na, maxw=800)
            y = y0 + 150
            with LAY.role("note"):
                for l in body:
                    if not l: y += 26; continue
                    _rich(cv, l, CX, y + 30, 60, na, maxw=800, minsz=52); y += 74
            c.restore()
        # -------------------------------------------- end cards
        for cd in CARDS:
            ea = win(t, cd["t0"] - 0.1, cd["t1"], 0.3, 0.3)
            if ea <= 0.01: continue
            sc = max(0.05, back(seg(t, cd["t0"] - 0.1, cd["t0"] + 0.3, lambda u: u))) if t < cd["t0"] + 0.3 else 1.0
            c = cv.c; y = 930; c.save(); c.translate(CX, y); c.scale(sc, sc); c.translate(-CX, -y)
            with LAY.role("end card"):
                if cd["kind"] == "debunk":
                    cv.rrect(BX0, 640, BX1 - BX0, 580, 36, "#06122B", 0.94 * ea, stroke=GOLD, lw=3, sa=0.9 * ea)
                    cv.text("Heard a claim about Israel?", CX, 720, 64, WHITE, ea, maxw=800)
                    cv.text("Comment", CX, 800, 56, "#C9D6EA", ea, bold=False, maxw=800)
                    cv.text("DEBUNK", CX, 890, 120, YEL, ea, maxw=800)
                    cv.text("Got an idea? Comment", CX, 1010, 64, WHITE, ea, maxw=800)
                    cv.text("IDEA", CX, 1110, 120, YEL, ea, maxw=800)
                else:
                    cv.rrect(BX0 + 40, 780, BX1 - BX0 - 80, 300, 36, "#06122B", 0.94 * ea, stroke=SKY, lw=3, sa=0.9 * ea)
                    cv.text("Like Israel facts?", CX, 860, 64, WHITE, ea, maxw=740)
                    _rich(cv, "Follow *@noamroz__*", CX, 960, 66, ea, maxw=740)
                    cv.circ(CX, 1150, 42, SKY, ea)
                    cv.line([(CX - 18, 1143), (CX, 1161), (CX + 18, 1143)], "#FFFFFF", 8, ea)
            c.restore()
        # -------------------------------------------- brand strip
        with LAY.role("brand"): HO.mono(cv, BRAND, CX, 276, 36, "#9FD8F0", 1.0, 2.0, cols=BRAND_COLS, maxw=SAFE["w"])
        out = cv.out().astype(np.float32)
        ha = max(1 - seg(t, T.E(0) + 0.1, T.E(0) + 0.45), seg(t, LOOP, LOOP + 0.3) if LOOP is not None else 0.0)
        if ha > 0.01:
            pop = 0.94 + 0.06 * eout(t / 0.2) if t < 1 else 1.0
            lay_img(hook_img, CX, HY, pop, ha, "hook", role="hook"); out = HK.paste(out, hook_img, CX, HY, pop, ha)
        cv2_ = Canvas(out)
        _subs(cv2_, t)
        return np.clip(cv2_.out(), 0, 255).astype(np.uint8)

    def _subs(cv, t):
        if t < T.E(0) + 0.3 or (LOOP is not None and t >= LOOP - 0.1): return
        with LAY.role("subtitle"):
            for txt, a, b in CH:
                if a - 0.05 <= t <= b:
                    al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4); sz = 56
                    ws = txt.split(); lines = [txt]
                    if cv.tw(txt, sz) > 780 and len(ws) > 1:
                        k = min(range(1, len(ws)), key=lambda k: max(cv.tw(" ".join(ws[:k]), sz), cv.tw(" ".join(ws[k:]), sz)))
                        lines = [" ".join(ws[:k]), " ".join(ws[k:])]
                    wmax = max(cv.tw(l, sz) for l in lines) + 60; hh = 40 + 64 * len(lines); yc = 1390
                    cv.rrect(CX - wmax / 2, yc - hh / 2, wmax, hh, 26, "#040B1C", 0.8 * al)
                    with LAY.group():
                        for k, l in enumerate(lines): cv.text(l, CX, yc + (k - (len(lines) - 1) / 2) * 64, sz, WHITE, al, maxw=820, shadow=False, minsz=44)
                    return

    ev = []
    for b in BOARDS:
        ev.append((b["t0"] - 0.15, "whoosh", -30))
        ev += [(r["t"], "tick", -32) for r in b["_rows"]]
        if b.get("_final"):
            hlr = [r for r in b["_rows"] if r["c"] == HL]
            if hlr: ev.append((hlr[0]["t"] + 0.05, "ding", -24))
    ev += [(x["t0"], "pop", -26) for x in NOTES + CARDS]
    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], body_s=END, mix=aud)
