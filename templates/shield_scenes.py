"""shield_scenes (@noamroz__, 10 Dec 2026, built for human_shields_law): "what does the law say?" told as stick-figure scenes.

Look: navy stage with a soft sky grid, flat stick figures (no faces beyond two dots, no blood, no realistic children).
Colour code: blue = YOU (or police, army), orange = the shooter / armed group, white = civilians, a small blue figure = YOUR child.
The shooter's fire is a yellow spark burst aimed at YOU, always above any child. A law card sits in the top band (quote text
in quotes, article label, yellow stamp), a case badge ("CASE 1") top right, "Israel Facts" mark top left, small source
chips, burned-in subtitles. Photo scenes and a connect-the-dots scene as in claim_split. Every scene wipes in on a slanted
sky edge; the last scene repeats frame 0, then the last 0.5 s dissolves into frame 0 (circular).

data keys (times are anchors: 12.5, "L3", "L3e", "L3:word", "L3:word+0.2", "END-2"):
  scenes  [{kind, at, ...}] in order; a scene shows from its `at` until the next scene's `at`.
    stage   set: "alone" | "house" | "crowd" | "yours" | "debate", case ("CASE 1"), hook (true: the hook over the top band),
            point_at (YOU points back), talk_at (police speech bubble + clock), glow_at (civilians get "still protected" rings),
            ask_at ("?" over YOU), zoom (slow push in), card {at, title, lines [..], quote, label, stamp {text, at, color}},
            mytake {at, text} (yellow "My take" card in the band)
    photo   file, credit, kb, dim, year, title, sub, low
    card    title, sub, emo, photo {file, credit, kb, dim}, tag (small pill over the title, e.g. "MY TAKE")
    dots    dots [{label, at}], text, follow, text_at
  brand  "Israel Facts";  subs_y (1650), subs_size (64), src_y (1532)
"""
import os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
from map_counter import draw_brand
from claim_split import _bgr, _grad, _grid, _photo, _kb, _poly_mask

LAB = "#C9D6EA"; DARK = "#0B1A3C"
ORG = "#FF9F43"; YOU = SKY; CIV = "#F4F7FB"
NV0, NV1 = "#061229", "#163261"
G_REC = _grad(NV1, NV0)
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
GLOW = np.exp(-(((_xx - 540) / 620) ** 2 + ((_yy - 1150) / 520) ** 2))[..., None].astype(np.float32)
del _yy, _xx
GROUND = 1340


def run(S):
    D = S["data"]; work = workdir(S)
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.75)); A = T.at
    BRAND = D.get("brand", "Israel Facts")
    SC = [dict(s) for s in D["scenes"]]
    for i, s in enumerate(SC):
        s["t0"] = A(s.get("at", 0.0))
    for i, s in enumerate(SC):
        s["t1"] = SC[i + 1]["t0"] if i + 1 < len(SC) else T.END + 1
        if s["kind"] in ("photo", "card") and (s.get("file") or (s.get("photo") or {}).get("file")):
            s["_im"] = _photo(s.get("file") or s["photo"]["file"])
        for k in ("point_at", "talk_at", "glow_at", "ask_at"):
            if s.get(k) is not None: s["_" + k] = A(s[k])
        if s.get("card"):
            c = s["card"]; c["_t"] = A(c.get("at"), s["t0"] + 0.2)
            if c.get("stamp"): c["stamp"]["_t"] = A(c["stamp"].get("at"), c["_t"] + 0.8)
        if s.get("mytake"): s["mytake"]["_t"] = A(s["mytake"].get("at"), s["t0"] + 0.3)
        if s["kind"] == "dots":
            for j, d in enumerate(s["dots"]): d["t"] = A(d["at"]) if d.get("at") is not None else s["t0"] + 0.25 + 0.28 * j
            s["tt"] = A(s.get("text_at"), s["dots"][-1]["t"] + 0.4)
    hook_img = HK.make(S["_hook"], size=int(D.get("hook_size", 108)), maxw=940)
    CH = sub_chunks(T, S.get("subs_replace")); SUBY = D.get("subs_y", 1650); SUBS = D.get("subs_size", 64)

    # ------------------------------------------------------------------ text helpers
    def wrapped(cv, txt, cy, a, sz, maxw=960, col=WHITE, cx=540):
        toks, hl = [], False
        for w in txt.replace("|", " | ").split():
            if w == "|": toks.append(("|", False)); continue
            on = w.startswith("*"); off = w.rstrip(".,!?:;”").endswith("*")
            toks.append((w.replace("*", ""), hl or on)); hl = (hl or on) and not off
        lines = [[]]
        for tk in toks:
            if tk[0] == "|": lines.append([]); continue
            if lines[-1] and cv.tw(" ".join(x[0] for x in lines[-1] + [tk]), sz) > maxw: lines.append([tk])
            else: lines[-1].append(tk)
        lines = [l for l in lines if l]
        lh = sz * 1.18; y0 = cy - lh * (len(lines) - 1) / 2
        for i, ln in enumerate(lines):
            parts = [(w + (" " if k < len(ln) - 1 else ""), YEL if h else col) for k, (w, h) in enumerate(ln)]
            cv.rich(parts, cx, y0 + i * lh, sz, a, maxw + 40)
        return len(lines) * lh

    def pill(cv, txt, x, y, col, a, fg=WHITE, sz=40):
        if a <= 0.01: return
        w = cv.tw(txt, sz) + 50
        cv.rrect(x - w / 2, y - 31, w, 62, 31, col, a); cv.text(txt, x, y, sz, fg, a, maxw=w, shadow=False, minsz=36)

    def credit(cv, txt, y=312, a=0.85):
        if not txt or a <= 0.01: return
        if cv.tw(txt, 36, False) <= 1000: cv.text(txt, 540, y, 36, LAB, a, bold=False, maxw=1000, minsz=36); return
        w = txt.split(); best = None
        for k in range(1, len(w)):
            l1, l2 = " ".join(w[:k]), " ".join(w[k:]); m = max(cv.tw(l1, 36, False), cv.tw(l2, 36, False))
            if best is None or m < best[0]: best = (m, l1, l2)
        cv.text(best[1], 540, y - 22, 36, LAB, a, bold=False, maxw=1000, minsz=36); cv.text(best[2], 540, y + 22, 36, LAB, a, bold=False, maxw=1000, minsz=36)

    def stamp(cv, txt, x, y, ts, t, col=YEL, ang=-6, sz=64):
        if t < ts: return
        u = (t - ts) / 0.28; s_ = 1 + 1.2 * (1 - eout(min(1, u))); al = min(1, u * 3)
        c = cv.c; c.save(); c.translate(x, y); c.rotate(math.radians(ang)); c.scale(s_, s_)
        w = cv.tw(txt, sz) + 70
        cv.rrect(-w / 2, -54, w, 108, 20, "#0B1730", 0.92 * al, stroke=col, lw=7, sa=al)
        cv.text(txt, 0, 0, sz, col, al, maxw=w - 30, shadow=False); c.restore()

    # ------------------------------------------------------------------ stick figures
    def person(cv, x, y, sc, col, a=1.0, arms="down", flip=1, bob=0.0, lw=7):
        """flat stick figure; y = feet line; returns (head, hand) points. arms: down | point | hold | up | open"""
        y = y - bob
        hs = 22 * sc; L = 60 * sc; Tt = 62 * sc
        hip = (x, y - L); neck = (x, hip[1] - Tt); head = (x, neck[1] - hs - 4 * sc)
        cv.line([hip, neck], col, lw * sc, a)
        cv.line([hip, (x - 20 * sc, y)], col, lw * sc, a); cv.line([hip, (x + 20 * sc, y)], col, lw * sc, a)
        sh = (x, neck[1] + 12 * sc)
        if arms == "point": ends = [(x + flip * 34 * sc, sh[1] + 40 * sc), (x + flip * 66 * sc, sh[1] + 2 * sc)]
        elif arms == "hold": ends = [(x + flip * 40 * sc, sh[1] + 56 * sc), (x + flip * 66 * sc, sh[1] - 4 * sc)]
        elif arms == "up": ends = [(x - 36 * sc, sh[1] - 40 * sc), (x + 36 * sc, sh[1] - 40 * sc)]
        elif arms == "open": ends = [(x - 46 * sc, sh[1] + 14 * sc), (x + 46 * sc, sh[1] + 14 * sc)]
        else: ends = [(x - 28 * sc, sh[1] + 44 * sc), (x + 28 * sc, sh[1] + 44 * sc)]
        for e in ends: cv.line([sh, e], col, lw * sc, a)
        cv.circ(*head, hs, "#0E2250", a, stroke=col, lw=lw * sc)
        for sgn in (-1, 1): cv.circ(head[0] + flip * 4 * sc + sgn * 7 * sc, head[1] - 2 * sc, 2.4 * sc, col, a)
        return head, ends[1]

    def spark(cv, x, y, t, t0, flip=-1, a=1.0):
        """a short yellow burst (fire), pulsing; flip = direction it points"""
        ph = ((t - t0) % 1.1) / 1.1
        if ph > 0.35: return
        k = 1 - ph / 0.35; r = 34 + 30 * (1 - k)
        for j in range(7):
            ang = math.radians(-60 + 20 * j) if flip > 0 else math.radians(120 + 20 * j)
            cv.line([(x + math.cos(ang) * r * 0.35, y + math.sin(ang) * r * 0.35), (x + math.cos(ang) * r, y + math.sin(ang) * r)], YEL, 7, a * k)
        cv.circ(x, y, 12 * k + 4, "#FFF4C2", a * k)

    def tag(cv, txt, x, y, col, a, fg=DARK, sz=38):
        if a <= 0.01: return
        w = cv.tw(txt, sz) + 34
        cv.rrect(x - w / 2, y - 26, w, 52, 26, col, 0.95 * a); cv.text(txt, x, y, sz, fg, a, maxw=w, shadow=False, minsz=36)

    def bubble(cv, txt, x, y, a, sz=44):
        if a <= 0.01: return
        w = cv.tw(txt, sz) + 60
        cv.rrect(x - w / 2, y - 44, w, 88, 30, WHITE, 0.95 * a)
        c = cv.c; c.new_path(); c.move_to(x - 20, y + 40); c.line_to(x - 46, y + 82); c.line_to(x + 8, y + 40); c.close_path()
        cv.col(WHITE, 0.95 * a); c.fill()
        cv.text(txt, x, y, sz, DARK, a, maxw=w, shadow=False)

    def house(cv, x0, x1, top, a):
        cv.rrect(x0, top, x1 - x0, GROUND - top, 8, "#12285A", 0.95 * a, stroke=LAB, lw=5, sa=0.8 * a)
        c = cv.c; c.new_path(); c.move_to(x0 - 30, top + 4); c.line_to((x0 + x1) / 2, top - 150); c.line_to(x1 + 30, top + 4); c.close_path()
        cv.col("#1B3A78", 0.95 * a); c.fill_preserve(); cv.col(LAB, 0.8 * a); c.set_line_width(5); c.stroke(); c.new_path()

    def building(cv, x, w, h, emo, label, a):
        top = GROUND - h
        cv.rrect(x - w / 2, top, w, h, 10, "#12285A", 0.95 * a, stroke=LAB, lw=4, sa=0.7 * a)
        for r in range(2):
            for k in range(2):
                cv.rrect(x - w / 2 + 26 + k * (w / 2 - 6), top + 110 + r * 70, w / 2 - 52, 40, 6, "#2C4F8F", 0.9 * a)
        WG.emo(cv, emo, x, top + 52, 62, a)
        cv.text(label, x, top - 34, 40, LAB, a, maxw=w + 60, minsz=36)

    def ground(cv, a=1.0):
        cv.line([(30, GROUND), (1050, GROUND)], LAB, 4, 0.5 * a)

    def card_band(cv, c, t, a_scene):
        """the law card in the top band: title, extra lines, quote (in quotes), label; stamp"""
        a = a_scene * seg(t, c["_t"] - 0.05, c["_t"] + 0.3)
        if a <= 0.01: return
        y0 = c.get("y", 300)
        items = []                                    # (text, size, maxw, col)
        if c.get("title"): items.append((c["title"], c.get("size", 72), 940, WHITE))
        for ln in c.get("lines", []): items.append((ln, 56, 940, LAB))
        if c.get("quote"): items.append(("“" + c["quote"] + "”", 58, 900, WHITE))
        hs = [wrapped(cv, tx, -500, 0.0, sz, mw, col) for tx, sz, mw, col in items]   # measure only (off screen)
        h = 60 + sum(hs) + 18 * max(0, len(items) - 1) + (64 if c.get("label") else 0)
        WG.panel(cv, 40, y0, 1000, h, a, stroke=c.get("stroke", SKY))
        y = y0 + 30
        for (tx, sz, mw, col), hh in zip(items, hs):
            wrapped(cv, tx, y + hh / 2, a, sz, mw, col); y += hh + 18
        if c.get("label"): cv.text(c["label"], 540, y + 18, 40, YEL, a, bold=False, maxw=960, minsz=36)
        st = c.get("stamp")
        if st: stamp(cv, st["text"], st.get("x", 760), st.get("y", y0 + h + 30), st["_t"], t, st.get("color", YEL), -6, st.get("size", 60))

    # ------------------------------------------------------------------ stage sets
    def draw_set(cv, s, t, a=1.0):
        st = s["set"]; lt = t - s["t0"]
        bob = lambda ph: 4 * math.sin(t * 2.4 + ph)
        ground(cv, a)
        if st == "alone":
            pa = s.get("_point_at")
            pointing = pa is not None and t >= pa
            hy, hand = person(cv, 250, GROUND, 2.1, YOU, a, "point" if pointing else "down", 1, bob(0))
            if s.get("_ask_at") is not None and t >= s["_ask_at"] and not pointing:
                cv.text("?", hy[0], hy[1] - 110, 120, YEL, a * seg(t, s["_ask_at"], s["_ask_at"] + 0.25), maxw=200)
            hs, sh = person(cv, 830, GROUND, 2.1, ORG, a, "point", -1, bob(1))
            spark(cv, sh[0] - 26, sh[1], t, s["t0"] + 0.15, -1, a)
            if pointing: spark(cv, hand[0] + 26, hand[1], t, pa + 0.2, 1, a * 0.9)
            tag(cv, "YOU", 250, GROUND + 52, YOU, a); tag(cv, "SHOOTER", 830, GROUND + 52, ORG, a)
        elif st == "house":
            house(cv, 560, 1040, 970, a)
            # police outside (blue), shooter in the doorway (orange) holding his son (white) in front
            for k, x in enumerate((150, 330)):
                person(cv, x, GROUND, 1.75, YOU, a, "down", 1, bob(k))
            tag(cv, "POLICE", 240, GROUND + 52, YOU, a)
            hs, sh = person(cv, 850, GROUND, 1.75, ORG, a, "hold", -1, bob(2))
            person(cv, 730, GROUND, 1.15, CIV, a, "down", -1, bob(3) * 0.5, lw=8)
            spark(cv, sh[0] - 22, sh[1] - 10, t, s["t0"] + 0.2, -1, a)
            tag(cv, "SHOOTER", 890, GROUND + 52, ORG, a); tag(cv, "HIS SON", 700, GROUND + 112, CIV, a)
            ta = s.get("_talk_at")
            if ta is not None and t >= ta:
                ba = seg(t, ta, ta + 0.25)
                bubble(cv, "Let's talk.", 300, 880, ba)
                WG.emo(cv, "⏱️", 110, 740, 84, ba)
        elif st == "crowd":
            building(cv, 470, 190, 330, "\U0001f3e0", "Home", a)
            building(cv, 690, 200, 390, "\U0001f3eb", "School", a)
            building(cv, 920, 220, 440, "\U0001f3e5", "Hospital", a)
            ga = seg(t, s["_glow_at"], s["_glow_at"] + 0.35) if s.get("_glow_at") is not None else 0
            for k, (x, sc) in enumerate(((420, 1.25), (540, 1.15), (760, 1.25), (880, 1.15), (1000, 1.2))):
                if ga > 0: cv.circ(x, GROUND - 110 * sc, 62 * sc, WHITE, 0.10 * ga * a, stroke=YEL, lw=4)
                person(cv, x, GROUND, sc, CIV, a, "down", -1, bob(k))
            hs, sh = person(cv, 650, GROUND, 1.45, ORG, a, "point", -1, bob(6))
            spark(cv, sh[0] - 22, sh[1], t, s["t0"] + 0.2, -1, a)
            for k, x in enumerate((110, 230)):
                person(cv, x, GROUND, 1.45, YOU, a, "down", 1, bob(7 + k))
            tag(cv, "ARMY", 170, GROUND + 52, YOU, a); tag(cv, "ARMED GROUP", 650, GROUND + 52, ORG, a)
            if ga > 0: tag(cv, "STILL PROTECTED", 830, GROUND + 112, YEL, a * ga)
            else: tag(cv, "CIVILIANS", 830, GROUND + 112, CIV, a)
        elif st == "yours":
            hy, _ = person(cv, 250, GROUND, 2.1, YOU, a, "open", 1, bob(0))
            if s.get("_ask_at") is not None and t >= s["_ask_at"]:
                cv.text("?", hy[0], hy[1] - 110, 120, YEL, a * seg(t, s["_ask_at"], s["_ask_at"] + 0.25), maxw=200)
            hs, sh = person(cv, 850, GROUND, 2.1, ORG, a, "hold", -1, bob(1))
            person(cv, 760, GROUND, 1.1, YOU, a, "up", -1, bob(2) * 0.5, lw=8)
            spark(cv, sh[0] - 26, sh[1] - 12, t, s["t0"] + 0.15, -1, a)
            tag(cv, "YOU", 250, GROUND + 52, YOU, a); tag(cv, "SHOOTER", 890, GROUND + 52, ORG, a)
            tag(cv, "YOUR CHILD", 730, GROUND + 112, YOU, a)

    def mini(cv, s, t, which, cx, label, a):
        """a scene drawn at 0.5 scale inside a framed box (debate)"""
        c = cv.c; bx, by, bw, bh = cx - 250, 760, 500, 560
        cv.rrect(bx, by, bw, bh, 26, "#0B1A3C", 0.9 * a, stroke=SKY, lw=3, sa=0.7 * a)
        c.save(); c.rectangle(bx, by, bw, bh); c.clip()
        c.translate(bx, by + 40); c.scale(bw / W, bw / W); c.translate(0, -(GROUND - 1040))
        draw_set(cv, dict(s, set=which, _glow_at=s["t0"], _ask_at=s["t0"]), t, a)
        c.restore()
        pill(cv, label, cx, by - 46, YEL, a, DARK, 46)

    def sc_stage(s, t):
        lt = t - s["t0"]
        cv = Canvas(G_REC + _grid(t) + GLOW * _bgr(SKY) * 0.10)
        z = 1.0 + (0.06 * ease(lt / max(1.0, s["t1"] - s["t0"])) if s.get("zoom") else 0)
        c = cv.c
        if s["set"] == "debate":
            WG.title(cv, s.get("title", "What would *you* do?"), 470, seg(lt, 0.05, 0.35), 84, maxw=960)
            mini(cv, s, t, "crowd", 280, "CASE 3", seg(lt, 0.1, 0.4))
            mini(cv, s, t, "yours", 800, "CASE 4", seg(lt, 0.25, 0.55))
        else:
            c.save(); c.translate(540, GROUND); c.scale(z, z); c.translate(-540, -GROUND)
            draw_set(cv, s, t, 1.0); c.restore()
        if s.get("case"): pill(cv, s["case"], 900, 228, YEL, seg(lt, 0.0, 0.2), DARK, 42)
        if s.get("card"): card_band(cv, s["card"], t, 1.0)
        mt = s.get("mytake")
        if mt:
            a = seg(t, mt["_t"] - 0.05, mt["_t"] + 0.3)
            if a > 0.01:
                WG.panel(cv, 40, 320, 1000, 330, a, stroke=YEL)
                pill(cv, "MY TAKE", 540, 320, YEL, a, DARK, 40)
                wrapped(cv, mt["text"], 490, a, 76, 920)
        out = cv.out().astype(np.float32)
        if s.get("hook"):
            out = HK.paste(out, hook_img, 540, D.get("hook_y", 480), 0.96 + 0.04 * eout(lt / 0.25), 1.0)
        return out

    VIG = [None]
    def sc_photo(s, t):
        if VIG[0] is None:
            y_ = np.arange(H, dtype=np.float32)[:, None]
            VIG[0] = (1 - np.maximum(np.clip(1 - y_ / 520, 0, 1) ** 1.5 * 0.55, np.clip((y_ - 900) / 800, 0, 1) ** 1.0 * 0.88))[..., None]
        kb = s.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.12]
        u = ease((t - s["t0"]) / max(0.6, s["t1"] - s["t0"] + 0.3))
        img = _kb(s["_im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
        dim = s.get("dim", 0.15)
        img = img * (1 - dim) * VIG[0] + _bgr(NV0) * (1 - VIG[0]) * 0.9
        cv = Canvas(img); lt = t - s["t0"]
        if s.get("year"):
            ya = seg(lt, 0.15, 0.45); w = cv.tw(s["year"], 96) + 80; yy = 1040
            c = cv.c; c.save(); c.translate(540, yy); c.scale(0.9 + 0.1 * ya, 0.9 + 0.1 * ya); c.translate(-540, -yy)
            cv.rrect(540 - w / 2, yy - 70, w, 140, 36, YEL, ya); cv.text(s["year"], 540, yy, 96, DARK, ya, maxw=w - 30, shadow=False)
            c.restore()
        if s.get("title"): wrapped(cv, s["title"], 1225, seg(lt, 0.3, 0.6), 72, 960)
        if s.get("sub"): wrapped(cv, s["sub"], 1375, seg(lt, 0.45, 0.75), 46, 980, LAB)
        if s.get("credit"): credit(cv, "Photo: " + s["credit"], 312, 0.85 * seg(lt, 0.2, 0.5))
        return cv.out().astype(np.float32)

    def sc_card(s, t):
        lt = t - s["t0"]
        if s.get("_im") is not None:
            ph = s["photo"]; kb = ph.get("kb") or [0.5, 0.5, 1.0, 0.5, 0.5, 1.1]
            u = ease(lt / max(0.6, s["t1"] - s["t0"]))
            img = _kb(s["_im"], kb[0] + (kb[3] - kb[0]) * u, kb[1] + (kb[4] - kb[1]) * u, kb[2] + (kb[5] - kb[2]) * u)
            dm = ph.get("dim", 0.62); base = img * (1 - dm) + _bgr(NV0) * dm
        else: base = G_REC + _grid(t) + GLOW * _bgr(SKY) * 0.10
        cv = Canvas(base)
        if s.get("emo"): WG.emo(cv, s["emo"], 540, 600, 150, seg(lt, 0.05, 0.3))
        col = YEL if s.get("tag") == "MY TAKE" else s.get("stroke", SKY)
        WG.panel(cv, 60, 760, 960, 520, seg(lt, 0.0, 0.3), stroke=col)
        if s.get("tag"): pill(cv, s["tag"], 540, 760, YEL if s["tag"] == "MY TAKE" else SKY, seg(lt, 0.05, 0.3), DARK, 40)
        wrapped(cv, s.get("title", ""), 960, seg(lt, 0.1, 0.4), s.get("size", 72), 880)
        if s.get("sub"): wrapped(cv, s["sub"], 1190, seg(lt, 0.35, 0.65), 46, 880, LAB)
        if (s.get("photo") or {}).get("credit"): credit(cv, "Photo: " + s["photo"]["credit"], 312)
        return cv.out().astype(np.float32)

    DOTP = [(170, 760), (420, 600), (700, 700), (900, 540), (820, 900), (520, 1000), (260, 1080), (640, 1220)]
    def sc_dots(s, t):
        cv = Canvas(G_REC + _grid(t) + GLOW * _bgr(YEL) * 0.05)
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
            if d.get("label"):
                la = seg(t, d["t"] + 0.05, d["t"] + 0.3)
                tw_ = cv.tw(d["label"], 40) + 36; lx = min(max(x, tw_ / 2 + 16), W - tw_ / 2 - 16); ly = y - 64
                cv.rrect(lx - tw_ / 2, ly - 30, tw_, 60, 30, DARK, 0.85 * la, stroke=YEL, lw=2, sa=0.6 * la)
                cv.text(d["label"], lx, ly, 40, WHITE, la, maxw=tw_, shadow=False)
        ta = seg(t, s["tt"], s["tt"] + 0.35)
        wrapped(cv, s.get("text", "We connect the *dots.*"), 400, ta, 84, 960)
        fa = seg(t, s["tt"] + 0.4, s["tt"] + 0.75)
        if fa > 0:
            txt = s.get("follow", "Follow *@noamroz__*"); w = min(980, cv.tw(txt.replace("*", ""), 66) + 110)
            cv.rrect(540 - w / 2, 1330, w, 120, 60, SKY, fa); WG.title(cv, txt, 1390, fa, 66, col=DARK)
        return cv.out().astype(np.float32)

    DRAW = dict(stage=sc_stage, photo=sc_photo, card=sc_card, dots=sc_dots)

    def scene_img(i, t): return DRAW[SC[i]["kind"]](SC[i], t)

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
        draw_sources(cv, S, T, t, D.get("src_y", 1532))
        draw_subs(cv, CH, t, SUBY, SUBS)
        return np.clip(cv.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = []
    for i, s in enumerate(SC):
        if i > 0: ev.append((s["t0"] - 0.05, "whoosh", -28))
        c = s.get("card") or {}
        if c.get("stamp"): ev += [(c["stamp"]["_t"], "thud", -20), (c["stamp"]["_t"], "pop", -28)]
        if c: ev.append((c["_t"], "tick", -30))
        if s.get("mytake"): ev.append((s["mytake"]["_t"], "ding", -28))
        if s.get("_talk_at") is not None: ev.append((s["_talk_at"], "pop", -30))
        if s.get("_glow_at") is not None: ev.append((s["_glow_at"], "ding", -30))
        if s["kind"] == "dots": ev += [(d["t"], "tick", -26) for d in s["dots"]]
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], scenes=len(SC), photos=[dict(file=s.get("file") or (s.get("photo") or {}).get("file"), credit=s.get("credit") or (s.get("photo") or {}).get("credit")) for s in SC if s["kind"] in ("photo", "card") and (s.get("file") or (s.get("photo") or {}).get("file"))])
