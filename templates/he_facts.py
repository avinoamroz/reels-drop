"""he_facts: fast "cool facts" reel, narration in HEBREW, burned-in subtitles in ENGLISH (28 Dec 2026, Noam: aimed first
at Israelis, then others). One scene per spoken line: a full-bleed photo or the moving brand background, a big Hebrew
headline at the top, one visual in the middle, English subtitle at the bottom. Hook card (Hebrew) from frame 0.

line keys
  say      Hebrew text (matches the voice's words); nikud never shows on screen
  sub_en   English subtitle, "|" splits it. With one part per Hebrew sentence it follows the sentences, otherwise the
           parts share the line's time by length
  scene    {head: "Hebrew|two lines" or [{text, at}, ...] (the headline changes, so an answer never shows early), photo, credit, kb, dim, fit, src, visual}
visuals (scene.visual, times are seconds after the line starts, or anchors like "L3:word")
  {type: "count", from, to, at, sub}                 big yellow number with a Hebrew line under it
  {type: "bars", bars: [{v, label, at, col}]}        rising columns with a counting number on top, to scale
  {type: "chips", items: [{flag|emoji, text, at}]}   rows that pop in
  {type: "grid", emoji, n, at, step, cols}           n emojis popping in one by one
  {type: "emoji", emoji, at, size}                   one big emoji
  {type: "quote", text, who, at}                     Hebrew quote card
data: hook_y, photo credits show small above the subtitle."""
import os, sys, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import numpy as np
from common import *
from photo_story import _load, _kb, _contain

GOLD = (255, 205, 80)
SUBC = (201, 214, 234)


def en_chunks(T, SAY):
    CH = []
    for i, (l, L) in enumerate(zip(T.L, SAY)):
        parts = [p.strip() for p in (L.get("sub_en") or "").split("|") if p.strip()]
        if not parts: continue
        ends = [k for k, w in enumerate(l["words"]) if re.search(r"[.?!:]$", w["w"])]
        if len(ends) == len(parts):
            st = [0] + [k + 1 for k in ends[:-1]]; tm = [l["words"][k]["t0"] for k in st]
        else:
            n = [len(p) + 6 for p in parts]; tot = sum(n); tm = [l["t0"] + (l["t1"] - l["t0"]) * sum(n[:k]) / tot for k in range(len(parts))]
        nxt = T.S(i + 1) if i + 1 < len(T.L) else T.END
        for k, p in enumerate(parts): CH.append([p, tm[k], (tm[k + 1] if k + 1 < len(parts) else min(nxt, l["t1"] + 0.6)) - 0.02])
    return CH


def he_block(cv, txt, y, sz, a, col=(255, 255, 255), maxw=840, lh=1.18):
    """centred Hebrew lines ("|" = new line), shrunk together until the widest fits"""
    ls = [x.strip() for x in txt.split("|")]
    while sz > 40 and max(hebrew_img(x, sz).shape[1] for x in ls) > maxw: sz -= 4
    with LAY.group():
        for k, x in enumerate(ls): hebrew(cv, x, CXS(), y + (k - (len(ls) - 1) / 2) * sz * lh, sz, col, a)
    return sz


def run(S):
    D = S["data"]; work = workdir(S); use_safe(S); CX = CXS()
    J = build_voice(S, work); T = Timing(J, D.get("tail", 0.6))
    SAY = [L for L in S["lines"] if L.get("say", "").strip()]
    SC = []
    for i, L in enumerate(SAY):
        s = dict(L.get("scene") or {}); s["t0"] = 0.0 if i == 0 else T.S(i) - 0.12
        s["t1"] = T.S(i + 1) - 0.12 if i + 1 < len(SAY) else T.END
        s["at"] = lambda a, i=i, t0=T.S(i): t0 + float(a or 0) if not isinstance(a, str) else T.at(a)
        if s.get("photo"):
            s["im"] = _load(s["photo"])
            if s.get("fit") == "contain": s["bgc"] = cv2.GaussianBlur(_kb(s["im"], 0.5, 0.5, 1.0), (0, 0), 28) * 0.55
        SC.append(s)
    CH = en_chunks(T, SAY); hook = hook_make(S); HY = D.get("hook_y", 820)
    y_ = np.arange(H, dtype=np.float32)[:, None]
    VIG = (1 - np.maximum(np.clip(1 - y_ / 760, 0, 1) ** 1.2 * 0.8, np.clip((y_ - 1100) / 700, 0, 1) * 0.75))[..., None]

    def bg(s, t):
        if s.get("im") is None: return bars_moving_bg(t, 22)
        kb = s.get("kb") or [0.5, 0.5, 1.02, 0.5, 0.5, 1.14]; u = (t - s["t0"]) / max(0.5, s["t1"] - s["t0"])
        q = [kb[j] + (kb[j + 3] - kb[j]) * u for j in range(3)]
        img = _contain(s["im"], s["bgc"], *q, s.get("fy", 860)) if s.get("fit") == "contain" else _kb(s["im"], *q)
        return img * (1 - s.get("dim", 0.2)) * VIG

    def visual(cv, s, V, t, a):
        at = s["at"]; k = V["type"]; cy = V.get("y", 860)
        if k == "count":
            t0 = at(V.get("at")); va = a * seg(t, t0 - 0.1, t0 + 0.2)
            cv.rrect(CX - 400, cy - 190, 800, 380, 44, "#0B1730", 0.86 * va, stroke=YEL, lw=3, sa=va)
            with LAY.role("big number"): cv.text(WG.fmtn(WG.roll(t, t0, V.get("from", 0), V["to"], V.get("roll", 0.9))), CX, cy - 45, 190, YEL, va, maxw=740)
            if V.get("sub"): he_block(cv, V["sub"], cy + 115, 64, va, maxw=740)
        elif k == "bars":
            B = V["bars"]; mx = max(b["v"] for b in B); w = 300; base = V.get("base", 1130); hmax = V.get("h", 420)
            for j, b in enumerate(B):
                t0 = at(b.get("at")); u = eout(seg(t, t0, t0 + 0.9, lambda x: x)); va = a * seg(t, t0 - 0.1, t0 + 0.1)
                x = CX + (j - (len(B) - 1) / 2) * 400; hh = max(6, hmax * b["v"] / mx * u)
                if va <= 0.01: continue
                cv.rrect(x - w / 2, base - hh, w, hh, 24, b.get("col", SKY), va)
                with LAY.role("big number"): cv.text(b.get("prefix", "") + WG.fmtn(b["v"] * u), x, base - hh - 62, 92, YEL, va, maxw=390)
                hebrew(cv, b["label"], x, base + 48, 54, (255, 255, 255), va)
        elif k == "chips":
            I = V["items"]; ph = V.get("pitch", 170)
            for j, c in enumerate(I):
                t0 = at(c.get("at")); 
                if t < t0: continue
                y = cy + (j - (len(I) - 1) / 2) * ph; p = WG.pop_s(t, t0); w = 760 * min(1.06, p)
                cv.rrect(CX - w / 2, y - 68, w, 136, 34, "#0B1730", 0.86 * a, stroke=SKY, lw=3, sa=0.7 * a)
                (WG.flag if c.get("flag") else WG.emo)(cv, c.get("flag") or c["emoji"], CX + 270, y, 96 * min(1.1, p), a)
                hebrew(cv, c["text"], CX - 60, y, 72, (255, 255, 255), a * seg(t, t0 + 0.08, t0 + 0.25))
        elif k == "grid":
            n, cols = V["n"], V.get("cols", 4); st = V.get("step", 0.12); t0 = at(V.get("at")); rows = -(-n // cols); g = V.get("gap", 215)
            for j in range(n):
                if t < t0 + j * st: continue
                r, c = divmod(j, cols); WG.emo(cv, V["emoji"], CX + ((cols - 1) / 2 - c) * g, cy + (r - (rows - 1) / 2) * g, 190 * WG.pop_s(t, t0 + j * st), a)
        elif k == "emoji":
            t0 = at(V.get("at"))
            if t >= t0: WG.emo(cv, V["emoji"], CX, cy + 10 * np.sin((t - t0) * 2.4), V.get("size", 400) * WG.pop_s(t, t0), a)
        elif k == "quote":
            t0 = at(V.get("at")); va = a * seg(t, t0, t0 + 0.3)
            cv.rrect(CX - 420, cy - 230, 840, 460, 44, "#0B1730", 0.88 * va, stroke=YEL, lw=3, sa=va)
            he_block(cv, V["text"], cy - 45, 110, va, GOLD, 760); hebrew(cv, V["who"], CX, cy + 145, 54, SUBC, va)
        else: raise SystemExit(f"he_facts: unknown visual {k}")

    XF = 0.14

    def frame(t):
        i = max([k for k, s in enumerate(SC) if t >= s["t0"]] or [0]); s = SC[i]; b = bg(s, t)
        if i and t < s["t0"] + XF: u = (t - s["t0"]) / XF; b = bg(SC[i - 1], t) * (1 - u) + b * u
        cv = Canvas(b.astype(np.float32)); a = 1.0 if i == 0 else seg(t, s["t0"], s["t0"] + 0.2)
        if i and t > s["t1"] - 0.12 and i + 1 < len(SC): a *= seg(-t, -s["t1"], -s["t1"] + 0.12)
        for V in (s["visual"] if isinstance(s.get("visual"), list) else [s["visual"]] if s.get("visual") else []): visual(cv, s, V, t, a)
        HD = s.get("head") or []; HD = [dict(text=HD, at=0)] if isinstance(HD, str) else HD
        for k, h in enumerate(HD):
            h0 = s["at"](h.get("at")) if k else s["t0"]; h1 = s["at"](HD[k + 1].get("at")) if k + 1 < len(HD) else 1e9
            if h0 <= t < h1:
                with LAY.role("title"): he_block(cv, h["text"], s.get("head_y", 400), s.get("head_size", 124), a * (seg(t, h0, h0 + 0.18) if k else 1.0), maxw=min(850, MAXW()))
        if s.get("credit"):
            with LAY.role("photo credit"): WG.small(cv, "Photo: " + s["credit"], CX, 1300, 0.85 * a)
        if s.get("src"):                                        # source of the fact on screen (higher when a photo credit sits under it)
            with LAY.role("source"): WG.small(cv, "Source: " + s["src"], CX, 1250 if s.get("credit") else 1300, 0.85 * a)
        out = paste_hook(cv.out().astype(np.float32), hook, t, T.E(0) + 0.05, HY, 1.0) if t < T.E(0) + 0.4 else cv.out()
        c2 = Canvas(out.astype(np.float32)); draw_subs(c2, CH, t); return np.clip(c2.out(), 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    ev = [(s["t0"], "whoosh", -30) for s in SC[1:]]
    for s in SC:
        for V in (s["visual"] if isinstance(s.get("visual"), list) else [s["visual"]] if s.get("visual") else []):
            if V["type"] == "chips": ev += [(s["at"](c.get("at")), "pop", -26) for c in V["items"]]
            elif V["type"] == "bars": ev += [(s["at"](c.get("at")) + 0.9, "ding", -27) for c in V["bars"]]
            elif V["type"] == "grid": ev += [(s["at"](V.get("at")) + j * V.get("step", 0.12), "pop", -28) for j in range(V["n"])]
            else: ev.append((s["at"](V.get("at")), "pop", -26))
    aud = build_mix(S, T, work, ev)
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    encode(frame, T.END, f"{work}/mix.m4a", final, loop=True)
    return dict(voice=J["voice"], mix=aud, photos=[dict(file=s["photo"], credit=s.get("credit")) for s in SC if s.get("photo")])
