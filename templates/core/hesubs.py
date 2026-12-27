"""Hebrew subtitle line under the English one. A spec line's "sub_he" is a list, one text per English sentence
(null = the previous text stays); "|" cuts a long text into parts that share the sentence's time by length."""
import re
import common as C
Y_EN, Y_HE = 1358, 1454


def he_chunks(S, T):
    if any(L.get("sub_he") for L in S["lines"]):
        for s_ in S.get("sources", []): s_.setdefault("y", 1276)                  # room for two subtitle lines
    out = []; SAY = [L for L in S["lines"] if L.get("say", "").strip()]
    for i, L in enumerate(SAY):
        if not L.get("sub_he"): continue
        sents, cur = [], []
        for w in T.L[i]["words"]:
            cur.append(w)
            if re.search(r"[.?!]$", w["w"]): sents.append(cur); cur = []
        if cur: sents.append(cur)
        if len(sents) != len(L["sub_he"]): raise SystemExit(f"line {i}: {len(sents)} English sentences, {len(L['sub_he'])} Hebrew texts")
        for ws, he in zip(sents, L["sub_he"]):
            if he is None: out[-1][2] = ws[-1]["t1"]; continue
            ps = [p.strip() for p in he.split("|")]; a, b = ws[0]["t0"], ws[-1]["t1"]; n = sum(len(p) + 4 for p in ps)
            for p in ps: d = (b - a) * (len(p) + 4) / n; out.append([p, a, a + d]); a += d
    for j in range(len(out)): nx = out[j + 1][1] if j + 1 < len(out) else 1e9; out[j][2] = min(nx - 0.02, out[j][2] + 0.4)
    return out


def draw(cv, EN, HE, t):
    if not HE: return C.draw_subs(cv, EN, t)
    with C.LAY.role("subtitle"): C._draw_subs(cv, EN, t, Y_EN, 54)
    with C.LAY.role("subtitle he"): C._draw_subs(cv, HE, t, Y_HE, 54)
