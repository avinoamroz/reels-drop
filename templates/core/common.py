"""templates/core/common.py: everything the five templates share.

  spec      load + lint (no dashes, HAMAS in caps, hook max 6 words with a number, max 12 English words per card)
  voice     Cartesia TTS (sonic-3, "Noam Roz - reels", same body as Make TTS1) or a pre-made voice/<id>_*.wav,
            house chain (pitch 0.9715 formant preserved, bass +2 dB at 135 Hz, atempo), lines re-spaced by spec gaps,
            voice.maxpause (or a line's maxpause): pauses inside a line cut down to that many seconds
  timing    T.S(i), T.E(i), T.WT(i, word), T.at("L3:fifteen" | "L3" | "L3e" | 12.5)
  overlays  hook card at frame 0, screen-text titles, source chips, end card (balance line + CTA), subtitles
  audio     music bed at -16 LUFS ducked 9 dB under speech, SFX, final two-pass loudnorm (spec music.lufs, default -16)
  video     parallel frame render, circular ending (last 0.5 s dissolves into frame 0), map opener wrap,
            cover (1080x1920 jpg), 540p preview, frame grabs, report json
"""
import os, sys, re, json, math, subprocess, hashlib, time, shutil, tempfile
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); TPL = os.path.dirname(HERE); REPO = os.path.dirname(TPL)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(TPL, "opener"))
from base import *
import widgets as WG
import hook as HK

SR = 48000
VOICE_ID = "cd06f613-0c92-4347-9b94-b34cb4a0239f"      # Cartesia clone "Noam Roz - reels" (reelkit/tts.py, cloud_voice.py)
TTS_URL = "https://api.cartesia.ai/tts/sse"              # Make TTS1 4998936: https://api.cartesia.ai/tts/{endpoint}, endpoint sse
TTS_VERSION = "2025-04-16"                               # Make TTS1 header Cartesia-Version
HEEBO = os.path.join(TPL, "fonts", "Heebo-800.ttf")
DASH_RE = re.compile("[\u2012\u2013\u2014\u2015]")
# Follow line (Noam 22 Nov 2026: his pasted recording stood out, so the line is voiced by the reel clone itself, in context,
# by tools/follow_tts.py). ref/follow_line_tts.wav is the RAW Cartesia cut (+ _words.json): it gets the same house chain,
# tempo and loudness as the narration at render time. Old specs that name Noam's recording are switched to it automatically;
# a line with "own_voice": true keeps the recording. New specs: a line {"follow": true} fills say, wav and screen.
FOLLOW_TEXT = "If you love Israeli facts, follow Noam Roz for more."
FOLLOW_SCREEN = "Like Israel facts? Follow *@noamroz__*"
# 22 Nov round 2 (mix test in the 14 reels, tools/follow_mix.py): take 3 (120 ms break, name at 0.9 speed, comma after Roz)
# read "Noam Roz" in 10 of 14 mixes against 7 of 14 for the first cut, so it is the default from now on. Specs that name
# ref/follow_line_tts.wav keep that exact cut (their renders were checked with it).
# 9 Dec (Noam): no break inside the line. Take 4 = take 3 with the 1.07 s gap between "follow" and "Noam Roz" cut to
# about 0.1 s and the gap after "Roz" cut to 0.14 s (8 ms crossfades). Default for all new reels.
# 18 Dec (Noam): t4 was heard "Noam Raz". Roz rhymes with rose /roʊz/: t4 (+ follow_line_tts_chain.wav) re-voiced in context
# through the pronunciation gate (tools/follow_tts.py gate mode, job ref/follow_tts/job.json tag roz_), same file names.
FOLLOW_TTS = "ref/follow_line_tts_t4.wav"
FOLLOW_TTS_ALL = ("ref/follow_line_tts.wav", "ref/follow_line_tts_t3.wav", "ref/follow_line_tts_t4.wav")
OWN_FOLLOW = ("ref/follow_line_noam.wav", "ref/follow_line_noam_short.wav")


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ================================================================== spec
def load_spec(path):
    S = json.load(open(path, encoding="utf-8"))
    S.setdefault("id", os.path.splitext(os.path.basename(path))[0])
    S.setdefault("lines", []); S.setdefault("sources", []); S.setdefault("data", {})
    S["_path"] = os.path.abspath(path)
    S["_hook"] = wrap_hook(S.get("hook", ""))
    if S.get("skin"):                     # colour + font skin (core/skin.py), before the template module is imported
        import skin as SK_; SK_.apply(S["skin"])
    follow_defaults(S)
    CUR["S"] = S
    return S


CUR = {}            # the spec being rendered (one per process): the layout pass in encode() names its outputs after it


def use_safe(S):
    """safe layout (14 Dec 2026, Noam: text overlapped and sat under Instagram's UI). Called by map_counter, data_race,
    scorecard and photo_story. On unless the spec says "layout": {"legacy": true}. Text centres on SAFE cx (490) with max
    width 860 inside the usable box x 60 to 920, y 250 to 1500; zones: title 250 to 520, main visual 540 to 1260, source
    label 1270 to 1310, subtitles 1330 to 1480. The layout check is enforced (CI red) for these renders."""
    L = S.get("layout") or {}
    SAFE["on"] = not L.get("legacy") and os.environ.get("LAYOUT_LEGACY", "") != "1"
    return SAFE["on"]


def zy(D, key, legacy, safe):
    """a y position from the spec, else the safe-layout zone default, else the old default"""
    return D[key] if D.get(key) is not None else (safe if SAFE["on"] else legacy)


def follow_defaults(S):
    """{"follow": true} lines get the standard follow line; Noam's old recording becomes the TTS take (Noam 22 Nov)"""
    for L in S["lines"]:
        if L.get("follow"):
            L.setdefault("say", FOLLOW_TEXT); L.setdefault("wav", FOLLOW_TTS); L.setdefault("screen", FOLLOW_SCREEN)
        if L.get("wav") in OWN_FOLLOW and not L.get("own_voice"):
            L["_wav_was"] = L["wav"]; L["wav"] = FOLLOW_TTS; L["say"] = FOLLOW_TEXT
            L.pop("wav_db", None)


def wrap_hook(h):
    """'A b c d e' -> 'A b c|d e' (two balanced lines) unless the spec already breaks it with |"""
    if not h or "|" in h: return h
    w = h.split()
    if len(w) < 4: return h
    best = min(range(1, len(w)), key=lambda k: abs(len(" ".join(w[:k])) - len(" ".join(w[k:]))))
    return " ".join(w[:best]) + "|" + " ".join(w[best:])


def lint(S):
    """hard errors raise; soft problems return as warnings (they go into the report)"""
    errs, warn = [], []
    def walk(x, where):
        if isinstance(x, str):
            if DASH_RE.search(x): errs.append(f"dash in {where}: {x[:60]}")
            if re.search(r"\bhamas\b", x, re.I) and not re.search(r"\bHAMAS\b", x) and not where.startswith("lines") : errs.append(f"HAMAS not in caps in {where}")
        elif isinstance(x, dict):
            for k, v in x.items():
                if not k.startswith("_"): walk(v, f"{where}.{k}" if where else k)
        elif isinstance(x, list):
            for i, v in enumerate(x): walk(v, f"{where}[{i}]")
    walk(S, "")
    if not re.match(r"^[a-z0-9_]+$", S["id"]): errs.append("id must be lower case letters, digits and _")
    if os.path.basename(S["_path"]) != S["id"] + ".json" and "/examples/" not in S["_path"]: errs.append(f"file name must be {S['id']}.json")
    if S.get("account") not in ("noamroz__", "expressenglishcom"): errs.append("account must be noamroz__ or expressenglishcom")
    hook = S.get("hook", "")
    hw = len(re.sub(r"[*|]", " ", hook).split())
    if S.get("template") != "rehook" or hook:
        if not hook: errs.append("hook missing")
        elif hw > 6 and not S.get("hook_original"): errs.append(f"hook has {hw} words (max 6)")   # hook_original: a winner's original hook kept on a remake (Noam 14 Nov)
        elif not re.search(r"\d", hook): warn.append("hook has no number")
    for i, L in enumerate(S["lines"]):
        scr = L.get("screen") or ""
        n = len(re.sub(r"[*|]", " ", scr).split())
        if n > 12: errs.append(f"line {i} screen text has {n} words (max 12)")
        if L.get("say") and re.search(r"\bhamas\b", L["say"], re.I) and not re.search(r"\bHAMAS\b", scr or "HAMAS"):
            pass
    for s in S["sources"]:
        if not s.get("year"): warn.append(f"source without year: {s.get('label')}")
    if not S["sources"] and S.get("template") not in ("rehook", "slang_scene", "pun_sequence"): warn.append("no sources")
    if errs: raise SystemExit("spec lint failed:\n  " + "\n  ".join(errs))
    return warn


# ================================================================== voice
def script_lines(S):
    """the TTS script: every spoken line except lines voiced by a recording ("wav", e.g. Noam's own follow line)"""
    return [L["say"].strip() for L in S["lines"] if L.get("say", "").strip() and not L.get("wav")]


def own_line(L, ref_lufs, tempo=1.1, plain=False):
    """a spoken line from a file (spec line "wav": repo path).
    TTS take with a <name>_words.json beside it (ref/follow_line_tts.wav, the follow line in the reel clone): the same
    house chain and tempo as the narration, trimmed by its word timestamps like a TTS line, loudness matched to the
    narration (+ line "wav_db"), real word times.
    Real recording (ref/follow_line_noam.wav, only with "own_voice": true): no house chain, silence trimmed, loudness
    matched to the TTS voice (+ "wav_db"), words spread over the voiced part by length"""
    p = os.path.join(REPO, L["wav"]); wj = p[:-4] + "_words.json"
    if not os.path.exists(p) or not os.path.exists(wj):      # the CI checkout is sparse: pull the file in
        subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + L["wav"], "/" + L["wav"][:-4] + "_words.json"],
                       check=False, capture_output=True)
    if not os.path.exists(p): raise SystemExit(f"recording not found: {L['wav']}")
    if os.path.exists(wj):
        y, k = house_chain(p, tempo, plain)
        tw = json.load(open(wj)); ws = L["say"].split()
        a = max(0.0, tw[0]["start"] * k - 0.05); b = min(len(y) / SR, tw[-1]["end"] * k + 0.10)
        y = y[int(a * SR):int(b * SR)].copy(); f = int(0.01 * SR); y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
        y *= 10 ** ((ref_lufs + float(L.get("wav_db", 0)) - lufs_of(np.stack([y, y]))) / 20)
        if len(tw) != len(ws):     # say text differs from the take: spread its words over the take's voiced span
            t0, t1 = tw[0]["start"], tw[-1]["end"]; w8 = np.array([len(re.sub(r"[^\w]", "", w)) + 2 for w in ws], float)
            cum = np.concatenate([[0], np.cumsum(w8)]) / w8.sum()
            tw = [dict(start=t0 + (t1 - t0) * cum[j], end=t0 + (t1 - t0) * cum[j + 1] - 0.02) for j in range(len(ws))]
        return y, [dict(w=w, t0=x["start"] * k - a, t1=max(x["end"], x["start"] + 0.04) * k - a) for w, x in zip(ws, tw)]
    y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", p, "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"],
                                     check=True, capture_output=True).stdout, np.float32).copy()
    fr = int(0.02 * SR); env = np.array([np.sqrt(np.mean(y[i:i + fr] ** 2) + 1e-12) for i in range(0, max(1, len(y) - fr), fr)])
    on = np.where(env > env.max() * 0.06)[0]
    a = max(0, on[0] * fr - int(0.06 * SR)) if len(on) else 0; b = min(len(y), (on[-1] + 1) * fr + int(0.12 * SR)) if len(on) else len(y)
    y = y[a:b]; f = int(0.01 * SR); y[:f] *= np.linspace(0, 1, f); y[-f:] *= np.linspace(1, 0, f)
    y *= 10 ** ((ref_lufs + float(L.get("wav_db", 0)) - lufs_of(np.stack([y, y]))) / 20)
    ws = L["say"].split(); d = len(y) / SR; w8 = np.array([len(re.sub(r"[^\w]", "", w)) + 2 for w in ws], float); cum = np.concatenate([[0], np.cumsum(w8)]) / w8.sum()
    v0, v1 = 0.06, d - 0.12
    return y, [dict(w=w, t0=v0 + (v1 - v0) * cum[k], t1=v0 + (v1 - v0) * cum[k + 1] - 0.02) for k, w in enumerate(ws)]


def script_hash(lines): return hashlib.sha1("\n".join(lines).encode()).hexdigest()[:12]


def tts_body(text, lang="en", vid=None):
    return {"model_id": "sonic-3", "transcript": text, "voice": {"mode": "id", "id": vid or VOICE_ID},
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": 44100},
            "add_timestamps": True, "language": lang}


def cartesia(text, out_prefix, lang="en", vid=None):
    """one SSE call (same body and headers as Make TTS1) -> out_prefix.wav (44.1 kHz mono) + out_prefix_words.json"""
    import requests, base64, wave
    key = os.environ.get("CARTESIA_API_KEY", "").strip()
    if not key: raise RuntimeError("CARTESIA_API_KEY not set")
    r = requests.post(TTS_URL, json=tts_body(text, lang, vid), timeout=300, stream=True,
                      headers={"X-API-Key": key, "Cartesia-Version": TTS_VERSION, "Content-Type": "application/json"})
    if r.status_code != 200: raise RuntimeError(f"Cartesia HTTP {r.status_code}: {r.text[:300]}")
    pcm, words = bytearray(), []
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"): continue
        try: ev = json.loads(line[5:].strip())
        except Exception: continue
        if ev.get("type") == "error": raise RuntimeError(f"Cartesia error: {str(ev)[:300]}")
        if ev.get("type") == "chunk" and ev.get("data"): pcm += base64.b64decode(ev["data"])
        wt = ev.get("word_timestamps")
        if wt:
            for w, s, e in zip(wt["words"], wt["start"], wt["end"]): words.append({"word": w, "start": s, "end": e})
    if not pcm: raise RuntimeError("Cartesia returned no audio")
    with wave.open(out_prefix + ".wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes(bytes(pcm))
    json.dump(words, open(out_prefix + "_words.json", "w"), indent=0)
    return len(pcm) / 88200, len(words)


def voices():
    """templates/voices.json: Cartesia voice id per language ("en": Noam Roz - reels, "he": Hebrew voice)"""
    p = os.path.join(TPL, "voices.json")
    v = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    return {k: (x["id"] if isinstance(x, dict) else x) for k, x in v.items() if not k.startswith("_")}


def line_lang(S, L): return L.get("lang") or S.get("voice", {}).get("lang", "en")


def line_voice(S, lang):
    """voice.ids.<lang>, else voice.id for the spec's main language, else voices.json, else Noam's English clone"""
    V = S.get("voice", {})
    return (V.get("ids") or {}).get(lang) or (V.get("id") if lang == V.get("lang", "en") else None) or voices().get(lang) or VOICE_ID


def pron_plan(S):
    """the pronunciation pass (core/pron.py) for every TTS line -> [(line, lang, voice id, [(word, tts chunk)])], notes"""
    import pron as PR
    notes, plan = [], []
    for L in S["lines"]:
        if not L.get("say", "").strip() or L.get("wav"): continue
        lg = line_lang(S, L); txt = DASH_RE.sub(",", L["say"].strip())
        plan.append((L, lg, L.get("voice_id") or line_voice(S, lg), PR.prepare(txt, lg, S.get("pron"), L, notes)))   # line voice_id: a second speaker
    return plan, notes


def cartesia_runs(S, plan, pre):
    """one Cartesia call per run of lines with the same language and voice; PCM joined with 0.25 s of silence;
    word timestamps folded back onto the spec's own words -> pre.wav + pre_words.json"""
    import wave, pron as PR, pron_gate as PG
    gate = PG.enabled(S) and PG.Phon.ready()          # pronunciation gate (core/pron_gate.py, 18 Dec 2026)
    if PG.enabled(S) and not gate:
        if PG.IN_CI: raise SystemExit("pronunciation gate: the phoneme model could not load (torch/transformers missing?). "
                                      "Nothing is voiced without the gate in CI; spec \"pron_gate\": {\"off\": true} skips it.")
        log("pron gate: phoneme model missing locally, voicing WITHOUT the gate (CI never does this)")
    if gate: runs, _ = PG.split_runs(S, plan)
    else:
        runs = []
        for p in plan:
            if runs and runs[-1][0] == (p[1], p[2]): runs[-1][1].append(p)
            else: runs.append(((p[1], p[2]), [p], []))
    pcm, words, t_off, info = bytearray(), [], 0.0, []
    for k, ((lg, vid), ps, occs) in enumerate(runs):
        pairs = [x for p in ps for x in p[3]]
        tmp = f"{pre}_r{k}"; gi = None
        if occs:                                       # a line with risky words: up to 5 takes, phoneme check, golden splice
            fr, grp, gi = PG.voice_line(S, ps, occs, cartesia, tmp, lg, vid); exact = True; n = len(grp); sec = len(fr) / 88200
        else:
            sec, n = cartesia(PR.tts_text(pairs), tmp, lg, vid)
            W_ = json.load(open(tmp + "_words.json")); grp, exact = PR.regroup(W_, pairs)
            if not exact: log(f"pron: run {k} ({lg}) Cartesia gave {len(W_)} words for {sum(len(c.split()) for _, c in pairs)}: timestamps mapped proportionally")
            with wave.open(tmp + ".wav") as w: fr = w.readframes(w.getnframes())
        if k: pcm += b"\x00\x00" * int(0.25 * 44100); t_off += 0.25
        words += [dict(word=g["word"], start=round(g["start"] + t_off, 3), end=round(g["end"] + t_off, 3)) for g in grp]
        pcm += fr; t_off += len(fr) / 88200
        info.append(dict(lang=lg, voice=vid, secs=round(sec, 2), words=n, exact=exact, text=PR.tts_text(pairs), **({"gate": gi} if gi else {})))
        for f in (tmp + ".wav", tmp + "_words.json"):
            try: os.remove(f)
            except OSError: pass
    with wave.open(pre + ".wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(44100); w.writeframes(bytes(pcm))
    json.dump(words, open(pre + "_words.json", "w"), indent=0, ensure_ascii=False)
    return len(pcm) / 88200, len(words), info


def get_voice(S):
    """returns (raw_wav, words_json, how). Order: voice/<id>_vo.wav whose .hash matches the script (no new TTS cost),
    then Cartesia if the secret is set, then any pre-made voice/<id>_*.wav (+ _words.json), else a clear failure.
    Every Cartesia script goes through the pronunciation pass first (core/pron.py: numbers as words, heteronym and name
    phonemes, Hebrew nikud); voice/<id>_vo_pron.json keeps exactly what was sent."""
    vd = os.path.join(REPO, "voice"); os.makedirs(vd, exist_ok=True)
    vid = S.get("voice", {}).get("id")            # optional stock/other Cartesia voice id (default: Noam's clone)
    lines = script_lines(S); legacy = script_hash(lines + ([f"voice:{vid}"] if vid else [])); pre = os.path.join(vd, f"{S['id']}_vo")
    plan, notes = pron_plan(S)
    h = "p2:" + script_hash([f"{lg}|{v}|" + " ".join(c for _, c in pr) for _, lg, v, pr in plan])
    if os.path.exists(pre + ".wav") and os.path.exists(pre + "_words.json") and os.path.exists(pre + ".hash") \
            and open(pre + ".hash").read().strip() in (h, legacy):
        bad = None
        if os.environ.get("CARTESIA_API_KEY", "").strip() and os.environ.get("PRON_RECHECK_CACHED", "1") != "0":
            import pron_gate as PG           # pronunciation gate: a cached voice whose risky words fail is voiced again
            bad = PG.check_cached(S, plan, pre + ".wav", pre + "_words.json")
            if bad: log("pron gate: cached voice fails on " + "; ".join(bad) + ": voicing again with takes")
        if not bad: return pre + ".wav", pre + "_words.json", "cached voice (script unchanged)"
    if os.environ.get("CARTESIA_API_KEY", "").strip() and not S.get("voice", {}).get("file"):
        sec, n, info = cartesia_runs(S, plan, pre)
        open(pre + ".hash", "w").write(h)
        json.dump(dict(notes=notes, runs=info), open(pre + "_pron.json", "w"), indent=1, ensure_ascii=False)
        for x in info: log(f"pron [{x['lang']}]:", x["text"][:400])
        if notes: log("pron notes:", "; ".join(notes))
        return pre + ".wav", pre + "_words.json", f"Cartesia sonic-3 ({sec:.1f} s, {n} words, {len(info)} run(s), pronunciation pass)"
    named = S.get("voice", {}).get("file")
    cands = [os.path.join(REPO, named)] if named else sorted(
        p for p in (os.path.join(vd, f) for f in os.listdir(vd)) if os.path.basename(p).startswith(S["id"] + "_") and p.endswith(".wav"))
    for p in cands:
        wj = p[:-4] + "_words.json"
        if os.path.exists(p) and os.path.exists(wj): return p, wj, f"pre-made voice file {os.path.relpath(p, REPO)}"
    raise SystemExit(f"NO VOICE for {S['id']}: CARTESIA_API_KEY is not set and there is no voice/{S['id']}_*.wav "
                     f"with a matching _words.json. Add the repo secret CARTESIA_API_KEY, or commit voice/{S['id']}_vo.wav "
                     f"+ voice/{S['id']}_vo_words.json (Cartesia SSE output, e.g. from Make TTS1 + tools/sse_parse.py).")


def house_chain(raw, tempo, plain=False):
    """raw wav -> float mono 48 kHz after pitch/bass/atempo (the reels' deeper Noam voice), plus the time factor k.
    plain=True (spec voice.chain "plain", e.g. a stock voice that is not Noam's): atempo only, no pitch or bass."""
    af = f"atempo={tempo}" if plain else f"rubberband=pitch=0.9715:formant=preserved,bass=g=2:f=135,atempo={tempo}"
    def go(f):
        return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", raw, "-af", f, "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"],
                                            check=True, capture_output=True).stdout, np.float32).copy()
    try: y = go(af)
    except subprocess.CalledProcessError:
        log("rubberband missing, using asetrate pitch fallback")
        y = go(f"asetrate=44100*0.9715,aresample=44100,atempo={tempo / 0.9715:.5f},bass=g=2:f=135")
    dry = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", raw], capture_output=True, text=True).stdout)
    return y, (len(y) / SR) / dry


def build_voice(S, work):
    """-> work/vo.wav (48 kHz mono) + work/timing.json {dur, lines:[{i,text,t0,t1,words:[{w,t0,t1}]}]}"""
    raw, wj, how = get_voice(S); log("voice:", how)
    V = S.get("voice", {}); tempo = float(V.get("tempo", 1.1)); lead = float(V.get("lead", 0.3))
    y, k = house_chain(raw, tempo, V.get("chain", "house") == "plain")
    W_ = json.load(open(wj)); SAY = [L for L in S["lines"] if L.get("say", "").strip()]; lines = [L["say"].strip() for L in SAY]
    tot = sum(len(l.split()) for l in script_lines(S))
    if tot != len(W_): raise SystemExit(f"voice/script mismatch: script has {tot} words, voice has {len(W_)} (re-voice or fix the spec lines)")
    peak = np.abs(y).max() + 1e-9; y = y / peak * 0.89
    segs, out, idx, t = [], [], 0, lead
    gaps = [float(L.get("gap", V.get("gap", 0.3))) for L in SAY]
    ref = lufs_of(np.stack([y, y])) if any(L.get("wav") for L in SAY) else None
    for i, text in enumerate(lines):
        if SAY[i].get("wav"):          # a line from a file (the follow line TTS take, or a real recording): no new TTS
            seg_, wl = own_line(SAY[i], ref, tempo, V.get("chain", "house") == "plain"); segs.append((t, seg_))
            out.append(dict(i=i, text=text, t0=round(t + wl[0]["t0"], 3), t1=round(t + wl[-1]["t1"], 3), own=SAY[i]["wav"],
                            words=[dict(w=w["w"], t0=round(t + w["t0"], 3), t1=round(t + w["t1"], 3)) for w in wl]))
            t += len(seg_) / SR + gaps[i]; continue
        n = len(text.split()); ws = W_[idx:idx + n]; idx += n
        a, b = ws[0]["start"] * k - 0.05, ws[-1]["end"] * k + 0.10; a = max(0, a)
        seg_ = y[int(a * SR):int(b * SR)].copy(); f = int(0.01 * SR)
        mp_ = SAY[i].get("maxpause", V.get("maxpause"))
        rel = [(w["start"] * k - a, max(w["end"], w["start"] + 0.04) * k - a) for w in ws]
        cuts = []                      # voice.maxpause (or line maxpause): pauses inside a line longer than this are cut down to it
        if mp_ is not None:
            for j in range(len(rel) - 1):
                g = rel[j + 1][0] - rel[j][1]
                if g > float(mp_) + 0.02: cuts.append((rel[j][1] + float(mp_) / 2, rel[j + 1][0] - float(mp_) / 2))
        if cuts:
            parts_, s0, cf = [], 0.0, int(0.008 * SR)
            for c0, c1 in cuts + [(len(seg_) / SR, None)]:
                pc = seg_[int(s0 * SR):int(c0 * SR)].copy()
                if len(pc) > 2 * cf: pc[:cf] *= np.linspace(0, 1, cf); pc[-cf:] *= np.linspace(1, 0, cf)
                parts_.append(pc); s0 = c1 if c1 is not None else s0
            seg_ = np.concatenate(parts_)
        def mapt(x):
            return x - sum(c1 - c0 for c0, c1 in cuts if c1 <= x + 1e-6)
        if len(seg_) > 2 * f: seg_[:f] *= np.linspace(0, 1, f); seg_[-f:] *= np.linspace(1, 0, f)
        segs.append((t, seg_))
        out.append(dict(i=i, text=text, t0=round(t + 0.05, 3), t1=round(t + len(seg_) / SR - 0.10, 3),
                        words=[dict(w=sw, t0=round(t + mapt(r0), 3), t1=round(t + mapt(r1), 3))
                               for (r0, r1), sw in zip(rel, text.split())]))
        t += len(seg_) / SR + gaps[i]
    vo = np.zeros(int((t + 1) * SR), np.float32)
    for t0, s_ in segs: vo[int(t0 * SR):int(t0 * SR) + len(s_)] += s_
    import soundfile as sf
    sf.write(f"{work}/vo.wav", vo[:int(t * SR)], SR)
    J = dict(dur=round(t, 3), voice=how, lines=out); json.dump(J, open(f"{work}/timing.json", "w"), indent=0)
    return J


# ================================================================== timing
class Timing:
    def __init__(s, tj, tail=0.75):
        s.L = tj["lines"]; s.tail = tail
    def S(s, i): return s.L[i]["t0"]
    def E(s, i): return s.L[i]["t1"]
    def WT(s, i, word, end=False, n=1):
        k = 0; wl = re.sub(r"[^\w]", "", word).lower()
        for w in s.L[i]["words"]:
            if re.sub(r"[^\w]", "", w["w"]).lower().startswith(wl):
                k += 1
                if k == n: return w["t1" if end else "t0"]
        raise SystemExit(f"anchor word '{word}' not found in line {i}: {s.L[i]['text']}")
    @property
    def END(s): return round(s.L[-1]["t1"] + s.tail, 2)
    def at(s, a, default=0.0):
        """anchor -> seconds. 12.5 | "L3" (start of line 3) | "L3e" (end) | "L3:word" | "L3:word#2" | "L3:word+0.2" | "END" | "END-2" """
        if a is None: return default
        if isinstance(a, (int, float)): return float(a)
        a = str(a).strip().replace(" ", "")
        m = re.match(r"^(?:L(\d+)(e?)(?::([^#+\-]+)(?:#(\d+))?)?|(END))([+-]\d+(?:\.\d+)?)?$", a)
        if not m: raise SystemExit(f"bad anchor {a} (use 12.5, L3, L3e, L3:word, L3:word#2, L3+0.4, END-2)")
        off = float(m.group(6) or 0)
        if m.group(5): return s.END + off
        i = int(m.group(1))
        if i >= len(s.L): raise SystemExit(f"anchor {a}: there are only {len(s.L)} lines (L0 to L{len(s.L) - 1})")
        if m.group(3): return s.WT(i, m.group(3), n=int(m.group(4) or 1)) + off
        return (s.E(i) if m.group(2) else s.S(i)) + off


# ================================================================== overlays
def hebrew_img(txt, sz, col=(255, 255, 255)):
    from PIL import Image, ImageDraw, ImageFont
    from bidi.algorithm import get_display
    txt = re.sub(r"[\u0591-\u05BD\u05BF\u05C1\u05C2\u05C4\u05C5\u05C7]", "", txt)          # on-screen Hebrew is always plain: nikud only goes to the voice (Noam 18 Dec)
    f = ImageFont.truetype(HEEBO, int(sz), layout_engine=ImageFont.Layout.BASIC); vis = get_display(txt)   # basic layout + bidi = right order everywhere
    w = int(f.getlength(vis)) + 20; h = int(sz * 1.5)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); ImageDraw.Draw(im).text((10, h / 2), vis, font=f, fill=tuple(col) + (255,), anchor="lm")
    return np.asarray(im)


def hebrew(cv, txt, cx, cy, sz=56, col=(255, 255, 255), a=1.0):
    if a > 0.01 and txt:
        im = hebrew_img(txt, sz, col); cv.image(im, cx, cy, 1.0, a)
        lay_img(im, *cv.c.user_to_device(cx, cy), 1.0, a, txt)


def screen_cards(S, T):
    """[(text, t0, t1, y, size)] from the lines' "screen" fields: each shows from its anchor until the next screen card"""
    cards = []
    for i, L in enumerate(S["lines"]):
        if L.get("screen"):
            cards.append([L["screen"], T.at(L.get("at"), T.S(i)), L.get("until"), L.get("screen_y"), L.get("screen_size")])
    out = []
    for j, c in enumerate(cards):
        t1 = T.at(c[2]) if c[2] else (cards[j + 1][1] if j + 1 < len(cards) else T.END - 0.6)
        out.append((c[0], c[1], t1, c[3], c[4]))
    return out


def draw_screen(cv, cards, t, y=270, sz=80):
    with LAY.role("title"):
        for txt, t0, t1, yy, ss in cards:
            a = win(t, t0 - 0.1, t1, 0.3, 0.3)
            if a > 0.01: WG.title(cv, txt.replace("|", " "), yy or y, a, ss or sz)


def draw_sources(cv, S, T, t, y=1488):
    if SAFE["on"]: y = 1290                          # safe layout: the source label always sits in its zone (1270 to 1310)
    with LAY.role("source"):
        _draw_sources(cv, S, T, t, y)


def _draw_sources(cv, S, T, t, y):
    for s in S["sources"]:
        t0 = T.at(s.get("at"), T.S(min(1, len(T.L) - 1))); t1 = T.at(s.get("until"), T.END - 0.6)
        a = win(t, t0, t1, 0.3, 0.3)
        if a > 0.01:
            WG.src(cv, f"{s['label']}, {s['year']}" if s.get("year") and str(s["year"]) not in s["label"] else s["label"], a, s.get("y", y))


def draw_end(cv, S, T, t):
    E = S.get("end") or {}
    if not E: return
    t0 = T.at(E.get("at"), T.S(len(T.L) - 2) if len(T.L) > 1 else T.END - 3); t1 = T.at(E.get("until"), T.END - 0.5)   # until: opt-in early exit (chart visible at the reveal)
    a = win(t, t0 - 0.1, t1, 0.35, 0.3)
    if a <= 0.01: return
    y = E.get("y", 900 if SAFE["on"] else 1010); px, pw, cx = (60, 860, SAFE["cx"]) if SAFE["on"] else (60, 960, 540)
    WG.panel(cv, px, y - 230, pw, 460, a)
    with LAY.role("end card"):
        if E.get("balance"): WG.title(cv, E["balance"], y - 90, a, 66)
        if E.get("cta"):
            ca = a * seg(t, t0 + 0.6, t0 + 1.0)
            tw = cv.tw(E["cta"].replace("*", ""), 60) + 90; tw = min(tw, pw - 20)
            cv.rrect(cx - tw / 2, y + 60, tw, 120, 60, SKY, ca)
            WG.title(cv, E["cta"], y + 120, ca, 60)


def sub_chunks(T, repl=None):
    CH = []
    for l in T.L:
        cur = []
        if l.get("subs") and sum(n for n, _ in l["subs"]) == len(l["words"]):      # hand-made chunks [[word count, text], ...]
            k = 0
            for n, txt in l["subs"]:
                CH.append([txt, l["words"][k]["t0"], l["words"][k + n - 1]["t1"]]); k += n
            continue
        for w in l["words"]:
            cur.append(w)
            if len(cur) >= 6 or re.search(r"[.,?!:;]$", w["w"]) and len(cur) >= 2:
                CH.append([" ".join(x["w"] for x in cur), cur[0]["t0"], cur[-1]["t1"]]); cur = []
        if cur: CH.append([" ".join(x["w"] for x in cur), cur[0]["t0"], cur[-1]["t1"]])
    for c in CH:
        c[0] = re.sub(r"[\"“”\u0591-\u05C7]", "", c[0]).rstrip(",;:")     # nikud written into a say line never shows in subtitles
        for a, b in (repl or {}).items(): c[0] = c[0].replace(a, b)
    for j in range(len(CH) - 1):
        CH[j][2] = min(CH[j + 1][1] - 0.02, CH[j][2] + 0.5) if CH[j + 1][1] - CH[j][2] < 0.5 else CH[j][2] + 0.25
    if CH: CH[-1][2] += 0.4
    return CH


def draw_subs(cv, CH, t, y=1612, sz=56):
    if SAFE["on"]: y = 1405                          # safe layout: subtitle band 1330 to 1480 (pill 1357 to 1453)
    with LAY.role("subtitle"):
        _draw_subs(cv, CH, t, y, sz)


def _draw_subs(cv, CH, t, y, sz):
    cx, mw = (SAFE["cx"], SAFE["w"]) if SAFE["on"] else (540, 1000)
    for txt, a, b in CH:
        if a - 0.05 <= t <= b:
            al = min(1, (t - (a - 0.05)) / 0.1) * min(1, (b - t) / 0.1 + 1e-4)
            if re.search(r"[֐-׿]", txt):      # Hebrew (or mixed) subtitle: Heebo + bidi, right to left
                s2 = sz; im = hebrew_img(txt, s2)
                while im.shape[1] > mw - 60 and s2 > 40: s2 -= 4; im = hebrew_img(txt, s2)
                w = min(mw, im.shape[1] + 56)
                cv.rrect(cx - w / 2, y - 48, w, 96, 28, "#0B1730", 0.82 * al, stroke=YEL, lw=2, sa=0.5 * al)
                cv.image(im, cx, y, 1.0, al); lay_img(im, cx, y, 1.0, al, txt); return
            w = min(mw, cv.tw(txt, sz) + 56)
            cv.rrect(cx - w / 2, y - 48, w, 96, 28, "#0B1730", 0.82 * al, stroke=YEL, lw=2, sa=0.5 * al)
            cv.text(txt, cx, y, sz, WHITE, al, maxw=mw - 40, shadow=False)
            return


def brand_bg():
    return BG.copy()


# ================================================================== audio
def bed(name, dur, lift=None):
    import music as MU
    if name.startswith("file:"):
        y = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-stream_loop", "-1", "-i", os.path.join(REPO, name[5:]), "-t", f"{dur:.3f}",
                                          "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"], check=True, capture_output=True).stdout, np.float32)
        return y.reshape(-1, 2).T.astype(np.float64)
    if name == "doc_piano": return MU.doc_music(dur)
    if name == "journey": return MU.music(dur)
    if name in ("bounce", "skip", "warm"): return MU.kit_music(dur, name)
    if name == "soft_piano": return MU.soft_piano(dur, lift_at=lift)
    raise SystemExit(f"unknown music bed {name} (doc_piano, journey, bounce, skip, warm, soft_piano, file:<repo path>)")


def lufs_of(x):
    o = subprocess.run(["ffmpeg", "-v", "info", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0", "-af", "ebur128", "-f", "null", "-"],
                       input=x.T.astype(np.float32).tobytes(), capture_output=True).stderr.decode()
    return float(o[o.rfind("I:"):].split()[1])


def _sfx_lib():
    rng = np.random.default_rng(3); tt = lambda d: np.arange(int(d * SR)) / SR
    def tick(): x = tt(0.03); return np.sin(2 * np.pi * 1800 * x) * np.exp(-x * 220)
    def pop(): x = tt(0.14); return np.sin(2 * np.pi * (500 + 900 * x * 6) * x) * np.exp(-x * 30)
    def whoosh(d=0.6, f0=300, f1=2400):
        x = tt(d); ph = 2 * np.pi * np.cumsum(f0 + (f1 - f0) * (x / d) ** 2) / SR
        return (rng.standard_normal(len(x)) * 0.35 + np.sin(ph) * 0.2) * np.sin(np.pi * x / d) ** 1.5
    def thud(): x = tt(0.35); y = np.sin(2 * np.pi * 70 * x) * np.exp(-x * 16); return y / np.abs(y).max()
    def ding(): x = tt(0.6); return (np.sin(2 * np.pi * 1320 * x) + 0.5 * np.sin(2 * np.pi * 1980 * x)) * np.exp(-x * 7)
    def buzz(): x = tt(0.25); return np.sign(np.sin(2 * np.pi * 110 * x)) * 0.5 * np.exp(-x * 9)
    def check(): x = tt(0.18); return np.sin(2 * np.pi * (880 + 600 * x / 0.18) * x) * np.exp(-x * 18)
    return dict(tick=tick, pop=pop, whoosh=whoosh, thud=thud, ding=ding, buzz=buzz, check=check)


def build_mix(S, T, work, events=(), vo_path=None, dur=None, speech=None):
    """vo + bed (-16 LUFS, ducked 9 dB under speech) + SFX -> work/mix.m4a at spec music.lufs (default -16 LUFS, TP -1.5)"""
    import soundfile as sf
    M = S.get("music") or {}; M = {"bed": M} if isinstance(M, str) else M
    T_ = dur or T.END; n = int(T_ * SR)
    if vo_path or T is not None:
        vo, sr = sf.read(vo_path or f"{work}/vo.wav"); vo = np.pad(vo, (0, max(0, n - len(vo))))[:n]
    else: vo = np.zeros(n)
    b = bed(M.get("bed", "doc_piano"), T_ + 0.6, M.get("_lift"))[:, :n]
    b = np.pad(b, ((0, 0), (0, max(0, n - b.shape[1]))))
    b *= 10 ** ((M.get("bed_lufs", -16) - lufs_of(b)) / 20)
    m = np.zeros(n)
    for a0, a1 in (speech if speech is not None else [(l["t0"], l["t1"]) for l in T.L]):
        m[max(0, int((a0 - 0.08) * SR)):int((a1 + 0.12) * SR)] = 1
    k = int(0.12 * SR); m = np.convolve(m, np.ones(k) / k, "same"); b *= (10 ** (-M.get("duck_db", 9) * m / 20))[None]
    if T is not None:   # music.mute [{at, until, fade, db}]: bed faded out for a window (e.g. a solemn beat), opt-in
        tt = np.arange(n) / SR
        for w_ in M.get("mute") or []:
            a0, a1, f_ = T.at(w_["at"]), T.at(w_["until"]), float(w_.get("fade", 0.4)); fl = 10 ** (float(w_.get("db", -60)) / 20)
            g_ = np.clip((tt - (a0 - f_)) / f_, 0, 1) * np.clip(((a1 + f_) - tt) / f_, 0, 1)
            b *= (1 - (1 - fl) * g_)[None]
    sfx = np.zeros(n); K = _sfx_lib()
    for ev in events:
        t0, kind = ev[0], ev[1]; db = ev[2] if len(ev) > 2 else -24
        if kind == "roll":
            for tt_ in np.arange(t0, ev[2], 0.045):
                y = K["tick"](); i = int(tt_ * SR); j = min(n, i + len(y))
                if 0 <= i < n: sfx[i:j] += y[:j - i] * 10 ** (-36 / 20)
            continue
        y = K[kind](); i = int(t0 * SR); j = min(n, i + len(y))
        if 0 <= i < n: sfx[i:j] += y[:j - i] * 10 ** (db / 20)
    x = np.stack([vo, vo]) + b + np.stack([sfx, sfx])
    return loudnorm(x, f"{work}/mix.m4a", M.get("lufs", -16))


def loudnorm(x, out, target=-16, tp=-1.5):
    raw = x.T.astype(np.float32).tobytes()
    meas = subprocess.run(["ffmpeg", "-v", "info", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0", "-af",
                           f"loudnorm=I={target}:TP={tp - 0.7}:LRA=11:print_format=json", "-f", "null", "-"], input=raw, capture_output=True).stderr.decode()
    J = json.loads(meas[meas.rfind("{"):meas.rfind("}") + 1])
    af = (f"loudnorm=I={target}:TP={tp - 0.7}:LRA=11:measured_I={J['input_i']}:measured_TP={J['input_tp']}:measured_LRA={J['input_lra']}:"
          f"measured_thresh={J['input_thresh']}:offset={J['target_offset']}:linear=true,aresample=48000")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "pipe:0", "-af", af,
                    "-c:a", "aac", "-b:a", "192k", "-ar", "48000", out], input=raw, check=True)
    return measure(out)


def measure(path):
    o = subprocess.run(["ffmpeg", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
    I = [l for l in o.splitlines() if l.strip().startswith("I:")]; P = [l for l in o.splitlines() if l.strip().startswith("Peak:")]
    return dict(lufs=float(I[-1].split()[1]) if I else None, true_peak=float(P[-1].split()[1]) if P else None)


# ================================================================== video
_FR = [None]


def _one(i): return _FR[0](i / FPS).tobytes()


class LayoutOnly(Exception):
    """raised by encode() when LAYOUT_ONLY=1: the layout pass ran, no video was made"""


def _lay_one(t):
    LAY.on = True; LAY.items = []; LAY.grp = None; LAY.roles = ["text"]
    try: _LF[0](t)
    finally: LAY.on = False
    return LAY.items


_LF = [None]


def layout_pass(frame, dur, step=0.25):
    """samples every `step` s: every text element's box (role, text, alpha) -> out/<id>.layout.json, the check
    (templates/core/layout_check.py) and previews/<id>_igmask.jpg (8 busiest frames with Instagram's UI drawn on top)"""
    import multiprocessing as mp, layout_check as LC
    S = CUR.get("S")
    if not S or os.environ.get("LAYOUT", "1") == "0": return None
    sid = S["id"]; ts = [round(x, 2) for x in np.arange(0.0, max(0.25, dur - 0.05), step)]
    _LF[0] = frame
    try:
        with mp.get_context("fork").Pool(os.cpu_count()) as P: items = P.map(_lay_one, ts, chunksize=4)
    except Exception as e:                 # no fork (or a worker died): sequential
        log("layout pass: pool failed, sequential:", str(e)[:120]); items = [_lay_one(t) for t in ts]
    enforce = bool(SAFE["on"] or (S.get("layout") or {}).get("enforce"))
    J = dict(id=sid, template=S.get("template"), dur=round(dur, 3), step=step, time_base="body (video time minus opener)" if S.get("opener") else "video",
             usable=dict(x0=SAFE["x0"], x1=SAFE["x1"], y0=SAFE["y0"], y1=SAFE["y1"]), safe_layout=SAFE["on"], enforce=enforce,
             samples=[dict(t=t, items=it) for t, it in zip(ts, items)])
    R = LC.check(J); J["result"] = R
    os.makedirs(os.path.join(REPO, "out"), exist_ok=True); os.makedirs(os.path.join(REPO, "previews"), exist_ok=True)
    json.dump(J, open(os.path.join(REPO, "out", f"{sid}.layout.json"), "w"), separators=(",", ":"), ensure_ascii=False)
    pick = LC.pick_times(J, 8)
    LC.igmask_sheet([(t, frame(t)) for t in pick], J, os.path.join(REPO, "previews", f"{sid}_igmask.jpg"))
    log(f"layout: {R['result'].upper()} ({len(R['violations'])} violation spans, enforced={enforce})")
    for v in R["violations"][:40]: log("  layout:", v["msg"])
    for w_ in R.get("warnings", []): log("  layout warning:", w_)
    CUR["layout"] = dict(result=R["result"], enforced=enforce, violations=[v["msg"] for v in R["violations"]], warnings=R.get("warnings", []),
                         file=f"out/{sid}.layout.json", igmask=f"previews/{sid}_igmask.jpg")
    if os.environ.get("LAYOUT_ONLY") == "1": raise LayoutOnly(sid)
    return CUR["layout"]


def encode(frame, dur, audio, out, loop=True, crf=18):
    """frame(t) -> BGR uint8 (H, W, 3). Rendered in parallel (fork), muxed with audio. loop: last 0.5 s dissolves into frame 0."""
    import multiprocessing as mp
    layout_pass(frame, dur)
    f0 = frame(0.0).astype(np.float32)
    def fr(t):
        img = frame(t)
        if loop and t > dur - 0.5:
            u = ease((t - (dur - 0.5)) / 0.5); img = (img.astype(np.float32) * (1 - u) + f0 * u).astype(np.uint8)
        return img
    _FR[0] = fr; nfr = int(round(dur * FPS))
    sil = out + ".silent.mp4"
    pr = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", sil], stdin=subprocess.PIPE)
    ctx = mp.get_context("fork")
    with ctx.Pool(os.cpu_count()) as P:
        for i, b in enumerate(P.imap(_one, range(nfr), chunksize=6)):
            pr.stdin.write(b)
            if i % 300 == 0: log(f"frame {i}/{nfr}")
    pr.stdin.close(); assert pr.wait() == 0
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", sil]
    cmd += (["-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "copy"] if audio else [])
    subprocess.run(cmd + ["-c:v", "copy", "-shortest", "-movflags", "+faststart", out], check=True); os.remove(sil)


def dur_of(p):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p], capture_output=True, text=True).stdout)


def wrap_opener(body, S, out, cam, hook_y=930, work="."):
    """map_open.py motion opener (globe or paper map, hook on screen from frame 0) in front of the body; the body's audio
    starts on the zoom (z0), the body's last 0.5 s dissolves into the opener's frame 0 (circular). Logic of fix_1109/rmk/op_wrap_p.py."""
    O = S.get("opener") or {}; style = O.get("style", "globe_spin_whip"); T = float(O.get("dur", 2.4))
    z0 = (0.5 if style == "globe_unpeel" else 0.625) * T; d = T - z0
    MO = os.path.join(TPL, "opener", "map_open.py"); tmp = tempfile.mkdtemp(prefix="opw_", dir=work)
    common = ["--style", style, "--cam=" + ",".join(str(x) for x in cam) + ",960", "--hook", S["_hook"], "--hook-y", str(hook_y),
              "--hook-s", "1.0", "--dur", str(T)] + (["--plain"] if O.get("plain", True) else [])
    subprocess.run([sys.executable, MO, *common, "--snaps", "0", "--out", f"{tmp}/op.mp4"], check=True); op0 = f"{tmp}/op_0.00.png"
    L = dur_of(body) - d; bod = f"{tmp}/body.mp4"
    fc = (f"[0:v]setpts=PTS-STARTPTS,format=yuv420p[b];[1:v]scale=1080:1920,format=rgba,fade=in:st={L - 0.5:.3f}:d=0.5:alpha=1[o];"
          f"[b][o]overlay=shortest=1:format=auto,format=yuv420p[v]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{d:.4f}", "-i", body, "-loop", "1", "-framerate", "30", "-t", f"{L:.3f}", "-i", op0,
                    "-filter_complex", fc, "-map", "[v]", "-an", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-t", f"{L:.3f}", bod], check=True)
    subprocess.run([sys.executable, MO, *common, "--reel", bod, "--out", f"{tmp}/joined.mp4"], check=True)
    tot = dur_of(f"{tmp}/joined.mp4"); ms = int(round(z0 * 1000))
    fc = (f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo[s];[1:a]aformat=sample_rates=48000:channel_layouts=stereo,adelay={ms}|{ms}[r];"
          f"[s][r]amix=inputs=2:normalize=0:duration=first,atrim=0:{tot:.3f}[a]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{tmp}/joined.mp4", "-i", body, "-filter_complex", fc, "-map", "0:v", "-map", "[a]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return dict(style=style, opener_s=T, narration_starts=round(z0, 3))


def grab(path, t, scale=None):
    vf = ["-vf", f"scale={scale}:-2"] if scale else []
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0, t):.3f}", "-i", path, "-frames:v", "1", *vf, "-f", "image2pipe", "-vcodec", "png", "-"],
                       capture_output=True, check=True).stdout
    return cv2.imdecode(np.frombuffer(r, np.uint8), cv2.IMREAD_COLOR)


def cover(S, final, out_jpg):
    """1080x1920: one strong visual (a reel frame, blurred and darkened, or the brand gradient), the hook in huge text inside
    the centre 1080x1440 grid-safe area (y 240 to 1680), optional big number. No faces: pick a frame without people (cover.t)."""
    C = S.get("cover") or {}; d = dur_of(final)
    if C.get("style") == "v2":                # magazine cover system (16 Dec 2026): templates/cover_v2.py
        import cover_v2
        return cover_v2.make(S, final, out_jpg, None if C.get("photo") else grab(final, float(C.get("t", d * 0.6))))
    if (C.get("theme") or S.get("theme")) == "light":       # light theme (people_stock pop_stock_4000): pale frame, ink hook
        bg = grab(final, float(C.get("t", d * 0.6))).astype(np.float32)
        bg = cv2.GaussianBlur(bg, (0, 0), C.get("blur", 18)) * 0.35 + np.array([248, 251, 251], np.float32) * 0.65
        cv_out = bg.copy()
        img = HK.make(wrap_hook(C.get("text") or S.get("hook", "")), size=int(C.get("size", 150)), maxw=960, col=(0x14, 0x21, 0x3D), gold=(0x8A, 0x61, 0x00))
        cv_out = HK.paste(cv_out, img, 540, C.get("y") or 960, 1.0, 1.0, halo="light")
        cv = Canvas(cv_out)
        if C.get("label"): cv.text(C["label"], 540, 1560, 52, "#4A5B78", 1.0, bold=False, maxw=960, shadow=False)
        cv2.imwrite(out_jpg, cv.out(), [cv2.IMWRITE_JPEG_QUALITY, 90]); return
    if S.get("_cover_bg"):                    # a clean frame a template wrote (pun_sequence: cover.bg "scene")
        bg = cv2.imread(S["_cover_bg"]).astype(np.float32) * C.get("dim", 0.75)
    elif C.get("bg", "frame") == "frame":
        bg = grab(final, float(C.get("t", d * 0.6))).astype(np.float32)
        bg = cv2.GaussianBlur(bg, (0, 0), C.get("blur", 18)) * 0.42
    else: bg = BG.copy()
    y = np.arange(H, dtype=np.float32)[:, None, None] / H
    bg = bg * (1 - 0.35 * np.clip(1 - np.abs(y - 0.5) * 2.2, 0, 1)) + np.array(SKIN.get("cover_tint") or [97, 50, 22], np.float32) * 0.35 * np.clip(1 - np.abs(y - 0.5) * 2.2, 0, 1)
    cv = Canvas(bg)
    cv.rrect(0, 240, 1080, 1440, 0, None)
    cv_out = cv.out().astype(np.float32)
    text = wrap_hook(C.get("text") or S.get("hook", ""))
    img = HK.make(text, size=int(C.get("size", 150)), maxw=960)
    yc = C.get("y") or (960 if not C.get("big") else 1180)
    cv_out = HK.paste(cv_out, img, 540, yc, 1.0, 1.0)
    cv = Canvas(cv_out)
    if C.get("big"): cv.text(C["big"], 540, 640, 300, YEL, 1.0, maxw=960)
    if C.get("label"): cv.text(C["label"], 540, 1560, 52, "#C9D6EA", 1.0, bold=False, maxw=960)
    cv2.imwrite(out_jpg, cv.out(), [cv2.IMWRITE_JPEG_QUALITY, 90])


def finish(S, final, extra):
    """outputs in the repo: out/<id>.mp4 (already), covers/<id>_cover.jpg, previews/<id>_540.mp4, out/frames/<id>_*.jpg, out/<id>.report.json"""
    sid = S["id"]
    for d_ in ("covers", "previews", "out/frames"): os.makedirs(os.path.join(REPO, d_), exist_ok=True)
    cover(S, final, os.path.join(REPO, "covers", f"{sid}_cover.jpg"))
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", final, "-vf", "scale=540:-2", "-c:v", "libx264", "-crf", "28", "-preset", "veryfast",
                    "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", os.path.join(REPO, "previews", f"{sid}_540.mp4")], check=True)
    d = dur_of(final); frames = {}
    for lab, t in (("0", 0.0), ("1", 1.0), ("3", 3.0), ("last", d - 0.15)):
        p = f"out/frames/{sid}_{lab}.jpg"; cv2.imwrite(os.path.join(REPO, p), grab(final, t, 540), [cv2.IMWRITE_JPEG_QUALITY, 85]); frames[lab] = p
    rep = dict(id=sid, account=S.get("account"), template=S.get("template"), hook=S.get("hook"), duration=round(d, 2),
               audio=measure(final), outputs=dict(mp4=f"out/{sid}.mp4", cover=f"covers/{sid}_cover.jpg", preview=f"previews/{sid}_540.mp4"),
               frames=frames, caption_en=S.get("caption_en"), caption_he=S.get("caption_he"), hashtags=S.get("hashtags"),
               sources=S.get("sources"), transcript=None, status="rendered, not posted")
    if CUR.get("layout"): rep["layout"] = CUR["layout"]
    rep.update(extra)
    json.dump(rep, open(os.path.join(REPO, "out", f"{sid}.report.json"), "w"), indent=1, ensure_ascii=False)
    return rep


def workdir(S):
    w = os.path.join(tempfile.gettempdir(), "tpl_" + S["id"]); os.makedirs(w, exist_ok=True); return w


def snaps(frame, work):
    """local check: TPL_SNAPS=0,3,10 renders those frames to <work>/snaps.png instead of a video"""
    ts = [float(x) for x in os.environ["TPL_SNAPS"].split(",")]
    tiles = [cv2.resize(frame(t), (360, 640), interpolation=cv2.INTER_AREA) for t in ts]
    p = f"{work}/snaps.png"; cv2.imwrite(p, np.hstack(tiles)); print("snaps", p); return {"snaps": p}


def paste_hook(out, hook_img, t, t_end, y=930, scale=1.0, halo="dark"):
    """hook card from frame 0 (pops 0.94 -> 1 in 0.2 s), fades out 0.15 to 0.55 s after t_end; halo "light" on light themes"""
    a = 1 - seg(t, t_end + 0.15, t_end + 0.55)
    if a <= 0.01: return out
    pop = 0.94 + 0.06 * eout(t / 0.2)
    lay_img(hook_img, CXS(), y, scale * pop, a, "hook", role="hook")
    return HK.paste(out, hook_img, CXS(), y, scale * pop, a, halo=halo)


def hook_make(S, **kw):
    """the hook card image; in the safe layout it fits the usable width (860 px)"""
    if SAFE["on"]: kw.setdefault("maxw", SAFE["w"])
    return HK.make(S["_hook"], **kw)


def bars_moving_bg(t, speed=18.0):
    """brand gradient with a slowly drifting sky grid (motion from frame 0)"""
    b = BG.copy(); off = int(t * speed) % 120
    g = np.zeros((H, W), np.float32); g[:, (np.arange(W) + off) % 120 == 0] = 1; g[(np.arange(H) + off) % 120 == 0, :] = 1
    return b + g[..., None] * np.array([221, 164, 69], np.float32)[None, None] * 0.07
