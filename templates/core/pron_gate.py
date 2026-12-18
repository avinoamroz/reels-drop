"""templates/core/pron_gate.py: the pronunciation GATE (Noam, 18 Dec 2026).

Rules written as guidance did not stop mispronunciations (Michael said "kha", El said "en", Gabriel and Daniel lost the
final L, "debunk" stressed on the D, ACLED read "Akl"), and Cartesia is random: the same text is right in 1 or 2 takes
of 3. So the check is code, and a word that still fails turns the render red. How to add a word: templates/PRONUNCIATION.md.

  1. lexicon   templates/pron_lexicon.json: per word and voice the display text, the exact TTS text, the voice, the
               target IPA, the status (approved / unknown / avoid) and optional rules (has, not, ends, stress, min).
               Words the scan meets that are not in it are auto-added as "unknown" to voice/golden/<slug>.json.
  2. scan      every TTS line: Hebrew words, proper nouns (capitalised, not a sentence-initial dictionary word),
               acronyms, non-dictionary words and every lexicon word are RISKY. scan() needs no model.
  3. takes     a line with risky words is voiced on its own, up to 5 takes (PRON_TAKES); every risky word is cut by
               Cartesia's word timestamps and run through the phoneme recogniser (facebook/wav2vec2-xlsr-53-espeak-cv-ft,
               the same model as phon.yml); the first take where all of them pass wins (else the best take). A word that
               passes and has no golden clip yet becomes voice/golden/<slug>.wav. A word that fails in every take gets its
               golden clip spliced in (8 ms crossfades). English words with no target fall back to ASR (whisper small.en).
  4. final     after the render, every risky word is cut from the final voice track (vo.wav) and checked again
               -> out/<id>.pron.json; python pron_gate.py final exits 1 (CI red) if any still fails.
  5. sheet     out/<id>.pron.mp3: every risky word as spoken in the final reel (about 1 s each, a short beep between).
               INTERNAL QA FILE ONLY: Noam does not listen to it and is never asked to (18 Dec 2026). The gate decides.
  Hebrew: every Hebrew word sent to a voice is vocalised automatically first (core/pron.py vocalise(), Dicta Nakdan
  API, else the open Dicta model; lexicon overrides on top; the render stops if no nakdan answers). The vocalised
  text goes into out/<id>.pron.json "vocalised" and the report's "pron_gate". On-screen Hebrew stays plain.

  python3 templates/core/pron_gate.py scan specs/<id>.json      risky words + targets (no model, no TTS)
  python3 templates/core/pron_gate.py final specs/<id>.json     after a render: pron.json + pron.mp3, exit 1 on a fail
  python3 templates/core/pron_gate.py list [unknown]            the lexicon (+ auto-added words) with golden status
  python3 templates/core/pron_gate.py ipa "<ipa a>" "<ipa b>"    compare two IPA strings (score + rule check)
Spec switches: "pron_gate": {"off": true} (no gate, logged), "pron_gate": {"waive": ["word", ...]} (listed words are
reported but never fail; use only after Noam listened), "pron_gate": {"takes": 3}."""
import os, re, json, glob, subprocess, unicodedata, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TPL = os.path.dirname(HERE); REPO = os.path.dirname(TPL)
LEX_PATH = os.path.join(TPL, "pron_lexicon.json")
GOLD = os.path.join(REPO, "voice", "golden")
WORDS_PATH = os.path.join(TPL, "data", "en_words.txt")
MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
VERSION = "gate1"
HEB = re.compile(r"[\u0590-\u05FF]")
NIKUD = re.compile(r"[\u0591-\u05C7]")
MAX_TAKES = int(os.environ.get("PRON_TAKES", "5"))
IN_CI = os.environ.get("CI", "").lower() == "true" or os.environ.get("GITHUB_ACTIONS") == "true"


def log(*a): print(f"[{time.strftime('%H:%M:%S')}] gate:", *a, flush=True)


# ================================================================== lexicon
HE_TR = {"א": "a", "ב": "b", "ג": "g", "ד": "d", "ה": "h", "ו": "v", "ז": "z", "ח": "ch", "ט": "t", "י": "y", "כ": "k", "ך": "k",
         "ל": "l", "מ": "m", "ם": "m", "נ": "n", "ן": "n", "ס": "s", "ע": "e", "פ": "p", "ף": "p", "צ": "ts", "ץ": "ts", "ק": "q",
         "ר": "r", "ש": "sh", "ת": "t", "'": "", "׳": ""}


def bare(w):
    """match form: no nikud, no punctuation, lower case, straight apostrophes"""
    w = NIKUD.sub("", unicodedata.normalize("NFC", w)).replace("’", "'").replace("׳", "'")
    w = re.sub(r"^[^\w\u0590-\u05FF]+|[^\w\u0590-\u05FF']+$", "", w)
    return w.strip("'").lower()


def slug(word, voice="en"):
    b = bare(word)
    if HEB.search(b): s = "he_" + "".join(HE_TR.get(c, "") for c in b)
    else: s = re.sub(r"[^a-z0-9]+", "_", unicodedata.normalize("NFKD", b).encode("ascii", "ignore").decode()).strip("_") or "w"
    if HEB.search(b) and voice == "en": s += "__en"          # a Hebrew word said by the English voice
    if not HEB.search(b) and voice == "he": s += "__he"
    return s


_LEX = {}


def lexicon(reload=False):
    """{slug: entry} from templates/pron_lexicon.json + auto-added voice/golden/<slug>.json (status unknown) + index"""
    if _LEX and not reload: return _LEX
    J = json.load(open(LEX_PATH, encoding="utf-8")) if os.path.exists(LEX_PATH) else {"words": {}}
    W = {k: dict(v, slug=k) for k, v in J.get("words", {}).items()}
    for p in sorted(glob.glob(os.path.join(GOLD, "*.json"))):
        try: g = json.load(open(p, encoding="utf-8"))
        except Exception: continue
        k = os.path.basename(p)[:-5]
        if k in W: W[k]["golden"] = g.get("golden") or W[k].get("golden")
        elif g.get("entry"): W[k] = dict(g["entry"], slug=k, golden=g.get("golden"), auto=True)
    idx = {}
    for k, e in W.items():
        for m in e.get("match", [e.get("display", k)]): idx.setdefault((bare(m), e.get("voice", "en")), []).append(e)
    _LEX.clear(); _LEX.update(words=W, idx=idx, safe=set(J.get("_safe", [])))
    return _LEX


def lookup(word, voice, prev="", nxt=""):
    for e in lexicon()["idx"].get((bare(word), voice), []):
        c = e.get("context") or {}
        if c.get("prev") and prev not in c["prev"]: continue
        if c.get("next") and nxt not in c["next"]: continue
        return e
    return None


_DICT = None


def dictionary():
    global _DICT
    if _DICT is None:
        _DICT = set()
        if os.path.exists(WORDS_PATH):
            _DICT = {l.strip() for l in open(WORDS_PATH, encoding="utf-8") if l.strip() and not l.startswith("#")}
    return _DICT


# ================================================================== IPA
def he_ipa(v):
    """vowelised Hebrew -> rough modern Israeli IPA (no stress). None if the word has no nikud at all."""
    v = unicodedata.normalize("NFD", v)
    if not NIKUD.search(v): return None
    groups, cur = [], None
    for ch in v:
        if "\u05D0" <= ch <= "\u05EA" or ch in "'׳": 
            if ch in "'׳":
                if cur: cur[1].add("geresh")
                continue
            cur = [ch, set()]; groups.append(cur)
        elif cur is not None: cur[1].add(ch)
    out = []
    for i, (c, m) in enumerate(groups):
        dag = "\u05BC" in m; last = i == len(groups) - 1
        vow = ""
        if m & {"\u05B7", "\u05B8", "\u05B2", "\u05B3"}: vow = "a"
        elif m & {"\u05B6", "\u05B5", "\u05B1"}: vow = "e"
        elif "\u05B4" in m: vow = "i"
        elif "\u05B9" in m or "\u05BA" in m: vow = "o"
        elif "\u05BB" in m: vow = "u"
        if c == "ו":
            if "\u05B9" in m and not vow.startswith("v"): out.append("o"); continue
            if dag and not vow: out.append("u"); continue
            out.append("v" + vow); continue
        if c == "י" and not vow and out and out[-1].endswith(("i", "e")) and not dag: continue      # mater lectionis
        if c in "אע": out.append(vow); continue
        if c == "ה" and last and not dag and not vow: continue
        cons = {"ב": "b" if dag else "v", "ג": "g", "ד": "d", "ה": "h", "ז": "z", "ח": "χ", "ט": "t", "י": "j",
                "כ": "k" if dag else "χ", "ך": "χ", "ל": "l", "מ": "m", "ם": "m", "נ": "n", "ן": "n", "ס": "s",
                "פ": "p" if dag else "f", "ף": "f", "צ": "ts", "ץ": "ts", "ק": "k", "ר": "ʁ", "ת": "t",
                "ש": "s" if "\u05C2" in m else "ʃ"}.get(c, "")
        if "geresh" in m: cons = {"צ": "tʃ", "ץ": "tʃ", "ג": "dʒ", "ז": "ʒ"}.get(c, cons)
        out.append(cons + vow)
    return "".join(out) or None


def espeak_ipa(word):
    """English g2p for words with no lexicon target (espeak-ng, en-us). None if espeak-ng is missing."""
    try:
        r = subprocess.run(["espeak-ng", "-q", "--ipa", "-v", "en-us", word], capture_output=True, text=True, timeout=20)
        s = re.sub(r"\s+", "", r.stdout.strip())
        return s or None
    except Exception:
        return None


MULTI = {"tʃ": "ʧ", "dʒ": "ʤ", "ts": "ʦ", "eɪ": "e", "oʊ": "o", "əʊ": "o", "aɪ": "aɪ", "aʊ": "aʊ", "ɔɪ": "ɔɪ"}


def norm_ipa(s):
    """IPA -> list of phonemes for comparison: stress and length marks out, r-sounds as r, affricates as one symbol,
    ɚ/ɝ as ər, glottal stop out (the recogniser rarely writes it)"""
    if not s: return []
    s = unicodedata.normalize("NFD", s.replace("|", "").replace(" ", ""))
    s = re.sub(r"[ˈˌːˑ\u0361\u035C\u0329\u032F\u0303ʰʲʷ̃.\-_]", "", s)
    s = s.replace("ɚ", "ər").replace("ɝ", "ər").replace("ɜ", "ə").replace("ʔ", "").replace("ɡ", "g").replace("ɫ", "l")
    s = re.sub(r"[ɹʁɾʀr]", "r", s).replace("x", "χ")
    out, i = [], 0
    while i < len(s):
        two = s[i:i + 2]
        if two in ("tʃ", "dʒ", "ts"): out.append(MULTI[two]); i += 2; continue
        if two in ("eɪ", "oʊ", "əʊ"): out.append(MULTI[two]); i += 2; continue
        out.append(s[i]); i += 1
    return [c for c in out if c.strip()]


VOW = set("aeiouɑɒæɐʌəɛɪɔʊyøœɤɯɨʉ")
NEAR = [set("iɪje"), set("eɛæɪ"), set("aɑɒʌɐəæ"), set("oɔʊuɒ"), set("uʊw"), set("pb"), set("td"), set("kg"), set("fv"), set("sz"),
        set("ʃʒ"), set("θðt"), set("ʧʤʃ"), set("χh"), set("nŋm"), set("lr"), set("ʦs")]


def sub_cost(a, b):
    if a == b: return 0.0
    for g in NEAR:
        if a in g and b in g: return 0.4
    if a in VOW and b in VOW: return 0.7
    return 1.0


def align(T, Hh):
    """semi-global alignment: the whole target against any part of the heard string (neighbour words bleed into the
    cut, so leading and trailing heard phonemes are free) -> (cost, heard segment)"""
    n, m = len(T), len(Hh)
    if n == 0: return 0.0, []
    D = np.zeros((n + 1, m + 1)); D[1:, 0] = np.arange(1, n + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j - 1] + sub_cost(T[i - 1], Hh[j - 1]), D[i - 1, j] + 1.0, D[i, j - 1] + 0.9)
    j_end = int(np.argmin(D[n])); cost = float(D[n, j_end])
    i, j = n, j_end                                         # trace back for the heard segment
    while i > 0 and j > 0:
        if abs(D[i, j] - (D[i - 1, j - 1] + sub_cost(T[i - 1], Hh[j - 1]))) < 1e-9: i -= 1; j -= 1
        elif abs(D[i, j] - (D[i - 1, j] + 1.0)) < 1e-9: i -= 1
        else: j -= 1
    return cost, Hh[j:j_end]


def judge(target, heard, e=None, auto=False):
    """target IPA vs heard IPA (+ the entry's rules) -> dict(score, pass, seg, why)"""
    e = e or {}; T = norm_ipa(target); Hh = norm_ipa(heard)
    if not T: return dict(score=None, ok=None, seg="", why=["no target IPA"])
    if not Hh: return dict(score=0.0, ok=False, seg="", why=["nothing heard"])
    cost, seg = align(T, Hh); sc = max(0.0, 1 - cost / len(T)); S = "".join(seg); why = []
    mn = float(e.get("min", 0.5 if auto else 0.6))
    if sc < mn: why.append(f"score {sc:.2f} < {mn}")
    for rx in e.get("has", []):
        if not re.search(rx, S): why.append(f"missing /{rx}/")
    for rx in e.get("not", []):
        if re.search(rx, S): why.append(f"heard forbidden /{rx}/")
    if e.get("ends") and not re.search(f"({e['ends']})$", S[-3:] if len(S) > 3 else S): why.append(f"ending not /{e['ends']}/")
    return dict(score=round(sc, 3), ok=not why, seg=S, why=why)


# ================================================================== phoneme recogniser
class Phon:
    _m = None

    @classmethod
    def ready(cls):
        if cls._m is None:
            try:
                import torch
                from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
                P = Wav2Vec2Processor.from_pretrained(MODEL); M = Wav2Vec2ForCTC.from_pretrained(MODEL).eval()
                torch.set_num_threads(max(1, os.cpu_count() or 2)); cls._m = (P, M, torch)
            except Exception as ex:
                cls._m = False; log(f"phoneme model unavailable ({str(ex)[:160]})")
        return bool(cls._m)

    @classmethod
    def run(cls, x):
        """16 kHz float mono -> (ipa string with spaces, frame tokens, frame rms) ; 20 ms frames"""
        P, M, torch = cls._m
        if len(x) < 1600: x = np.pad(x, (0, 1600 - len(x)))
        with torch.no_grad():
            lg = M(P(x, sampling_rate=16000, return_tensors="pt").input_values).logits[0]
        ids = torch.argmax(lg, -1).tolist()
        toks = [P.tokenizer.convert_ids_to_tokens(i) for i in ids]
        txt = P.batch_decode(torch.argmax(lg, -1)[None])[0]
        hop = len(x) / max(1, len(ids))
        rms = [float(np.sqrt(np.mean(x[int(k * hop):int((k + 1) * hop)] ** 2) + 1e-12)) for k in range(len(ids))]
        return txt, toks, rms


def stress_check(target, toks, rms, seg):
    """rough stress test: the stressed target vowel must be the most prominent vowel heard (duration x loudness of each
    CTC vowel run). -> (ok or None if it cannot tell, note)"""
    pad = {"<pad>", "<s>", "</s>", "|", "<unk>"}
    runs, cur = [], None                                   # (phoneme, frames list) per emitted token
    for k, t in enumerate(toks):
        if t in pad:
            if cur: cur[1].append(k)
            continue
        if cur and cur[0] == t and cur[1][-1] == k - 1: cur[1].append(k); continue
        cur = [t, [k]]; runs.append(cur)
    vr = [(p, fr) for p, fr in runs if any(c in VOW for c in norm_ipa(p))]
    tv2 = []                                               # target syllable nuclei (adjacent vowels = one), stressed flag
    st, last_v = False, False
    for ch in unicodedata.normalize("NFD", target.replace("|", "")):
        if ch == "ˈ": st = True; continue
        if ch in "ːˌ": continue
        if ch in VOW:
            if last_v: tv2[-1] = tv2[-1] or st
            else: tv2.append(st)
            st = False; last_v = True
        else: last_v = False
    if True not in tv2: return None, "no stress mark in target"
    if len(vr) < 2: return None, "fewer than 2 vowels heard"
    prom = [len(fr) * np.mean([rms[k] for k in fr]) for _, fr in vr]
    want = tv2.index(True)
    if len(vr) != len(tv2):
        want = min(len(vr) - 1, int(round(want * (len(vr) - 1) / max(1, len(tv2) - 1))))
    best = int(np.argmax(prom)); ratio = prom[want] / max(1e-9, max(p for i, p in enumerate(prom) if i != want))
    return (best == want or ratio > 0.85), f"stressed vowel prominence ratio {ratio:.2f} (vowel {want + 1} of {len(vr)})"


_WH = {}


def asr_word(x, word):
    """ASR fallback for an English word with no target: does whisper small.en hear the word in the cut?"""
    try:
        from faster_whisper import WhisperModel
        if "m" not in _WH: _WH["m"] = WhisperModel("small.en", device="cpu", compute_type="int8")
        segs, _ = _WH["m"].transcribe(x.astype(np.float32), language="en", beam_size=5, condition_on_previous_text=False)
        got = " ".join(s.text for s in segs)
        return bare(word) in [bare(t) for t in got.split()], got.strip()
    except Exception as ex:
        return None, f"asr error {str(ex)[:80]}"


def to16k(y, sr):
    if sr == 16000: return y.astype(np.float32)
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(int(sr), 16000)
    return resample_poly(y.astype(np.float64), 16000 // g, int(sr) // g).astype(np.float32)


def check_cut(x16, occ):
    """phoneme check of one cut (16 kHz) for one risky occurrence -> result dict"""
    e = occ.get("entry") or {}; tgt = occ.get("target")
    r = dict(word=occ["word"], slug=occ["slug"], target_ipa=tgt, heard_ipa="", score=None, ok=None, why=[])
    if not Phon.ready():
        r.update(ok=None, why=["phoneme model unavailable"]); return r
    txt, toks, rms = Phon.run(x16); r["heard_ipa"] = txt
    if tgt:
        j = judge(tgt, txt, e, auto=occ.get("auto", False)); r.update(score=j["score"], ok=j["ok"], why=j["why"], heard_seg=j["seg"])
        if e.get("stress") and j["ok"] is not False:
            st, note = stress_check(tgt, toks, rms, j["seg"]); r["stress"] = note
            if st is False:
                if e["stress"] == "enforce": r["ok"] = False; r["why"].append("stress on the wrong syllable: " + note)
                else: r["why"].append("stress warning: " + note)
        if r["ok"] is False and occ.get("auto") and occ["voice"] == "en":     # unknown English word: ASR second opinion
            a, got = asr_word(x16, occ["word"]); r["asr"] = got
            if a: r["ok"] = True; r["why"].append("phonemes off, but ASR heard the word (unknown word: Noam to check by ear)")
    elif occ["voice"] == "en":
        a, got = asr_word(x16, occ["word"]); r.update(ok=bool(a), asr=got, why=[] if a else [f"no target IPA and ASR heard '{got}'"])
    else:
        r.update(ok=False, why=["no target IPA for this Hebrew word: add it to templates/pron_lexicon.json (tts with nikud + ipa)"])
    return r


# ================================================================== risk scan
def split_tok(tok):
    import pron as PR
    return PR.split_tok(tok)


def _ok_tts_target(chunk):
    m = re.search(r"<<(.+?)>>", chunk or "")
    return m.group(1).replace("|", "") if m else None


def scan(S, plan=None):
    """-> list of risky occurrences {li (index among spoken lines), wi, word, voice, slug, entry, target, auto, why}.
    plan: common.pron_plan output (the exact TTS chunks); built here if not given."""
    import common as CM
    if plan is None: plan, _ = CM.pron_plan(S)
    G = S.get("pron_gate") or {}; waive = {bare(w) for w in G.get("waive", [])}
    LX = lexicon(); safe = LX["safe"]; D = dictionary()
    main = (S.get("voice") or {}).get("lang", "en")
    SAY = [L for L in S["lines"] if L.get("say", "").strip()]
    pi = {id(p[0]): p for p in plan}
    occ = []
    for li, L in enumerate(SAY):
        p = pi.get(id(L))
        if p is None: continue                              # a recorded line (wav): not TTS
        lg, vid, pairs = p[1], p[2], p[3]
        toks = [o for o, _ in pairs]
        sent_start = True
        for wi, (tok, chunk) in enumerate(pairs):
            a, core, b = split_tok(tok)
            prev = bare(toks[wi - 1]) if wi else ""; nxt = bare(toks[wi + 1]) if wi + 1 < len(toks) else ""
            ss = sent_start; sent_start = bool(re.search(r"[.!?:][\"')\]]*$", tok))
            core = re.sub(r"['’]s$", "", core)
            if not core or core.startswith("<<") or re.fullmatch(r"[\d.,%$]+", core): continue
            e = lookup(core, lg, prev, nxt); why = None
            if e: why = "lexicon" if e.get("status") != "avoid" else "avoid"
            elif HEB.search(core):
                if lg == "en" or main != "he" or len(toks) <= 3: why = "hebrew"
            elif lg == "en":
                if re.fullmatch(r"(?:[A-Z]\.){2,}|[A-Z]{2,}s?", core) and core not in safe and core.rstrip("s") not in safe: why = "acronym"
                elif core[0].isupper() and core not in safe and (not ss or bare(core) not in D): why = "proper noun"
                elif core.islower() and core.isalpha() and D and bare(core) not in D: why = "non-dictionary"
            if not why: continue
            sl = e["slug"] if e else slug(core, lg)
            if not e:                                       # an auto-added word (or an earlier auto-added one)
                e = LX["words"].get(sl)
            auto = not e or bool(e.get("auto")) or e.get("status") == "unknown"
            tgt = (e or {}).get("ipa") or _ok_tts_target(chunk)
            if not tgt:
                tgt = (he_ipa(chunk) if HEB.search(chunk) else espeak_ipa(core.replace(".", "") if why != "acronym" else chunk))
            o = dict(li=li, wi=wi, word=core, voice=lg, voice_id=vid, slug=sl, entry=e, target=tgt, auto=auto, why=why,
                     tts=chunk, waived=bare(core) in waive, status=(e or {}).get("status", "unknown"))
            occ.append(o)
    return occ


def auto_add(occ, spec_id):
    """write voice/golden/<slug>.json for scanned words that are in no lexicon (status unknown)"""
    os.makedirs(GOLD, exist_ok=True); added = []
    for o in occ:
        if o["entry"]: continue
        p = os.path.join(GOLD, o["slug"] + ".json")
        if os.path.exists(p): continue
        ent = dict(display=o["word"], match=[bare(o["word"])], voice=o["voice"], tts=o["tts"], ipa=o["target"], status="unknown",
                   why=o["why"], first_seen=spec_id, added=time.strftime("%Y-%m-%d"))
        json.dump(dict(entry=ent, golden=None), open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        o["entry"] = dict(ent, slug=o["slug"], auto=True); added.append(o["slug"])
    if added: lexicon(reload=True); log("auto-added as unknown:", ", ".join(added))
    return added


# ================================================================== golden clips
def save_golden(o, y, sr, t0, t1, heard, voice_id, spec_id):
    """keep the passing word as voice/golden/<slug>.wav (raw TTS, 30 ms before, 50 ms after) + metadata"""
    import soundfile as sf
    os.makedirs(GOLD, exist_ok=True)
    wp = os.path.join(GOLD, o["slug"] + ".wav"); jp = os.path.join(GOLD, o["slug"] + ".json")
    if os.path.exists(wp): return False
    a, b = max(0, int((t0 - 0.03) * sr)), min(len(y), int((t1 + 0.05) * sr))
    sf.write(wp, y[a:b], sr, subtype="PCM_16")
    J = json.load(open(jp, encoding="utf-8")) if os.path.exists(jp) else {}
    J["golden"] = dict(file=os.path.relpath(wp, REPO), voice_id=voice_id, tts=o["tts"], heard_ipa=heard.get("heard_ipa"),
                       score=heard.get("score"), pre=round(t0 - a / sr, 3), word_dur=round(t1 - t0, 3), sr=sr, spec=spec_id,
                       made=time.strftime("%Y-%m-%d"), auto_verified=True, noam_ok=False)
    if not J.get("entry") and o["slug"] not in lexicon()["words"]:
        J["entry"] = dict(display=o["word"], match=[bare(o["word"])], voice=o["voice"], tts=o["tts"], ipa=o["target"], status="unknown")
    json.dump(J, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"golden clip saved: voice/golden/{o['slug']}.wav")
    return True


def golden_for(o, voice_id):
    jp = os.path.join(GOLD, o["slug"] + ".json"); wp = os.path.join(GOLD, o["slug"] + ".wav")
    if not (os.path.exists(jp) and os.path.exists(wp)): return None
    g = (json.load(open(jp, encoding="utf-8")) or {}).get("golden") or {}
    if g.get("voice_id") and g["voice_id"] != voice_id: return None
    return wp, g


def splice(y, sr, words, k, gw, g):
    """replace word k of a take with the golden clip (8 ms crossfades); later word times move by the length change"""
    import soundfile as sf
    z, zsr = sf.read(gw, dtype="float32")
    if z.ndim > 1: z = z.mean(1)
    if zsr != sr:
        from scipy.signal import resample_poly
        z = resample_poly(z, sr, zsr).astype(np.float32)
    w = words[k]; a = max(0, int((w["start"] - g.get("pre", 0.03)) * sr)); b = min(len(y), int((w["end"] + 0.05) * sr))
    cf = int(0.008 * sr)
    head, tail = y[:a].copy(), y[b:].copy()
    z = z.copy()
    if len(head) > cf and len(z) > cf: z[:cf] = z[:cf] * np.linspace(0, 1, cf) + head[-cf:] * np.linspace(1, 0, cf); head = head[:-cf]
    if len(tail) > cf and len(z) > cf: z[-cf:] = z[-cf:] * np.linspace(1, 0, cf) + tail[:cf] * np.linspace(0, 1, cf); tail = tail[cf:]
    out = np.concatenate([head, z, tail])
    d = (len(out) - len(y)) / sr; s0 = w["start"]
    nw = [dict(x) for x in words]
    nw[k] = dict(w, start=round(s0, 3), end=round(s0 + float(g.get("word_dur", w["end"] - w["start"])), 3))
    for j in range(k + 1, len(nw)): nw[j]["start"] = round(nw[j]["start"] + d, 3); nw[j]["end"] = round(nw[j]["end"] + d, 3)
    return out, nw


# ================================================================== TTS with takes (called by common.cartesia_runs)
def enabled(S):
    return not (S.get("pron_gate") or {}).get("off") and os.environ.get("PRON_GATE", "1") != "0"


def check_take(y, sr, grouped, occs):
    """y = raw take (float), grouped = one {word,start,end} per original word of the line(s), occs with local index 'k'"""
    res = []
    for o in occs:
        w = grouped[o["k"]]; a = max(0, int((w["start"] - 0.06) * sr)); b = min(len(y), int((w["end"] + 0.08) * sr))
        r = check_cut(to16k(y[a:b], sr), o); r["k"] = o["k"]; res.append(r)
    return res


def take_score(res): return (sum(1 for r in res if r["ok"] or r.get("waived")), sum((r["score"] or 0) for r in res))


def voice_line(S, ps, occs, cartesia, tmp, lang, vid):
    """voice one run (a line with risky words) with up to N takes -> (pcm bytes 44.1k s16, grouped words, gate info)"""
    import pron as PR, wave, soundfile as sf
    pairs = [x for p in ps for x in p[3]]; text = PR.tts_text(pairs)
    N = int((S.get("pron_gate") or {}).get("takes", MAX_TAKES)); takes = []
    for t in range(N):
        cartesia(text, f"{tmp}_t{t}", lang, vid)
        W_ = json.load(open(f"{tmp}_t{t}_words.json")); grouped, exact = PR.regroup(W_, pairs)
        y, sr = sf.read(f"{tmp}_t{t}.wav", dtype="float32")
        res = check_take(y, sr, grouped, occs)
        for r in res: r["waived"] = any(o["k"] == r["k"] and o.get("waived") for o in occs)
        takes.append(dict(y=y, sr=sr, grouped=grouped, res=res, exact=exact))
        bad = [f"{r['word']} ({', '.join(r['why'])})" for r in res if r["ok"] is False and not r["waived"]]
        log(f"take {t + 1}/{N} [{lang}] {text[:70]!r}: " + ("all risky words pass" if not bad else "FAIL " + "; ".join(bad)))
        if not bad: break
    best = max(takes, key=lambda T: take_score(T["res"])); y, sr, grouped = best["y"], best["sr"], best["grouped"]
    spliced = []
    for r in best["res"]:
        o = next(o for o in occs if o["k"] == r["k"])
        if r["ok"]:
            save_golden(o, y, sr, grouped[r["k"]]["start"], grouped[r["k"]]["end"], r, vid, S["id"])
        elif not r["waived"]:
            g = golden_for(o, vid)
            if g:
                y, grouped = splice(y, sr, grouped, r["k"], *g); r["ok"] = True; r["why"].append("golden clip spliced in")
                spliced.append(o["slug"]); log(f"'{o['word']}' failed in {len(takes)} takes: golden clip voice/golden/{o['slug']}.wav spliced in")
            else:
                log(f"'{o['word']}' failed in {len(takes)} takes and has no golden clip yet: the final gate will fail")
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes()
    if sr != 44100: raise RuntimeError("Cartesia take is not 44.1 kHz")
    for t in range(len(takes)):
        for f in (f"{tmp}_t{t}.wav", f"{tmp}_t{t}_words.json"):
            try: os.remove(f)
            except OSError: pass
    info = dict(takes=len(takes), spliced=spliced,
                words=[{k: r.get(k) for k in ("word", "slug", "target_ipa", "heard_ipa", "score", "ok", "why")} for r in best["res"]])
    return pcm, grouped, info


def split_runs(S, plan):
    """plan lines -> runs for Cartesia: consecutive lines with the same voice and no risky words stay together (as
    before); a line with risky words is voiced on its own (so it can be re-taken). -> [(key, [plan items], [occ])]"""
    occ = scan(S, plan) if enabled(S) else []
    SAY = [L for L in S["lines"] if L.get("say", "").strip()]
    li_of = {id(L): i for i, L in enumerate(SAY)}
    by_line = {}
    for o in occ: by_line.setdefault(o["li"], []).append(o)
    runs = []
    for p in plan:
        li = li_of[id(p[0])]; risky = by_line.get(li, [])
        key = (p[1], p[2])
        if not risky and runs and runs[-1][0] == key and not runs[-1][2]: runs[-1][1].append(p)
        else: runs.append((key, [p], [dict(o, k=o["wi"]) for o in risky]))
    return runs, occ


def tts_index(S):
    """(spoken line index, word index) -> index in the TTS words json (lines voiced from a wav file have no TTS words)"""
    SAY = [L for L in S["lines"] if L.get("say", "").strip()]; ix, n = {}, 0
    for li, L in enumerate(SAY):
        if L.get("wav"): continue
        for wi in range(len(L["say"].split())): ix[(li, wi)] = n; n += 1
    return ix, n


def check_cached(S, plan, raw, wj):
    """a cached voice (voice/<id>_vo.wav, script unchanged): check its risky words. -> list of failing words
    ([] if all pass, None if the gate is off or the model is missing)"""
    if not enabled(S) or not Phon.ready(): return None
    import soundfile as sf
    occ = [o for o in scan(S, plan) if o["status"] != "avoid" and not o.get("waived")]
    if not occ: return []
    y, sr = sf.read(raw, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; W = json.load(open(wj)); ix, n = tts_index(S)
    if len(W) != n: return None
    bad = []
    for o in occ:
        w = W[ix[(o["li"], o["wi"])]]; a, b = max(0, int((w["start"] - 0.06) * sr)), int((w["end"] + 0.08) * sr)
        r = check_cut(to16k(y[a:b], sr), o)
        if r["ok"] is False: bad.append(f"{o['word']} ({'; '.join(r['why'])})")
    return bad


# ================================================================== final gate on the rendered voice
def final(spec_path, sheet=True):
    import common as CM, tempfile
    S = CM.load_spec(spec_path); sid = S["id"]; os.makedirs(os.path.join(REPO, "out"), exist_ok=True)
    jp = os.path.join(REPO, "out", f"{sid}.pron.json")
    if not enabled(S):
        json.dump(dict(id=sid, gate=VERSION, result="off", note="pron_gate off in the spec"), open(jp, "w"), indent=1)
        log("gate off for this spec"); return 0
    plan, _ = CM.pron_plan(S); occ = scan(S, plan); added = auto_add(occ, sid)
    if not occ:
        json.dump(dict(id=sid, gate=VERSION, result="pass", words=[], note="no risky words", vocalised=vocalised(plan)), open(jp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        log("no risky words"); return 0
    work = os.path.join(tempfile.gettempdir(), "tpl_" + sid); tj = os.path.join(work, "timing.json"); vo = os.path.join(work, "vo.wav")
    if not (os.path.exists(tj) and os.path.exists(vo)): raise SystemExit(f"gate: {tj} or vo.wav missing (run the render first)")
    T = json.load(open(tj)); import soundfile as sf
    y, sr = sf.read(vo, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    raw = os.path.join(REPO, "voice", f"{sid}_vo.wav"); rw = raw[:-4] + "_words.json"; RAW = None
    if os.path.exists(raw) and os.path.exists(rw):
        yr, srr = sf.read(raw, dtype="float32"); RW = json.load(open(rw)); RAW = (yr.mean(1) if yr.ndim > 1 else yr, srr, RW)
    tts_idx, n = tts_index(S)                              # (li, wi) -> index in the raw TTS words json
    rows = []
    for o in occ:
        if o["status"] == "avoid":
            u = (o["entry"] or {}).get("use")
            rows.append(dict(word=o["word"], slug=o["slug"], line=o["li"], voice=o["voice"], target_ipa=o["target"], heard_ipa="",
                             ok=False, status="avoid", why=[f"never say this word with the {o['voice']} voice" + (f": use lexicon entry '{u}' (see its note)" if u else "")]))
            continue
        w = T["lines"][o["li"]]["words"][o["wi"]]
        a, b = max(0, int((w["t0"] - 0.06) * sr)), min(len(y), int((w["t1"] + 0.08) * sr))
        r = check_cut(to16k(y[a:b], sr), o); r.update(line=o["li"], t0=w["t0"], t1=w["t1"], voice=o["voice"], status=o["status"], why_risky=o["why"])
        if r["ok"] is False and RAW and (o["li"], o["wi"]) in tts_idx and len(RAW[2]) == n:    # second look: the raw TTS take
            rwd = RAW[2][tts_idx[(o["li"], o["wi"])]]
            a2, b2 = max(0, int((rwd["start"] - 0.06) * RAW[1])), int((rwd["end"] + 0.08) * RAW[1])
            r2 = check_cut(to16k(RAW[0][a2:b2], RAW[1]), o); r["raw_take"] = {k: r2.get(k) for k in ("heard_ipa", "score", "ok", "why")}
            if r2["ok"]: r["ok"] = True; r["why"] = r["why"] + ["passes on the raw TTS take (house chain blurred it)"]
        if o.get("waived") and not r["ok"]: r["ok"] = True; r["why"].append("WAIVED in spec pron_gate.waive")
        rows.append(r)
    fails = [r for r in rows if r["ok"] is not True]
    model_missing = any("phoneme model unavailable" in " ".join(r.get("why", [])) for r in rows)
    res = "fail" if fails else "pass"
    if model_missing and not IN_CI: res = "unchecked"
    J = dict(id=sid, gate=VERSION, model=MODEL, result=res, n=len(rows), failed=[f"{r['word']} ({'; '.join(r['why'])})" for r in fails],
             unknown=sorted({r["slug"] for r in rows if r.get("status") == "unknown"}), auto_added=added,
             words=[{k: r.get(k) for k in ("word", "slug", "line", "t0", "t1", "voice", "status", "why_risky", "target_ipa", "heard_ipa",
                                           "heard_seg", "score", "stress", "asr", "raw_take", "ok", "why")} for r in rows],
             sheet=f"out/{sid}.pron.mp3" if sheet else None,
             howto="Internal QA: out/<id>.pron.mp3 strings every risky word (beep between). Fix a word: templates/PRONUNCIATION.md")
    if sheet: J["sheet_order"] = make_sheet(sid, y, sr, rows)
    J["vocalised"] = vocalised(plan)
    json.dump(J, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    rp = os.path.join(REPO, "out", f"{sid}.report.json")
    if os.path.exists(rp):
        R = json.load(open(rp)); R["pron_gate"] = {k: J[k] for k in ("result", "n", "failed", "unknown", "sheet", "vocalised")}
        json.dump(R, open(rp, "w"), indent=1, ensure_ascii=False)
    for r in rows: log(("ok  " if r["ok"] else "FAIL") + f" {r['word']:<14} target {r.get('target_ipa')}  heard {r.get('heard_ipa')!s:<24} {r.get('score')} {'; '.join(r.get('why') or [])}")
    if fails:
        print("\n" + "=" * 72 + f"\nPRONUNCIATION GATE FAILED for {sid}: " + ", ".join(r["word"] for r in fails) +
              "\n  Every take and the golden-clip splice failed for these words. Fix: give the word a tts respelling or phonemes"
              "\n  and a target IPA in templates/pron_lexicon.json (templates/PRONUNCIATION.md), or after Noam listened,"
              "\n  spec \"pron_gate\": {\"waive\": [\"word\"]}. Details: out/" + sid + ".pron.json\n" + "=" * 72, flush=True)
        return 1 if (IN_CI or not model_missing) else 0
    log(f"{res}: {len(rows)} risky words checked; sheet out/{sid}.pron.mp3")
    return 0


def vocalised(plan):
    """every TTS line that carries Hebrew: what the screen shows vs the exact vocalised text sent to the voice"""
    import pron as PR
    out = []
    for L, lg, vid, pairs in plan:
        t = PR.tts_text(pairs)
        if HEB.search(t): out.append(dict(say=L["say"], lang=lg, voice=vid, tts=t))
    return out


def make_sheet(sid, y, sr, rows):
    """out/<id>.pron.mp3: each risky word once (its first occurrence, or the failing one), about 1 s, beep between"""
    seen, pick = {}, []
    for r in rows:
        if r.get("t0") is None: continue
        if r["slug"] not in seen or (r["ok"] is not True and seen[r["slug"]]["ok"] is True): seen[r["slug"]] = r
    pick = sorted(seen.values(), key=lambda r: r["t0"])
    bt = np.arange(int(0.12 * sr)) / sr; beep = (0.25 * np.sin(2 * np.pi * 1000 * bt) * np.sin(np.pi * bt / bt[-1])).astype(np.float32)
    gap = np.zeros(int(0.18 * sr), np.float32); parts = [gap]
    for r in pick:
        mid = (r["t0"] + r["t1"]) / 2; half = max(0.5, (r["t1"] - r["t0"]) / 2 + 0.2)
        a, b = max(0, int((mid - half) * sr)), min(len(y), int((mid + half) * sr)); c = y[a:b].copy()
        f = int(0.02 * sr)
        if len(c) > 2 * f: c[:f] *= np.linspace(0, 1, f); c[-f:] *= np.linspace(1, 0, f)
        parts += [beep, gap, c, gap]
    z = np.concatenate(parts); pk = np.abs(z).max() + 1e-9; z = z / pk * 0.8
    out = os.path.join(REPO, "out", f"{sid}.pron.mp3")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-c:a", "libmp3lame", "-b:a", "96k", out],
                   input=z.astype(np.float32).tobytes(), check=True)
    return [r["word"] for r in pick]


# ================================================================== CLI
def _cli():
    import sys
    sys.path.insert(0, HERE)
    a = sys.argv[1:]
    if not a: print(__doc__); return 0
    if a[0] == "scan":
        import common as CM
        S = CM.load_spec(a[1]); occ = scan(S)
        for o in occ:
            print(f"L{o['li']:<3} {o['word']:<16} {o['voice']} {o['why']:<15} {o['status']:<9} target {o['target']}  tts {o['tts']}  slug {o['slug']}")
        print(f"{len(occ)} risky words in {S['id']}"); return 0
    if a[0] == "final":
        return final(a[1], sheet="--no-sheet" not in a)
    if a[0] == "list":
        LX = lexicon()
        for k, e in sorted(LX["words"].items()):
            if len(a) > 1 and e.get("status") != a[1]: continue
            g = "golden" if os.path.exists(os.path.join(GOLD, k + ".wav")) else "-"
            print(f"{k:<22} {e.get('voice'):<3} {e.get('status', '?'):<9} {g:<7} {e.get('display')!s:<18} ipa {e.get('ipa')}  tts {e.get('tts')}")
        return 0
    if a[0] == "ipa":
        print(json.dumps(judge(a[1], a[2], json.loads(a[3]) if len(a) > 3 else {}), ensure_ascii=False)); return 0
    print(__doc__); return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
