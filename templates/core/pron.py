"""templates/core/pron.py: the pronunciation pass. Every TTS script goes through it before Cartesia (Noam, 20 Nov 2026).

English (lexicon templates/lexicon_en.json):
  numbers, years, decimals, percent, $, ordinals, 1990s  -> words ("1948" -> "nineteen forty eight")
  heteronyms by context (live, lives, read, lead, close, tear, tears, wind, record, records, present, minute, content,
  object, desert, wound, bass, row, use)                 -> Cartesia IPA phonemes, e.g. live (dwell) = <<ˈ|l|ɪ|v>>
  names and terms (HAMAS, Hezbollah, Druze, Knesset ...) -> phonemes; "HAMAS's" gets the phonemes + z
  a word already written as <<...>> is kept as is
Hebrew (lexicon templates/lexicon_he.json):
  numbers -> Hebrew words (feminine counting form, masculine before the nouns in lexicon "masc_nouns"; years as words)
  lexicon words -> their fixed vowelised spelling (words the voice got wrong)
  everything else -> automatic nikud, ALWAYS (Noam 18 Dec 2026): Dicta Nakdan API, else Dicta's open model
  dicta-il/dictabert-large-char-menaked; text that already has nikud is kept; if no nakdan answers the render stops
  (NikudMissing). Hebrew words inside English lines are vocalised the same way.
Every original word of the spec ("say") maps to one TTS chunk (one or more words), so the spec text, subtitles and
anchors stay exactly as written; regroup() folds Cartesia's word timestamps back onto the original words.
Spec switches: "pron": {"off": true} (no pass), "pron": {"lex": {"word": "ˈ|w|ɜ|r|d"}} (extra English phonemes),
"pron": {"nikud": "full" | "light"} (Hebrew nikud mode, default "full"; "lex"/"raw" are read as "full", see he_mode); a line's
"pron_off": true or "nikud": <mode> applies to that line only.
ElevenLabs is not used for TTS (Cartesia only since Oct 2026); el_alias() gives the ElevenLabs form if it comes back."""
import os, re, json, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__)); TPL = os.path.dirname(HERE)
PUNCT_L = "\"'“‘([«"
PUNCT_R = "\"'”’)]».,!?;:"
HEB = re.compile(r"[֐-׿]")
NIKUD = re.compile(r"[֑-ׇ]")
_LEX = {}


# Fixed spellings that override the lexicon files (Noam, 17 Dec 2026: "Michael, the origin is mi, K is like kmo, kaf
# that is emphasized, a K and not like an H, not like a chet. So Mi-K-El."). Picked by hevoice/mk*, mq* auditions of the
# Hebrew clone 176ee319: the kaf with a dagesh (מִיכָּאֵל) is still read "mi-kha" in 2 of 3 takes; a qof spelling gives a
# hard K in every take. Spec text and subtitles keep the real spelling (מִיכָּאֵל, כָּ); only the TTS text changes.
HE_FIX = {
    "מיכאל": "מִיקָאֵל",         # mee-kah-EL, hard K and final L in 4/4 takes (mr1); "מִי קָאֵל" lost the L (mr0, v3 render 1)
    "כ": "קָה",                  # the "like" part of Michael said alone: "ka", hard K; say it with "!" (mr7: 4/4 "ka")
    "כמו": "קָמוֹ",              # kamo, hard K
}
# English narration: Hebrew names get phonemes (Cartesia <<..>>), e.g. the Hebrew form of Michael said in English.
EN_FIX = {
    "mikael": "m|iː|k|ɑ|ˈ|ɛ|l", "mika'el": "m|iː|k|ɑ|ˈ|ɛ|l", "mikha'el": "m|iː|k|ɑ|ˈ|ɛ|l",   # Mee-kah-EL
}
# The bare Hebrew word אֵל ("El", God) said alone: the Hebrew clone ends it with N ("en") in about 2 of 3 takes
# (hevoice/nw*, nx*, ny*, mk*, mq*: every spelling tried). Say it with the English clone instead: line "say": "El!",
# "lang": "en", spec "pron": {"lex": {"el": "ˈ|ɛ|l"}} and subs_replace "El!" -> "אל" (name_michael_v3).
# Same for גבר (gever) said alone: every vowelised spelling is read "gebe" with a B, so "Gever!" by the English clone,
# lex "gever": "ˈ|ɡ|ɛ|v|ɛ|r" (name_gabriel_v3). Full names said with "!" (גַּבְרִיאֵל!, דָּנִיאֵל! one word, never דָּנִי אֵל):
# the final L comes in about half the takes and the gate (pron_gate.py) keeps a take that ends in L.


def lex(lang):
    if lang not in _LEX:
        p = os.path.join(TPL, f"lexicon_{lang}.json")
        _LEX[lang] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
        if lang == "he": _LEX[lang].setdefault("words", {}).update(HE_FIX)
        if lang == "en": _LEX[lang].setdefault("names", {}).update(EN_FIX)
        # the gate lexicon (templates/pron_lexicon.json, 18 Dec 2026): its approved TTS forms apply here too, so a word
        # added there is both voiced and checked. Existing entries above win (no change to tested forms).
        gp = os.path.join(TPL, "pron_lexicon.json")
        if os.path.exists(gp):
            for e in json.load(open(gp, encoding="utf-8")).get("words", {}).values():
                if e.get("voice") != lang or e.get("status") != "approved": continue
                for m in e.get("match", []):
                    if lang == "en" and e.get("cartesia") and not e.get("context"): _LEX[lang]["names"].setdefault(m.lower(), e["cartesia"])
                    if lang == "he" and e.get("tts") and NIKUD.search(e["tts"]): _LEX[lang]["words"].setdefault(m, e["tts"])
    return _LEX[lang]


def ph(ipa): return f"<<{ipa}>>"


def split_tok(tok):
    """'(live,' -> ('(', 'live', ',')"""
    a = 0
    while a < len(tok) and tok[a] in PUNCT_L: a += 1
    b = len(tok)
    while b > a and tok[b - 1] in PUNCT_R: b -= 1
    return tok[:a], tok[a:b], tok[b:]


def low(w): return re.sub(r"[^\w']", "", w.lower().replace("’", "'"))


# ------------------------------------------------------------------ English numbers
YEAR_PREV = {"in", "since", "by", "of", "from", "until", "till", "to", "before", "after", "around", "circa", "year",
             "the", "and", "between", "early", "late", "mid", "summer", "winter", "spring", "autumn", "fall",
             "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
             "november", "december"}


def _w(s): return re.sub(r"\s+", " ", s.replace("-", " ").replace(",", " ")).strip()


def en_number(core, prev):
    from num2words import num2words as N
    m = re.match(r"^(\$)?(\d[\d,]*)(\.\d+)?(%|k|m|bn|st|nd|rd|th|s|'s)?$", core, re.I)
    if not m: return None
    cur, ip, dec, suf = m.group(1), m.group(2), m.group(3), (m.group(4) or "").lower()
    if "," in ip and not re.match(r"^\d{1,3}(,\d{3})+$", ip): return None
    n = int(ip.replace(",", ""))
    if suf in ("st", "nd", "rd", "th"): return _w(N(n, to="ordinal"))
    if suf in ("s", "'s") and not dec and "," not in ip and 1100 <= n <= 2099 and n % 10 == 0:   # 1990s
        y = _w(N(n, to="year")); return re.sub(r"y$", "ies", y) if y.endswith("y") else y + "s"
    if not dec and not cur and not suf and "," not in ip and 1100 <= n <= 2099 and (prev in YEAR_PREV or prev == ""):
        return _w(N(n, to="year"))
    s = _w(N(float(ip.replace(",", "") + dec) if dec else n))
    if suf == "%": s += " percent"
    elif suf == "k": s += " thousand"
    elif suf == "m": s += " million"
    elif suf == "bn": s += " billion"
    if cur: s += " dollar" if (n == 1 and not dec) else " dollars"
    return s


# ------------------------------------------------------------------ English heteronyms (context rules)
def S(*w): return set(w)


SUBJ = S("i", "we", "you", "they", "people", "who", "families", "jews", "arabs", "citizens", "millions", "thousands",
         "israelis", "palestinians", "druze", "christians", "muslims", "residents", "others", "many", "most", "some",
         "all", "also", "still", "now", "never", "ever", "already", "and", "bedouin", "minorities", "communities", "kids",
         "children", "women", "men", "jewish", "arab", "speakers", "students", "immigrants", "refugees", "that", "where")
MODAL = S("to", "can", "could", "will", "would", "should", "must", "may", "might", "don't", "didn't", "doesn't",
          "do", "did", "let", "let's", "cannot", "can't", "won't", "wouldn't", "please", "we'll", "they'll", "i'll", "you'll")


PAST_CUES = S("yesterday", "ago", "last", "earlier", "already", "once", "had", "was", "were")


def heteronym(w, p1, p2, n1, n2, ctx=frozenset()):
    """w, previous two and next two words (lower case, no punctuation), ctx = the other words of the sentence
    -> IPA key in lexicon 'heteronyms' or None"""
    if w == "live":
        if n1 in S("show", "shows", "music", "stream", "streams", "streaming", "broadcast", "fire", "ammunition", "ammo",
                   "rounds", "coverage", "event", "events", "performance", "audience", "feed", "wire", "concert", "tv",
                   "television", "footage", "updates", "video", "videos", "session", "sessions", "chat", "q", "demo",
                   "translation", "map", "blog", "radio", "action", "bait", "target", "targets") \
                or (n1 == "on" and n2 in S("air", "tv", "television", "camera", "stage", "instagram")) \
                or p1 in S("go", "goes", "went", "going", "gone", "it's", "we're", "they're", "is", "are", "was", "were", "be", "being"):
            return "live_adj"
        return "live_verb"      # default: the verb (lɪv); reels say "live in Israel" far more than "a live show"
    if w == "lives":
        if p1 in S("their", "our", "his", "her", "my", "your", "its", "many", "thousands", "millions", "hundreds", "lost",
                   "save", "saved", "saves", "saving", "innocent", "civilian", "of", "whose", "the", "two", "three",
                   "four", "five", "ten", "nine", "daily", "everyday", "private", "personal", "human", "real", "changed",
                   "change", "risked", "risk", "jewish", "israeli", "palestinian", "arab", "family", "people's"):
            return "lives_noun"
        if p1 in S("he", "she", "it", "who", "that", "family", "which", "still", "now", "where", "also", "everyone", "nobody",
                   "somebody", "someone", "community", "minority", "population") or n1 in S("in", "with", "on", "near", "here", "there", "alongside", "among", "next", "under", "inside", "abroad"):
            return "lives_verb"
        return None
    if w == "read":
        if p1 in S("have", "has", "had", "was", "were", "been", "being", "i've", "you've", "we've", "they've", "already",
                   "is", "are", "be", "well", "widely", "never", "who's", "he's", "she's", "it's") or n1 in S("yesterday", "last") \
                or (p1 not in MODAL and ctx & PAST_CUES):
            return "read_past"
        if p1 in MODAL or p1 in S("you", "and", "they", "we", "i") and n1 in S("it", "this", "the", "a", "books", "english", "more", "aloud", "out"):
            return "read_present"
        return None
    if w == "lead":
        if n1 in S("poisoning", "pipes", "pipe", "paint", "bullets", "bullet", "pencil", "pencils") or p1 in S("cast", "made", "heavy"):
            return "lead_metal"
        if p1 in MODAL or p1 in S("they", "we", "you", "i", "who", "to", "and", "will", "the", "a", "take", "took"):
            return "lead_verb"
        return "lead_verb"
    if w == "close":
        if n1 in S("the", "a", "an", "its", "their", "his", "her", "our", "my", "your", "down", "off", "it", "them", "ranks", "deals", "deal", "gaps", "gap", "borders", "schools", "this", "that", "every"):
            return "close_verb"
        if n1 in S("to", "by", "call", "calls", "friend", "friends", "ally", "allies", "relationship", "relationships",
                   "ties", "race", "enough", "second", "together", "range", "contact", "behind", "up") or \
                p1 in S("so", "very", "too", "as", "how", "came", "come", "comes", "coming", "up", "get", "got", "this", "that", "pretty", "really", "stay", "stayed", "remain", "remained"):
            return "close_adj"
        if p1 in MODAL or p1 in S("they", "we", "i", "you"):
            return "close_verb"
        return None
    if w in ("tear", "tears"):
        rip, cry = ("tear_rip", "tear_cry") if w == "tear" else ("tears_rip", "tears_cry")
        if (p1 == "and" and p2 == "wear") or n1 in S("down", "up", "apart", "off", "it", "them", "through", "open", "into"):
            return rip
        if p1 in S("a", "one", "single", "in", "with", "into", "her", "his", "their", "my", "of", "crocodile", "shed", "without", "your", "our", "no", "to") \
                or n1 in S("gas", "drops", "fell", "rolled", "ducts", "streaming", "ran", "running", "of", "in"):
            return cry
        return None
    if w == "wind":
        if n1 in S("down", "up", "back", "the", "it", "its", "their") or p1 in MODAL:
            return "wind_turn"
        return "wind_air"
    if w in ("record", "records"):
        n, v = ("record_noun", "record_verb") if w == "record" else ("records_noun", "records_verb")
        if p1 in S("a", "the", "world", "new", "his", "her", "their", "its", "our", "track", "guinness", "all-time", "criminal",
                   "on", "off", "of", "broke", "broken", "break", "breaks", "breaking", "set", "sets", "historical", "public", "medical", "official", "court", "school", "police", "bank", "unbroken", "this", "that", "these", "those", "your", "my", "best", "voting", "human", "rights") \
                or n1 in S("high", "highs", "low", "lows", "number", "numbers", "year", "years", "levels", "level", "time", "breaking", "holder", "holders", "label", "labels", "show", "shows"):
            return n
        if p1 in MODAL or p1 in S("they", "we", "i", "you", "who", "and", "cameras", "phones") or n1 in S("it", "them", "every", "everything", "this", "your", "yourself", "yourselves", "videos", "video", "voice"):
            return v
        return None
    if w == "present":
        if p1 in S("the", "at", "birthday", "christmas", "past", "until", "up", "a", "hanukkah", "this") or n1 in S("day", "tense", "moment", "situation", "simple", "continuous", "perfect"):
            return "present_noun"
        if p1 in MODAL or p1 in S("we", "they", "i", "and", "you") or n1 in S("the", "it", "them", "their", "his", "her", "its", "evidence", "data", "findings", "yourself", "itself", "themselves", "your", "our", "my", "a", "an"):
            return "present_verb"
        if p1 in S("is", "are", "was", "were", "be", "been", "remain", "remains", "stay") or n1 in S("in", "at", "on"):
            return "present_noun"
        return None
    if w == "minute":
        if n1 in S("details", "detail", "amount", "amounts", "quantity", "quantities", "fraction", "particles", "traces", "differences", "changes"):
            return "minute_tiny"
        return None
    if w == "content":
        if n1 == "with" or p1 in S("be", "am", "is", "are", "was", "were", "feel", "felt", "remain", "stay", "seem", "quite", "perfectly", "not") and n1 in S("to", "with", ""):
            return "content_adj"
        if p1 in S("the", "our", "my", "your", "his", "her", "their", "of", "this", "video", "social", "online", "new", "good", "great", "more", "daily") or n1 in S("creator", "creators", "moderation", "strategy", "warning", "is"):
            return "content_noun"
        return None
    if w == "object":
        if n1 == "to" or p1 in S("they", "we", "i", "you", "will", "would", "didn't", "don't", "may", "might", "can", "could", "to"):
            return "object_verb"
        if p1 in S("an", "the", "this", "that", "any", "every", "flying", "sharp", "no"):
            return "object_noun"
        return None
    if w == "desert":
        if p1 in S("the", "a", "negev", "sinai", "sahara", "judean", "arabian", "open", "empty", "hot", "dry", "syrian") or n1 in S("sand", "heat", "storm", "storms", "island", "climate", "region", "town", "city", "air", "road"):
            return "desert_noun"
        if p1 in MODAL or p1 in S("they", "soldiers", "troops", "will", "would") or n1 in S("their", "his", "her", "the", "us", "them", "you"):
            return "desert_verb"
        return None
    if w == "wound":
        if n1 in S("up", "down", "around", "round", "through", "tight", "tightly"):
            return "wound_turn"
        if p1 in S("a", "the", "gunshot", "stab", "head", "open", "his", "her", "fatal", "old", "deep", "this", "that") or n1 in S("healed", "care", "heals"):
            return "wound_injury"
        return None
    if w == "bass":
        if n1 in S("fishing", "fish") or p1 in S("sea", "striped", "largemouth", "caught", "a", "the") and n1 in S("swam", "fish", "fishing"):
            return "bass_fish"
        return "bass_music"
    if w == "row":
        if p1 == "a" and p2 == "in": return "row_line"
        if p1 in S("diplomatic", "political", "blazing", "furious", "public", "bitter", "huge", "big") or n1 in S("erupted", "broke", "over", "between"):
            return "row_fight"
        if p1 in S("front", "back", "first", "second", "third", "last", "each", "every", "death", "skid", "the") or p1 in MODAL:
            return "row_line"
        return None
    if w == "use":
        if p1 in S("the", "of", "no", "any", "its", "their", "in", "for", "good", "daily", "dual", "military", "civilian",
                   "personal", "this", "that", "what's", "fair", "commercial", "everyday", "widespread", "excessive", "proper") or n1 in S("of", "case", "cases"):
            return "use_noun"
        if p1 in MODAL or p1 in S("we", "they", "i", "you", "and", "people", "who") or n1 in S("the", "a", "an", "it", "them", "this", "his", "her", "their", "our", "your", "my", "these", "those", "words", "english", "ai"):
            return "use_verb"
        return None
    return None


HETERONYMS = ("live", "lives", "read", "lead", "close", "tear", "tears", "wind", "record", "records", "present", "minute",
              "content", "object", "desert", "wound", "bass", "row", "use")


def en_pass(text, extra=None, notes=None):
    """-> [(original word, tts chunk)]"""
    L = lex("en"); H = L.get("heteronyms", {}); NM = {k.lower(): v for k, v in L.get("names", {}).items()}
    CS = L.get("case_sensitive", {}); NM.update({k.lower(): v for k, v in (extra or {}).items()})
    toks = text.split(); lows = [low(split_tok(t)[1]) for t in toks]; out = []
    sent, cur = [], 0                                   # sentence number per word, for context rules
    for t in toks:
        sent.append(cur)
        if re.search(r"[.!?][\"')\]]*$", t): cur += 1
    for i, tok in enumerate(toks):
        a, core, b = split_tok(tok)
        if not core or core.startswith("<<"):
            out.append((tok, tok)); continue
        p1 = lows[i - 1] if i > 0 else ""; p2 = lows[i - 2] if i > 1 else ""
        n1 = lows[i + 1] if i + 1 < len(toks) else ""; n2 = lows[i + 2] if i + 2 < len(toks) else ""
        w = lows[i]; rep = None
        num = en_number(core, p1)
        if num:
            rep = num
        elif core in CS:
            rep = ph(CS[core]["ipa"]) if not CS[core].get("prev") or p1 in CS[core]["prev"] else None
        if rep is None and not num:
            base, poss = w, ""
            if re.search(r"'s$", w) and w[:-2] in NM: base, poss = w[:-2], "|z"
            e = NM.get(base)
            if isinstance(e, dict):
                ok = (not e.get("prev") or p1 in e["prev"]) and (not e.get("next") or n1 in e["next"])
                if ok: rep = ph(e["ipa"] + poss)
            elif isinstance(e, str):
                rep = ph(e + poss)
        if rep is None and w in HETERONYMS:
            ctx = frozenset(lows[j] for j in range(len(toks)) if sent[j] == sent[i] and j != i)
            k = heteronym(w, p1, p2, n1, n2, ctx)
            if k and k in H:
                rep = ph(H[k])
                if notes is not None: notes.append(f"{tok} -> {k}")
        if rep is None:
            out.append((tok, tok)); continue
        if num:
            rep = rep.split(); rep[0] = a + rep[0]; rep[-1] = rep[-1] + b; out.append((tok, " ".join(rep)))
        else:
            out.append((tok, a + rep + b))
    return out


# ------------------------------------------------------------------ Hebrew
def he_number(core, nxt, masc):
    from num2words import num2words as N
    m = re.match(r"^([והבלמשכ]{0,2})[-־]?(\d[\d,]*)(\.\d+)?(%)?$", core)   # ו/ה/ב/ל/מ/ש/כ (+ maqaf) + digits
    if not m: return None
    pre, ip, dec, pc = m.group(1), m.group(2), m.group(3), m.group(4)
    n = int(ip.replace(",", "")); g = "m" if nxt in masc else "f"
    if dec: s = N(float(ip.replace(",", "") + dec), lang="he")
    elif n == 2 and nxt and not pc: s = "שני" if g == "m" else "שתי"      # construct form before a noun
    else:
        try: s = N(n, lang="he", gender=g)
        except TypeError: s = N(n, lang="he")
    if pc: s += " אחוז"
    if pre: s = pre + s
    return re.sub(r"\s+", " ", s.replace(",", " ")).strip()


NAKDAN_URLS = ["https://nakdan-5-3.loadbalancer.dicta.org.il/api", "https://nakdan-2-0.loadbalancer.dicta.org.il/api",
               "https://nakdan-for-morph-analysis.loadbalancer.dicta.org.il/api"]


def _nk_words(js):
    """Dicta answer (several shapes over the years) -> list of vowelised tokens incl. separators"""
    if isinstance(js, dict): js = js.get("data", js.get("result", []))
    out = []
    for it in js:
        if isinstance(it, dict) and "nakdan" in it: it = it["nakdan"]
        if not isinstance(it, dict): continue
        w = it.get("word", it.get("str", ""))
        if it.get("sep") or it.get("separator"): out.append(("sep", w)); continue
        opts = it.get("options") or []
        if opts:
            o = opts[0]
            if isinstance(o, dict): o = o.get("w", o.get("word", w))
            elif isinstance(o, (list, tuple)): o = o[0]
            w = o
        out.append(("w", w))
    return out


def nakdan(text, timeout=40):
    """automatic nikud for one Hebrew sentence or line (Dicta). Returns None on failure."""
    import requests
    body = {"task": "nakdan", "data": text, "genre": "modern", "addmorph": False, "keepqq": False,
            "nodageshdefmem": False, "patachma": False, "keepmetagim": False, "useTokenization": True}
    for u in NAKDAN_URLS:
        try:
            r = requests.post(u, json=body, timeout=timeout)
            if r.status_code != 200: continue
            ws = _nk_words(r.json())
            if not ws: continue
            s = "".join(w for _, w in ws).replace("|", "")
            s = re.sub(r"[֑-ֽ֯׀׃]", "", s)        # cantillation, meteg, paseq, sof pasuq out
            return unicodedata.normalize("NFC", s)
        except Exception:
            continue
    return None


LIGHT_STRIP = re.compile(r"[\u05B0\u05BC\u05BD\u05BF]")      # shva, dagesh/mapiq, meteg, rafe


ALLOW_PLAIN = os.environ.get("PRON_ALLOW_PLAIN_HE") == "1"     # audition tools only (tools/he_voice.py), never reels


def he_mode(m):
    """nikud mode. AUTOMATIC NIKUD RULE (Noam, 18 Dec 2026): every Hebrew word sent to any voice is fully vocalised by
    code, every time; Hebrew without nikud never reaches the voice. So the default is "full" (automatic nakdan on every
    word, lexicon overrides on top), and the old "lex" / "raw" modes are read as "full". "light" (vowels without dagesh
    and shva) stays allowed. Only audition tools may send plain Hebrew (env PRON_ALLOW_PLAIN_HE=1)."""
    if m is True or m is None: return "full"
    if m in (False, "off"): m = "raw"
    if m in ("lex", "raw") and not ALLOW_PLAIN: return "full"
    return m


NAKDAN_MODEL = "dicta-il/dictabert-large-char-menaked"      # Dicta's open nakdan model (fallback when the API is down)
_NKM = {}


def nakdan_model(text):
    """automatic nikud with Dicta's open model on HuggingFace (transformers, CPU). None on failure."""
    try:
        if "m" not in _NKM:
            from transformers import AutoModel, AutoTokenizer
            _NKM["t"] = AutoTokenizer.from_pretrained(NAKDAN_MODEL)
            _NKM["m"] = AutoModel.from_pretrained(NAKDAN_MODEL, trust_remote_code=True).eval()
        out = _NKM["m"].predict([text], _NKM["t"])
        s = out[0] if isinstance(out, (list, tuple)) else out
        s = s if isinstance(s, str) else str(s)
        s = re.sub(r"[\u0591-\u05AF\u05BD\u05C0\u05C3|]", "", s)
        return unicodedata.normalize("NFC", s) if NIKUD.search(s) else None
    except Exception as ex:
        print(f"nakdan model failed: {str(ex)[:200]}", flush=True); return None


def vocalise(text):
    """automatic nikud: Dicta Nakdan API, else the open Dicta model. -> (vowelised text, engine) or (None, None)"""
    v = nakdan(text)
    if v and len(v.split()) == len(text.split()): return v, "dicta-api"
    v = nakdan_model(text)
    if v and len(v.split()) == len(text.split()): return v, "dicta-model"
    return None, None


class NikudMissing(SystemExit):
    pass


def he_pass(text, use_nikud="full", notes=None):
    """-> [(original word, tts chunk)]. Order: numbers -> lexicon -> Dicta nikud for the rest (modes "full"/"light").
    Tested 20 Nov (hevoice/audition.json): Cartesia sonic-3 reads PLAIN Hebrew better than fully vowelised Hebrew
    (every voice: plain 0.91 to 1.00 vs full nikud 0.70 to 0.82 word accuracy by Hebrew ASR), so the default is "lex"."""
    mode = he_mode(use_nikud)
    L = lex("he"); WL = L.get("words", {}); masc = set(L.get("masc_nouns", []))
    toks = text.split(); out = []
    fixed = {}                                          # lexicon phrases: several words read together (context homographs)
    bare = [NIKUD.sub("", split_tok(t)[1]) for t in toks]
    for ph_, rep in L.get("phrases", {}).items():
        pw, rw = ph_.split(), rep.split()
        if len(pw) != len(rw): continue
        for i in range(len(toks) - len(pw) + 1):
            if bare[i:i + len(pw)] == pw:
                for k in range(len(pw)): fixed[i + k] = rw[k]
    plain = [split_tok(t)[1] for t in toks]
    for i, tok in enumerate(toks):
        a, core, b = split_tok(tok); nxt = NIKUD.sub("", plain[i + 1]) if i + 1 < len(toks) else ""
        num = he_number(core, nxt, masc) if core else None
        key = NIKUD.sub("", core)
        if num: out.append([tok, a + num + b, "num"])
        elif mode != "raw" and i in fixed and NIKUD.search(fixed[i]): out.append([tok, a + fixed[i] + b, "lex"])   # lexicon phrases (homographs) override the nakdan
        elif mode != "raw" and key in WL: out.append([tok, a + WL[key] + b, "lex"])
        elif not HEB.search(core) or NIKUD.search(core): out.append([tok, tok, "keep"])      # English word, digits, or already vowelised
        else: out.append([tok, tok, "auto"])
    if mode in ("full", "light") and any(k == "auto" for _, _, k in out):
        line = " ".join(c for _, c, _ in out)
        v, eng = vocalise(line)
        vt = v.split() if v else []
        if v:
            k = 0
            for o in out:
                n = len(o[1].split())
                if o[2] == "auto": o[1] = " ".join(vt[k:k + n]) if mode == "full" else LIGHT_STRIP.sub("", " ".join(vt[k:k + n]))
                k += n
            if notes is not None: notes.append(f"nikud: {eng} ({mode})")
        elif not ALLOW_PLAIN:
            raise NikudMissing(f"AUTOMATIC NIKUD FAILED for: {line[:120]!r}. Neither the Dicta Nakdan API nor the open model "
                               f"{NAKDAN_MODEL} answered. Hebrew without nikud never goes to the voice (Noam 18 Dec): render stopped.")
        elif notes is not None:
            notes.append("nikud: FAILED, plain text sent (audition mode)")
    if mode != "raw" and not ALLOW_PLAIN:
        plain_left = [o[1] for o in out if HEB.search(o[1]) and any(HEB.search(t) and not NIKUD.search(t) for t in o[1].split())]
        if plain_left: raise NikudMissing(f"Hebrew without nikud would reach the voice: {plain_left[:5]} (render stopped)")
    return [(o[0], o[1]) for o in out]


def he_in_en(pairs, notes=None):
    """Hebrew words inside an English line (said by the English voice) are vocalised too, lexicon first"""
    L = lex("he"); WL = L.get("words", {}); idx = [i for i, (_, c) in enumerate(pairs) if HEB.search(c) and not NIKUD.search(c)]
    if not idx: return pairs
    pairs = list(pairs); rest = []
    for i in idx:
        a, core, b = split_tok(pairs[i][1]); key = NIKUD.sub("", core)
        if key in WL: pairs[i] = (pairs[i][0], a + WL[key] + b)
        else: rest.append(i)
    if rest:
        v, eng = vocalise(" ".join(pairs[i][1] for i in rest))
        if not v:
            if ALLOW_PLAIN: return pairs
            raise NikudMissing(f"AUTOMATIC NIKUD FAILED for Hebrew in an English line: {[pairs[i][1] for i in rest]} (render stopped)")
        for i, w in zip(rest, v.split()): pairs[i] = (pairs[i][0], w)
        if notes is not None: notes.append(f"nikud (Hebrew in English line): {eng}")
    return pairs


# ------------------------------------------------------------------ shared
def prepare(text, lang="en", spec_pron=None, line=None, notes=None):
    P = spec_pron or {}; line = line or {}
    if P.get("off") or line.get("pron_off"): return [(t, t) for t in text.split()]
    if lang == "he":
        return he_pass(text, use_nikud=line.get("nikud", P.get("nikud", "full")), notes=notes)
    return he_in_en(en_pass(text, P.get("lex"), notes), notes)


def tts_text(pairs): return " ".join(c for _, c in pairs)


def regroup(words, pairs):
    """Cartesia words for tts_text(pairs) -> one {word,start,end} per original word. If Cartesia split differently,
    spans are mapped proportionally (logged by the caller)."""
    ns = [len(c.split()) for _, c in pairs]; N = sum(ns); M = len(words); out = []; k = 0
    exact = (N == M)
    for (orig, _), n in zip(pairs, ns):
        if exact: a, b = k, k + n
        else: a, b = int(k * M / N), max(int(k * M / N) + 1, int(round((k + n) * M / N)))
        seg = words[a:min(b, M)] or [words[min(a, M - 1)]]
        out.append({"word": orig, "start": seg[0]["start"], "end": seg[-1]["end"]}); k += n
    return out, exact


def el_alias(pairs):
    """ElevenLabs form (not used now): phoneme chunks -> <phoneme alphabet="ipa" ph="..">word</phoneme> SSML tags"""
    o = []
    for orig, c in pairs:
        m = re.search(r"<<(.+?)>>", c)
        o.append(f'<phoneme alphabet="ipa" ph="{m.group(1).replace("|", "")}">{split_tok(orig)[1]}</phoneme>' if m else c)
    return " ".join(o)


if __name__ == "__main__":       # python3 templates/core/pron.py en "People who live in Israel read it in 1948."
    import sys
    lg, tx = sys.argv[1], " ".join(sys.argv[2:]); nt = []
    for o, c in prepare(tx, lg, notes=nt): print(f"{o:>16}  ->  {c}")
    print("notes:", nt)
