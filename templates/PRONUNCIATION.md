# Pronunciation gate (18 Dec 2026)

Guidance did not stop mispronounced names (Michael said "kha", El said "en", Gabriel and Daniel lost the final L,
"debunk" stressed on the D, ACLED read "Akl"), and Cartesia is random (the same text is right in 1 or 2 takes of 3).
So pronunciation is checked by code on every render, and a word that still fails turns the render red. Noam does not
check anything by ear: the gate decides. Code: `templates/core/pron_gate.py` (+ the nikud pass in `templates/core/pron.py`).

## What happens on every render

1. **Automatic nikud.** Every Hebrew word sent to any voice (Hebrew lines, and Hebrew words inside English lines) is
   fully vocalised by code: Dicta Nakdan API, else Dicta's open model `dicta-il/dictabert-large-char-menaked`. Lexicon
   forms win over the nakdan (e.g. מיכאל -> מִיקָאֵל, hard K). Text that already has nikud is kept. If no nakdan answers,
   the render stops: Hebrew without nikud never reaches the voice. The nikud is ONLY for the voice: subtitles and every
   on-screen Hebrew text stay plain (nikud is stripped when drawn). The vocalised text is in `out/<id>.pron.json`
   ("vocalised") and the report (`pron_gate.vocalised`).
2. **Risk scan.** Every TTS line is scanned. Risky: every lexicon word, every Hebrew word (in an English reel; in a
   Hebrew reel lexicon words and short lines), proper nouns (capitalised and not a sentence-initial dictionary word),
   acronyms, and lower case words not in `templates/data/en_words.txt`. `_safe` in the lexicon lists words never flagged.
   A risky word with no lexicon entry is auto-added as `unknown` to `voice/golden/<slug>.json` (committed by CI) with a
   target IPA from espeak-ng (English) or from its nikud (Hebrew).
3. **Takes.** A line with risky words is voiced on its own, up to 5 takes. Each risky word is cut by Cartesia's word
   timestamps and run through the phoneme recogniser (wav2vec2 xlsr-53 espeak, as in phon.yml), compared with the
   target IPA (score + the entry's rules). The first take where every risky word passes is used. Lines with no risky
   words are voiced together as before.
4. **Golden clips.** The first time a word passes, its audio is kept as `voice/golden/<slug>.wav` (raw Cartesia, per
   voice). If a word fails in all 5 takes, its golden clip is spliced into the best take (8 ms crossfades).
5. **Final gate.** After the render every risky word is cut from the final voice track and checked again
   (`pron_gate.py final`, CI step "Pronunciation gate"). Any fail: the job goes red with the word, what was heard and why.
6. **QA sheet (internal).** `out/<id>.pron.mp3` strings every risky word as spoken in the reel (about 1 s each, a beep
   between) and `out/<id>.pron.json` lists word, target IPA, heard IPA, score, pass/fail. For builders and debugging only;
   never sent to Noam.

## Add or fix a word

Edit `templates/pron_lexicon.json` -> `words`:

```json
"karmiel": {"display": "Karmiel", "match": ["karmiel"], "voice": "en",
            "tts": "<<k|ɑ|r|m|i|ˈ|ɛ|l>>", "cartesia": "k|ɑ|r|m|i|ˈ|ɛ|l", "ipa": "kɑrmiˈɛl",
            "ends": "l", "status": "approved"}
```

* `voice`: `en` (Cartesia "Noam Roz - reels") or `he` (Hebrew clone 176ee319). One entry per word and voice.
* `tts`: exactly what the voice gets. English: plain word or Cartesia phonemes `<<..>>` (put the same phonemes in
  `cartesia`, one phoneme per `|`, stress mark as its own token). Hebrew: full nikud (a qof spelling for a hard K).
* `ipa`: what the recogniser must hear. Rules (regex on the heard IPA, normalised: r-sounds as `r`, kh as `χ`):
  `has` [..], `not` [..], `ends` (last phonemes), `stress`: `enforce` (stressed vowel must be the most prominent) or
  `warn`, `min` (score, default 0.6; auto words 0.5).
* `status`: `approved` | `unknown` | `avoid` (never with this voice; `use` names the entry to use, e.g. אל -> `el`).
* `context`: `{"prev": [...], "next": [...]}` when the form depends on the neighbour (Noam / Roz).

Promote an auto-added word: copy its `entry` from `voice/golden/<slug>.json` into the lexicon, fix `tts` / `ipa`, set
`approved`. Delete `voice/golden/<slug>.wav` to force a new golden clip (e.g. after changing `tts`).

Commands:

    python3 templates/core/pron_gate.py scan specs/<id>.json     risky words + targets (no model, no TTS)
    python3 templates/core/pron_gate.py final specs/<id>.json    after a render: pron.json + pron.mp3, exit 1 on a fail
    python3 templates/core/pron_gate.py list [unknown]           the lexicon, auto-added words, golden clips
    python3 templates/core/pron_gate.py ipa "miˈkael" "m i x a e l" '{"has":["k"]}'

Spec switches: `"pron_gate": {"off": true}` (no gate, logged), `"pron_gate": {"waive": ["word"]}` (reported, never
fails), `"pron_gate": {"takes": 3}`. A cached voice (script unchanged) is checked too, and voiced again if a risky word
fails. Audition tools (tools/he_voice.py) may still send plain Hebrew (env `PRON_ALLOW_PLAIN_HE=1`); reels never.
