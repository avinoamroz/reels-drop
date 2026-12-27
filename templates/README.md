# Reel templates (spec to reel on GitHub)

> **Pronunciation gate (18 Dec 2026), on every render.** Hebrew sent to any voice is vocalised automatically (Dicta
> Nakdan, lexicon overrides on top; the render stops if no nakdan answers; on-screen Hebrew stays plain). Every
> narration line is scanned for risky words (lexicon words, Hebrew, proper nouns, acronyms, non-dictionary words);
> those lines get up to 5 takes, each risky word is checked by a phoneme recogniser against the target IPA in
> `templates/pron_lexicon.json`, and a word that fails every take gets its golden clip (`voice/golden/<slug>.wav`)
> spliced in. After the render the job goes RED if any risky word still fails. Internal QA files:
> `out/<id>.pron.json` (target vs heard IPA, vocalised text) and `out/<id>.pron.mp3`. Noam does not check by ear.
> How it works and how to add a word: `templates/PRONUNCIATION.md`.

One short JSON spec in `specs/<id>.json` becomes one finished reel. Push the spec and the `spec-render` workflow
(`.github/workflows/spec-render.yml`) renders it on GitHub: voice, render, transcript check, then it commits

| file | what |
|---|---|
| `out/<id>.mp4` | the reel, 1080x1920, 30 fps, AAC 48 kHz, mix at -16 LUFS (spec `music.lufs`) |
| `covers/<id>_cover.jpg` | 1080x1920 cover, hook in huge text inside the centre 1080x1440 grid-safe area |
| `previews/<id>_540.mp4` | 540p preview for the review card |
| `out/frames/<id>_{0,1,3,last}.jpg` | frame grabs at 0 s, 1 s, 3 s and the last frame |
| `out/<id>.report.json` | duration, loudness, transcript match score (per line, MISS under 0.8), lint warnings, caption, sources |

Nothing is posted and nothing is approved by this pipeline. Specs named `test_*` are tests and never go to the Launch Map.

## Safe layout and the layout check (14 Dec 2026)

Noam: text overlapped and sat under Instagram's UI. Every render now runs a layout pass (`core/common.py` `layout_pass`,
inside `encode`): every 0.25 s it records each drawn TEXT element (titles, subtitles, source labels, map labels, pin tags,
bar labels and values, counters, overlays, hook card, comment text) with its box -> `out/<id>.layout.json`, and
`core/layout_check.py` fails the render when two text boxes overlap or a text box leaves the usable box
x 60 to 920, y 250 to 1500 (Instagram covers the top 250 px header, the right 160 px buttons and the bottom 420 px caption).
Maps, photos, panels, flags and emoji are backgrounds and exempt. `previews/<id>_igmask.jpg` is a contact sheet of the
8 busiest frames with the IG mask drawn on top and every text box outlined (green ok, red violation). The report gets
`"layout": {result, enforced, violations, warnings}`; the spec-render job goes red on a fail (outputs are still committed).

`map_counter`, `data_race`, `scorecard` and `photo_story` use the safe layout by default (spec `"layout": {"legacy": true}`
keeps the old positions and only reports): text centred on x 490, max width 860; zones: title 250 to 520 (title_y 400 to
430, never under the header), main visual 540 to 1260 (bars panel, counter, big number, overlays, map labels), source
label 1270 to 1310 (y 1290, one line, two only if it must), photo credit y 1236, subtitles 1330 to 1480 (y 1405).
Max 2 text layers: when a card or chart comes in the map dims to 25% and map labels fade out; panels behind tables are
solid. Map labels are clamped inside the box (x) and kept off screen outside the main visual zone (y); a label kept off
is a report warning ("move the camera"). Other templates are unchanged: their layout is reported, not enforced.

  python3 templates/render.py specs/<id>.json --layout-only   voice + layout pass only (no video), exit 1 on fail
  python3 templates/core/layout_check.py <id> [--strict]      re-check out/<id>.layout.json
  Actions: spec-render, Run workflow, ids, mode "layout"      the same on GitHub (commits layout.json + igmask)

## Templates

| template | the format | what it needs |
|---|---|---|
| `map_counter` | motion opener (globe spin, map tear, fold ...) with the hook from frame 0, region zoom, live counter, pins, bar cards, big number, source chips, end card, loop back into the opener | lines + voice, `data.cam0`, counter steps, pins, bars |
| `data_race` | bar race over time from a CSV or inline table, ranks glide, year label, callout card | lines + voice, `data.csv` or `data.table` |
| `scorecard` | live "0 out of 4" scorecard, countries around Israel first, sorted best first, "no data" pills, live score per row. Theme mode (23 Nov, `specs/anthems_compare.json`): `"score": false` (no score, up to 6 one-word columns), `"fill": "rows"` (each row fills at its own `at`, the active row glows sky), `data.photos` (full-bleed real photos between beats, credit line), Syria drawn as its current flag | lines + voice, `data.columns` (max 4, each with an icon; 6 with `score: false`), `data.rows` |
| `scorecard_panel` | one persistent glass scorecard (16 Dec 2026): a translucent navy panel in the same place for the whole reel over the holo map. Row labels appear one by one, countries are scored a few columns at a time (each cell pops on its beat, ticks / crosses / amber "partly, no point" / red badges like DEATH / "NO DATA" pills, live score), the last step highlights one column in gold among its neighbours ("?" until it fills). The map camera flies to each scored country, lifts it and fills it with its flag, with a "TURKEY 4/7" chip on a leader line. Fact chips (tracked mono source line + one line, optional real photo + credit) carry the payoffs; `panel_hide` + `cams` + `labels` give a labelled map close-up (balance line); DEBUNK / IDEA and follow end cards; loops to the hook. Brand strip "ISRAEL FACTS · NOAM ROZ · <TOPIC> 2026" at y 276, one title line (key word in sky), subtitles in their own band (1320 to 1440) with a small Hebrew line (`lines[i].he`) at y 1472 | lines + voice, `data.rows`, `data.countries`, `data.steps`, `data.facts`, `data.labels`, `data.cards`, `data.loop_at` (docstring in `scorecard_panel.py`; example `specs/muslims_freest_v2.json`) |
| `measure_board` | one measure at a time, full screen (16 Dec 2026, lib_kids_rights_v2): holo map + hook, then per measure a "TEST 1 OF 6" line, the title big and horizontal with a small Hebrew line, one glass board of horizontal country rows (flag, name 64 px, value pill or tick/cross) sorted best first, highlighted row in gold, "no data" pills; a final board with each country's tests led as ticks in numbered slots and "x/N"; fair-notes card, DEBUNK / IDEA and follow cards, loops to the hook. No rotated text, no card over a board | lines + voice, `data.measures`, `data.final`, `data.countries`, `data.notes`, `data.cards`, `data.loop_at` (docstring in `measure_board.py`) |
| `slang_scene` | Express: stick-figure scene first, Hebrew word as a small bottom line, 2 or 3 English options, mini chat, "Save this for your next meeting"; blue = active/speaker, orange = passive, red = new | lines + voice, `data.speaker`, `data.options`, `data.chat` |
| `pun_sequence` | humour: one stick figure ("little Roth") grows up, one pun per stage; each scene slides in, a big label pops on the pun word (changed part in yellow), optional small note; hook over the first scene, loops back | lines + voice, `data.stages` [{scene, at, tag, label, label_at, note}], `subs_replace` for hyphenated puns, `cover.bg: "scene"` |
| `classroom` | story + data: cartoon classroom, every kid a country (flag + name on the desk), hook on the board at frame 0, labelled troublemakers (groups or regimes only) throw paper at the hero who types and blocks, notes to classmates, then the board zooms to full screen: stat card, ranking sorted best first ("no data" pills, hero slot waits), two-number verdict, zoom back for the end card | lines + voice, `data.kids`, `data.bullies`, `data.stat`, `data.ranking`, `data.verdict` (docstring in `classroom.py`) |
| `two_paths` | split screen of two sides with a ground cutaway: soldier, shield, house and shelter on the left; houses, civilians and a tunnel with generic fighters on the right; camera moves split / left / right; sourced quote cards in the top area with focus rings; hook over the split from frame 0, loops back | lines + voice, `data.views`, `dome_at`, `shelter_at`, `tunnel_at`, `fighters_at`, `big`, `quotes`, `focus`, `tags`; `cover.bg: "scene"` |
| `crowd_equals` | data story: "1 Israeli = N neighbours". One sky-blue figure left, a regional map with the beat's country tinted sky (never red), a neutral white crowd of N figures pops in (fractional N: the last figure is cut), the equation counts up; bar cards between beats; emoji/flag icons; loops back to the single figure | lines + voice, `data.beats` [{code, demonym, flag, ratio, txt, tag, lon, lat, at}], `data.bars`, `data.icons` (docstring in `crowd_equals.py`) |
| `versus_card` | data story: one live scorecard per country, "<country> today" vs "at Israel's level" on up to 6 measures; rows fill on their anchors (or fast), a row glows while the voice talks about it, the "Upgrades" score counts up live ("same" rows show =), a yellow sticker (e.g. "16x income") pops; summary bar cards sorted best first; end card with a second balance line; loops back to the hook | lines + voice, `data.measures`, `data.israel`, `data.cards`, `data.bars` (docstring in `versus_card.py`) |
| `story_climb` | first-person story: one minimal female stick figure, scene by scene (film-strip tornado, rock wall on a rope, falls, a closing door, pharmacy and pill boxes, endless peaks, 5% dots, speech bubble, the woman and the little girl), cross dissolves, titles, small notes, credit; loops back | lines + voice, `data.scenes` [{scene, at, tag}], `data.titles`, `data.notes`, `data.credit` (docstring in `story_climb.py`) |
| `stock_chart` | numbers over time as stock charts: map with the hook at frame 0, then one full-screen chart per place (own scale, own year range), the line draws left to right, green rising, red falling, grey flat, ticker header ("IRAQ <150k [down] 90%") counting with the line head, tick sounds; photos between beats, recap grid of sparklines, end card, map + hook again for the loop | lines + voice, `data.map`, `data.charts`, `data.recap`, `data.photos` (docstring in `stock_chart.py`) |
| `zoom_stock` | "zoom out on the chart": dark trading screen, vertical 0 to 100 scale opened zoomed in (gold UTOPIA line at 100, Israel's line + mini map below, hook over the top band), red flaw blocks drop into the gap with band photos, then the scale zooms out to 0 to 100 and the neighbours' lines draw in with right axis price tags, bar cards, end card, zoom back in for the loop | lines + voice, `data.scale`, `data.utopia`, `data.israel`, `data.blocks`, `data.rows`, `data.bars`, `data.photos` (docstring in `zoom_stock.py`) |
| `cine_timeline` | "history in 60 seconds" documentary look: full bleed, no cards. Beats alternate every 2 to 4 s between a dark minimal map (near-black sea, charcoal land, thin borders, small uppercase grey labels; territory fills change in soft blues and muted browns per year; whole land of Israel always drawn, West Bank and Gaza a different shade, Green Line green; slow camera push) and full-bleed REAL archival photos (Ken Burns, muted film grade, grain, tiny credit). Big white karaoke subtitle one word at a time, year label top left (rolls), thin timeline scrubber with a moving dot, small source label under the year, hook from frame 0, `{"follow": true}` line, balance line as plain text, loops to frame 0. Photos are repo paths (e.g. `photos/gl_x.jpg` from photos.yml) and are pulled into the sparse CI checkout automatically | lines + voice, `data.span`, `data.years` [{at, year, label}], `data.beats` [{at, kind: map (cam0, cam1) or photo (file, credit, kb)}], `data.states` [{at, fills}], `data.labels`, `data.marks` (docstring in `cine_timeline.py`; example `specs/golan_100_years_cine.json`) |
| `name_sign` | story: famous street names that are surnames. Frame 0 a signpost (one arrow per name) under the hook; each beat a blue Israeli street sign (Hebrew + English) drops in and a drawn scene acts out the surname's meaning (shield, green, falcon, cape, island); the post and hook come back on the loop line | lines + voice, `data.post`, `data.beats` [{at, he, en, tag, scene, scene_at, swap_at, extra}], `data.hook_back` (docstring in `name_sign.py`) |
| `pet_story` | story: "If Israel were a dog / a cat". One original cartoon pet (dog or cat) with a blue collar and an Israeli flag tag sits centre stage; frame 0 is its sky silhouette with a big yellow "?" under the hook. Each beat maps a trait to a sourced fact: eased mood change (ears, eyes, mouth, tail), a drawn prop (lens, bulb, home, dome, bark, drip, bowl with a friend pet, spot, flag, medals, devices), optional move (shrink, flip = lands on its feet); info zone under the pet shows a counting number card, a text card or a real photo panel with credit; optional nine-lives heart row; loop line brings the silhouette and hook back | lines + voice, `data.pet`, `data.beats` [{at, mood, prop, move, extra}], `data.cards`, `data.lives`, `data.quiz` (docstring in `pet_story.py`; examples `specs/israel_dog.json`, `specs/israel_cat.json`) |
| `say_it` | "Words for what you already feel": frame-0 hook over a typing bubble, a simple drawn situation (dinner, group chat, comments, office; no faces), THE SENTENCE huge with each word landing on its voice timestamp (yellow key words, "SAY THIS"), 1 to 3 sourced fact cards (photo band edge to edge, counting yellow number), a shorter "SAVE THIS" card with a send-it line, a debate card with the series' sentences as chips, follow card, loop back to frame 0. Built for saves and shares | lines + voice, `data.hero` {lines, text}, `data.scene`, `data.facts`, `data.save`, `data.debate`, `data.part` (docstring in `say_it.py`) |
| `whiteboard_math` | deadpan "whiteboard math" comedy (itsbobbyfinn format, Noam 5 Dec): white scene line on top (the hook, max 8 words), a clean whiteboard fills the frame, handwritten equations (Permanent Marker, *x* = blue ink on a yellow highlighter swipe) write on one line per beat with a marker riding the ink and a soft marker squeak; red circle / underline / box marks, strike-through, eraser wipes between pages, optional running-total box, polaroid photos magneted to the board (credit on the polaroid), connect-the-dots ending drawn on the board, the last line rewrites frame 0 for the loop. Bottom-left avatar slot (x 20, y 1290, 440x630) kept free of text for a HeyGen avatar of Noam later | lines + voice, `data.pages` [{lines: [{text, at, pre, mark, mark_at, strike_at, color}]}], `data.photos`, `data.dots`, `data.total` (docstring in `whiteboard_math.py`; example `specs/whiteboard_un_math.json`) |
| `capital_timeline` | "how long has it been the capital?" (18 Dec 2026, jerusalem_capital_timeline): one glass panel over the holo map, a time axis from 1000 BCE to today; the hero row draws segment by segment with a playhead and a big rolling year (solid sky = self-ruled capital, dim sky = under empires, grey hatched = no capital of its own, amber marks), one mono callout at a time; then other capitals pop in underneath (flag, name, yellow "since" year, short muted bar) while the map flies out and lights each country; total card (rolling number + comparison bars), question card, loops to the hook | lines + voice, `data.hero` {segs, marks, callouts}, `data.rows`, `data.axis`, `data.total`, `data.question`, `data.loop_at` (docstring in `capital_timeline.py`) |
| `rehook` | a published reel with a new hook card (max 6 words with a number, frame 0, count-up moving by 1.5 s) instead of its first seconds; body kept; new cover | `data.source` (repo mp4), `data.cut`; no voice |
| `face_hook` | Noam's own face clip opens a published reel: his real voice (lips in sync), clip hflipped, big hook text over his chest, Israel Facts mark, subtitles of exactly `data.said` (timed by faster-whisper); hard cut into the source after its own hook line; rest kept; follow line in the reel clone (ref/follow_line_tts_chain.wav, Noam 22 Nov) replaces the TTS one or is inserted before the final lead-in; face levelled separately, then -16 LUFS; loops into the new frame 0 | `data.clip`, `data.said`, `data.source`, `data.cut` or `data.cut_after`, `data.follow` (docstring in `face_hook.py`) |

Follow line (Noam 22 Nov, replaces the 15 Nov recording): `{"follow": true}` on a line gives say "If you love Israeli facts, follow Noam Roz for more.", screen "Like Israel facts? Follow *@noamroz__*" and wav `ref/follow_line_tts.wav`, a RAW Cartesia take of the reel clone voiced in context (tools/follow_tts.py, workflow follow-tts) with `_words.json`; at render it gets the same house chain, tempo and loudness as the narration, so it blends. Old specs that name `ref/follow_line_noam.wav` are switched to it automatically; `"own_voice": true` keeps Noam's recording.

Recorded lines (15 Nov): a spec line with `"wav": "ref/follow_line_noam.wav"` (and its `say` text for subtitles and the transcript check) is placed from that recording instead of TTS (no house chain, silence trimmed, loudness matched to the voice); use it for Noam's own follow line. map_counter (15 Nov): `clock` (running year clock, `era` for BCE/CE), counter steps with `text`/`src` (ranges, "No reliable count"), highlight `color`/`alpha`/`flash` and `year` timing, `israel_at` (Israel plain until that anchor). Examples: specs/conquest_waves.json, specs/countries_clock.json.

Shared pieces (`core/common.py`): hook card at frame 0 (`opener/hook.py`), burned-in subtitles from the Cartesia word
timings, music bed (`doc_piano`, `journey`, `bounce`, `skip`, `warm` or `file:<repo path>`) at -16 LUFS ducked 9 dB
under speech, synthesised SFX, final two-pass loudnorm, circular ending (the last 0.5 s dissolves into frame 0, or into
the opener's frame 0), end card (balance line + CTA pill), cover generator, 540p preview, frame grabs.
Design: navy gradient, sky #45A4DD, yellow numbers, Inter Display ExtraBold, body text 64 px and up, nothing under 36 px,
max 12 English words per card (lint enforces), whole land of Israel gold with West Bank and Gaza a darker gold and the
Green Line green (`core/base.py` MapR, same as the 9 Nov remakes).

## Holo map style and the v2 cover (16 Dec 2026)

Learned from a competitor's design (principles only, none of their brand, wording or images): one persistent frame of
reference, a map that flies to what is being scored, a tiny brand strip, few text layers on one grid, covers as a strict system.

- **Holo map** (`core/holo.py`): dark blue ocean with a faint 5 degree grid, navy land, coastlines and borders glowing cyan,
  scanlines and a slow scan band. Countries can be lit (cyan tint) or lifted (3D extrude, teal walls) and filled with
  their flag (Noto flag, cover fit). Map rules kept: the whole land of Israel, Judea and Samaria (West Bank) and Gaza a
  slightly different shade, the Green Line green, place labels >= 40 px (white, dark outline); never "Palestine" as a country.
  `scorecard_panel` always uses it; `map_counter` with `"data": {"map_style": "holo"}` (a highlight with `"flag": "TR"`
  is lifted and flag-filled; `"flag": "IL"` on code `ISR` lifts the whole land of Israel).
- **Brand strip**: `holo.mono()` tracked mono caps (DejaVu Sans Mono Bold), "ISRAEL FACTS · NOAM ROZ · <TOPIC> 2026"
  (spec `data.brand.topic`), yellow dots, inside the safe zone (y 276). `holo.chip()` draws the "TURKEY 4/7" label chips.
- **Cover v2** (`cover_v2.py`, every new reel from now on): `"cover": {"style": "v2", "photo": "photos/<x>.jpg",
  "focus": [fx, fy], "line1": "...", "line2": "BIG GOLD CAPS", "sub": "7 QUESTIONS · 11 COUNTRIES · ..."}`. A real photo on
  the top two thirds fading into navy, a thin gold frame inset, line 1 white, line 2 big gold caps, a thin gold divider, a
  tracked mono subline, the small "NR" mark; all inside the profile-grid crop (y 240 to 1680). Without `photo` a blurred
  frame at `cover.t` is used. Credit the photo in the caption. Old covers (no `style`) are unchanged.

## Spec format

```json
{
 "id": "un_15_of_26",                      // = file name, lower case, digits, _
 "account": "noamroz__",                  // or "expressenglishcom"
 "template": "map_counter",
 "hook": "*15* of *26* UN|condemnations?", // max 6 words, a number, | = line break, *word* = gold
 "opener": {"style": "globe_spin_whip"},  // map_counter only: globe_spin_fast/_reverse/_whip/_night, globe_unpeel, map_tear, map_tear_v2, map_fold, map_puzzle, map_crumple
 "music": {"bed": "doc_piano", "lufs": -16},
 "voice": {"tempo": 1.1},                  // optional; "file": "voice/x.wav" to use a given recording
 "lines": [                                // one per spoken sentence group, in order
  {"say": "Fifteen out of twenty-six U.N. condemnations. One country.", "gap": 0.45},
  {"say": "Every year ... Let's watch the scoreboard.", "screen": "UN General Assembly *2025:* who got condemned?", "at": "L1:watch"}
 ],
 "data": { ... template specific, see the docstring at the top of each template file ... },
 "sources": [{"label": "UN Watch, UNGA resolutions", "year": 2025, "at": "L1", "until": "L7"}],
 "end": {"at": "L10", "balance": "Israel's war in Gaza deserves *scrutiny,* like any war.", "cta": "Comment SAFE for the sources"},
 "caption_en": "...", "caption_he": "...", "hashtags": ["#Israel"],
 "cover": {"t": 14.0, "big": "15 / 26", "text": "UN condemnations:|*one* country?"}
}
```

Time anchors (everywhere a time is asked for): `12.5` seconds, `"L3"` start of line 3 (0 based), `"L3e"` its end,
`"L3:fifteen"` the word, `"L3:one#2"` second "one", `"L3:fifteen+0.2"`, `"END-2"`. The voice's word timestamps
place everything, so a re-voice keeps the sync.

Lint (runs first, fails the job): no em or en dashes anywhere, HAMAS in caps, hook max 6 words, max 12 words per screen
card, file name = id, account valid. Warnings (go into the report): hook without a number, source without a year, no sources.
Your part, not the lint's: per capita by default, real sources and quotes, the CTA keyword is live in ManyChat, recognisable
people have media consent, the cover frame (`cover.t`) has no faces.

## Example spec per template

Full files in `templates/examples/` (the race and scorecard numbers there are placeholders: research and source before use).

**map_counter** (`examples/map_counter.json`, = `specs/test_map_un.json`)
```json
"data": {"cam0": [36.0, 31.5, 24.0],
 "cams": [{"at": "L1-0.2", "view": [18, 30, 205, 610], "dur": 1.4}],
 "highlight": [{"at": "L2", "until": "L7", "code": "RUS"}],
 "pins": [{"at": "L2", "until": "L7", "lon": 37.6, "lat": 55.75, "label": "Russia 6"}],
 "counter": {"label": "Condemnations", "of": 26, "steps": [{"at": "L2", "value": 6}, {"at": "L6:fifteen", "value": 26}]},
 "bars": [{"at": "L7:per", "until": "L9", "rows": [{"label": "Israel", "flag": "IL", "value": 14.9, "hl": true}]}],
 "big": [{"at": "L9", "value": 1100, "from": 1, "suffix": "x", "sub": "the rest of the world"}]}
```

**data_race** (`examples/data_race.json` + `examples/data_race_example.csv`)
```json
"data": {"csv": "templates/examples/data_race_example.csv",
 "meta": {"Israel": {"flag": "IL", "hl": true}, "Egypt": {"flag": "EG"}},
 "at": "L0+1.0", "until": "L5", "holds": {"1967": 1.2}, "top": 5, "dec": 1, "suffix": "M",
 "unit": "population, millions", "callouts": [{"at": "L5", "until": "L6", "text": "*17x* in one lifetime"}]}
```

**scorecard** (`examples/scorecard.json`)
```json
"data": {"columns": [{"label": "Women vote", "icon": "🗳️", "at": "L1:vote"}, {"label": "Criticise", "icon": "📢", "at": "L2:criticise"}],
 "rows": [{"label": "Egypt", "flag": "EG", "cells": ["Y", "N"]}, {"label": "Lebanon", "flag": "LB", "cells": ["Y", null]},
          {"label": "Israel", "flag": "IL", "cells": ["Y", "Y"], "hl": true}],
 "verdict": [{"at": "L5", "until": "L6", "text": "Only *one* gets 4 out of 4"}]}
```

**slang_scene** (`examples/slang_scene.json`, the walla reel)
```json
"data": {"he": "וואלה", "setting": "coffee",
 "speaker": {"name": "Emma", "says": "I'm moving to Tel Aviv!", "at": "L0:i'm"},
 "options": [{"tag": "Casual", "text": "*No way!*", "at": "L1:no"}, {"tag": "At work", "text": "*Wow,* that's big news!", "at": "L3:wow"}],
 "chat": [{"who": "them", "text": "I ran a marathon on Friday.", "at": "L4"}, {"who": "me", "text": "*Really?* How did it go?", "at": "L5"}],
 "save": {"at": "L7"}}
```

**rehook** (`examples/rehook.json`, = `specs/test_rehook_homicide.json`)
```json
"hook": "Who has *4x* Israel's|murder rate?",
"data": {"source": "homicide_race_v4.mp4", "cut": 2.55, "hook_dur": 2.2, "peek": 22.0,
 "count": {"from": 1, "to": 4, "suffix": "x", "label": "Israel's murder rate"}}
```
`cut` = a pause right after the old hook line (look at the source's ASR in `render/done/<id>.asr.txt` or its word timings).

## Running

- GitHub: commit `specs/<id>.json` (no `[skip ci]`) and push. Several specs in one push render in parallel (matrix, up to 20).
  Re-render: Actions, spec-render, Run workflow, ids `a b c`.
- Watch: `gh run list --workflow spec-render.yml`, then the report: `out/<id>.report.json`.
- Local look without a video (cheap, no disk): `TPL_SNAPS=0,3,10 python3 templates/render.py specs/<id>.json`
  (needs the voice locally) writes `/tmp/tpl_<id>/snaps.png`. Lint only: `--lint`.
- Voice: with the repo secret `CARTESIA_API_KEY` the job calls Cartesia directly (sonic-3, voice "Noam Roz - reels"
  `cd06f613-...`, SSE with word timestamps, Cartesia-Version 2025-04-16: the same body as Make TTS1) and commits
  `voice/<id>_vo.wav`, `_words.json` and a script hash, so re-renders of an unchanged script cost nothing. Without the
  secret it uses `voice/<id>_*.wav` + `_words.json` from the repo, or fails with a clear message.
- Other voices (spec `voice.id`): any Cartesia voice id instead of Noam's clone (e.g. a stock female voice for someone else's story);
  add `"chain": "plain"` to skip the Noam pitch/bass chain (atempo only). The voice id is part of the script hash, so a change re-voices.
  Specs without `voice.id` are unchanged. Music bed `soft_piano` (gentle piano + strings, no drums; `music.lift` anchor turns it hopeful).
