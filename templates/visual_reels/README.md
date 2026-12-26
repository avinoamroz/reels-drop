# Visual reels 11 to 15: how to build

- Reel names in the code: still = 12, moving = 11, line = 13, candle = 14, scroll = 15. Film code is web/<name>.js.
- `scripts.py` holds the scripts of 13, 14, 15 and writes ESTIMATED word times into web/data.json, so the pictures can be checked with no voice.
- When a voice exists: save `<name>.src.wav` and `<name>.json` (`original_words`: text, start_time, end_time), add the name to the list in `aud.py`, run it. The pictures follow the real times. Keep the script wording: scenes find their moment by the n-th time a word is said.
- `mus.py` has music for still and moving only. 13, 14, 15 still need theirs.
- `node run.js <name> stills auto`, then `python3 sheet.py <name> 7` for a contact sheet. `node run.js <name> video <from> <to> out.mp4` for the film.
- aud.py rewrites web/data.json with only the names in its list, so list every reel you need.
- Needs playwright, ffmpeg, soundfile, scipy.
