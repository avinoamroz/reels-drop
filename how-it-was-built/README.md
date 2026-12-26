# How it was built: source
3D scenes (three.js 0.x, files three.module.js and three.core.js from npm `three`; bgu.js is its BufferGeometryUtils) filmed frame by frame.
Scenes: tun (tunnel), har (harbor), tab (Tabernacle), mas (Masada), sky (Tel Aviv).
- `r/`: engine.js (look, text, subtitles, photos), one file per scene, *_t.json word times.
  Serve it: `cd r && python3 -m http.server 8123`. Stills: `./sh.sh <id> 3,10,cover`. Overlap check: `node chk.js <id>`. Full silent video: `./rend.sh <id>` (about 5 minutes on 4 cores).
- `a/aud.py <id>`: voice + music + sound effects (uses music16.py). `mux.sh <id> <name>` joins both.
- Paths assume the folder sits at /tmp/w (outputs in o/, v/).
- Fonts (Poppins Bold, Heebo 700/800) and photos: photo credits are in captions-and-sources.md.
- Voices: heygen/built_*.wav on this branch (cloned voice).
