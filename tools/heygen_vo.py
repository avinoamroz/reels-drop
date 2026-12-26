#!/usr/bin/env python3
"""tools/heygen_vo.py <spec id> <HeyGen create_speech JSON> : HeyGen narration -> voice/<id>_vo.wav + _vo_words.json

For reels voiced with HeyGen while Cartesia is cancelled. HeyGen's word end times come too early and clip the word tails, so
each word is extended to where the sound really stops (never into the next word)."""
import json, os, subprocess, sys, urllib.request
import numpy as np
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(sid, path):
    d = json.load(open(path)); d = json.loads(d[0]["text"]) if isinstance(d, list) else d
    pre = os.path.join(REPO, "voice", f"{sid}_vo"); tmp = pre + ".src"
    open(tmp, "wb").write(urllib.request.urlopen(d["audio_url"], timeout=60).read())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", pre + ".wav"], check=True); os.remove(tmp)
    y = np.frombuffer(open(pre + ".wav", "rb").read()[44:], np.int16).astype(np.float32) / 32768
    hop = 441; n = len(y) // hop; e = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1)); floor = max(e.max() * 0.012, 1e-4)
    ws = [w for w in d["original_words"] if any(c.isalnum() for c in w["text"])]
    out = []
    for i, w in enumerate(ws):
        lim = ws[i + 1]["start_time"] - 0.02 if i + 1 < len(ws) else n / 100 - 0.02
        k = int(w["end_time"] * 100)
        while k < min(n, int(lim * 100)) and e[k] > floor: k += 1
        out.append(dict(word=w["text"], start=round(w["start_time"], 3), end=round(max(w["end_time"], min(k / 100, lim)), 3)))
    json.dump(out, open(pre + "_words.json", "w"), indent=0, ensure_ascii=False)
    say = " ".join(L["say"] for L in json.load(open(os.path.join(REPO, "specs", sid + ".json")))["lines"] if L.get("say")).split()
    print(sid, "voice words", len(out), "script words", len(say), "seconds", round(len(y) / 44100, 2))
    if len(out) != len(say): raise SystemExit("word counts differ: the script and the recording do not match")


main(sys.argv[1], sys.argv[2])
