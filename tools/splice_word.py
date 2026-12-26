#!/usr/bin/env python3
"""tools/splice_word.py <spec id> <word index> <source id> <source word index> : replace one spoken word by a clean one of the same voice

For a word the voice read badly (capitals spelled out, "BABYLON"). Rewrites voice/<id>_vo.wav and _vo_words.json; later words move."""
import json, os, sys, wave
import numpy as np
V = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "voice"); SR = 44100


def rd(i):
    with wave.open(f"{V}/{i}_vo.wav") as w: y = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    return y, json.load(open(f"{V}/{i}_vo_words.json"))


sid, k, src, j = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
y, w = rd(sid); ys, ws = rd(src); pad = 0.03
a, b = w[k]["start"], w[k]["end"]; c, d = ws[j]["start"], ws[j]["end"]
clip = ys[int((c - pad) * SR):int((d + pad) * SR)].copy(); n = int(0.012 * SR); f = np.linspace(0, 1, n); clip[:n] *= f; clip[-n:] *= f[::-1]
pre, post = y[:int((a - pad) * SR)].copy(), y[int((b + pad) * SR):].copy(); pre[-n:] *= f[::-1]; post[:n] *= f
rms = lambda s: np.sqrt((s ** 2).mean()); clip *= np.clip(rms(y[np.abs(y) > 300]) / rms(clip[np.abs(clip) > 300]), 0.7, 1.4)
dt = (d - c) - (b - a); w[k]["end"] = round(a + d - c, 3)
for x in w[k + 1:]: x["start"] = round(x["start"] + dt, 3); x["end"] = round(x["end"] + dt, 3)
with wave.open(f"{V}/{sid}_vo.wav", "wb") as o: o.setnchannels(1); o.setsampwidth(2); o.setframerate(SR); o.writeframes(np.clip(np.concatenate([pre, clip, post]), -32767, 32767).astype(np.int16).tobytes())
json.dump(w, open(f"{V}/{sid}_vo_words.json", "w"), indent=0, ensure_ascii=False); print(sid, w[k])
