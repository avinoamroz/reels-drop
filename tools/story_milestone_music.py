#!/usr/bin/env python3
"""Celebration bed for story_7000_v2: repo kit_music('bounce') (118 BPM marimba pop, original procedural, no licence needed),
bar downbeat + boom + sparkle on the 7,000 reveal (2.6 s), riser into it, stamp thunks on scene cuts. Writes 48 kHz stereo wav."""
import sys
sys.path.insert(0, "/home/claude/rd_wb/templates/core")
import numpy as np, subprocess
import music as M

SR = M.SR
DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 22.0
REVEAL = 2.6
CUTS = [5.0, 10.0, 14.0, 18.0]
bpm = 118; bar = 4 * 60 / bpm
# music time m maps to video time v = m - off; put a bar downbeat (bar 2) exactly on the reveal
off = 2 * bar - REVEAL
bed = M.kit_music(DUR + off + 2, "bounce", seed=3)
i0 = int(off * SR); n = int(DUR * SR)
bed = bed[:, i0:i0 + n].copy()
t = np.arange(n) / SR
bed *= np.minimum(1, t / 0.12)
bed *= np.minimum(1, (DUR - t) / 1.6)
# a bit quieter before the reveal so the drop lands
bed *= np.where(t < REVEAL, 0.7, 1.0)[None, :]

def add(sig, at, g):
    if sig.ndim == 1:
        sig = np.stack([sig, sig])
    i = int(at * SR); j = min(n, i + sig.shape[1])
    if j > i:
        bed[:, i:j] += g * sig[:, :j - i]

# riser into the reveal
d = 1.6; tr = np.arange(int(d * SR)) / SR
nz = np.random.default_rng(4).standard_normal(len(tr))
riser = M.sweep(nz, 400 + 5000 * (tr / d) ** 2, 300, 7000) * (tr / d) ** 2
add(M.norm(riser), REVEAL - d, 0.18)
# reveal: boom + bright sparkle chord
add(M.soft_hit(1.8), REVEAL, 0.55)
ts = np.arange(int(1.4 * SR)) / SR
sp = sum(np.sin(2 * np.pi * f * ts) * np.exp(-ts * 3.5) for f in (1046.5, 1318.5, 1568.0, 2093.0))
add(M.norm(M.room(sp, 1.0, 0.3)), REVEAL, 0.22)
for c in CUTS:
    add(M.stamp(int(c)), c, 0.28)
bed /= np.abs(bed).max() + 1e-9
bed *= 0.9
raw = (bed.T.astype(np.float32)).tobytes()
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-",
                "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", "48000", sys.argv[1]], input=raw, check=True)
