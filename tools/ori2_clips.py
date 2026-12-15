#!/usr/bin/env python3
"""ori2 clips (ori_israel_tour_v2): probe a long Drive video (info, contact sheets, whisper words, loudness envelope)
and cut short vertical clips WITH audio. Driven by ori2/jobs.json. Big sources go to /mnt (runner temp disk)."""
import json, os, subprocess, sys, math
import numpy as np

J = json.load(open("ori2/jobs.json"))
SRC = J.get("src", {})
TMP = "/mnt/ori2" if os.access("/mnt", os.W_OK) or os.system("sudo mkdir -p /mnt/ori2 && sudo chmod 777 /mnt/ori2") == 0 else "/tmp/ori2"
os.makedirs(TMP, exist_ok=True)
os.makedirs("ori2/probe", exist_ok=True); os.makedirs("templates/clips/ori2", exist_ok=True)


def sh(*a, **k):
    print("+", " ".join(str(x) for x in a)[:300], flush=True)
    return subprocess.run([str(x) for x in a], **k)


def url(fid): return f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"


def local(name):
    p = os.path.join(TMP, name)
    if not os.path.exists(p):
        r = sh("curl", "-sSL", "--fail", "--retry", "3", "-o", p + ".part", url(SRC[name]))
        if r.returncode: raise SystemExit(f"download failed {name}")
        if os.path.getsize(p + ".part") < 10_000_000: raise SystemExit(f"download of {name} is only {os.path.getsize(p + '.part')} bytes (Drive quota page?)")
        os.rename(p + ".part", p)
        print("downloaded", name, os.path.getsize(p), flush=True)
    return p


def dur(p):
    return float(sh("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p, capture_output=True, text=True).stdout.strip())


def probe(name):
    out = f"ori2/probe/{name}"
    if os.path.exists(out + "_words.json"): return
    p = local(name); D = dur(p)
    info = sh("ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate,sample_rate,channels",
              "-of", "compact", p, capture_output=True, text=True).stdout
    open(out + "_info.txt", "w").write(info)
    # contact sheets: one frame every 6 s, 5x6 tiles (3 min per sheet), timestamp burned in
    step = 6.0; per = 30; n = int(D // step)
    for s in range(0, n, per):
        t0 = s * step; t1 = min(D, t0 + per * step)
        sh("ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", f"{t0:.2f}", "-t", f"{t1 - t0:.2f}", "-i", p, "-vf",
           f"fps=1/{step},scale=256:-2,drawtext=text='%{{pts\\:hms\\:{t0}}}':x=4:y=4:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.7,tile=5x6",
           "-frames:v", "1", "-q:v", "5", f"{out}_sheet_{int(t0):05d}.jpg")
    # audio: 16 kHz mono for whisper + envelope
    wav = os.path.join(TMP, name + ".wav")
    sh("ffmpeg", "-nostdin", "-v", "error", "-y", "-i", p, "-vn", "-ac", "1", "-ar", "16000", wav, check=True)
    x = np.frombuffer(open(wav, "rb").read()[44:], np.int16).astype(np.float32) / 32768
    hop = 4000                                         # 0.25 s
    rms = [float(20 * math.log10(max(1e-6, np.sqrt(np.mean(x[i:i + hop] ** 2))))) for i in range(0, len(x) - hop, hop)]
    json.dump(dict(hop=0.25, db=[round(v, 1) for v in rms]), open(out + "_env.json", "w"))
    from faster_whisper import WhisperModel
    m = WhisperModel("small", device="cpu", compute_type="int8")
    segs, inf = m.transcribe(wav, word_timestamps=True, vad_filter=True, beam_size=1)
    S = []
    with open(out + "_tx.txt", "w") as f:
        f.write(f"language {inf.language} {inf.language_probability:.2f} duration {D:.1f}\n")
        for s in segs:
            S.append(dict(a=round(s.start, 2), b=round(s.end, 2), t=s.text.strip(), w=[[w.word, round(w.start, 2), round(w.end, 2)] for w in (s.words or [])]))
            f.write(f"{s.start:8.2f} {s.end:8.2f}  {s.text.strip()}\n")
    json.dump(S, open(out + "_words.json", "w"), ensure_ascii=False)
    # laugh candidates: loud windows (>= 1 s) outside speech segments
    sp = np.zeros(len(rms), bool)
    for s in S: sp[int(s["a"] / 0.25):int(s["b"] / 0.25) + 1] = True
    med = float(np.median(rms)); L = []
    i = 0
    while i < len(rms):
        if not sp[i] and rms[i] > med + 4:
            j = i
            while j < len(rms) and not sp[j] and rms[j] > med + 1: j += 1
            if j - i >= 4: L.append((i * 0.25, j * 0.25, max(rms[i:j]) - med))
            i = j
        else: i += 1
    with open(out + "_laughs.txt", "w") as f:
        f.write(f"median {med:.1f} dB\n")
        for a, b, d in sorted(L, key=lambda z: -z[2] * (z[1] - z[0]))[:60]: f.write(f"{a:8.2f} {b:8.2f} +{d:4.1f} dB {b - a:4.1f}s\n")


def face_x(p, ss, d, z=1.0):
    import cv2
    cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    xs = []; W = None
    for k in range(8):
        t = ss + d * (k + 0.5) / 8
        r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", p, "-frames:v", "1", "-vf", "scale=960:-2", "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        im = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_GRAYSCALE)
        if im is None: continue
        W = im.shape[1]
        f = cc.detectMultiScale(im, 1.1, 5, minSize=(30, 30))
        if len(f): x, y, w, h = max(f, key=lambda z: z[2] * z[3]); xs.append((x + w / 2) / W)
    if not xs: return 0.5
    c = float(np.median(xs))                         # face centre as fraction of width -> crop offset fraction
    vis = 9 / 16 / (16 / 9) / z                      # crop width fraction of a 16:9 frame scaled to 1920*z high
    return float(min(1, max(0, (c - vis / 2) / (1 - vis))))


def cut(c):
    o = f"templates/clips/ori2/{c['out']}.mp4"
    if os.path.exists(o): return
    p = local(c["src"])
    x = c.get("xoff", 0.5)
    if x == "auto": x = face_x(p, float(c["ss"]), float(c["dur"]), float(c.get("zoom", 1.0))); print(c["out"], "auto xoff", round(x, 3))
    vf = f"scale=-2:1920,crop=1080:1920:(iw-1080)*{x}:0,fps=30,format=yuv420p"
    if c.get("zoom"): z = float(c["zoom"]); vf = f"scale=-2:{int(1920 * z)},crop=1080:1920:(iw-1080)*{x}:(ih-1920)*{c.get('yoff', 0.3)},fps=30,format=yuv420p"
    sh("ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", c["ss"], "-i", p, "-t", c["dur"], "-vf", vf, "-c:v", "libx264", "-crf", "19", "-preset", "medium",
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", o, check=True)
    sh("ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(float(c["dur"]) / 2), "-i", o, "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", o[:-4] + ".jpg")
    json.dump(dict(c, xoff_used=x), open(o[:-4] + ".json", "w"))


for n in J.get("probe", []): probe(n)
for c in J.get("cuts", []): cut(c)
os.system("ls -la ori2/probe templates/clips/ori2 | tail -40")
