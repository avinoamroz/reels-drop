"""rehook: a new hook on a published reel. Takes the reel mp4 from the repo, cuts its first seconds (the old hook) at
`cut`, puts a new hook card in front (max 6 words with a number, on screen at frame 0, a count-up moving by 1.5 s over
a blurred, slowly zooming peek of the reel's own reveal), keeps the body untouched, and dissolves the last 1 s into
the new frame 0 (circular, starts before the source's own loop dissolve). New cover from the new hook. No new voice needed (the card runs on music and SFX);
Spoken new hook (optional): give the spec "lines" (one line, the new hook); it is voiced like any spec (Cartesia, Noam's clone),
mixed over the ducked bed, subtitled, and the card lasts as long as the line. data.brand true adds the Israel Facts mark.

data keys:
  source     repo path of the published reel, e.g. "homicide_race_v4.mp4"
  cut        seconds: where the body starts (pick a pause after the old hook line)
  hook_dur   seconds of the new hook card (default 2.2)
  peek       source time for the card's background (the reveal; no faces), default 60 % of the reel
  count      {from, to, prefix, suffix, dec, label}  the moving number on the card
  hook_y     default 760
  peek_blur, peek_dim, text_panels   background blur (default 16), brightness (default 0.36), dark panels behind the text
  peek_src   optional repo path of another clip for the card's background (e.g. a pre-rendered frame-0 map), default the source
  peek_speed playback speed of the background clip (default 0.6; "match" = (cut - peek) / card length, so the
             background reaches the cut frame as the card ends); peek_zoom extra slow zoom over the card (default 0.08)
  peek_zoom0 starting zoom of the background (default 1.0); with peek_zoom = 1 - peek_zoom0 the card ends at the
             source's own framing, so the cross-fade into the body does not jump (12 Dec)
  hook_size  hook text size in px (default 130)
  hook_font  repo path of a font for the new hook card (refresh test, e.g. "templates/fonts/Poppins-Bold.ttf")
  body_zoom  zoom of the kept body, e.g. 1.06 (centre crop; refresh test 14 Dec)
  body_hue, body_sat  hue shift in degrees and saturation factor on the kept body (refresh test)
  mask       list of {y0, y1, blur, dim}: horizontal bands of the background (output coords) blurred and dimmed with
             feathered edges, to hide the source's own old hook text and burned-in subtitles under the new card (12 Dec)
"""
import os, sys, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np
from common import *


def read_frames(src, t0, dur):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", src, "-t", f"{dur:.3f}", "-vf", f"scale={W}:{H},fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    n = len(raw) // (W * H * 3); return np.frombuffer(raw[:n * W * H * 3], np.uint8).reshape(n, H, W, 3)


def run(S):
    D = S["data"]; work = workdir(S); src = os.path.join(REPO, D["source"])
    if not os.path.exists(src): raise SystemExit(f"rehook source not found: {D['source']}")
    L = dur_of(src); cut = float(D.get("cut", 3.0)); hd = float(D.get("hook_dur", 2.2)); xf = 0.25
    VO = None; CH = []
    if S.get("lines"):                       # spoken new hook (Cartesia via the normal voice path): the card lasts as long as the line
        J = build_voice(S, work); T = Timing(J, 0.35); VO = f"{work}/vo.wav"; hd = max(hd, T.END + 0.15); CH = sub_chunks(T, S.get("subs_replace"))
    PS = D.get("peek_speed", 0.6); PS = max(0.1, (cut - float(D.get("peek", 0.0))) / hd) if PS == "match" else float(PS); psrc = os.path.join(REPO, D["peek_src"]) if D.get("peek_src") else src
    peek = float(D.get("peek", 0.0 if D.get("peek_src") else L * 0.6)); PF = read_frames(psrc, peek, hd * PS + 0.2)
    hook_img = HK.make(S["_hook"], int(D.get("hook_size", 130)), font=(os.path.join(REPO, D["hook_font"]) if D.get("hook_font") else None)); HY = D.get("hook_y", 760); CT = D.get("count")
    BR = D.get("brand")

    def frame(t):
        k = min(len(PF) - 1, int(t * PS * FPS)); z = float(D.get("peek_zoom0", 1.0)) + float(D.get("peek_zoom", 0.08)) * (t / hd)
        bl = float(D.get("peek_blur", 16)); bg = (cv2.GaussianBlur(PF[k], (0, 0), bl) if bl > 0 else PF[k]).astype(np.float32)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 0, z); bg = cv2.warpAffine(bg, M, (W, H), borderMode=cv2.BORDER_REFLECT) * float(D.get("peek_dim", 0.36))
        for mk in D.get("mask") or []:   # hide old hook text / burned subtitles in the background (feathered band)
            y0, y1 = max(0, int(mk["y0"])), min(H, int(mk["y1"])); fe = float(mk.get("feather", 28))
            band = cv2.GaussianBlur(bg[y0:y1], (0, 0), float(mk.get("blur", 30))) * float(mk.get("dim", 0.4))
            yy = np.arange(y1 - y0, dtype=np.float32); a = np.clip(np.minimum(yy, y1 - y0 - 1 - yy) / fe, 0, 1)[:, None, None]
            bg[y0:y1] = bg[y0:y1] * (1 - a) + band * a
        cv = Canvas(bg)
        if D.get("text_panels"):     # readable panels over a sharp, moving background; the source's burned subtitles band is shaded out
            cv.rrect(0, 1480, 1080, 300, 0, "#0B1730", 0.92)
            cv.rrect(40, HY - 190, 1000, 380, 44, "#0B1730", 0.78)
            if CT: cv.rrect(90, 1030, 900, 420, 44, "#0B1730", 0.78)
        if CT:
            u = eout((t - 0.3) / 1.1); v = CT.get("from", 0) + (CT["to"] - CT.get("from", 0)) * u if t > 0.3 else CT.get("from", 0)
            cv.text(WG.fmtn(v, CT.get("dec", 0), CT.get("prefix", ""), CT.get("suffix", "")), 540, 1180, 300, YEL, 1.0, maxw=960)
            if CT.get("label"): cv.text(CT["label"], 540, 1370, 56, WHITE, seg(t, 0.3, 0.8), maxw=960)
        if BR:
            import map_counter as MC
            MC.draw_brand(cv, BR if isinstance(BR, str) else "Israel Facts", 1.0)
        out = HK.paste(cv.out().astype(np.float32), hook_img, 540, HY, 0.94 + 0.06 * eout(t / 0.2), 1.0)
        if CH:
            c2 = Canvas(out); draw_subs(c2, CH, t, D.get("subs_y", 1612)); out = c2.out().astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)

    if os.environ.get("TPL_SNAPS"): return snaps(frame, work)
    # 1. hook card video + its audio (bed + whoosh + ding)
    card = f"{work}/card.mp4"; encode(frame, hd, None, card, loop=False)
    M = S.get("music") or {}; M = {"bed": M} if isinstance(M, str) else M
    n = int((hd + 0.3) * SR); b = bed(M.get("bed", "doc_piano"), hd + 0.3)[:, :n]; b *= 10 ** ((-18 - lufs_of(b)) / 20)
    import common as CM_; K = CM_._sfx_lib(); sfx = np.zeros(n)
    for t0, kind, db in ((0.0, "whoosh", -16), (1.4, "ding", -18)):
        y = K[kind](); i = int(t0 * SR); sfx[i:i + len(y)] += y[:n - i] * 10 ** (db / 20)
    if VO:   # voice on top, bed ducked under it
        import soundfile as sf_
        v, _ = sf_.read(VO); v = np.pad(v, (0, max(0, n - len(v))))[:n]; b *= 0.35; sfx *= 0.5
        b = b + np.stack([v, v]) * 0.9
    fade = np.minimum(1, (n - np.arange(n)) / (0.35 * SR)); a = (b + sfx[None]) * fade[None]
    import soundfile as sf
    sf.write(f"{work}/card.wav", a.T.astype(np.float32), SR)
    # 2. body: source from cut, last 0.5 s dissolving into the new frame 0
    f0 = f"{work}/f0.png"; cv2.imwrite(f0, frame(0.0)); BL = L - cut
    BZ = float(D.get("body_zoom", 1.0)); BH = float(D.get("body_hue", 0)); BS = float(D.get("body_sat", 1.0))
    pre = (f"scale={int(round(W * BZ / 2) * 2)}:{int(round(H * BZ / 2) * 2)},crop={W}:{H}," if BZ != 1.0 else f"scale={W}:{H},") + (f"hue=h={BH}:s={BS}," if (BH or BS != 1.0) else "")
    fc = (f"[0:v]{pre}fps={FPS},setsar=1,format=yuv420p[b];[1:v]format=rgba,fade=in:st={BL - 1.0:.3f}:d=0.9:alpha=1[o];"
          f"[b][o]overlay=shortest=1:format=auto,format=yuv420p[v]")
    body = f"{work}/body.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{cut:.3f}", "-i", src, "-loop", "1", "-framerate", str(FPS), "-t", f"{BL:.3f}", "-i", f0,
                    "-filter_complex", fc, "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "aac", "-b:a", "192k",
                    "-ar", "48000", "-t", f"{BL:.3f}", body], check=True)
    # 3. join (0.25 s cross-fade) and set loudness
    joined = f"{work}/joined.mp4"
    fc = (f"[0:v]fps={FPS},format=yuv420p,setsar=1[a];[2:v]fps={FPS},format=yuv420p,setsar=1[c];[a][c]xfade=transition=fade:duration={xf}:offset={hd - xf:.3f}[v];"
          f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo[x];[2:a]aformat=sample_rates=48000:channel_layouts=stereo[y];[x][y]acrossfade=d={xf}[m]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", card, "-i", f"{work}/card.wav", "-i", body, "-filter_complex", fc, "-map", "[v]", "-map", "[m]",
                    "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-c:a", "pcm_s16le", f"{work}/joined.mkv"], check=True)
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", f"{work}/joined.mkv", "-vn", "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(pcm, np.float32).reshape(-1, 2).T.astype(np.float64)
    aud = loudnorm(x, f"{work}/mix.m4a", M.get("lufs", -16))
    final = os.path.join(REPO, "out", f"{S['id']}.mp4"); os.makedirs(os.path.dirname(final), exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{work}/joined.mkv", "-i", f"{work}/mix.m4a", "-map", "0:v", "-map", "1:a", "-c", "copy",
                    "-shortest", "-movflags", "+faststart", final], check=True)
    return dict(voice=("new spoken hook + " if VO else "") + "source reel audio kept after the cut", source=D["source"], cut=cut, hook_dur=hd, mix=aud,
                body_kept_s=round(BL, 2))
