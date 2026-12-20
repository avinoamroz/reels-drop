#!/usr/bin/env python3
"""Express session teaser story (1080x1920, 9 s). Rebuilt 20 Dec 2026 after a container reset.
Base (logo, "join today" block, yellow CTA pill) comes from /home/claude/testi/base_teaser.png
(frame of stories/teaser_t1216_places.mp4).
Usage: teaser.py OUT "<when line, Hebrew>" "<English title>" "<Hebrew descriptor, under ~30 chars>"
"""
import subprocess, sys
from PIL import Image, ImageDraw, ImageFont

OUT, WHEN, TITLE, DESC = sys.argv[1:5]
FONT = "/home/claude/fonts/Heebo.ttf"
BASE = "/home/claude/testi/base_teaser.png"
BED = "/home/claude/film/bed.wav"
W, H, FPS, DUR = 1080, 1920, 30, 9
YELLOW, SKY, WHITE, GREEN = (245, 197, 24), (69, 164, 221), (255, 255, 255), (52, 199, 120)


def font(size, weight=700):
    f = ImageFont.truetype(FONT, size, layout_engine=ImageFont.Layout.RAQM)
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass
    return f


def fit(text, size, weight, maxw, rtl):
    while size > 30:
        f = font(size, weight)
        kw = dict(direction="rtl", language="he") if rtl else {}
        if ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(text, font=f, **kw) <= maxw:
            return f
        size -= 2
    return font(size, weight)


base = Image.open(BASE).convert("RGB")
clean = base.copy()
px = clean.load()
Y0, Y1 = 240, 1090
c0, c1 = base.getpixel((5, Y0 - 1)), base.getpixel((5, Y1 + 1))
for y in range(Y0, Y1):  # smooth vertical gradient between the clean rows above and below
    k = (y - Y0) / (Y1 - Y0)
    c = tuple(round(a + (b - a) * k) for a, b in zip(c0, c1))
    for x in range(W):
        px[x, y] = c
d = ImageDraw.Draw(clean)
d.text((W // 2, 330), "מה אתם עושים", font=font(76, 800), fill=WHITE, anchor="mm", direction="rtl", language="he")
d.text((W // 2, 465), WHEN, font=fit(WHEN, 88, 800, 1000, True), fill=YELLOW, anchor="mm", direction="rtl", language="he")

box = Image.new("RGBA", (W, 430), (0, 0, 0, 0))
b = ImageDraw.Draw(box)
b.rounded_rectangle((50, 2, 1030, 418), 36, fill=(23, 43, 84, 240), outline=(69, 164, 221, 220), width=3)
b.text((980, 62), "הרצאה אונליין באנגלית", font=font(36, 700), fill=GREEN, anchor="rm", direction="rtl", language="he")
b.text((W // 2, 178), TITLE, font=fit(TITLE, 78, 700, 900, False), fill=WHITE, anchor="mm")
b.text((W // 2, 318), DESC, font=fit(DESC, 44, 500, 900, True), fill=SKY, anchor="mm", direction="rtl", language="he")

ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-i", BED, "-t", str(DUR), "-c:v", "libx264", "-preset", "veryfast",
                       "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
                       "-af", f"afade=t=out:st={DUR-1}:d=1", "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for n in range(FPS * DUR):
    t = n / FPS
    fr = clean.copy().convert("RGBA")
    p = min(max((t - 0.3) / 0.6, 0), 1)
    if p > 0:
        p = 1 - (1 - p) ** 3
        a = box.copy()
        a.putalpha(a.getchannel("A").point(lambda v, p=p: int(v * p)))
        fr.alpha_composite(a, (0, 640 + int((1 - p) * 50)))
    ff.stdin.write(fr.convert("RGB").tobytes())
ff.stdin.close()
ff.wait()
print(OUT)
