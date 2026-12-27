#!/usr/bin/env python3
"""Weekly Express sessions story (1080x1920, 10 s). Rebuilt 20 Dec 2026 after a container reset.
Base layout (logo, title, footer) is taken from the reference frame /home/claude/testi/base.png
(frame of stories/express_week_sessions_2026-12-06.mp4). Edit ROWS / COUNT / OUT, then run.
"""
import subprocess, sys
from PIL import Image, ImageDraw, ImageFont

OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/testi/week.mp4"
COUNT = "4 מפגשים אונליין השבוע"
# (time, day line, English title, Hebrew descriptor)
ROWS = [
    ("15:00", "יום ב׳ · 21.12", "AI vs Oil Spills", "הרצאה: AI שמזהה דליפות נפט"),
    ("09:30", "2× · יום ג׳ · 22.12", "English Buddies", "שיחה פתוחה באנגלית"),
    ("20:00", "יום ה׳ · 24.12", "Inside Exodigo", "הרצאה: הכירו את Exodigo"),
]
FONT = "/home/claude/fonts/Heebo.ttf"
BASE = "/home/claude/testi/base.png"
BED = "/home/claude/film/bed.wav"
W, H, FPS, DUR = 1080, 1920, 30, 10
YELLOW, SKY, WHITE, GREY = (245, 197, 24), (69, 164, 221), (255, 255, 255), (185, 195, 215)


def font(size, weight=700):
    f = ImageFont.truetype(FONT, size, layout_engine=ImageFont.Layout.RAQM)
    try:
        f.set_variation_by_axes([weight])
    except Exception:
        pass
    return f


def he(d, xy, text, f, fill, anchor):
    d.text(xy, text, font=f, fill=fill, anchor=anchor, direction="rtl", language="he")


base = Image.open(BASE).convert("RGB")
# clear the variable band (subtitle + cards) with the row colour from the left edge
clean = base.copy()
px = clean.load()
for y in range(360, 1290):
    c = base.getpixel((5, y))
    for x in range(W):
        px[x, y] = c
d = ImageDraw.Draw(clean)
he(d, (W // 2, 400), COUNT, font(52, 800), YELLOW, "mm")

GAP = 240 if len(ROWS) <= 3 else 200
TOP = 540 if len(ROWS) <= 3 else 500
CH = 165 if len(ROWS) <= 3 else 160


def card(i):
    t, day, title, desc = ROWS[i]
    im = Image.new("RGBA", (W, CH + 4), (0, 0, 0, 0))
    c = ImageDraw.Draw(im)
    c.rounded_rectangle((50, 2, 1030, CH), 28, fill=(21, 42, 81, 235), outline=(69, 164, 221, 140), width=3)
    c.rounded_rectangle((70, 20, 285, CH - 18), 20, fill=(15, 34, 68, 255))
    c.text((177, 58), t, font=font(54, 800), fill=YELLOW, anchor="mm")
    he(c, (177, 117), day, font(29, 500), GREY, "mm")
    c.text((995, 50), title, font=font(48, 800), fill=WHITE, anchor="rm")
    he(c, (995, 118), desc, font(35, 500), SKY, "rm")
    return im


cards = [card(i) for i in range(len(ROWS))]
ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                       "-r", str(FPS), "-i", "-", "-i", BED, "-t", str(DUR), "-c:v", "libx264", "-preset", "veryfast",
                       "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-shortest",
                       "-movflags", "+faststart", OUT], stdin=subprocess.PIPE)
for n in range(FPS * DUR):
    t = n / FPS
    fr = clean.copy().convert("RGBA")
    for i, cd in enumerate(cards):
        p = min(max((t - 0.4 - 0.35 * i) / 0.5, 0), 1)
        if p <= 0:
            continue
        p = 1 - (1 - p) ** 3
        a = cd.copy()
        a.putalpha(a.getchannel("A").point(lambda v, p=p: int(v * p)))
        fr.alpha_composite(a, (0, TOP + i * GAP + int((1 - p) * 40)))
    ff.stdin.write(fr.convert("RGB").tobytes())
ff.stdin.close()
ff.wait()
print(OUT)
