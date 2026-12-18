#!/usr/bin/env python3
"""Milestone follower story for @noamroz__ (Israel Facts). Rebuild of story_6000_v4 look.
Usage: build_story.py out.mp4 audio_src.mp4
"""
import sys, math, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DUR = 1080, 1920, 30, 22.0
N = int(DUR * FPS)

# ---- content (only this block changes between milestones) ----
COUNT = 7000
GOAL = "50,000"
GOAL_SUB = "by March"
GOAL_FRAC = 7000 / 50000
AT_LINE = "we're at 7,000"
# ---------------------------------------------------------------

POP = "/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf"
IM = "/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf"
ISB = "/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf"
IB = "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf"
YEL = (255, 204, 41)
SKY = (69, 164, 221)
WHITE = (255, 255, 255)
NAVY_TXT = (18, 28, 52)

_fc = {}
def F(p, s):
    k = (p, s)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(p, s)
    return _fc[k]

def txt(s, font, size, color, track=0):
    f = F(font, size)
    if track == 0:
        l, t, r, b = f.getbbox(s)
        asc, desc = f.getmetrics()
        im = Image.new("RGBA", (r - l + 8, asc + desc + 8), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((4 - l, 4), s, font=f, fill=color + (255,))
        return im
    l, t, r, b = f.getbbox(s)
    asc, desc = f.getmetrics()
    tr = track * size
    wid = int(f.getlength(s) + tr * (len(s) - 1)) + 16
    im = Image.new("RGBA", (wid, asc + desc + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for i, ch in enumerate(s):
        x = f.getlength(s[:i]) + tr * i
        d.text((8 + x - (l if i == 0 else 0) * 0, 4), ch, font=f, fill=color + (255,))
    bb = im.getbbox()
    return im.crop((bb[0] - 4, 0, bb[2] + 4, im.height)) if bb else im

def heart(size, color):
    S = size * 4
    im = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(im)
    r = S * 0.27
    d.ellipse([S*0.5 - 2*r + S*0.02, S*0.12, S*0.5 + S*0.02, S*0.12 + 2*r], fill=255)
    d.ellipse([S*0.5 - S*0.02, S*0.12, S*0.5 + 2*r - S*0.02, S*0.12 + 2*r], fill=255)
    d.polygon([(S*0.5 - 2*r + S*0.035, S*0.12 + r*1.25), (S*0.5 + 2*r - S*0.035, S*0.12 + r*1.25), (S*0.5, S*0.92)], fill=255)
    m = im.resize((size, size), Image.LANCZOS)
    out = Image.new("RGBA", (size, size), color + (0,))
    out.putalpha(m)
    return out

def hcat(a, b, gap):
    h = max(a.height, b.height)
    im = Image.new("RGBA", (a.width + gap + b.width, h), (0, 0, 0, 0))
    im.alpha_composite(a, (0, (h - a.height) // 2))
    im.alpha_composite(b, (a.width + gap, (h - b.height) // 2 + 6))
    return im

# ---------- easing ----------
def clamp(x): return max(0.0, min(1.0, x))
def ease_out(x): x = clamp(x); return 1 - (1 - x) ** 3
def ease_io(x): x = clamp(x); return x * x * (3 - 2 * x)
def fade(t, t0, d=0.4): return ease_out((t - t0) / d)

# ---------- backgrounds ----------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

def radial_bg(cy=820):
    d = np.sqrt(((xx - 540) / 620) ** 2 + ((yy - cy) / 900) ** 2)
    d = np.clip(d, 0, 1.4) / 1.4
    c0 = np.array([34, 72, 124], np.float32)
    c1 = np.array([8, 22, 50], np.float32)
    k = (d ** 0.9)[..., None]
    img = c0 * (1 - k) + c1 * k
    return img

BG = radial_bg()

# scene 1 dot grid: each dot is a follower; gold dots spread from the centre with the counter
SP = 19
gx = np.arange(SP // 2, W, SP)
gy = np.arange(SP // 2, H, SP)
GX, GY = np.meshgrid(gx, gy)
rng = np.random.default_rng(7)
dist = np.sqrt(((GX - 540) / 560.0) ** 2 + ((GY - 980) / 760.0) ** 2)
thr = np.clip(dist / dist.max() * 0.85 + rng.random(dist.shape) * 0.25, 0, 1.08)

def s1_bg(p):
    img = (BG * 0.78 + np.array([6, 14, 30], np.float32) * 0.22).copy()
    gold = thr <= p
    # draw 5x5 rounded dots
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if abs(dx) == 2 and abs(dy) == 2:
                continue
            ys, xs = GY + dy, GX + dx
            img[ys[~gold], xs[~gold]] = img[ys[~gold], xs[~gold]] * 0.35 + np.array([62, 96, 146]) * 0.65
            img[ys[gold], xs[gold]] = img[ys[gold], xs[gold]] * 0.12 + np.array([206, 170, 62]) * 0.88
    return img

# ---------- static text layers ----------
HDR1 = txt("ISRAEL FACTS", POP, 74, WHITE, -0.035)
HDR2 = txt("by Noam Roz", IM, 44, YEL)

S1_TOP = txt("WE JUST HIT", IM, 92, SKY, -0.02)
S1_FOL = txt("followers.", IB, 100, WHITE)
S1_TY = hcat(txt("Thank you.", ISB, 88, WHITE), heart(78, WHITE), 18)

S2_A = txt("We spread facts,", IM, 64, SKY)
S2_B = txt("easy to share.", IM, 64, SKY)
S2_C = txt("Here we", POP, 108, WHITE, -0.035)
S2_D = txt("connect the dots:", POP, 108, WHITE, -0.035)
PILLS = [("1", "The facts", "clear and structured."),
         ("2", "How to say them", "easy to communicate."),
         ("3", "How to stay calm", "while you do.")]

def make_pill(n, title, sub):
    w, h = 900, 200
    S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([2, 2, w * S - 3, h * S - 3], radius=34 * S, fill=(44, 66, 104, 200), outline=(74, 118, 180, 255), width=3 * S)
    cx, cy, r = 94 * S, h * S // 2, 56 * S
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=YEL + (255,))
    im = im.resize((w, h), Image.LANCZOS)
    num = txt(n, POP, 66, NAVY_TXT, -0.035)
    im.alpha_composite(num, (94 - num.width // 2, 100 - num.height // 2 + 4))
    t1 = txt(title, POP, 70, YEL, -0.035)
    t2 = txt(sub, IM, 58, WHITE)
    im.alpha_composite(t1, (186, 100 - 74 - 4))
    im.alpha_composite(t2, (188, 100 + 4))
    return im

PILL_IMG = [make_pill(*p) for p in PILLS]

def make_follow_pill():
    w, h, S = 640, 120, 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle([0, 0, w * S - 1, h * S - 1], radius=h * S // 2, fill=YEL + (255,))
    im = im.resize((w, h), Image.LANCZOS)
    t = txt("Follow @noamroz__", POP, 54, NAVY_TXT, -0.03)
    im.alpha_composite(t, ((w - t.width) // 2, (h - t.height) // 2 + 4))
    return im

FPILL = make_follow_pill()

S3_A = txt("NEXT STOP", IM, 60, SKY)
S3_GOAL = txt(GOAL, POP, 150, WHITE, -0.035)
S3_SUB = txt(GOAL_SUB, IM, 66, WHITE)
S3_AT = txt(AT_LINE, ISB, 46, YEL)
S3_FS = txt("Follow. Share.", POP, 100, WHITE, -0.035)
S3_HELP = txt("Help us get there.", IM, 74, WHITE)

S4_A = txt("Got a question?", POP, 100, WHITE, -0.035)
S4_B = txt("Heard a claim", IM, 76, SKY)
S4_C = txt("you want debunked?", IM, 76, SKY)
S4_DM = txt("DM me.", POP, 200, YEL, -0.035)
S4_E = txt("I'll answer it in a video.", ISB, 64, WHITE)
S4_F = txt("Or just say hi.", ISB, 64, WHITE)
S4_G = txt("Tell me where you're from.", ISB, 64, SKY)

def ring_layer(frac, alpha):
    R, SW, S = 330, 22, 2
    size = (R + SW) * 2 + 8
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = size * S / 2
    rr = R * S
    d.ellipse([c - rr, c - rr, c + rr, c + rr], outline=(88, 110, 150, 210), width=SW * S)
    if frac > 0.002:
        d.arc([c - rr, c - rr, c + rr, c + rr], start=-90, end=-90 + 360 * frac, fill=YEL + (255,), width=SW * S)
    im = im.resize((size, size), Image.LANCZOS)
    if alpha < 1:
        a = np.array(im)
        a[..., 3] = (a[..., 3] * alpha).astype(np.uint8)
        im = Image.fromarray(a)
    return im

# ---------- compositing ----------
def put(canvas, layer, cx, cy, a=1.0, dy=0.0, scale=1.0):
    if a <= 0.003:
        return
    L = layer
    if abs(scale - 1) > 0.002:
        L = L.resize((max(1, int(L.width * scale)), max(1, int(L.height * scale))), Image.LANCZOS)
    if a < 0.997:
        arr = np.array(L)
        arr[..., 3] = (arr[..., 3].astype(np.float32) * a).astype(np.uint8)
        L = Image.fromarray(arr)
    canvas.alpha_composite(L, (int(round(cx - L.width / 2)), int(round(cy - L.height / 2 + dy))))

def header(c):
    put(c, HDR1, 540, 248)
    put(c, HDR2, 540, 314)

def scene1(t):
    p = ease_out((t - 0.15) / 2.45)
    val = int(round(COUNT * p))
    bg = s1_bg(min(1.0, p * 1.02))
    c = Image.fromarray(bg.astype(np.uint8)).convert("RGBA")
    header(c)
    put(c, S1_TOP, 540, 650, fade(t, 0.0, 0.3))
    num = txt(f"{val:,}", POP, 300, YEL, -0.035)
    put(c, num, 540, 905)
    put(c, S1_FOL, 540, 1126, fade(t, 0.25, 0.5))
    put(c, S1_TY, 540, 1380, fade(t, 2.75, 0.45), dy=(1 - fade(t, 2.75, 0.45)) * 30)
    return c

def scene2(t):
    c = Image.fromarray(BG.astype(np.uint8)).convert("RGBA")
    header(c)
    u = t - 5.0
    put(c, S2_A, 540, 480, fade(u, 0.0, 0.4))
    put(c, S2_B, 540, 560, fade(u, 0.0, 0.4))
    a = fade(u, 0.25, 0.45)
    put(c, S2_C, 540, 712, a, dy=(1 - a) * 24)
    put(c, S2_D, 540, 822, a, dy=(1 - a) * 24)
    for i, t0 in enumerate([1.0, 2.0, 2.75]):
        a = fade(u, t0, 0.4)
        put(c, PILL_IMG[i], 540, 1030 + i * 250, a, dy=(1 - a) * 40)
    return c

def scene3(t):
    c = Image.fromarray(BG.astype(np.uint8)).convert("RGBA")
    header(c)
    u = t - 10.0
    a0 = fade(u, 0.0, 0.3)
    put(c, S3_A, 540, 486, a0)
    frac = GOAL_FRAC * ease_out((u - 0.25) / 1.0)
    put(c, ring_layer(frac, a0), 540, 900)
    put(c, S3_GOAL, 540, 860, a0)
    put(c, S3_SUB, 540, 990, a0)
    put(c, S3_AT, 540, 1072, fade(u, 1.0, 0.4))
    a = fade(u, 1.75, 0.3)
    put(c, S3_FS, 540, 1366, a, dy=(1 - a) * 24)
    put(c, S3_HELP, 540, 1480, fade(u, 2.25, 0.35))
    a = fade(u, 2.5, 0.3)
    put(c, FPILL, 540, 1640, a, scale=0.9 + 0.1 * a)
    return c

def scene4(t):
    c = Image.fromarray(BG.astype(np.uint8)).convert("RGBA")
    header(c)
    u = t - 14.0
    put(c, S4_A, 540, 560, fade(u, 0.0, 0.3))
    put(c, S4_B, 540, 690, fade(u, 0.4, 0.4))
    put(c, S4_C, 540, 790, fade(u, 0.4, 0.4))
    a = fade(u, 0.8, 0.3)
    put(c, S4_DM, 540, 1030, a, scale=0.86 + 0.14 * a)
    put(c, S4_E, 540, 1225, fade(u, 1.2, 0.4))
    a = fade(u, 1.6, 0.4)
    put(c, S4_F, 540, 1345, a, dy=(1 - a) * 20)
    a = fade(u, 1.9, 0.4)
    put(c, S4_G, 540, 1425, a, dy=(1 - a) * 20)
    a = fade(u, 2.3, 0.3)
    put(c, FPILL, 540, 1640, a, scale=0.9 + 0.1 * a)
    return c


# ---------- scene 5: share ask ----------
S5_A = txt("Help us reach 50,000", IM, 70, SKY)
S5_B = txt("Share this", POP, 150, YEL, -0.035)
S5_C = txt("story", POP, 150, YEL, -0.035)
S5_D = txt("Send it to one friend", ISB, 64, WHITE)
S5_E = txt("who should follow.", ISB, 64, WHITE)
# empty sticker box (nothing drawn): x 240-840, y 1110-1310
STICKER_BOX = (240, 1110, 840, 1310)
# Instagram story viewer: paper-plane share icon sits bottom right, about (1000, 1840) on a 1080x1920 frame
ARROW_FROM = (870, 1390)
ARROW_TO = (1000, 1770)

def arrow_layer(prog, bob):
    S = 2
    im = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    (x0, y0), (x1, y1) = ARROW_FROM, (ARROW_TO[0], ARROW_TO[1] + bob)
    cx, cy = x1 + 40, y0 + 80   # control point: curve bows right, then drops
    pts = []
    m = max(2, int(60 * prog))
    for k in range(m + 1):
        u = prog * k / m
        x = (1 - u) ** 2 * x0 + 2 * (1 - u) * u * cx + u * u * x1
        y = (1 - u) ** 2 * y0 + 2 * (1 - u) * u * cy + u * u * y1
        pts.append((x * S, y * S))
    d.line(pts, fill=YEL + (255,), width=14 * S, joint="curve")
    r = 7 * S
    d.ellipse([pts[0][0] - r, pts[0][1] - r, pts[0][0] + r, pts[0][1] + r], fill=YEL + (255,))
    if prog > 0.98:
        (ax, ay), (bx, by) = pts[-4], pts[-1]
        ang = math.atan2(by - ay, bx - ax)
        L = 58 * S
        p1 = (bx + 10 * S * math.cos(ang), by + 10 * S * math.sin(ang))
        p2 = (bx - L * math.cos(ang - 0.5), by - L * math.sin(ang - 0.5))
        p3 = (bx - L * math.cos(ang + 0.5), by - L * math.sin(ang + 0.5))
        d.polygon([p1, p2, p3], fill=YEL + (255,))
    return im.resize((W, H), Image.LANCZOS)

_arrow_cache = {}
def scene5(t):
    c = Image.fromarray(BG.astype(np.uint8)).convert("RGBA")
    header(c)
    u = t - 18.0
    put(c, S5_A, 540, 480, fade(u, 0.0, 0.35))
    a = fade(u, 0.3, 0.35)
    sc = 0.85 + 0.15 * a
    put(c, S5_B, 540, 650, a, scale=sc)
    put(c, S5_C, 540, 800, a, scale=sc)
    put(c, S5_D, 540, 960, fade(u, 0.9, 0.4))
    put(c, S5_E, 540, 1040, fade(u, 0.9, 0.4))
    prog = ease_out((u - 1.3) / 0.6)
    if prog > 0:
        bob = 0 if prog < 1 else int(round(12 * math.sin((u - 1.9) * 2 * math.pi * 1.2)))
        key = (round(prog, 3), bob)
        if key not in _arrow_cache:
            _arrow_cache[key] = arrow_layer(prog, bob)
        c.alpha_composite(_arrow_cache[key])
    return c

def blend(a, b, k):
    return Image.blend(a.convert("RGB"), b.convert("RGB"), k)

def frame(i):
    t = i / FPS
    if t < 5.0:
        return scene1(t).convert("RGB")
    if t < 5.3:
        return blend(scene1(t), scene2(t), ease_io((t - 5.0) / 0.3))
    if t < 9.75:
        return scene2(t).convert("RGB")
    if t < 10.05:
        return blend(scene2(t), scene3(t), ease_io((t - 9.75) / 0.3))
    if t < 13.8:
        return scene3(t).convert("RGB")
    if t < 14.05:
        return blend(scene3(t), scene4(t), ease_io((t - 13.8) / 0.25))
    if t < 17.8:
        return scene4(t).convert("RGB")
    if t < 18.05:
        return blend(scene4(t), scene5(t), ease_io((t - 17.8) / 0.25))
    return scene5(t).convert("RGB")

if __name__ == "__main__":
    out, asrc = sys.argv[1], sys.argv[2]
    only = sys.argv[3] if len(sys.argv) > 3 else None
    if only:  # dump single frames: comma list of seconds
        for s in only.split(","):
            frame(int(round(float(s) * FPS))).save(f"{out}_{s}.png")
        sys.exit(0)
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", asrc, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-t", str(DUR), "-movflags", "+faststart", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(N):
        p.stdin.write(frame(i).tobytes())
    p.stdin.close()
    sys.exit(p.wait())
