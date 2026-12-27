"""cover_v2: the magazine cover system (16 Dec 2026). Every new reel's cover from now on: spec
  "cover": {"style": "v2", "photo": "photos/<x>.jpg", "line1": "Where are Muslims", "line2": "MOST FREE?",
            "sub": "7 QUESTIONS · 11 COUNTRIES · 1 SCORECARD", "focus": [0.5, 0.45], "t": 12.0}

Layout (1080x1920, everything that matters inside the profile-grid crop y 240 to 1680):
  a cinematic real photo on the top two thirds (cover crop at `focus`, cool grade, fades into navy at the bottom);
  without "photo" a blurred frame of the reel at cover.t is used instead
  a thin gold frame inset (x 44 to 1036, y 262 to 1658)
  headline: line 1 white (Inter ExtraBold 86 px), line 2 big gold caps (up to 168 px, shrinks to fit 900 px)
  a thin gold divider, a small tracked mono subline (count or source), the small "NR" mark at the bottom
Option "title_at": "eye" (Noam, 27 Dec 2026: text at eye height too, not only at the bottom): the headline sits 60 to 75%
  up the cover (line 1 y 520, line 2 y 650), the photo starts `drop` px lower (its top edge runs on upwards, darkened),
  and "he" (Hebrew headline) + sub + the NR mark stay at the bottom.
Colours: navy #163261 / #0B1730, gold #FFC94D, sky #45A4DD. No faces unless they have media consent; no dashes.
Called by core/common.py cover() when cover.style is "v2"."""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core"))
import numpy as np, cv2
from base import *
import holo as HO

GOLD = "#FFC94D"


def _photo(path, focus):
    REPO = os.path.dirname(HERE); p = os.path.join(REPO, path)
    if not os.path.exists(p): subprocess.run(["git", "-C", REPO, "sparse-checkout", "add", "/" + path], check=False, capture_output=True)
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None: raise SystemExit(f"cover_v2: cannot read photo {path}")
    return im


def _cover_crop(im, w, h, fx, fy):
    ih, iw = im.shape[:2]; s = max(w / iw, h / ih); cw, ch = w / s, h / s
    x0 = min(max(fx * iw - cw / 2, 0), iw - cw); y0 = min(max(fy * ih - ch / 2, 0), ih - ch)
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    return cv2.warpAffine(im, M, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT).astype(np.float32)


def _make_eye(C, out_jpg):
    """title_at "eye": headline at eye height, Hebrew and subline at the bottom"""
    drop = int(C.get("drop", 0)); ph_h = 1500; navy = np.array([0x30, 0x17, 0x0B], np.float32)
    fx, fy = (C.get("focus") or [0.5, 0.5])
    ph = _cover_crop(_photo(C["photo"], None), W, ph_h - drop, fx, fy)
    if drop:                                                        # carry the top edge up, softly
        edge = cv2.GaussianBlur(ph[:40].mean(0, keepdims=True), (0, 0), sigmaX=220, sigmaY=1, borderType=cv2.BORDER_REPLICATE)
        ph = np.concatenate([np.repeat(edge, drop, 0), ph], 0)
        a = np.clip((np.arange(ph_h, dtype=np.float32)[:, None, None] - drop) / 160, 0, 1)
        ph = ph * a + np.repeat(edge, ph_h, 0) * (1 - a)
    ph = np.clip((ph - 128) * 1.08 + 118, 0, 255) * np.array([1.04, 0.98, 0.92], np.float32)
    y = np.arange(ph_h, dtype=np.float32)[:, None, None]
    fade = np.clip((y - 1080) / (ph_h - 1080 - 100), 0, 1) ** 1.2
    veil = 0.66 * np.clip(1 - np.maximum(y - 700, 0) / 260, 0, 1)      # navy behind the headline
    base = np.zeros((H, W, 3), np.float32) + navy
    base[:ph_h] = (ph * (1 - veil) + navy * veil) * (1 - fade) + navy * fade
    cv = Canvas(base)
    cv.rrect(44, 262, 992, 1396, 18, None, 0, stroke=GOLD, lw=3, sa=0.9)
    cv.text(C.get("line1", ""), 540, 510, 104, WHITE, 1.0, maxw=900, shadow=True)
    l2, sz = C.get("line2", ""), 176
    while cv.tw(l2, sz) > 900 and sz > 90: sz -= 4
    cv.text(l2, 540, 655, sz, GOLD, 1.0, maxw=900, shadow=True)
    cv.line([(420, 655 + sz * 0.5 + 34), (660, 655 + sz * 0.5 + 34)], GOLD, 3, 0.95)
    if C.get("he"):
        import common as CM
        CM.hebrew(cv, C["he"], 540, 1392, 66)
    if C.get("sub"): HO.mono(cv, C["sub"], 540, 1490, 40, "#C9D6EA", 1.0, 3.0, maxw=900)
    cv.circ(540, 1590, 34, "#0B1730", 0.9, stroke=GOLD, lw=3)
    HO.mono(cv, "NR", 540, 1590, 36, GOLD, 1.0, 1.0)
    cv2.imwrite(out_jpg, cv.out(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_jpg


def make(S, final, out_jpg, frame_grab=None):
    C = S.get("cover") or {}
    if C.get("title_at") == "eye" and C.get("photo"): return _make_eye(C, out_jpg)
    base = np.zeros((H, W, 3), np.float32) + np.array([0x30, 0x17, 0x0B], np.float32)      # navy #0B1730 (BGR)
    ph_h = 1290
    if C.get("photo"):
        fx, fy = (C.get("focus") or [0.5, 0.5])
        ph = _cover_crop(_photo(C["photo"], None), W, ph_h, fx, fy)
    elif frame_grab is not None:
        ph = cv2.resize(frame_grab, (W, ph_h)).astype(np.float32)
    else: ph = base[:ph_h].copy()
    # cool, slightly crushed grade
    ph = np.clip((ph - 128) * 1.08 + 118, 0, 255) * np.array([1.04, 0.98, 0.92], np.float32)
    y = np.arange(ph_h, dtype=np.float32)[:, None, None]
    fade = np.clip((y - 820) / (ph_h - 820), 0, 1) ** 1.3                  # photo fades into navy from y 820
    top = np.clip(1 - y / 300, 0, 1) ** 2 * 0.45                          # a little darker at the very top
    base[:ph_h] = ph * (1 - fade) * (1 - top) + base[:ph_h] * fade + base[:ph_h] * top * (1 - fade)
    cv = Canvas(base)
    cv.rrect(44, 262, 992, 1396, 18, None, 0, stroke=GOLD, lw=3, sa=0.9)          # gold frame inset
    l1, l2 = C.get("line1", ""), C.get("line2", "")
    cv.text(l1, 540, 1200, 86, WHITE, 1.0, maxw=900, shadow=True)
    sz = 168
    while cv.tw(l2, sz) > 900 and sz > 90: sz -= 4
    cv.text(l2, 540, 1200 + 62 + sz * 0.5, sz, GOLD, 1.0, maxw=900, shadow=True)
    dy = 1200 + 62 + sz + 30
    cv.line([(420, dy), (660, dy)], GOLD, 3, 0.95)
    if C.get("sub"): HO.mono(cv, C["sub"], 540, dy + 58, 36, "#C9D6EA", 1.0, 3.0, maxw=900)
    my = 1596                                                                   # the NR mark
    cv.circ(540, my, 34, "#0B1730", 0.9, stroke=GOLD, lw=3)
    HO.mono(cv, "NR", 540, my, 36, GOLD, 1.0, 1.0)
    cv2.imwrite(out_jpg, cv.out(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return out_jpg
