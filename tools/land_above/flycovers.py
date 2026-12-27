"""cover backgrounds for the three flight reels, drawn with the same terrain and map"""
import sys, os; sys.path[:0] = ["templates/core", "templates"]
import numpy as np, cv2
from terrain import Terrain
D = os.environ.get("LAND_DATA", "/home/user/land_data")
G = Terrain(np.load(f"{D}/ter_g.npy", mmap_mode="r"), np.load(f"{D}/ter_h.npy"), 560000, 3730000, 60)
a, _ = G.render((35.79, 33.33, 19, 23, 190), mt=True); snow = np.clip(a, 0, 255).astype(np.uint8)
r = cv2.imread("photos/lf_reefa.jpg"); k = 1920 / r.shape[0]; r = cv2.resize(r, None, fx=k, fy=k); x = int(r.shape[1] * .42); r = r[:, x:x + 1080]
m = np.clip((np.arange(1920)[:, None] - 1130 - 34 * np.sin(np.arange(1080)[None] / 120)) / 5, 0, 1)[..., None]; im = snow * (1 - m) + r * m; e = np.exp(-((m[..., 0] - .5) / .3) ** 2)[..., None]
cv2.imwrite("covers/land_reef_bg.jpg", np.clip(im + 200 * e, 0, 255).astype(np.uint8), [1, 92]); cv2.imwrite("/tmp/snow.jpg", snow)
