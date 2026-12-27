"""terrain: a real 3D flight over satellite pictures (27 Dec 2026). One pinhole camera for everything from a map seen
straight down to a low flight. The ground is a height grid with a colour picture on the same grid (UTM metres).
cam = (lon, lat, distance km, pitch degrees, heading degrees): looks at that ground point; pitch 90 = straight down."""
import math
import numpy as np, cv2
from numba import njit


@njit(fastmath=True, inline="always")
def _h(D, u, v):
    H, W = D.shape
    if u < 0: u = 0.0
    if v < 0: v = 0.0
    if u > W - 2: u = W - 2.0
    if v > H - 2: v = H - 2.0
    i, j = int(u), int(v); a, b = u - i, v - j
    return (D[j, i] * (1 - a) + D[j, i + 1] * a) * (1 - b) + (D[j + 1, i] * (1 - a) + D[j + 1, i + 1] * a) * b


def _render_py(D, D2, C0, C1, C2, C3, res, ex, ey, ez, R, f, cx, cy, W, H, exag, hmax, fog, sky0, sky1, out, T0, st):
    """st > 1: first pass, one ray every st pixels, writes the distance into T0; st = 1: the picture, each ray starting just before its neighbours' hit"""
    ch, cw = T0.shape
    for y in range(0, H, st):
        for x in range(0, W, st):
            a, b = (x - cx) / f, (y - cy) / f
            dx, dy, dz = R[0, 0] * a + R[0, 1] * b + R[0, 2], R[1, 0] * a + R[1, 1] * b + R[1, 2], R[2, 0] * a + R[2, 1] * b + R[2, 2]
            n = math.sqrt(dx * dx + dy * dy + dz * dz); dx /= n; dy /= n; dz /= n
            s = min(1.0, max(0.0, dz * 5.0)); hit = False; t = 0.0
            if ez > hmax and dz < 0: t = (ez - hmax) / -dz
            go = dz < 0.06
            if st == 1:
                cj, ci = y // 6, x // 6; m0 = 1e12
                for j_ in range(max(0, cj - 1), min(ch, cj + 3)):
                    for i_ in range(max(0, ci - 1), min(cw, ci + 3)):
                        if T0[j_, i_] < m0: m0 = T0[j_, i_]
                if m0 > 1e11: go = False
                else: t = max(t, m0 * 0.985 - 60)
            if go:
                pt = t
                for k in range(140):
                    u, v = (ex + dx * t) / res, (ey - dy * t) / res; z = ez + dz * t
                    g = (_h(D2, u / 8, v / 8) if t > 60000 else _h(D, u, v)) * exag
                    c = z - g
                    if c < 0.0006 * t + 4:
                        hit = True; break
                    pt = t; t += max(c * 0.55, 0.0015 * t + 15)
                    if t > 420000 + 1.6 * ez or (dz >= 0 and z > hmax): break
                if hit:
                    lo, hi = pt, t
                    for k in range(5):
                        m = (lo + hi) / 2; u, v = (ex + dx * m) / res, (ey - dy * m) / res
                        if ez + dz * m - (_h(D2, u / 8, v / 8) if t > 60000 else _h(D, u, v)) * exag < 0.0006 * m + 4: hi = m
                        else: lo = m
                    t = hi
            if st > 1: T0[y // st, x // st] = t if hit else 1e12; continue
            if hit:
                u, v = (ex + dx * t) / res, (ey - dy * t) / res
                fp = t / f / res                                          # texels per pixel: choose the picture size, no shimmer
                L = math.log2(fp) if fp > 1 else 0.0
                if L > 2.999: L = 2.999
                l0 = int(L); w1 = L - l0; F = 1 - math.exp(-(t / fog) ** 1.5) if fog > 0 else 0.0
                r = g_ = b_ = 0.0
                for z_ in range(2):
                    l = l0 + z_; wl = w1 if z_ else 1 - w1
                    if wl <= 0: continue
                    T = C0 if l == 0 else (C1 if l == 1 else (C2 if l == 2 else C3)); m = 1 << l
                    uu, vv = (u + .5) / m - .5, (v + .5) / m - .5; HH, WW = T.shape[0], T.shape[1]
                    uu = min(max(uu, 0.0), WW - 2.0); vv = min(max(vv, 0.0), HH - 2.0); i, j = int(uu), int(vv); p, o = uu - i, vv - j
                    a0, a1, a2, a3 = (1 - p) * (1 - o) * wl, p * (1 - o) * wl, (1 - p) * o * wl, p * o * wl
                    r += T[j, i, 0] * a0 + T[j, i + 1, 0] * a1 + T[j + 1, i, 0] * a2 + T[j + 1, i + 1, 0] * a3
                    g_ += T[j, i, 1] * a0 + T[j, i + 1, 1] * a1 + T[j + 1, i, 1] * a2 + T[j + 1, i + 1, 1] * a3
                    b_ += T[j, i, 2] * a0 + T[j, i + 1, 2] * a1 + T[j + 1, i, 2] * a2 + T[j + 1, i + 1, 2] * a3
                out[y, x, 0] = r * (1 - F) + sky0[0] * F; out[y, x, 1] = g_ * (1 - F) + sky0[1] * F; out[y, x, 2] = b_ * (1 - F) + sky0[2] * F
            else:
                for q in range(3): out[y, x, q] = sky0[q] * (1 - s) + sky1[q] * s


_render = njit(fastmath=True)(_render_py)                          # one core: safe inside the encoder's worker processes


class Terrain:
    def __init__(s, colour, height, x0, y1, res, exag=1.8, W=1080, H=1920, fov=46.0, cy=900.0):
        from pyproj import Transformer
        s.C = [colour]; s.D = np.maximum(height, -440); s.x0, s.y1, s.res, s.exag = x0, y1, float(res), exag; s.W, s.H, s.cy = W, H, cy
        for _ in range(3): a = s.C[-1]; s.C.append(cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA))
        s.D2 = cv2.resize(s.D, (height.shape[1] // 8, height.shape[0] // 8), interpolation=cv2.INTER_AREA)
        s.f = W / 2 / math.tan(math.radians(fov / 2)); s.T = Transformer.from_crs(4326, 32636, always_xy=True); s.hmax = float(height.max()) * exag + 20
        s.sky0, s.sky1 = np.array([214, 196, 176], np.float32), np.array([150, 92, 40], np.float32)
    def xy(s, lon, lat): return s.T.transform(lon, lat)
    def h(s, lon, lat):
        x, y = s.xy(lon, lat); return float(_h(s.D, (x - s.x0) / s.res, (s.y1 - y) / s.res))
    def pose(s, cam):
        lon, lat, dist, pitch, head = cam; x, y = s.xy(lon, lat); z = _h(s.D, (x - s.x0) / s.res, (s.y1 - y) / s.res) * s.exag
        p, a = math.radians(pitch), math.radians(head); fwd = np.array([math.sin(a) * math.cos(p), math.cos(a) * math.cos(p), -math.sin(p)])
        right = np.array([math.cos(a), -math.sin(a), 0.0]); down = np.cross(fwd, right); d = dist * 1000.0
        e = np.array([x, y, z]) - fwd * d; u, v = (e[0] - s.x0) / s.res, (s.y1 - e[1]) / s.res
        if 0 <= u < s.D.shape[1] and 0 <= v < s.D.shape[0]: e[2] = max(e[2], _h(s.D, u, v) * s.exag + 350)      # never under the ground
        return e, np.stack([right, down, fwd], 1)
    def render(s, cam, fog=150.0):
        e, R = s.pose(cam); out = np.empty((s.H, s.W, 3), np.float32); fg = fog * 1000.0 * max(1.0, cam[2] / 60.0) if cam[3] < 80 else 0.0
        T0 = np.empty(((s.H + 5) // 6, (s.W + 5) // 6), np.float32)
        for st in (6, 1): _render(s.D, s.D2, *s.C, s.res, e[0] - s.x0, s.y1 - e[1], e[2], R, s.f, s.W / 2, s.cy, s.W, s.H, s.exag, s.hmax, fg, s.sky0, s.sky1, out, T0, st)
        return out, (e, R)
    def px(s, P, lon, lat, up=0.0, z=None):
        """screen x, y and depth (km); up = metres above the ground, z = metres above the sea instead"""
        e, R = P; x, y = s.xy(lon, lat); h = (s.h(lon, lat) + up if z is None else z) * s.exag; q = R.T @ (np.array([x, y, h]) - e)
        if q[2] < 50: return -9999.0, -9999.0, -1.0
        return s.W / 2 + s.f * q[0] / q[2], s.cy + s.f * q[1] / q[2], q[2] / 1000
