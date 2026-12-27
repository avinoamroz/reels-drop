#!/usr/bin/env python3
"""templates/core/layout_check.py: automatic layout check for every render (Noam 14 Dec 2026: text overlapped and sat
under Instagram's UI, so viewers could not read it).

The render's layout pass (common.layout_pass, run inside common.encode) samples the reel every 0.25 s and records every
drawn TEXT element (titles, subtitles, source labels, map labels, pin tags, bar labels and values, counters, overlays,
hook card, comment bubble text ...) with its box, role and alpha -> out/<id>.layout.json. Backgrounds (maps, photos,
panels, flags, emoji) are not text and are exempt.

FAIL when, at any sample, for two elements both at least half visible (alpha >= 0.5):
  overlap   two text boxes intersect (more than 3 px each way)
  outside   a text box leaves the usable box x 60 to 920, y 250 to 1500
            (Instagram covers the top 250 px header, the right 160 px buttons column and the bottom 420 px caption)
Consecutive samples with the same problem are merged into one span ("t 12.25 to 14.00 s").

  python3 templates/core/layout_check.py <id | out/<id>.layout.json>   prints the violations; exit 1 on FAIL when the
                                                                         render is enforced (safe-layout templates or
                                                                         spec "layout": {"enforce": true}), else exit 0
  --strict   exit 1 on any FAIL
Also writes previews/<id>_igmask.jpg helpers: pick_times() and igmask_sheet() (called by the render).
"""
import os, sys, json

ALPHA = 0.5          # both elements at least this visible
TOL = 3.0            # px: intersections thinner than this are ignored; outside: more than 1 px past the edge
EDGE = dict(x0="left edge 60", x1="right edge 920, IG buttons", y0="top edge 250, IG header", y1="bottom edge 1500, IG caption")


def _name(it):
    return f'{it["role"]} "{it["text"]}"'


def check(J):
    U = J.get("usable") or dict(x0=60, x1=920, y0=250, y1=1500)
    spans = {}            # key -> dict(kind, a, b, t0, t1, n, last)
    step = float(J.get("step", 0.25))
    for smp in J["samples"]:
        t = smp["t"]; its = [i for i in smp["items"] if i["a"] >= ALPHA]
        hits = []
        for it in its:
            x0, y0, x1, y1 = it["box"]; out = []
            if x0 < U["x0"] - 1: out.append("x0")
            if x1 > U["x1"] + 1: out.append("x1")
            if y0 < U["y0"] - 1: out.append("y0")
            if y1 > U["y1"] + 1: out.append("y1")
            if out: hits.append((("outside", _name(it), ",".join(out)), it, None, out))
        for i in range(len(its)):
            for j in range(i + 1, len(its)):
                a, b = its[i]["box"], its[j]["box"]
                w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
                if w > TOL and h > TOL:
                    na, nb = sorted([_name(its[i]), _name(its[j])])
                    hits.append((("overlap", na, nb), its[i], its[j], None))
        for key, a, b, out in hits:
            sp = spans.get(key)
            if sp and t - sp["last"] <= step + 1e-6:
                sp["last"] = t; sp["n"] += 1
            else:
                if sp: spans.setdefault("_done", []).append(sp)
                spans[key] = dict(kind=key[0], a=a, b=b, out=out, t0=t, last=t, n=1)
    done = spans.pop("_done", []) + list(spans.values())
    done.sort(key=lambda s: (s["t0"], s["kind"]))
    V = []
    for s in done:
        when = f"t {s['t0']:.2f} s" if s["n"] == 1 else f"t {s['t0']:.2f} to {s['last']:.2f} s"
        if s["kind"] == "overlap":
            msg = f"OVERLAP {when}: {_name(s['a'])} overlaps {_name(s['b'])}"
        else:
            bx = s["a"]["box"]
            msg = (f"OUTSIDE {when}: {_name(s['a'])} (box x {bx[0]:.0f} to {bx[2]:.0f}, y {bx[1]:.0f} to {bx[3]:.0f}) "
                   f"crosses the {', '.join(EDGE[e] for e in s['out'])}")
        V.append(dict(kind=s["kind"], t0=s["t0"], t1=s["last"], a=s["a"], b=s["b"], msg=msg))
    hid = {}
    for smp in J["samples"]:
        for i in smp["items"]:
            if i["role"] == "hidden": hid.setdefault(i["text"], []).append((smp["t"], i["box"][1]))
    W_ = [f'map label "{k}" kept off screen at t {min(x[0] for x in v):.2f} to {max(x[0] for x in v):.2f} s (its y {min(x[1] for x in v):.0f} to '
          f'{max(x[1] for x in v):.0f} is outside the main visual zone 540 to 1260): move the camera or the label' for k, v in hid.items()]
    return dict(result="fail" if V else "pass", violations=V, warnings=W_)


def bad_boxes(J, t):
    """boxes (and whether each is in a violation) at sample t, for the contact sheet"""
    R = J.get("result") or check(J)
    smp = min(J["samples"], key=lambda s: abs(s["t"] - t))
    badt = set()
    for v in R["violations"]:
        if v["t0"] - 1e-6 <= smp["t"] <= v["t1"] + 1e-6:
            badt.add(tuple(v["a"]["box"]))
            if v.get("b"): badt.add(tuple(v["b"]["box"]))
    return [(i, tuple(i["box"]) in badt) for i in smp["items"] if i["a"] >= ALPHA]


def pick_times(J, n=8):
    """one sample per equal window: the one with the most text, a violating one first if the window has any"""
    R = J.get("result") or check(J); S = J["samples"]
    if not S: return []
    bad = [(v["t0"], v["t1"]) for v in R["violations"]]
    out = []
    for k in range(n):
        a, b = J["dur"] * k / n, J["dur"] * (k + 1) / n
        cand = [s for s in S if a <= s["t"] < b] or [min(S, key=lambda s: abs(s["t"] - (a + b) / 2))]
        def score(s):
            nb = sum(1 for t0, t1 in bad if t0 - 1e-6 <= s["t"] <= t1 + 1e-6)
            return (nb > 0, len([i for i in s["items"] if i["a"] >= ALPHA]), -abs(s["t"] - (a + b) / 2))
        out.append(max(cand, key=score)["t"])
    return out


def igmask_sheet(frames, J, out_path, tile=(360, 640)):
    """frames [(t, BGR 1080x1920)] -> contact sheet (4 per row) with Instagram's UI mask on top: header (top 250 px),
    buttons column (right 160 px), caption area (bottom 420 px); text boxes outlined green (ok) or red (violation)"""
    import numpy as np, cv2
    tiles = []
    for t, img in frames:
        im = img.copy()
        ov = im.copy()
        cv2.rectangle(ov, (0, 0), (1079, 249), (20, 20, 20), -1)
        cv2.rectangle(ov, (920, 250), (1079, 1499), (20, 20, 20), -1)
        cv2.rectangle(ov, (0, 1500), (1079, 1919), (20, 20, 20), -1)
        im = cv2.addWeighted(ov, 0.62, im, 0.38, 0)
        for (x, y, lab) in ((40, 140, "IG header"), (60, 1640, "IG caption, username, audio"), (928, 900, "IG")):
            cv2.putText(im, lab, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0 if x < 900 else 1.6, (235, 235, 235), 4, cv2.LINE_AA)
        for k, cy in enumerate((1060, 1240, 1420)):          # like, comment, share button dots
            cv2.circle(im, (1000, cy - 200), 34, (235, 235, 235), 4, cv2.LINE_AA)
        cv2.rectangle(im, (60, 250), (920, 1500), (69, 164, 221), 2)
        nbad = 0
        for it, bad in bad_boxes(J, t):
            x0, y0, x1, y1 = [int(round(v)) for v in it["box"]]
            cv2.rectangle(im, (x0, y0), (x1, y1), (60, 60, 235) if bad else (90, 200, 90), 6 if bad else 2)
            nbad += bad
        sm = cv2.resize(im, tile, interpolation=cv2.INTER_AREA)
        bar = np.full((44, tile[0], 3), (40, 26, 12), np.uint8)
        cv2.putText(bar, f"t {t:.2f} s  " + (f"{nbad} bad boxes" if nbad else "ok"), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (80, 80, 255) if nbad else (140, 230, 140), 2, cv2.LINE_AA)
        tiles.append(np.vstack([sm, bar]))
    while len(tiles) % 4: tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    R = J.get("result") or check(J)
    head = np.full((70, rows[0].shape[1], 3), (40, 26, 12), np.uint8)
    cv2.putText(head, f"{J['id']}  layout {R['result'].upper()}  ({len(R['violations'])} violation spans)  usable box x 60-920, y 250-1500",
                (14, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 255) if R["violations"] else (140, 230, 140), 2, cv2.LINE_AA)
    cv2.imwrite(out_path, np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out_path


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args: raise SystemExit(__doc__)
    p = args[0]
    if not p.endswith(".json"):
        p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "out", f"{p}.layout.json")
    if not os.path.exists(p):
        print(f"layout check: {p} not found (the render made no layout pass)"); sys.exit(1 if "--strict" in sys.argv else 0)
    J = json.load(open(p, encoding="utf-8")); R = check(J)
    print(f"layout check {J['id']}: {R['result'].upper()}, {len(R['violations'])} violation spans, enforced={J.get('enforce')}")
    for v in R["violations"]: print("  " + v["msg"])
    for w in R.get("warnings", []): print("  warning: " + w)
    if R["result"] == "fail" and (J.get("enforce") or "--strict" in sys.argv):
        print(f"::error title=layout check failed ({J['id']})::{len(R['violations'])} text overlaps or text under Instagram's UI. First: "
              + R["violations"][0]["msg"].replace("\n", " ")[:400])
        sys.exit(1)


if __name__ == "__main__":
    main()
