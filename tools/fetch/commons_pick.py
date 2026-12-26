#!/usr/bin/env python3
"""Commons photo picker for a project branch: photos/pick.txt lines "name | search words" -> photos/<name>.jpg + .json (credits).
Generic client name, no personal details. Slow on purpose (Commons limits downloads)."""
import json, os, re, html, time, io, requests
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
UA = {"User-Agent": "reel-photo-fetcher/1.0"}; API = "https://commons.wikimedia.org/w/api.php"
strip = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()
def get(url, **k):
    for i in range(6):
        r = requests.get(url, headers=UA, timeout=60, **k)
        if r.status_code != 429: r.raise_for_status(); return r
        time.sleep(min(60, int(r.headers.get("retry-after", 10)) + 5 * i))
    r.raise_for_status()
for line in open("photos/pick.txt", encoding="utf-8"):
    if "|" not in line: continue
    name, q = [x.strip() for x in line.split("|", 1)]
    if os.path.exists(f"photos/{name}.jpg"): continue
    try:
        p = dict(action="query", format="json", prop="imageinfo", iiprop="url|size|extmetadata", iiurlwidth=1920)
        if q.startswith("File:"): p["titles"] = q
        else: p.update(generator="search", gsrsearch=q + " filetype:bitmap", gsrnamespace=6, gsrlimit=8)
        pg = sorted(get(API, params=p).json()["query"]["pages"].values(), key=lambda x: x.get("index", 0))
        out = []
        for x in pg:
            i = x["imageinfo"][0]; m = {k: strip(str(v.get("value"))) for k, v in i.get("extmetadata", {}).items()}
            out.append(dict(title=x["title"], page=i["descriptionurl"], license=m.get("LicenseShortName"), author=m.get("Artist", "")[:90], date=m.get("DateTimeOriginal", "")[:40],
                            description=m.get("ImageDescription", "")[:300], w=i["width"], h=i["height"], thumb=i.get("thumburl") or i["url"]))
        json.dump(dict(query=q, picked=out[0], others=out[1:]), open(f"photos/{name}.json", "w"), indent=1, ensure_ascii=False)
        for j, o in enumerate(out[:3]):
            im = Image.open(io.BytesIO(get(o["thumb"]).content)).convert("RGB"); im.thumbnail((1920, 1920))
            im.save(f"photos/{name}{'' if not j else '_' + str(j + 1)}.jpg", quality=88); time.sleep(2)
        print("ok", name, out[0]["title"])
    except Exception as e: print("failed", name, str(e)[:200])
