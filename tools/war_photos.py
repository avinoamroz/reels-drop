"""Commons photos for the war reels, one request at a time.
photos/war_list.txt lines:  "name | File title"  -> photos/name.jpg + .json (credits);  "? key | search words"  -> small previews in photos/war_search/"""
import io, json, os, re, time
import requests
from PIL import Image
UA = {"User-Agent": "photo-credits-fetcher/1.0 python-requests"}
API = "https://commons.wikimedia.org/w/api.php"
clean = lambda m, k: re.sub(r"\s+", " ", re.sub("<.*?>", "", m.get(k, {}).get("value", ""))).strip()


def get(u, **k):
    for _ in range(4):
        r = requests.get(u, headers=UA, timeout=90, **k)
        if r.status_code == 200: return r
        time.sleep(min(int(r.headers.get("retry-after") or 20), 120))
    print("FAILED", r.status_code, u[:120])


def info(m):
    return dict(license=clean(m, "LicenseShortName"), author=clean(m, "Artist"), date=clean(m, "DateTimeOriginal"), description=clean(m, "ImageDescription")[:400])


for line in open("photos/war_list.txt", encoding="utf-8"):
    if "|" not in line: continue
    name, q = [x.strip() for x in line.split("|", 1)]
    P = dict(action="query", format="json", prop="imageinfo", iiprop="url|size|extmetadata", iiurlwidth=1280)
    if name.startswith("?"):
        key = name[1:].strip(); out = f"photos/war_search/{key}.json"
        if os.path.exists(out): continue
        r = get(API, params=dict(P, iiurlwidth=500, generator="search", gsrnamespace=6, gsrsearch=q + " filetype:bitmap", gsrlimit=8))
        res = []
        for i, p in enumerate(sorted((r.json() if r else {}).get("query", {}).get("pages", {}).values(), key=lambda p: p["index"])):
            ii = p["imageinfo"][0]; g = get(ii["thumburl"])
            if g: open(f"photos/war_search/{key}_{i}.jpg", "wb").write(g.content)
            res.append(dict(i=i, title=p["title"][5:], size=[ii["width"], ii["height"]], **info(ii["extmetadata"]))); time.sleep(1)
        json.dump(res, open(out, "w"), ensure_ascii=False, indent=1); continue
    if os.path.exists(f"photos/{name}.jpg"): continue
    r = get(API, params=dict(P, titles="File:" + q)); p = list(r.json()["query"]["pages"].values())[0] if r else {}
    if "imageinfo" not in p: print("MISSING", q); continue
    ii = p["imageinfo"][0]; g = get(ii["url"])
    if not g: continue
    im = Image.open(io.BytesIO(g.content)).convert("RGB"); im.thumbnail((2000, 2000), Image.LANCZOS); im.save(f"photos/{name}.jpg", quality=90)
    json.dump(dict(name=name, title=p["title"], page=ii["descriptionurl"], size=list(im.size), **info(ii["extmetadata"])), open(f"photos/{name}.json", "w"), ensure_ascii=False, indent=1)
    print("ok", name, im.size); time.sleep(2)
