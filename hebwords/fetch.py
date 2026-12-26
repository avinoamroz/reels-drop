"""Photos for the "Hebrew words you already use" reels: hebwords/list.txt lines "name|File title" or "name|?search|n"."""
import html, io, json, os, re, time, requests
from PIL import Image, ImageOps
S = requests.Session(); S.headers["User-Agent"] = "reels-photo-tool/1.0"
API = "https://commons.wikimedia.org/w/api.php"
strip = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()
def get(url, **k):
    for a in range(5):
        r = S.get(url, timeout=60, **k)
        if r.status_code != 429: r.raise_for_status(); return r
        time.sleep(int(r.headers.get("retry-after", 10)) + 1)
    r.raise_for_status()
def pages(**q):
    r = get(API, params=dict(action="query", format="json", prop="imageinfo", iiprop="url|extmetadata|size", iiurlwidth=1920, **q)).json()
    return print(q, len(r.get("query", {}).get("pages", {}))) or sorted(r.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
def save(name, p):
    ii = p["imageinfo"][0]; md = {k: v.get("value") for k, v in ii["extmetadata"].items()}
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(get(ii["thumburl"]).content))).convert("RGB"); im.thumbnail((1920, 1920)); im.save(f"hebwords/{name}.jpg", quality=88)
    time.sleep(3); json.dump(dict(title=p["title"], page=ii["descriptionurl"], license=strip(md.get("LicenseShortName")), author=strip(md.get("Artist"))[:90], date=strip(md.get("DateTimeOriginal"))[:40], desc=strip(md.get("ImageDescription"))[:200], size=im.size), open(f"hebwords/{name}.json", "w"), ensure_ascii=False, indent=1)
for l in open("hebwords/list.txt", encoding="utf-8"):
    l = l.strip()
    if not l: continue
    n, q, *m = l.split("|")
    try:
        if q[0] == "?":
            for i, p in enumerate(pages(generator="search", gsrnamespace=6, gsrlimit=int(m[0]), gsrsearch=q[1:])): 
                if not p["imageinfo"][0]["url"].split("?")[0].lower().endswith((".jpg", ".jpeg")): continue
                if not os.path.exists(f"hebwords/{n}{i}.jpg"): save(f"{n}{i}", p)
        elif not os.path.exists(f"hebwords/{n}.jpg"): save(n, pages(titles="File:" + q)[0])
    except Exception as e: print("fail", n, str(e)[:200])
    time.sleep(1)
