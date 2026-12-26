#!/usr/bin/env python3
"""csearch worker: photos/search_req.txt lines "tag query" -> photos/search/<tag>.json (Commons file search with license, author, size)"""
import html, json, os, re, time, requests
UA = {"User-Agent": "photo-fetch/1.0"}
API = "https://commons.wikimedia.org/w/api.php"
strip = lambda s: re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def ask(params):
    """Commons limits anonymous clients: wait and retry on 429 / 5xx, one request at a time"""
    for i in range(7):
        r = requests.get(API, params=params, headers=UA, timeout=60)
        if r.status_code == 200: time.sleep(1.5); return r
        time.sleep(min(90, max(int(r.headers.get("Retry-After") or 0), 6 * 2 ** i)))
    return r


os.makedirs("photos/search", exist_ok=True)
for l in open("photos/search_req.txt", encoding="utf-8"):
    p = l.strip().split(None, 1)
    if len(p) != 2 or l.startswith("#") or os.path.exists(f"photos/search/{p[0]}.json"): continue
    tag, q = p
    out = []
    try:
        if q.startswith("Category:"):
            r = ask(dict(action="query", format="json", generator="categorymembers", gcmtitle=q, gcmtype="file", gcmlimit=60,
                prop="imageinfo", iiprop="url|extmetadata|size", iiurlwidth=320))
        else:
            r = ask(dict(action="query", format="json", generator="search", gsrsearch=q, gsrnamespace=6, gsrlimit=50,
                prop="imageinfo", iiprop="url|extmetadata|size", iiurlwidth=320))
        for pg in (r.json().get("query", {}).get("pages", {})).values():
            ii = (pg.get("imageinfo") or [{}])[0]; md = {k: v.get("value") for k, v in ii.get("extmetadata", {}).items()}
            out.append(dict(title=pg["title"], w=ii.get("width"), h=ii.get("height"), license=strip(md.get("LicenseShortName")), author=strip(md.get("Artist"))[:80],
                            date=strip(md.get("DateTimeOriginal"))[:30], desc=strip(md.get("ImageDescription"))[:160]))
    except Exception as e:
        out = [dict(error=str(e)[:300])]
    json.dump(out, open(f"photos/search/{tag}.json", "w"), indent=1, ensure_ascii=False)
