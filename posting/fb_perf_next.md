# FB page repost: how to post the next N

Target page ONLY: "נועם רז - English Express / תכנית ביצועים באנגלית להייטקיסטים", page id `1154857144379801`.
Never post to any other page (not the English Express page 1792867521003763) or any other account.
Approved by Noam on 12 Nov 2026: repost already-published IG reels here, half Express, half advocacy, about 5 a day (max 10).

Queue: `posting/fb_perf_queue.json` (`queue` is already interleaved Express / advocacy, best first; `posted` and `skipped` are the logs).

## 0. Precondition (blocker as of 12 Nov 2026)
Publishing needs a Facebook connection that can see this page. On 12 Nov the Make connection
4884728 ("Noam's Facebook connection") only listed page 1792867521003763, and the data-store token has no
`pages_manage_posts`. Check first:
- `mcp__Make__rpc_execute` appName `facebook-pages`, appVersion 6, rpcName `Pages`, data `{"__IMTCONN__": 4884728}`.
- If `1154857144379801` is not in the result, STOP and report "Noam must reauthorize Make connection 4884728 and select the page". Do not try other pages or connections.

## 1. Tools (load with ToolSearch)
- `mcp__Make__s5034882_fb_1_facebook_page_video_list_or_publish_page_i` (FB1)
  - list: `page_id=1154857144379801, mode=list, tag=<tag>`
  - publish: `page_id=1154857144379801, mode=publish, file_url=<mp4>, description=<text>, tag=<tag>`
  - Returns nothing inline. Result lands on webhook 2850117:
    `mcp__Make__hook-incomings_list` (hookId 2850117, pg {limit:1, sortBy:created, sortDir:desc}) then `mcp__Make__hook-incomings_get`.
    Publish OK = `{"tag":..,"fb1":"ok","video_id":"<id>"}`; failure = `{"fb1":"error"}`. List = `{"status":"200","response":{"data":[...]}}`.
- `mcp__Make__s5039348_99_ai_graph_get_read_only_returns_response` (read-only Graph GET, body capped at 4000 chars)
  - fresh mp4 + caption: `<ig_id>?fields=media_url,caption,permalink,timestamp`

## 2. Per reel, in queue order (skip ids already in `posted` or `skipped`, and items with a `skip` field)
1. Graph GET `<ig_id>?fields=media_url,caption,permalink,timestamp` right before publishing (CDN links expire).
2. Screen the caption. Move to `skipped` (with reason) if: about Express City; a Hebrew-only promo for an event whose date is past (ExpressX invites etc.); names Adi Barazany, Michal Hanukah or Matan Yehezkel; or a near-duplicate of something already posted.
3. Dedupe: run FB1 list; if any page video has `created_time` within 30 min of the IG `timestamp`, or one of our `posted` fb ids is missing info, treat it as already posted and skip.
4. Description: the IG caption, Hebrew paragraphs first if it has Hebrew; keep at most 3 hashtags; replace every em dash and en dash with a comma or colon. Empty caption = no description.
5. Publish with FB1 (tag `fbperf_<ig_id>`). Read the webhook result.
6. Verify with FB1 list that the new video is there. NEVER retry a publish before a list shows it is not on the page.
7. Append to `posted`: `{ig_id, account, views, fb_video_id, posted_at}`; fill `permalink` and `caption_short` on the queue item.
8. Wait at least 2 minutes before the next publish.

Ordering: keep the interleave (Express, advocacy, Express, ...). Stop at N (default 5, max 10 a day).

## 3. Refill
Queue covers the newest 254 Express and 200 @noamroz__ media. Older media: page with `after` cursors in `coverage`
(`<ig_user_id>/media?fields=media_product_type,insights.metric(views){values}&limit=22&after=<cursor>`; keep limit about 22 so the cursor is not cut off).
IG ids: @noamroz__ 17841400746045382, @expressenglishcom 17841406916610308. Reels only, 300+ views.

## 4. Commit
Commit only `posting/fb_perf_queue.json` and this file. `git -c gc.auto=0 push`. Never prune, gc or reflog expire.
Do not touch `posting/queue.json` or the Launch Map. Never read Make data store 94072, never print tokens.

## Known issue (4 Dec 2026, 12:40 Israel)
FB1 list runs succeed in Make (status SUCCESS, 4 ops) but nothing new lands on webhook 2850117 after 2 Dec 13:41 UTC
(queue 1068 of 5336, hook enabled). Graph GET with the user token cannot list page videos (empty data, or "Page access token required").
So the spacing guard and post-publish verification cannot run. Runs post nothing until results land on 2850117 again.
Still the case on 5 Dec 2026, 09:38 Israel: FB1 list execution a9c95a78 SUCCESS (4 ops), nothing new on 2850117 (latest item still 2 Dec 13:41 UTC). Posted nothing.
5 Dec 2026, 12:37 Israel: same. FB1 list execution 0ac4d116 SUCCESS, nothing on 2850117. Likely cause from the FB1 blueprint: the list branch starts with a data store search for a `meta_token` record with continueWhenNoRes=false, so if that record is gone the run ends silently as SUCCESS (an expired token would fail at the HTTP step instead). Not inspected (data store is off limits). Noam was notified once on 5 Dec 12:40; later runs should not notify again for this issue.
Note: the FB1 publish branch uses connection 4787335, not 653317.
6 Dec 2026, 09:37 Israel: same. FB1 list execution aca9ec74 started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
6 Dec 2026, 12:37 Israel: same. FB1 list execution daeb67dd started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
7 Dec 2026, 09:37 Israel: same. FB1 list execution b6712eed started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
7 Dec 2026, 12:37 Israel: same. FB1 list execution a2d58d26 started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
8 Dec 2026, 09:47 Israel: same. FB1 list execution fe428dad started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
8 Dec 2026, 12:37 Israel: same. FB1 list execution 2b59e00d started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
9 Dec 2026, 09:38 Israel: same. FB1 list execution f8f0ae78 SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
9 Dec 2026, 12:37 Israel: same. FB1 list execution 12f73877 SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
10 Dec 2026, 09:42 Israel: same. FB1 list execution 88372e50 SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
10 Dec 2026, 12:46 Israel: same. FB1 list execution fec944cf SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
11 Dec 2026, 09:45 Israel: same. FB1 list execution 7e2da664 started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
11 Dec 2026, 12:39 Israel: same. FB1 list execution 48a713e6 started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
12 Dec 2026, 09:37 Israel: same. FB1 list execution 275cb5eb SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
12 Dec 2026, 12:37 Israel: same. FB1 list execution 77057b54 started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
13 Dec 2026, 09:37 Israel: same. FB1 list execution fd7d8de2 SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
13 Dec 2026, 12:47 Israel: same. FB1 list execution 1976af15 started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
14 Dec 2026, 09:37 Israel: same. FB1 list execution 65851f00 SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
14 Dec 2026, 12:37 Israel: same. FB1 list execution 980e20eb started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
15 Dec 2026, 09:47 Israel: same. FB1 list execution f964a3c6 SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
15 Dec 2026, 12:37 Israel: same. FB1 list execution dcc3a915 SUCCESS, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
16 Dec 2026, 09:49 Israel: same. FB1 list execution e2ec0c0b started, nothing new on 2850117 (latest still 2 Dec 13:41 UTC). Posted nothing, no message sent.
16 Dec 2026, 12:49 Israel: FB1 list execution 0ecc072d SUCCESS (4 ops). Make webhook-queue tools (hook-incomings) not available in this session, so the result on 2850117 could not be read; spacing guard and verification cannot run. Posted nothing, no message sent.

## Resolved (17 Dec 2026, 09:49 Israel)
Root cause: webhook 2850117 answers 410 "There is no scenario listening for this webhook", so FB1 results never land there.
Workaround that works: the FB1 and Graph GET tools may be missing from the session; run them with `mcp__Make__scenario_run` (FB1 = scenario 5034882, inputs page_id/mode/tag/file_url/description; Graph GET = 5039348, input `path`, returns the body inline).
Read FB1 results from the execution itself: `mcp__Make__scenario_execution_module_get` scenario 5034882, cycle 1, moduleId 4 for list (input record holds the response JSON), moduleId 6 for publish (input holds `fb1`/`video_id`). Use `_save_result_to_file` and jq. Never read module 1 (data store).
A new video can take 2 to 3 minutes to show up in list; wait before verifying, never republish.
17 Dec 09:49: posted Express 18020757947514833 as FB 1171050282564380 (verified). Skipped 18021529100853189 (same caption as 2 Dec post).
17 Dec 12:49: posted advocacy 17905143408665851 (biggest cities, 5,000 years) as FB 1655255525554186 (verified). Skipped 18120644074636164 (Shahar Hason promo) and 18025489352944072 (colonizer near duplicate).
18 Dec 09:49: posted Express 18151827646504340 (numbers in English) as FB 1503901585233325 (verified). Nothing skipped.
18 Dec 12:47: posted advocacy 18123657289776524 (presenting your unit, Hebrew sketch) as FB 2072127703457027 (verified). Skipped 18041292092814684 (colonizer near duplicate) and 17926332978433418 (3,000 years near duplicate).
19 Dec 09:50: posted Express 18056946287685308 (3 levels of learning English) as FB 1745035807183748 (verified). Nothing skipped.
19 Dec 12:39: posted advocacy 18120656686788362 (how each faith spread, Some colonizers) as FB 1175499121504042 (verified). Nothing skipped.
20 Dec 09:39: posted Express 17864279976648605 (A jack of all trades) as FB 1735513228315992 (verified). Nothing skipped.
20 Dec 12:40: posted advocacy 18090273959179634 (how we mess up our thinking, Hebrew) as FB 1736426397990913 (verified). Nothing skipped.
21 Dec 09:40: posted Express 18050019484645916 (no caption, May 2024 reel) as FB 4462441764065959 (verified). Nothing skipped. Note: the verify list run 4696bf22 ended with status warning, OutOfSpaceError in a datastore:AddRecord module (data store at its 1024 KiB limit); the list result itself was fine. Not inspected (data store off limits).
21 Dec 12:53: posted advocacy 17987094948082054 (Hebrew words we ruined in Israel) as FB 2166578627296613 (verified). Nothing skipped. Guard and verify list runs again ended with the data store OutOfSpaceError warning; list results were fine.
22 Dec 09:49: posted Express 18059774938776926 (Karin testimonial, Express community) as FB 1117747407983864 (verified). Nothing skipped.
22 Dec 12:50: posted advocacy 18134076670666782 (Israelis and coffee, drinks rankings) as FB 1107679198975365 (verified). Skipped 18150459868573240 (UN condemnations near duplicate) and 18107357822575419 (3,000 years near duplicate). Verify list run again ended with the data store OutOfSpaceError warning; list result was fine.
23 Dec 09:49: posted Express 18075235643361804 (just a different English) as FB 1925302472170801 (verified). Nothing skipped.
23 Dec 12:52: posted advocacy 18288583900289207 (where Muslims are most free, Part 2) as FB 1862561971660631 (verified). Skipped 18507653836097644 (colonizer near duplicate). Verify list run again ended with the data store OutOfSpaceError warning; list result was fine.
24 Dec 09:54: posted Express 17983651514777903 (what doors would you choose this year) as FB 2605820233236803 (verified). Nothing skipped.
24 Dec 12:53: posted advocacy 18122960374775286 (spices, Hebrew) as FB 1235213118935259 (verified). Nothing skipped.
25 Dec 09:54: posted Express 17910809934474622 (How do you say I am Jewish) as FB 2995089520864199 (verified). Nothing skipped. Verify list run again ended with the data store OutOfSpaceError warning; list result was fine.
25 Dec 12:53: posted advocacy 18107410592528489 (political murder, who goes to jail) as FB 1478469070534252 (verified). Skipped 17988723158887001 (Arabia 1,400 years, colonization near duplicate). Guard and verify list runs again ended with the data store OutOfSpaceError warning; list results were fine.
26 Dec 09:39: posted Express 18029813752877425 (no caption, May 2024 reel) as FB 2564942684031081 (verified). Skipped 18120986798508931 (3 levels of learning English near duplicate). Guard and verify list runs again ended with the data store OutOfSpaceError warning; list results were fine.
26 Dec 12:39: posted advocacy 18222344992340087 (friends who learned English from series, Hebrew) as FB 1645878566806123 (verified). Nothing skipped. Guard and verify list runs again ended with the data store OutOfSpaceError warning; list results were fine.
27 Dec 09:46: posted Express 18010247105610521 (why not translate English words to Hebrew) as FB 1485255526496647 (verified). Nothing skipped.
27 Dec 12:41: posted advocacy 18042539195771224 (sales calls, spouse in state service, Hebrew) as FB 1538253348201914 (verified). Nothing skipped.
28 Dec 09:50: posted Express 18015277622162936 (no caption, Mar 2024 reel) as FB 1956669168647920 (verified). Skipped 18135517594666122 (How do you say Jew in 15 languages, near duplicate of 25 Dec post) and 17992145513876314 (no media_url from Graph).
28 Dec 12:42: posted advocacy 18190245076365517 (best place to be an Arab) as FB 1847749666455525 (verified). Nothing skipped.
29 Dec 10:13: posted Express 18082962706929166 (how to get to know the new Express method, book a call) as FB 1744871597035799 (verified). Nothing skipped.
30 Dec 09:43: posted advocacy 18113402978177745 (Is Israel perfect? Compared to what?) as FB 2156457432424573 (verified). Nothing skipped. (No post on 29 Dec 12:37: guard list this morning showed the last page video at 29 Dec 08:13 UTC.)
30 Dec 12:39: posted Express 18062746364003735 (סבלנות, Apr 2025 reel) as FB 1703652058107247 (verified). Skipped 17902307055280078 (past Express X 9th birthday promo, no media_url).
31 Dec 10:07: posted advocacy 18089248301643699 (Russian weekday names, Hebrew) as FB 1222764093617485 (verified). Nothing skipped. First verify list run 9001c6c6 returned a one-off 401 "Cannot parse access token"; the retry 5181b5fc was fine, so no message sent.
31 Dec 12:39: posted Express 18078436907741571 (Greenland is lying to you, Mercator map sizes) as FB 1701686455015084 (verified). Nothing skipped.
1 Jan 2027 09:51: posted advocacy 18490006999118938 (persecution is economic suicide) as FB 1871987733951894 (verified). Nothing skipped. Repo note: the old depth 20 clone hung on fetch; a fresh blob:none clone with sparse checkout of posting/ worked.
1 Jan 2027 12:43: posted Express 17986357724670954 (no caption, Jun 2024 reel) as FB 2264259070794618 (verified). Nothing skipped. Repo note: fetch and fresh clones hung; the existing clone already matched remote main (checked via gh api).
2 Jan 2027 09:39: posted Express 17894863821423744 (stop letting English insecurity hold you back, Hebrew) as FB 1319592680371976 (verified). Nothing skipped.
2 Jan 2027 12:38: posted Express 18038269436727692 (silent B in English words, Hebrew) as FB 3718323574998194 (verified). Nothing skipped.
