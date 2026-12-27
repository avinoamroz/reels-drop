#!/usr/bin/env python3
"""hebrew_subs.py: burns Hebrew subtitles under the English ones on the finished neighbors reels (27 Dec 2026).
  python3 hebrew_subs.py egypt|lebanon|iraq|jordan IN.mp4 OUT.mp4 [--list]
Each item is "word|Hebrew": the Hebrew starts with that spoken English word (searched in order)."""
import sys, json, re, os, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from bidi.algorithm import get_display
HERE = os.path.dirname(os.path.abspath(__file__)); FONT = os.environ.get("REPO", "/home/user/reels-drop") + "/templates/fonts/Heebo-700.ttf"
CX, Y, SZ, MAXW, YEL = 490, 1502, 54, 800, (255, 210, 63)
FK = dict(egypt="egypt", lebanon="leb3", iraq="iraq", jordan="jordan")
HE = dict(
egypt=[["Egypt|במצרים דיברו מצרית 4,000 שנה.", "So|אז למה היום מדברים שם ערבית?"],
 ["Two|לפני 2,000 שנה רומא שולטת.", "The|האלים מצריים.", "The|השפה מצרית."],
 ["By|בשנת 400 רוב המצרים נוצרים.", "They're|קוראים להם קופטים.", "Copt|קופטי זה פשוט מצרי.", "But|אבל תראו מי מגיע."],
 ["Six|641.", "Arab|צבאות ערביים כובשים את מצרים.", "The|העם נשאר.", "The|השליטים מתחלפים."],
 ["And|ועכשיו, מס.", "Every|כל גבר נוצרי משלם.", "Muslims|מוסלמים לא.", "Guess|נחשו כמה זמן זה נמשך.", "Twelve|1,200 שנה."],
 ["They|הם מתקוממים.", "In|בשנת 831 המרד נמחץ.", "Men|גברים מוצאים להורג.", "Women|נשים וילדים מגורשים", "or|או נמכרים."],
 ["By|עד שנת 1200", "eighty-four|84% מהמצרים כבר מוסלמים.", "And|ומה עם השפה?"],
 ["Arabic|הערבית משתלטת.", "By|במאה ה-17", "almost|כמעט אף אחד לא מדבר מצרית בבית."],
 ["Except|חוץ מכאן.", "In|בכנסיות הקופטיות", "they|עדיין מתפללים בשפה של הפרעונים."],
 ["Today,|היום כתוב בחוקה:", "Egypt|מצרים היא חלק מהאומה הערבית.", "One|אחד מכל עשרה עדיין נוצרי."],
 ["Now|עכשיו תקראו את אמנת חמאס.", "It|היא תובעת כל אדמה", "the|שהמוסלמים כבשו בכוח.", "Until|עד יום הדין.", "That|וזה כולל גם את ישראל."],
 ["Here's|וזה ההבדל.", "Egypt|מצרים איבדה את השפה שלה.", "We|אנחנו החזרנו את שלנו."],
 ["Follow|עקבו אחרי נועם רז בשביל השכן הבא.", "Because|כי הכול מתחיל אותו דבר."]],
lebanon=[["In|ב-1932 חצי מלבנון היה נוצרי.", "Today,|היום, בערך 30%.", "So|אז מה קרה?"],
 ["Go|נחזור 2,000 שנה אחורה.", "Rome|רומא שולטת.", "At|בבעלבכ מתפללים לבעל.", "At|בבית מדברים ארמית."],
 ["By|במאה החמישית נזירים עולים להרים.", "And|וההרים נעשים נוצריים."],
 ["Then,|ואז, שנות ה-630.", "Arab|צבאות ערביים כובשים את החוף.", "But|אבל תסתכלו למעלה.", "The|ההרים נשארים נוצריים."],
 ["Seven|700 שנה אחר כך", "they|עדיין מדברים שם ארמית.", "The|השפה של ישו.", "How|כמה זמן זה יכול להחזיק?"],
 ["Slowly,|לאט לאט הערבית מנצחת.", "The|האמונה מחזיקה.", "Until|עד 1860.", "War|מלחמה בהרים.", "Thousands|אלפי נוצרים נהרגים", "in|בתוך שבועות."],
 ["Nineteen|1920.", "France|צרפת משרטטת מדינה חדשה.", "Nineteen|1932.", "They|סופרים את כולם.", "Half|חצי נוצרים.", "And|ומאז לא ספרו שוב."],
 ["Nineteen|1975.", "Fifteen|15 שנה של מלחמת אזרחים.", "Christians|הנוצרים ממשיכים לעזוב."],
 ["Nineteen|1990.", "The|עכשיו כתוב בחוקה:", "Lebanon|לבנון ערבית בזהותה.", "But|אבל ה-DNA מספר סיפור אחר."],
 ["Over|יותר מ-90% מהמוצא שלהם", "goes|מגיע מהכנענים.", "Same|אותם אנשים.", "New|תווית חדשה."],
 ["And|ומה איתנו?", "In|ב-1985 חיזבאללה, בגיבוי איראן,", "put|כתב את המטרה שלו:", "Our|המאבק שלנו ייגמר רק", "when|כשהישות הזאת תימחק.", "This|הישות הזאת היא ישראל."],
 ["Christians|לנוצרים הייתה מדינה ערבית אחת", "where|שבה הם היו חצי.", "Jews|ליהודים יש מדינה אחת.", "And|ואנחנו שומרים עליה."],
 ["Comment|כתבו EGYPT בתגובות", "and|ואשלח לכם מה קרה שם."]],
iraq=[["Iraq|בעיראק דיברו בשפה של ישו.", "Now|היום מדברים שם ערבית.", "What|מה קרה?"],
 ["Two|לפני 2,000 שנה", "this|מדברים כאן ארמית", "and|ומתפללים לאלים עתיקים."],
 ["By|במאה השביעית", "Christians|הנוצרים הם כנראה הקבוצה הכי גדולה."],
 ["And|והיהודים?", "In|בבבל, כבר 1,000 שנה.", "They|כאן הם כתבו את התלמוד."],
 ["The|שנות ה-630.", "Arab|צבאות ערביים כובשים את עיראק", "from|מידי הפרסים."],
 ["It|זה לא קרה בן לילה.", "But|אבל עד שנת 1000", "most|הרוב כבר מוסלמים."],
 ["Still,|ועדיין, עיראק הישנה החזיקה.", "Nineteen|1917:", "four|4 מכל 10 תושבי בגדד הם יהודים."],
 ["Then,|ואז, 1933.", "Iraq's|הצבא של עיראק עצמה", "massacres|טובח בנוצרים אשורים."],
 ["By|עד 1951", "a|120,000 יהודים כבר אינם שם.", "Today?|היום?", "A|קומץ."],
 ["Twenty|2014.", "ISIS|דאעש אומר לנוצרים של מוסול:", "convert,|להתאסלם, לשלם או למות."],
 ["One|מיליון וחצי נוצרים ב-2003.", "Now?|והיום?", "Fewer|פחות מ-150,000."],
 ["Now|עכשיו תפתחו את אמנת חמאס.", "It|כיבוש עיראק מוזכר בה בשם.", "And|וכתוב שאותו כלל חל גם עלינו."],
 ["But|אבל יהודי עיראק לא נעלמו.", "They|הם חזרו הביתה."],
 ["And|ומה עם לבנון?", "Comment|כתבו LEBANON בתגובות", "and|ואשלח לכם מה קרה שם."]],
jordan=[["Three|300 כנסיות עתיקות.", "In|בירדן.", "So|אז לאן נעלמו הנוצרים?"],
 ["Two|לפני 2,000 שנה, זאת פטרה.", "Its|כותבים כאן ארמית", "and|ומתפללים לאלים משלהם."],
 ["By|במאה השישית", "most|רוב האנשים כאן נוצרים."],
 ["Look|תראו את רצפת הכנסייה הזאת.", "It's|המפה העתיקה ביותר של ארץ הקודש.", "And|והעיר שבאמצע?", "Jerusalem.|ירושלים."],
 ["Six|636.", "Arab|צבאות ערביים מביסים את הביזנטים", "at|בנהר הירמוך."],
 ["The|הכנסיות לא נסגרות בן לילה.", "It|זה לוקח מאות שנים.", "One|אחת אחת הן מתרוקנות."],
 ["Nineteen|1921.", "Britain|בריטניה מוסרת את השטח", "to|לנסיך מהעיר מכה."],
 ["Nineteen|1948.", "His|הצבא שלו כובש את העיר העתיקה.", "And|וכל יהודי שם חייב לעזוב."],
 ["Their|המפקד שלהם מדווח:", "not|לא נשאר אף יהודי אחד", "in|ברובע היהודי."],
 ["Nineteen|1954.", "Jordan|ירדן כותבת חוק: מי יכול להיות אזרח.", "It|ויש בו תנאי:", "not|לא להיות יהודי."],
 ["In|ב-1994 ירדן עשתה איתנו שלום.", "Hamas|חמאס אף פעם לא.", "They|הם עדיין רוצים הכול,", "from|מהים עד הנהר."],
 ["We've|כבר ראינו ירושלים בלי יהודים.", "Never|לעולם לא עוד."],
 ["And|ומה עם עיראק?", "Comment|כתבו IRAQ בתגובות", "and|ואשלח לכם מה קרה שם."]])


def cues(key):
    L = json.load(open(f"{HERE}/{FK[key]}_timing.json"))["lines"]; assert len(L) == len(HE[key]), (len(L), len(HE[key])); C = []
    for l, items in zip(L, HE[key]):
        w = l["words"]; i = -1
        for n, it in enumerate(items):
            a, h = it.split("|"); i = next(j for j in range(i + 1, len(w)) if w[j]["w"].strip('"').rstrip(",.") == a.rstrip(",.") and (j == 0 or n == 0 or re.search(r"[.?!:,]$", w[j - 1]["w"]) or a[0].islower()))
            C.append([h, w[i]["t0"], None, " ".join(x["w"] for x in w), i, w])
    for c, d in zip(C, C[1:] + [None]):
        w = c[5]; same = d is not None and d[5] is w; e = w[d[4] - 1 if same else -1]["t1"]
        c[2] = min(d[1] - .02, e + .5) if d else e + .4; c.append(" ".join(x["w"] for x in w[c[4]:(d[4] if same else None)]))
    C[0][1] = -.2
    return [(c[0], c[1], c[2], c[6]) for c in C]


def pill(txt):
    """RGBA plate with the Hebrew in yellow, same dark plate as the English line"""
    sz = SZ; f = lambda z: ImageFont.truetype(FONT, z, layout_engine=ImageFont.Layout.BASIC); v = get_display(txt)
    while f(sz).getlength(v) > MAXW: sz -= 1
    w = int(f(sz).getlength(v)) + 48; w += w % 2; h = 82; im = Image.new("RGBA", (w * 2, h * 2), (11, 23, 48, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, w * 2 - 1, h * 2 - 1), 44, fill=(11, 23, 48, 209)); d.text((w, h), v, font=f(sz * 2), fill=YEL + (255,), anchor="mm")
    return np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32), sz


def main():
    key, src, out = sys.argv[1:4]; C = cues(key); P = [pill(c[0]) for c in C]
    for c, p in zip(C, P): print(f"{c[1]:6.2f} {c[2]:6.2f} {c[2]-c[1]:5.2f}s {len(c[0])/(c[2]-max(0,c[1])):4.0f}c/s {p[1]} {c[0]}  <  {c[3]}")
    if "--list" in sys.argv: return
    W, H = 1080, 1920
    r = subprocess.Popen(["ffmpeg", "-v", "error", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    e = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-i", src, "-map", "0:v", "-map", "1:a", "-c:a", "copy",
                          "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    n = 0
    while True:
        b = r.stdout.read(W * H * 3)
        if len(b) < W * H * 3: break
        t = n / 30; n += 1
        for (h, a, z, _), (im, _) in zip(C, P):
            if a - .05 <= t <= z:
                al = min(1, (t - a + .05) / .1) * min(1, (z - t) / .1 + 1e-4); F = np.frombuffer(b, np.uint8).reshape(H, W, 3).copy(); ph, pw = im.shape[:2]; y, x = Y - ph // 2, CX - pw // 2
                A = im[..., 3:] / 255 * al; R = F[y:y + ph, x:x + pw]; F[y:y + ph, x:x + pw] = np.clip(R * (1 - A) + im[..., :3] * A + .5, 0, 255).astype(np.uint8); b = F.tobytes(); break
        e.stdin.write(b)
    e.stdin.close(); e.wait(); r.wait(); print(out, n, "frames", e.returncode)


if __name__ == "__main__": main()
