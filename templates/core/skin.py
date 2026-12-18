"""templates/core/skin.py: colour palette + font skin for a whole reel (Noam 18 Dec 2026: "take successful reels, change them
a bit and upload them again as trial. You can change the color, the font, other things").

spec "skin": "<preset name>"  or  {"preset": "<name>", <any preset key overridden>}

A skin re-colours everything the shared code draws (brand gradient, panels, subtitle pill, hook card gold, end card,
map ocean/land/grid, cover tint) and swaps the font family of every Canvas text and the hook card. Map rules stay:
Israel gold, the Green Line green, Judea and Samaria (West Bank) and Gaza in the darker gold; red/green score marks stay.

How: load_spec() calls apply() BEFORE the template module is imported, so the patched constants (NAVY0, NAVY1, SKY, YEL,
WHITE, GREY, BG) reach every `from common import *`. Literal hex colours are remapped in Canvas.col (base.SKIN["map"]).
Fonts: templates/fonts/skin/Skin<Family>-{Bold,Regular}.ttf (OFL, static instances renamed "Skin<Family>" so they never
clash with system fonts) are installed into ~/.local/share/fonts for cairo, and handed to PIL (hook card) by path.
Subprocesses (map opener) get the skin through the env var REEL_SKIN (hook.py reads it at import).
"""
import os, sys, json, shutil, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TPL = os.path.dirname(HERE); FD = os.path.join(TPL, "fonts", "skin")

# palette keys: bg0 (top of gradient, darkest), bg1 (bottom / panels), accent (old sky), hi (old yellow: numbers, *words*),
# (accent is also the CTA pill under white text: keep it mid-dark for contrast), text (old white), soft (old #C9D6EA labels), muted (old grey), ocean / land / land_b / grid (map), font (family)
PRESETS = {
    "ember":    dict(bg0="#170E1D", bg1="#35203F", accent="#9B6BFF", hi="#FF7A59", text="#FFF7F2", soft="#E6D6EE", muted="#A895B4",
                     ocean="#120A17", land="#3A2745", land_b="#7A5A92", grid="#C7A8FF", font="Montserrat"),
    "forest":   dict(bg0="#0A1814", bg1="#15382E", accent="#17A97E", hi="#E4FF5C", text="#F4FFF9", soft="#CFEBDF", muted="#8DB3A5",
                     ocean="#07130F", land="#1D4739", land_b="#3F8A72", grid="#5FE3B3", font="Poppins"),
    "graphite": dict(bg0="#111316", bg1="#2A2F38", accent="#1E9BD7", hi="#FF5CA8", text="#FFFFFF", soft="#D8DEE8", muted="#8E97A6",
                     ocean="#0C0E11", land="#2B313B", land_b="#5A6576", grid="#4FD8FF", font="FiraSans"),
    "lagoon":   dict(bg0="#05222A", bg1="#0E4350", accent="#1C9C8E", hi="#8CF0FF", text="#F5FFFE", soft="#CDEDEA", muted="#86B5B5",
                     ocean="#041A20", land="#13434D", land_b="#2E808B", grid="#7FE7D9", font="DMSans"),
    "royal":    dict(bg0="#0F112C", bg1="#2A2E6E", accent="#5D6CF5", hi="#5CF2C8", text="#FFFFFF", soft="#D9DEFF", muted="#949BD0",
                     ocean="#0A0C24", land="#242866", land_b="#4B53AA", grid="#9DB2FF", font="ArchivoBlack"),
}

OLD = dict(bg0=("#0B1730", "#06122B", "#0B1A3C", "#111827"), bg1=("#163261",), accent=("#45A4DD", "#4FC3F7", "#3FD8FF"),
           hi=("#FFD23F", "#FFD93D", "#FFC94D", "#F2A93B"), text=("#F5F5F7",), soft=("#C9D6EA", "#D5DBE5", "#E8ECF4"),
           muted=("#9FB0C8", "#8A93A6", "#8C97AA", "#5B6B85"))


def resolve(spec_skin):
    if not spec_skin: return None
    if isinstance(spec_skin, str): spec_skin = {"preset": spec_skin}
    P = dict(PRESETS[spec_skin.get("preset", "ember")]); P.update({k: v for k, v in spec_skin.items() if k != "preset"})
    return P


def font_files(fam):
    b = os.path.join(FD, f"Skin{fam}-Bold.ttf"); r = os.path.join(FD, f"Skin{fam}-Regular.ttf")
    return b, (r if os.path.exists(r) else b)


def install_fonts(fam):
    """copy the skin's two files into the user font dir so cairo's toy font API (fontconfig) finds family "Skin<fam>" """
    dst = os.path.join(os.path.expanduser("~"), ".local", "share", "fonts", "reels_skin"); os.makedirs(dst, exist_ok=True)
    for p in font_files(fam):
        q = os.path.join(dst, os.path.basename(p))
        if not os.path.exists(q) or os.path.getsize(q) != os.path.getsize(p): shutil.copy(p, q)
    subprocess.run(["fc-cache", "-f", dst], check=False, capture_output=True)


def _rgb(h): h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def apply(spec_skin):
    """patch the shared modules in place; returns the resolved palette (or None)"""
    P = resolve(spec_skin)
    if not P: return None
    import base, common, widgets, hook
    fam = P["font"]; install_fonts(fam); bold, reg = font_files(fam)
    base.SKIN.update(on=True, family="Skin" + fam, map={})
    for k, olds in OLD.items():
        for o in olds: base.SKIN["map"][o.upper()] = P[k]
    os.environ["REEL_SKIN"] = json.dumps(dict(font=bold, hi=P["hi"]))
    # named constants in every template module already loaded (and, through common, in every template imported later)
    new = dict(NAVY0=P["bg0"], NAVY1=P["bg1"], SKY=P["accent"], YEL=P["hi"], WHITE=P["text"], GREY=P["muted"], GOLD=P["hi"],
               LAB=P["soft"], SOFT=P["soft"])
    olds = dict(NAVY0="#0B1730", NAVY1="#163261", SKY="#45A4DD", YEL=("#FFD23F", "#FFD93D"), WHITE=("#F5F5F7", "#FFFFFF"),
                GREY=("#9FB0C8", "#5B6B85"), GOLD="#FFC94D", LAB="#C9D6EA", SOFT="#C9D6EA")
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None) or ""
        if not f.startswith(TPL): continue
        for name, val in new.items():
            cur = getattr(m, name, None); o = olds[name]
            if isinstance(cur, str) and cur.upper() in ((o,) if isinstance(o, str) else o): setattr(m, name, val)
    # brand gradient
    c0 = np.array(_rgb(P["bg0"])[::-1], np.float32); c1 = np.array(_rgb(P["bg1"])[::-1], np.float32)
    g = (np.arange(base.H, dtype=np.float32) / base.H)[:, None, None]
    BGn = (c0 * (1 - g) + c1 * g) * np.ones((1, base.W, 1), np.float32)
    for m in (base, common): m.BG = BGn.astype(np.float32)
    # map colours (base.MapR, map_tear grid)
    import map_tear as mt
    base.MapR.OCEAN, base.MapR.LAND, base.MapR.LAND_B = mt.hexc(P["ocean"]), mt.hexc(P["land"]), mt.hexc(P["land_b"])
    mt.SKY = mt.hexc(P["grid"])
    # hook card (PIL): font file + *word* colour
    hook.FONT = bold; hook.GOLD_RGB = _rgb(P["hi"])
    base.SKIN["font_file"] = bold; base.SKIN["font_file_reg"] = reg; base.SKIN["cover_tint"] = list(_rgb(P["bg1"])[::-1])
    common.log(f"skin: {spec_skin} -> font Skin{fam}, bg {P['bg0']}/{P['bg1']}, accent {P['accent']}, hi {P['hi']}")
    return P
