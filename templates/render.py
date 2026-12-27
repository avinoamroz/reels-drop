#!/usr/bin/env python3
"""templates/render.py: one JSON spec -> one reel.

  python3 templates/render.py specs/<id>.json            full render: out/<id>.mp4, covers/<id>_cover.jpg,
                                                          previews/<id>_540.mp4, out/frames/<id>_{0,1,3,last}.jpg, out/<id>.report.json
  python3 templates/render.py specs/<id>.json --lint     spec checks only (no voice, no render)
  python3 templates/render.py specs/<id>.json --voice-only   Cartesia TTS (secret) or check voice/<id>_*.wav, nothing else
  TPL_SNAPS=0,3,10 python3 templates/render.py spec.json  a few frames to /tmp/tpl_<id>/snaps.png (local look, no video)
  python3 templates/render.py specs/<id>.json --layout-only  voice + layout pass only (no video): out/<id>.layout.json,
                                                          previews/<id>_igmask.jpg, exit 1 if the layout check fails
  Every full render runs the layout pass too (core/layout_check.py, 14 Dec 2026); LAYOUT_LEGACY=1 forces the old layout.

Templates: map_counter, data_race, scorecard, scorecard_panel, slang_scene, rehook, pun_sequence, pun_ladder, classroom (see templates/README.md).
"""
import os, sys, time, json, importlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "core")); sys.path.insert(0, HERE)
import common as CM

TEMPLATES = ("journey", "clip_story", "name_origin", "scatter_flags", "name_rain", "claim_split", "whiteboard_math", "elders_board", "say_it", "h2h", "israel_fits", "pet_story", "name_sign", "endonym_fly", "judged_like", "cine_timeline", "he_cards", "camp_story", "talk_cut", "face_hook", "column_recut", "trend_text", "irony_cine", "brand_timeline", "myth_scroll", "irony_reasons", "law_grid", "map_counter", "data_race", "scorecard", "slang_scene", "rehook", "pun_sequence", "pun_ladder", "classroom", "build_vs_war", "two_paths", "surgery", "crowd_equals", "versus_card", "board_insert", "story_climb", "story_climb_full", "rulebook", "stock_chart", "zoom_stock", "gdp_stock", "pop_stock", "high_horse", "case_board", "fert_race", "fert_stock", "people_stock", "bracket", "boxing_ring", "holiday_wheel", "swot", "ikigai", "lens_podium", "chem_lab", "city_flyover", "game_show", "framework", "faith_tree", "shield_scenes", "grounded", "scorecard_panel", "measure_board", "running_map", "live_counter", "capital_timeline", "split_footage", "size_story", "star_story", "tower_race", "bible_scroll", "build80", "land_above", "land_flight")


def main():
    S = CM.load_spec(sys.argv[1])
    if S.get("template") not in TEMPLATES + ("photo_story",): raise SystemExit(f"template must be one of {TEMPLATES + ('photo_story',)}")
    warn = CM.lint(S)
    for w in warn: CM.log("lint warning:", w)
    if "--lint" in sys.argv: print("lint ok"); return
    if "--voice-only" in sys.argv:          # workflow step 1: make sure a voice exists (Cartesia or voice/<id>_*.wav)
        if (S["template"] in ("rehook", "trend_text", "column_recut", "face_hook", "talk_cut") or S.get("data", {}).get("take")) and not S.get("lines"): print(f"{S['template']}: no new voice needed"); return
        raw, wj, how = CM.get_voice(S); print("voice ok:", how, os.path.relpath(raw, CM.REPO)); return
    t0 = time.time(); mod = importlib.import_module(S["template"])
    if "--layout-only" in sys.argv: os.environ["LAYOUT_ONLY"] = "1"
    try:
        extra = mod.run(S) or {}
    except CM.LayoutOnly:
        L = CM.CUR.get("layout") or {}
        print(json.dumps(dict(id=S["id"], layout=L.get("result"), enforced=L.get("enforced"), violations=L.get("violations"), warnings=L.get("warnings")), indent=1))
        sys.exit(1 if L.get("result") == "fail" and L.get("enforced") else 0)
    if os.environ.get("LAYOUT_ONLY") == "1":
        print(f"{S['template']}: this template makes no layout pass (it does not render through common.encode)"); return
    if os.environ.get("TPL_SNAPS"): return
    final = os.path.join(CM.REPO, "out", f"{S['id']}.mp4")
    extra.update(lint_warnings=warn, render_s=round(time.time() - t0, 1))
    rep = CM.finish(S, final, extra)
    print(json.dumps({k: rep[k] for k in ("id", "duration", "audio", "outputs", "render_s")}, indent=1))


if __name__ == "__main__":
    main()
