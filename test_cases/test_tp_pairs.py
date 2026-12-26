#!/usr/bin/env python3
"""Tests for tp_pairs and for what tp_report writes for captures named by
the naming standard. The captures are the ones test_tp_compare builds. The
tool that reads the standard is in another repository; without it these
tests are skipped."""

import sys, os, contextlib, io, json, re, shutil, tempfile
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import capture_names
import tp_compare
import tp_measure
import tp_pairs
import tp_report
from test_tp_compare import _cap, _section

MINUS = "\u2212"


def _sw2(path, **changes):
    return _cap(f"sw2_{path}_orig", **changes)


def _keys(pairs):
    return [tuple(capture_names.recording(tp_compare._stem(p[k])) for k in ("first", "second"))
            for p in pairs]


def _at(capture, frame):
    capture["_meta"]["frame_index"] = frame
    return capture


# --- which captures make a pair ----------------------------------------

def test_a_later_take_is_paired_with_the_first():
    caps = [_sw2("tpg21_cvbs_machhd-pedOn_take2"), _sw2("tpg21_cvbs_machhd-pedOn"),
            _sw2("tpg21_svideo_machhd-pedOn"), _sw2("tpg21_cvbs_machhd-pedOn_take3")]
    first = "sw2_tpg21_cvbs_machhd-pedOn"
    assert _keys(tp_pairs.repeat_pairs(caps)) == [(first, first + "_take2"), (first, first + "_take3")]


def test_a_setting_pair_differs_in_one_setting_and_goes_from_off_to_on():
    caps = [_sw2("tpg21_cvbs_x50-combOn-tbcOn"), _sw2("tpg21_cvbs_x50-combOn-tbcOff"),
            _sw2("tpg21_cvbs_x50-combOff-tbcOff"), _sw2("tpg21_svideo_x50-combOn-tbcOn")]
    pairs = tp_pairs.setting_pairs(caps)
    x50 = "sw2_tpg21_cvbs_x50-"
    assert _keys(pairs) == [(x50 + "combOff-tbcOff", x50 + "combOn-tbcOff"),
                            (x50 + "combOn-tbcOff", x50 + "combOn-tbcOn")]
    assert [(p["control"], p["from"], p["to"]) for p in pairs] == [
        ("comb", "Off", "On"), ("tbc", "Off", "On")]


def test_a_setting_left_out_of_a_name_makes_no_pair():
    assert not tp_pairs.setting_pairs([_sw2("tpg21_cvbs_machhd"), _sw2("tpg21_cvbs_machhd-pedOn")])
    assert not tp_pairs.setting_pairs([_sw2("tpg21_cvbs_machhd-ctiOn-syncOn"),
                                       _sw2("tpg21_cvbs_machhd-ctiOn-nrOn-syncOn")])


def test_a_setting_is_not_compared_across_takes():
    caps = [_sw2("tpg21_cvbs_machhd-ctiOn-nrOff-syncOn"), _sw2("tpg21_cvbs_machhd-ctiOn-nrOn-syncOn"),
            _sw2("tpg21_cvbs_machhd-ctiOn-nrOn-syncOn_take2")]
    assert [b for _, b in _keys(tp_pairs.setting_pairs(caps))] == [
        "sw2_tpg21_cvbs_machhd-ctiOn-nrOn-syncOn"]


def test_another_player_is_compared_with_every_take_of_the_usual_one():
    path = "cvbs_machhd-ctiOn-nrOn-syncOn"
    caps = [_sw2(f"tpg21_{path}"), _sw2(f"redpitaya_{path}"), _sw2(f"tpg21_{path}_take2"),
            _sw2("tpg21_cvbs_machhd-pedOn")]
    assert _keys(tp_pairs.source_pairs(caps)) == [
        (f"sw2_tpg21_{path}", f"sw2_redpitaya_{path}"),
        (f"sw2_tpg21_{path}_take2", f"sw2_redpitaya_{path}")]
    assert not tp_pairs.repeat_pairs(caps[:2]), "another player is not a repeat"


def test_only_a_comb_on_svideo_is_idle():
    caps = [_sw2(f"tpg21_{cable}_x50-comb{comb}-tbc{tbc}") for cable in ("cvbs", "svideo")
            for comb in ("On", "Off") for tbc in ("On", "Off")]
    idle = tp_pairs.idle_comb_pairs(tp_pairs.setting_pairs(caps))
    assert len(idle) == 2 and {(p["link"], p["control"]) for p in idle} == {("svideo", "comb")}


# --- how much a figure changes ------------------------------------------

def test_a_change_is_the_second_minus_the_first_unrounded():
    a = _sw2("tpg21_cvbs_x50-combOff-tbcOff", levels__luma__gain_pct=-1.004)
    b = _sw2("tpg21_cvbs_x50-combOn-tbcOff", levels__luma__gain_pct=2.51, levels__chroma__hue_deg=9.0)
    got = tp_pairs.changes(a, b)
    assert list(got) == [m.id for m in tp_compare.MEASURES] and len(got) == 15
    assert abs(got["luma_gain"]["change"] - 3.514) < 1e-9 and got["luma_gain"]["text"] == "+3.51%"
    assert got["luma_gain"]["bands"] == ["good", "warn"]
    assert got["hue"]["bands"] == ["good", "out"]
    assert got["luma_m6db"]["text"] == "both beyond" and got["luma_m6db"]["change"] is None
    assert got["clipping"]["text"] == "same"
    back = tp_pairs.changes(b, a)
    assert back["luma_gain"]["text"] == MINUS + "3.51%"


def test_a_change_from_beyond_the_pattern_is_at_least_that_much():
    a = _sw2("tpg21_cvbs_x75pqm-tbcOff")
    b = _sw2("tpg21_cvbs_x75pqm-tbcOn")
    k = [m.id for m in tp_compare.MEASURES].index("luma_m6db")
    top = tp_compare.glance_raw(a)[k]
    real_raw, real_beyond = tp_compare.glance_raw, tp_compare.beyond_range
    try:
        tp_compare.glance_raw = lambda c: [v if c is a or i != k else 2.0
                                           for i, v in enumerate(real_raw(c))]
        tp_compare.beyond_range = lambda c: real_beyond(c) if c is a else {
            **real_beyond(c), "luma_m6db": False}
        got = tp_pairs.changes(a, b)["luma_m6db"]
    finally:
        tp_compare.glance_raw, tp_compare.beyond_range = real_raw, real_beyond
    assert got["at_least"] and abs(got["change"] - (2.0 - top)) < 1e-9
    assert got["text"].startswith("at least " + MINUS), got["text"]


def test_the_spread_is_the_range_over_the_frames_of_one_capture():
    name = "tpg21_cvbs_machhd-pedOn"
    cap = _at(_sw2(name, levels__luma__gain_pct=1.0), 60)
    frames = {f"sw2_{name}": [_at(_sw2(name, levels__luma__gain_pct=g), n)
                              for n, g in ((15, 1.2), (100, 0.9), (150, 1.1), (200, 1.0))]}
    (got,) = tp_pairs.spreads([cap], frames)
    assert got["frames"] == [15, 60, 100, 150, 200]
    assert abs(got["range"]["luma_gain"] - 0.3) < 1e-9 and abs(got["mean"]["luma_gain"] - 1.04) < 1e-9
    assert got["range"]["luma_m6db"] is None, "beyond the pattern on every frame"
    frames[f"sw2_{name}"].pop()
    assert tp_pairs.spreads([cap], frames) == [], "four frames say little"


def test_noise_is_the_larger_of_the_frames_and_the_idle_comb():
    name = "tpg21_cvbs_machhd-pedOn"
    caps = [_at(_sw2(name), 60),
            _sw2("tpg21_svideo_x50-combOff-tbcOn", levels__luma__gain_pct=0.0),
            _sw2("tpg21_svideo_x50-combOn-tbcOn", levels__luma__gain_pct=0.5,
                 levels__chroma__hue_deg=0.1)]
    base = _sw2(name)["levels"]
    frames = {f"sw2_{name}": [_at(_sw2(name, levels__chroma__hue_deg=base["chroma"]["hue_deg"] + d), n)
                              for n, d in ((15, 0.4), (90, 0.0), (120, -0.3), (150, 0.2))]}
    result = tp_pairs.compare(caps, frames)
    assert abs(result["noise"]["luma_gain"] - 0.5) < 1e-9, "the idle comb moved it more"
    assert abs(result["noise"]["hue"] - 0.7) < 1e-9, "the frames moved it more"


# --- the page and the data -------------------------------------------------

def _set(shift=0.0):
    first, second = "tpg21_cvbs_machhd-pedOn", "tpg21_svideo_machhd-pedOn"
    return [_at(_sw2(first), 60), _at(_sw2(second), 60),
            _at(_sw2(first + "_take2", levels__luma__gain_pct=shift), 60),
            _at(_sw2(second + "_take2", levels__luma__gain_pct=shift + 0.1), 60),
            _sw2("tpg21_svideo_x50-combOff-tbcOn"), _sw2("tpg21_svideo_x50-combOn-tbcOn")]


def test_pairs_that_all_move_one_way_are_called_no_repeats():
    assert "not plain repeats" in tp_compare.render_page(_set(5.0))
    page = tp_compare.render_page(_set(0.0))
    assert "not plain repeats" not in page and "small sample" in _section(page, "repeats")


def test_the_sections_are_on_the_page_only_when_the_names_give_pairs():
    page = tp_compare.render_page(_set())
    assert 'href="#repeats"' in page and 'href="#settings"' in page
    assert 'href="#source"' not in page, "there is no other player"
    page = tp_compare.render_page([_cap("tpgSw2_composite_A_sdi"), _cap("tpgSw2_svideo_A_sdi")])
    for sid in ("repeats", "settings", "source"):
        assert f'id="{sid}"' not in page and f'href="#{sid}"' not in page


def test_glance_data_has_every_capture_and_measure_and_no_path():
    caps = _set(9.0)
    data = tp_compare.glance_data(caps)
    assert [m["id"] for m in data["measures"]] == [
        "luma_m6db", "luma_4p2", "luma_gain", "black", "clipping", "cc_still", "cc_moving",
        "diag_luma", "c_gain", "hue", "c_err", "c_m3db", "yc_delay", "ring", "v300"]
    assert all(m[k] for m in data["measures"] for k in ("group", "column", "meaning", "band"))
    assert [c["rank"] for c in data["captures"]] == sorted(c["rank"] for c in data["captures"])
    by = {c["recording"]: c for c in data["captures"]}
    assert len(by) == len(caps)
    figure = by["sw2_tpg21_cvbs_machhd-pedOn_take2"]["figures"]["luma_gain"]
    assert figure == {"text": "+9.0%", "value": 9.0, "band": "out"}
    assert by["sw2_tpg21_cvbs_machhd-pedOn"]["figures"]["luma_m6db"]["text"] == ">5.4 MHz"
    assert "/captures" not in json.dumps([data, tp_pairs.as_data(tp_pairs.compare(caps))])


def test_report_tool_writes_by_recording_and_leaves_out_and_reuses():
    tmp = tempfile.mkdtemp(prefix="tp_pairs_test_")
    measured = []
    real = tp_measure.measure, tp_report._frame_count, sys.argv

    def measure(cap, frame):
        measured.append((os.path.basename(cap), frame))
        c = _cap(os.path.splitext(os.path.basename(cap))[0])
        c["_meta"]["capture"] = cap
        return _at(c, frame)

    try:
        clips, out = os.path.join(tmp, "clips"), os.path.join(tmp, "out")
        os.makedirs(clips)
        names = ["sw2_tpg21_cvbs_machhd-pedOn_orig.avi", "sw2_tpg21_cvbs_machhd-pedOn_take2_orig.avi",
                 "sw2_tpg21_cvbs_at61-normalOn_cvbs_machhd_orig.avi"]
        for n in names:
            open(os.path.join(clips, n), "w").close()
        tp_measure.measure = measure
        tp_report._frame_count = lambda path: 300
        sys.argv = ["tp_report.py", clips, "--exclude", "*_at61*", "--outdir", out, "--no-overlays",
                    "--output", os.path.join(out, "report.html"), "--data",
                    "--spread", "*machhd-pedOn_orig*"]
        with contextlib.redirect_stdout(io.StringIO()):
            tp_report.main()
        first = "sw2_tpg21_cvbs_machhd-pedOn"
        assert {f for f in os.listdir(out)} == {
            f"{first}_stage2.json", f"{first}_take2_stage2.json", "frames", "report.html",
            "glance.json", "comparisons.json"}
        frames = sorted(os.listdir(os.path.join(out, "frames")))
        assert len(frames) == tp_report.SPREAD_FRAMES and all(
            re.fullmatch(re.escape(first) + r"_f\d{3}\.json", f) for f in frames), frames
        n = len(measured)
        with contextlib.redirect_stdout(io.StringIO()):
            tp_report.main()
        assert len(measured) == n, "nothing needed measuring again"
        assert "Within one capture" in open(os.path.join(out, "report.html")).read()
    finally:
        tp_measure.measure, tp_report._frame_count, sys.argv = real
        shutil.rmtree(tmp, ignore_errors=True)


def test_a_crop_is_found_by_its_present_and_its_older_name():
    tmp = tempfile.mkdtemp(prefix="tp_pairs_test_")
    try:
        path = os.path.join(tmp, "a_stage2.json")
        assert tp_compare.sidecar_path(path, "_wedge.png") == os.path.join(tmp, "a_wedge.png")
        assert tp_compare.find_sidecar(path, "_wedge.png") is None
        older = os.path.join(tmp, "a_stage2_wedge.png")
        open(older, "w").close()
        assert tp_compare.find_sidecar(path, "_wedge.png") == older
        newer = tp_compare.sidecar_path(path, "_wedge.png")
        open(newer, "w").close()
        assert tp_compare.find_sidecar(path, "_wedge.png") == newer
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]


def main():
    if capture_names.tool() is None:
        print("SKIP  the naming tool is not installed")
        return
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {str(e)[:600]}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
