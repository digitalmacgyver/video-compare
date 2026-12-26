#!/usr/bin/env python3
"""Tests for capture_names: names that follow the naming standard, and what
the tools do with them. The tool that reads the standard is in another
repository; the tests that need it are skipped where it is not installed."""

import sys, os, argparse, contextlib, io, json, shutil, subprocess, tempfile
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import capture_names as cn


def needs_tool(test):
    test.needs_tool = True
    return test


@needs_tool
def test_the_recording_is_the_name_up_to_its_version():
    assert cn.recording("sw2_tpg21_cvbs_x50-combOn-tbcOff_orig") == "sw2_tpg21_cvbs_x50-combOn-tbcOff"
    assert cn.recording("clip04_ag1980-tbcOn_svideo_aja_viewtrim-60p") == "clip04_ag1980-tbcOn_svideo_aja"
    assert (cn.recording("sw2_tpg21_cvbs_machhd-pedOn_take2_orig")
            == "sw2_tpg21_cvbs_machhd-pedOn_take2"), "a second take is its own recording"
    assert cn.recording("tpgSw2_svideo_dps_sdi") == "tpgSw2_svideo_dps_sdi"


@needs_tool
def test_recordings_of_different_material_match_without_their_content():
    assert cn.without_content("clip04_ag1980-tbcOn_svideo_aja") == "ag1980-tbcOn_svideo_aja"
    assert cn.without_content("twister_ag1980-tbcOn_svideo_aja") == "ag1980-tbcOn_svideo_aja"
    assert cn.without_content("jvctbc1") == "jvctbc1"


@needs_tool
def test_controls_and_their_states():
    assert cn.controls(("frameCombOn", "nrOff")) == {"frameComb": "On", "nr": "Off"}
    assert cn.controls(("syncmodeTbc", "tbcExtreme")) == {"syncmode": "Tbc", "tbc": "Extreme"}
    assert cn.controls(()) == {}


@needs_tool
def test_fields_of_a_capture_by_sdi_by_component_and_straight_into_the_card():
    f = cn.fields("sw2_tpg21_cvbs_x50-combOn-tbcOff_orig")
    assert (f["link"], f["processor"], f["settings"], f["output"]) == (
        "composite", "x50", ["combOn", "tbcOff"], "sdi")
    assert f["recording"] == "sw2_tpg21_cvbs_x50-combOn-tbcOff"
    f = cn.fields("sw2_tpg21_svideo_es35v_ypbpr_decklink_orig")
    assert (f["link"], f["processor"], f["settings"], f["output"]) == (
        "S-Video", "es35v", [], "component")
    f = cn.fields("sw2_tpg21_cvbs_decklink-pedOn_orig")
    assert (f["processor"], f["settings"], f["output"]) == ("decklink", ["pedOn"], "composite")
    assert cn.fields("sw2_tpg21_cvbs_machhd-pedOn_take2_orig")["settings"] == ["pedOn", "take 2"]
    assert cn.fields("tpgSw2_svideo_dps_sdi") is None


@needs_tool
def test_a_chain_of_two_devices_keeps_the_second():
    f = cn.fields("sw2_tpg21_cvbs_at61-normalOn-fieldOn-frameOn_cvbs_machhd_orig")
    assert f["processor"] == "at61"
    assert f["settings"][-1] == "then composite to machhd"


@needs_tool
def test_a_wrong_name_is_told_what_is_wrong_with_it():
    assert cn.problem("sw2_tpg21_cvbs_x50-combOn-tbcOff_orig") is None
    said = cn.problem("sw2_tpg21_hdmi_x50_orig")
    assert said and ".mov" not in said, said
    assert cn.parse("sw2_tpg21_hdmi_x50_orig") is None


@needs_tool
def test_reports_on_two_clips_are_matched_by_path():
    """cross_clip_report puts one path of two clips on one line."""
    from common import ALL_KEYS
    tmp = tempfile.mkdtemp(prefix="capture_names_test_")
    try:
        paths = ("ag1980-tbcOn_svideo_aja", "ag1980-tbcOn_svideo_fora")
        inputs = []
        for clip in ("clip04", "twister"):
            data = {f"{clip}_{p}": {k: {"mean": 0.1 * n + 0.01 * len(k), "std": 0.01}
                                    for k in ALL_KEYS} for n, p in enumerate(paths, 1)}
            inputs.append(os.path.join(tmp, f"{clip}_report.json"))
            with open(inputs[-1], "w") as f:
                json.dump(data, f)
        done = subprocess.run([sys.executable, "cross_clip_report.py", *inputs, "--output",
                               os.path.join(tmp, "out.html")], cwd=PROJECT_ROOT,
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-400:]
        assert done.stdout.count(f"2 devices \u2014 {', '.join(paths)}") == 2, done.stdout
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_without_the_tool_a_name_is_like_any_other():
    code = ("import capture_names as cn; s = 'sw2_tpg21_cvbs_x50-combOn-tbcOff_orig'; "
            "assert cn.tool() is None and cn.parse(s) is None and cn.problem(s) is None; "
            "assert cn.recording(s) == s and cn.fields(s) is None; "
            "assert cn.without_content(s) == s and cn.device_in_words('x50') == 'x50'; "
            "import metrics; assert metrics.short_name('twister_es15_svideo_sdi.mov') == 'es15'; "
            "import tp_pairs; assert tp_pairs.compare([]) is None")
    env = dict(os.environ, SOURCE_NAMES="/nonexistent/source_names.py")
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_nothing_is_written_into_the_folder_of_captures():
    tmp = tempfile.mkdtemp(prefix="capture_names_test_")
    try:
        sources = os.path.join(tmp, "sources")
        deep = os.path.join(sources, "view", "normalized")
        os.makedirs(deep)
        beside = os.path.join(tmp, "report")
        assert not cn.in_sources_folder(deep)
        open(os.path.join(sources, "source-history.csv"), "w").close()
        assert cn.in_sources_folder(sources) and cn.in_sources_folder(deep)
        assert cn.in_sources_folder(os.path.join(sources, "orig", "not_made_yet"))
        assert not cn.in_sources_folder(tmp) and not cn.in_sources_folder(beside)
        cn.check_output(argparse.ArgumentParser(), beside, "--outdir")
        said = io.StringIO()
        try:
            with contextlib.redirect_stderr(said):
                cn.check_output(argparse.ArgumentParser(), deep, "--outdir")
        except SystemExit as e:
            assert e.code == 2 and "--outdir" in said.getvalue()
        else:
            raise AssertionError("writing into the folder of captures was allowed")

        # every tool that writes beside its input by default says so and stops
        clips = os.path.join(sources, "orig")
        os.makedirs(clips)
        open(os.path.join(clips, "a.mov"), "w").close()
        for command in (["tp_report.py", clips, "--output", os.path.join(tmp, "r.html")],
                        ["tp_report.py", clips, "--outdir", beside,
                         "--output", os.path.join(clips, "r.html")],
                        ["quality_report.py", clips], ["quality_metrics.py", clips],
                        ["normalize.py", clips], ["normalize_linear.py", clips]):
            done = subprocess.run([sys.executable, *command], cwd=PROJECT_ROOT,
                                  capture_output=True, text=True)
            assert done.returncode == 2 and "shared folder of captures" in done.stderr, (
                command[0], done.returncode, done.stderr[-300:])
        assert os.listdir(clips) == ["a.mov"], "something was written beside the captures"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [v for k, v in list(globals().items()) if k.startswith("test_")]


def main():
    failed = skipped = 0
    for t in TESTS:
        if getattr(t, "needs_tool", False) and cn.tool() is None:
            skipped += 1
            print(f"SKIP  {t.__name__}: the naming tool is not installed")
            continue
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {str(e)[:600]}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS) - skipped} tests passed" + (f", {skipped} skipped" if skipped else ""))


if __name__ == "__main__":
    main()
