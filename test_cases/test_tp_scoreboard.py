#!/usr/bin/env python3
"""Tests for tp_scoreboard: the one-table summary of chart captures.

The captures are the ones test_tp_compare builds: real tp_measure output
for a synthesized chart, altered per test."""

import sys, os, json, re, shutil, subprocess, tempfile
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import tp_compare
import tp_scoreboard
from test_tp_compare import _cap

MINUS = "\u2212"


def _rows(*caps):
    return tp_scoreboard.scoreboard_rows(tp_scoreboard.prepare(list(caps)))


def _by_device(rows):
    return {(r["device"], r["link"]): r for r in rows}


def _body_rows(page):
    """Each capture's cells, as text, in page order."""
    out = []
    for body in re.findall(r"<tbody>(.*?)</tbody>", page, re.S):
        cells = re.findall(r"<t[hd]\b[^>]*>(.*?)</t[hd]>", body, re.S)
        out.append([re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", c)).strip() for c in cells])
    return out


def test_value_places_count_values_not_captures():
    places = tp_scoreboard.value_places([0.0, 0.0, 0.0, 1.5, None, 0.2, 1.5, 9.0])
    assert places == [1, 1, 1, 3, None, 2, 3, 4]
    assert tp_scoreboard.value_places([None, None]) == [None, None]
    assert tp_scoreboard.value_places([float("-inf"), -5.0]) == [1, 2]


def test_rows_come_best_rank_first_with_the_rank_of_the_full_report():
    good = _cap("tpgSw2_composite_Good-One_sdi")
    worse = _cap("tpgSw2_composite_Worse-One_sdi", levels__luma__gain_pct=-6.0,
                 levels__chroma__hue_deg=4.0)
    rows = _rows(worse, good)
    assert [r["device"] for r in rows] == ["Good-One", "Worse-One"]
    assert rows[0]["rank"] < rows[1]["rank"]
    captures = tp_scoreboard.prepare([worse, good])
    _, places = tp_compare.glance_places(captures)
    assert rows[1]["rank"] == tp_compare.glance_rank(places, 0)
    page = tp_compare.render_page([worse, good])
    assert f'>{rows[1]["rank"]:.1f}</td>' in page


def test_best_is_shared_by_a_tie_and_marked_when_held_alone():
    a = _cap("tpgSw2_composite_Dev-A_sdi")
    b = _cap("tpgSw2_composite_Dev-B_sdi", levels__chroma__hue_deg=2.0)
    c = _cap("tpgSw2_composite_Dev-C_sdi", levels__chroma__hue_deg=2.0,
             levels__luma__gain_pct=3.0)
    rows = _by_device(_rows(a, b, c))
    best = lambda dev: dict(rows[(dev, "composite")]["best"])
    # all three read the same on most measurements, so all three are best in them
    assert "clipping" in best("Dev-A") and "clipping" in best("Dev-C")
    assert best("Dev-A")["clipping"] is False
    assert best("Dev-A")["hue"] is True                  # alone at the top
    assert "hue" not in best("Dev-B") and "hue" not in best("Dev-C")
    assert best("Dev-A")["luma gain"] is False and best("Dev-B")["luma gain"] is False
    assert "luma gain" not in best("Dev-C")


def test_the_top_three_is_counted_in_values():
    caps = [_cap(f"tpgSw2_composite_Dev-{i}_sdi", levels__chroma__hue_deg=float(h))
            for i, h in enumerate((0.0, 0.0, 1.0, 2.0, 2.0, 3.0))]
    rows = _by_device(_rows(*caps))
    hue = lambda i: rows[(f"Dev-{i}", "composite")]["top"].get("hue")
    # two captures at the best value, then one, then two more at the third value
    assert [hue(i) for i in range(6)] == [1, 1, 2, 3, 3, None]
    # the captures differ in nothing else, so the count differs by that one measurement
    first, last = rows[("Dev-0", "composite")]["top"], rows[("Dev-5", "composite")]["top"]
    assert set(first) - set(last) == {"hue"} and set(last) <= set(first)
    assert set(first) <= set(tp_compare.GLANCE_NAMES)


def test_warning_and_bad_measurements_are_listed_with_their_figures():
    hot = _cap("tpgSw2_composite_Hot-One_sdi", levels__luma__gain_pct=4.4,
               levels__chroma__hue_deg=-9.0)
    fine = _cap("tpgSw2_composite_Fine-One_sdi")
    rows = _by_device(_rows(hot, fine))
    r = rows[("Hot-One", "composite")]
    assert r["warn"] == [("luma gain", "+4.4%")]
    assert r["bad"] == [("hue", f"{MINUS}9.0\u00b0")]
    # a resolution point reads on one line, and what is clipped stands for itself
    notch = _cap("tpgSw2_composite_Notch-One_sdi",
                 resolution__minus_6db={"mhz": 1.8, "text": "1.80 MHz (143 TVL)"},
                 levels__clipping__chroma__verdict="clipping")
    r = _by_device(_rows(notch, fine))[("Notch-One", "composite")]
    assert ("luma \u22126 dB point", "1.80 MHz (143 TVL)") in r["bad"] + r["warn"]
    assert ("clipping", "chroma clipped") in r["bad"]
    page = tp_scoreboard.render_page([notch, fine])
    assert "chroma clipped" in page and "clipping <span" not in page
    assert rows[("Fine-One", "composite")]["warn"] == []
    assert rows[("Fine-One", "composite")]["bad"] == []


def test_picture_position_and_cropping_are_described():
    whole = _cap("tpgSw2_composite_Whole-One_sdi")
    moved = _cap("tpgSw2_composite_Moved-One_sdi", _meta__raster__shift_x_px=11.02,
                 _meta__raster__row_offset=-2,
                 _meta__raster__lines_lost={"top": 2, "bottom": 0},
                 _meta__raster__lines_off_raster={"top": 2, "bottom": 0},
                 _meta__raster__px_lost={"left": 0, "right": 3},
                 _meta__registration__quality_flag="degraded")
    rows = _by_device(_rows(whole, moved))
    assert rows[("Whole-One", "composite")]["position"] == []
    assert rows[("Moved-One", "composite")]["position"] == [
        "top 2 chart lines missing (2 off-raster)", "right 3 px of the chart missing",
        "picture 2 lines high", "picture 11.0 px right",
        "position found with less confidence (degraded)"]


def test_the_page_is_one_table_in_rank_order():
    caps = [_cap("tpgSw2_svideo_Dev-A_sdi", levels__chroma__hue_deg=0.5),
            _cap("tpgSw2_composite_Dev-A_sdi", levels__luma__gain_pct=4.4),
            _cap("tpgSw2_composite_Dev-B_tbcOn_sdi", levels__chroma__hue_deg=-9.0,
                 _meta__raster__shift_x_px=-1.6),
            _cap("tpgSw2_composite_Dev-B_tbcOff_sdi", levels__chroma__hue_deg=1.0)]
    page = tp_scoreboard.render_page(caps, report_link="report.html")
    assert page.count("<table") == 1 and 'href="report.html"' in page
    rows = _body_rows(page)
    assert len(rows) == 4 and all(len(r) == 9 for r in rows)
    assert [r[0] for r in rows] == ["1", "2", "3", "4"]
    ranks = [float(r[3]) for r in rows]
    assert ranks == sorted(ranks)
    by = {(r[1], r[2]): r for r in rows}
    # a device with two groups of settings is numbered and shows them
    on = by[("Dev-B (2)tbcOn", "composite")]
    assert ("Dev-B (1)tbcOff", "composite") in by
    assert "hue" in on[7] and f"{MINUS}9.0" in on[7] and on[6] == tp_compare.DASH
    assert on[8] == "picture 1.6 px left"
    hot = by[("Dev-A", "composite")]
    assert "luma gain" in hot[6] and "+4.4%" in hot[6] and hot[7] == tp_compare.DASH
    assert by[("Dev-A", "S-Video")][8] == "in place, whole"
    # one capture alone has no hue error; the best luma gain is shared by three
    bodies = re.findall(r"<tbody>.*?</tbody>", page, re.S)
    assert ["<b>hue</b>" in b for b in bodies] == ["+4.4%" in b for b in bodies]
    assert page.count("<b>hue</b>") == 1 and "<b>luma gain</b>" not in page
    # the count of top-three measurements sorts as a number and explains itself
    assert re.search(r'<td class="num count" data-v="\d+" title="best value: ', page) \
        or re.search(r'<td class="num count" title="best value: [^"]*" data-v="\d+"', page)
    assert "\x00" not in page and not re.search(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", page)


def test_no_report_link_without_a_report_and_old_files_are_refused():
    page = tp_scoreboard.render_page([_cap("tpgSw2_composite_Dev-A_sdi")])
    assert "<a href" not in page and "1 capture<" in page
    try:
        tp_scoreboard.render_page([_cap("old", _meta__schema_version=1)])
    except tp_compare.SchemaError:
        pass
    else:
        raise AssertionError("an old measurement file was accepted")


def test_command_line_reads_a_report_directory():
    tmp = tempfile.mkdtemp(prefix="tp_scoreboard_test_")
    try:
        for name in ("tpgSw2_composite_Dev-A_sdi", "tpgSw2_svideo_Dev-A_sdi"):
            with open(os.path.join(tmp, f"{name}_stage2.json"), "w") as f:
                json.dump(_cap(name), f)
        with open(os.path.join(tmp, "report.html"), "w") as f:
            f.write("<html></html>")
        run = subprocess.run([sys.executable, os.path.join(PROJECT_ROOT, "tp_scoreboard.py"),
                              tmp], capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-600:]
        out = os.path.join(tmp, "scoreboard.html")
        assert os.path.exists(out) and "(2 captures)" in run.stdout
        page = open(out).read()
        assert len(_body_rows(page)) == 2 and 'href="report.html"' in page
        empty = tempfile.mkdtemp(prefix="tp_scoreboard_empty_")
        try:
            run = subprocess.run([sys.executable,
                                  os.path.join(PROJECT_ROOT, "tp_scoreboard.py"), empty],
                                 capture_output=True, text=True)
            assert run.returncode == 2 and "no measurement files" in run.stderr
        finally:
            shutil.rmtree(empty, ignore_errors=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [
    test_value_places_count_values_not_captures,
    test_rows_come_best_rank_first_with_the_rank_of_the_full_report,
    test_best_is_shared_by_a_tie_and_marked_when_held_alone,
    test_the_top_three_is_counted_in_values,
    test_warning_and_bad_measurements_are_listed_with_their_figures,
    test_picture_position_and_cropping_are_described,
    test_the_page_is_one_table_in_rank_order,
    test_no_report_link_without_a_report_and_old_files_are_refused,
    test_command_line_reads_a_report_directory,
]


def main():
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
