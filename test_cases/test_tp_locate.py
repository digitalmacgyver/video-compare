#!/usr/bin/env python3
"""Tests for tp_locate: the picture locator and raster report."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tp_chart
import tp_fixtures
import tp_locate


def _loc(**kw):
    Y, U, V, truth = tp_fixtures.simulate_capture(**kw)
    return tp_locate.locate(Y), truth


def test_identity_is_identity():
    r, _ = _loc()
    assert r["quality_flag"] == "ok", r["quality_reason"]
    assert r["row_offset"] == 0
    assert abs(r["shift_x"]) < 0.05, r["shift_x"]
    assert abs(r["scale_x"] - 1.0) < 2e-4, r["scale_x"]
    np.testing.assert_allclose(r["affine_matrix"], [[1, 0, 0], [0, 1, 0]], atol=0.06)
    ra = r["raster"]
    assert ra["lines_lost"] == {"top": 0, "bottom": 0}
    assert ra["px_lost"] == {"left": 0, "right": 0}
    assert ra["chart_rows_visible"] == [0, 485]
    assert r["checks"]["segments_used"] >= 40
    assert r["checks"]["residual_rms_px"] < 0.1
    assert r["checks"]["ideal_correlation"] > 0.95
    assert tp_locate.describe(ra) == []


def test_vertical_shifts_are_found_exactly():
    for sy in (-7, -3, -1, 1, 2, 6):
        r, t = _loc(shift_y=sy)
        assert r["quality_flag"] == "ok", (sy, r["quality_reason"])
        assert r["row_offset"] == sy, (sy, r["row_offset"])
        assert abs(r["shift_x"]) < 0.05
        assert r["raster"]["field_parity_swapped"] == bool(sy % 2)
        # A picture moved up loses its top lines; moved down, its bottom.
        assert r["raster"]["lines_lost"]["top"] == max(0, -sy), (sy, r["raster"])
        assert r["raster"]["lines_lost"]["bottom"] == max(0, sy), (sy, r["raster"])


def test_horizontal_shift_subpixel():
    for sx in (-3.3, -0.4, 0.25, 2.05, 5.0):
        r, _ = _loc(shift_x=sx)
        assert r["quality_flag"] == "ok", (sx, r["quality_reason"])
        assert r["row_offset"] == 0
        assert abs(r["shift_x"] - sx) < 0.08, (sx, r["shift_x"])
        assert abs(r["scale_x"] - 1.0) < 3e-4


def test_horizontal_scale_is_recovered():
    for sc in (0.9962, 1.004):
        r, _ = _loc(scale_x=sc, shift_x=1.5)
        assert r["quality_flag"] == "ok", (sc, r["quality_reason"])
        assert abs(r["scale_x"] - sc) < 3e-4, (sc, r["scale_x"])
        assert abs(r["shift_x"] - 1.5) < 0.1, r["shift_x"]


def test_480_line_rasters_all_conventions():
    for drop_top in (3, 4, 5):
        r, t = _loc(out_height=480, drop_top=drop_top)
        assert r["quality_flag"] == "ok", (drop_top, r["quality_reason"])
        assert r["row_offset"] == -drop_top
        assert r["raster"]["raster"] == [720, 480]
        assert r["raster"]["lines_lost"]["top"] == drop_top
        assert r["raster"]["lines_lost"]["bottom"] == 6 - drop_top
        assert r["raster"]["lines_off_raster"] == {"top": drop_top,
                                                   "bottom": 6 - drop_top}


def test_blank_bars_are_reported_not_fitted():
    # Like the dvsc capture: 3 lines up, 11 px blank at the left, 9 lines
    # blank at the bottom.
    r, t = _loc(shift_y=-3, shift_x=-0.4, blank_left=11, blank_right=4,
                blank_bottom=9)
    assert r["quality_flag"] == "ok", r["quality_reason"]
    assert r["row_offset"] == -3
    assert abs(r["shift_x"] + 0.4) < 0.08
    ra = r["raster"]
    assert ra["lines_lost"]["top"] == t["lines_truncated_top"] == 3
    assert ra["lines_lost"]["bottom"] == t["lines_truncated_bottom"] == 6
    assert ra["lines_off_raster"]["top"] == 3 and ra["lines_blanked"]["bottom"] == 6
    assert ra["dark_edges"]["left"] == 11
    # Chart border at x = 2.0 here; columns 2..10 of the chart are gone.
    assert ra["px_lost"]["left"] == 9
    assert ra["px_lost"]["right"] == 0
    vb = ra["valid_box"]
    assert vb["x0"] == 11 and vb["y0"] == 3 and vb["y1"] == 479
    notes = " ".join(tp_locate.describe(ra))
    assert "top 3 chart lines missing" in notes
    assert "bottom 6 chart lines missing" in notes


def test_lines_carrying_other_content_are_not_picture():
    """Like the dvsc capture: the picture is 3 lines high and the first
    3 lines of the raster hold a test signal and a blank line instead of
    the chart. Six chart lines are gone, for three different reasons."""
    Y, U, V, t = tp_fixtures.simulate_capture(shift_y=-3, junk_top=2)
    Y[2] = tp_fixtures.BLANK_Y10
    r = tp_locate.locate(Y)
    assert r["quality_flag"] == "ok", r["quality_reason"]
    assert r["row_offset"] == -3
    ra = r["raster"]
    assert ra["lines_lost"]["top"] == 6, ra
    assert ra["lines_off_raster"]["top"] == 3
    assert ra["lines_other_content"]["top"] == 2
    assert ra["lines_blanked"]["top"] == 1
    assert ra["chart_rows_visible"] == [6, 485]
    assert ra["valid_box"]["y0"] == 6.0
    notes = " ".join(tp_locate.describe(ra))
    assert "top 6 chart lines missing" in notes
    assert "2 carrying other content" in notes


def test_deep_blanking_is_measured_in_full():
    r, _ = _loc(blank_bottom=40, blank_top=33)
    assert r["quality_flag"] in ("ok", "degraded"), r["quality_reason"]
    ra = r["raster"]
    assert ra["lines_lost"] == {"top": 33, "bottom": 40}, ra["lines_lost"]
    assert ra["lines_blanked"] == {"top": 32, "bottom": 39} or \
        ra["lines_blanked"] == {"top": 33, "bottom": 40}
    assert ra["chart_rows_visible"] == [33, 445]
    r, _ = _loc(blank_left=70, blank_right=45)
    ra = r["raster"]
    assert ra["valid_box"]["x0"] == 70.0 and ra["valid_box"]["x1"] == 674.0
    assert ra["px_lost"] == {"left": 67, "right": 42}, ra["px_lost"]


def test_blank_top_lines_like_es35v():
    r, t = _loc(shift_y=-1, blank_top=4, blank_bottom=2, blank_right=4)
    assert r["row_offset"] == -1
    assert r["raster"]["lines_lost"]["top"] == t["lines_truncated_top"] == 5
    assert r["raster"]["lines_off_raster"]["top"] == 1
    assert r["raster"]["lines_blanked"]["top"] == 4


def test_levels_do_not_affect_location():
    cases = [
        dict(luma_gain=0.9),
        dict(luma_gain=1.08, luma_offset=-10),
        dict(setup_retained=True, clip_low=64, clip_high=940),
        dict(luma_gain=0.6, luma_offset=120),
    ]
    for kw in cases:
        r, _ = _loc(shift_y=-2, shift_x=1.25, **kw)
        assert r["quality_flag"] == "ok", (kw, r["quality_reason"])
        assert r["row_offset"] == -2, kw
        assert abs(r["shift_x"] - 1.25) < 0.08, (kw, r["shift_x"])


def test_noise_and_blur_tolerated():
    Y, U, V, _ = tp_fixtures.simulate_capture(shift_y=3, shift_x=-1.7,
                                              noise_sigma=12.0)
    import cv2
    Yb = cv2.GaussianBlur(Y, (0, 0), 1.2)
    r = tp_locate.locate(Yb)
    assert r["quality_flag"] == "ok", r["quality_reason"]
    assert r["row_offset"] == 3
    assert abs(r["shift_x"] + 1.7) < 0.15, r["shift_x"]


def test_no_skew_reported_on_clean_capture_and_skew_flagged():
    r, _ = _loc(shift_x=1.0)
    assert abs(r["checks"]["skew_px_per_100_lines"]) < 0.05
    # Shear the picture 1 px per 100 lines: the locator must not follow
    # it, but must say so.
    import cv2
    Y, _, _, _ = tp_fixtures.simulate_capture()
    M = np.float32([[1, 0.01, -2.43], [0, 1, 0]])
    Ys = cv2.warpAffine(Y, M, (720, 486), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    r = tp_locate.locate(Ys)
    assert abs(r["checks"]["skew_px_per_100_lines"] - 1.0) < 0.2, r["checks"]
    assert r["quality_flag"] == "degraded"
    assert "skew" in r["quality_reason"]
    assert r["affine_matrix"][0][1] == 0.0 and r["affine_matrix"][1][0] == 0.0


def test_not_a_chart_fails():
    flat = np.full((486, 720), 502, dtype=np.uint16)
    r = tp_locate.locate(flat)
    assert r["quality_flag"] == "failed" and r["affine_matrix"] is None
    rng = np.random.default_rng(3)
    noise = rng.integers(64, 940, size=(486, 720)).astype(np.uint16)
    r = tp_locate.locate(noise)
    assert r["quality_flag"] == "failed", r["checks"]
    # Colour bars-like stripes: structure, but not this chart.
    bars = np.repeat(np.linspace(940, 64, 8).astype(np.uint16), 90)[None, :]
    r = tp_locate.locate(np.repeat(bars, 486, axis=0))
    assert r["quality_flag"] == "failed", r["checks"]


def test_to_canvas_reindexes_rows():
    Y, U, V, _ = tp_fixtures.simulate_capture(out_height=480, drop_top=5)
    Yi, Ui, Vi, _ = tp_fixtures.simulate_capture()
    Yc, Uc, Vc, present = tp_locate.to_canvas(Y, U, V, -5)
    assert Yc.shape == (486, 720) and Uc.shape == (486, 360)
    assert present.sum() == 480 and not present[:5].any() and not present[485]
    assert np.array_equal(Yc[5:485], Yi[5:485])
    assert np.array_equal(Uc[5:485], Ui[5:485])
    # Absent rows are neutral, never read as picture.
    assert (Yc[:5] == tp_chart.GREY_BACKGROUND_Y10).all()
    assert (Uc[485] == tp_chart.CHROMA_CENTER).all()


def test_chart_variant_is_detected():
    import tp_synthesize
    r, _ = _loc(shift_y=-3)
    assert r["chart_variant"] == "standard"
    # Top arrows gone entirely (20 lines blanked): the bottom pair decides.
    r, _ = _loc(blank_top=20)
    assert r["chart_variant"] == "standard"
    dvd = tp_synthesize.synthesize(720, 486, variant="dvd")
    for kw in (dict(), dict(out_height=480, drop_top=5, scale_x=0.9962,
                            shift_x=3.5),
               dict(luma_gain=0.9, setup_retained=True)):
        Y, _, _, _ = tp_fixtures.simulate_capture(source=dvd, **kw)
        r = tp_locate.locate(Y)
        assert r["quality_flag"] == "ok", (kw, r["quality_reason"])
        assert r["chart_variant"] == "dvd", kw


def test_raster_report_units_and_valid_box():
    r, _ = _loc(shift_x=2.7, blank_left=14)
    ra = r["raster"]
    # 2.7 px at 13.5 MHz is 200 ns.
    assert abs(ra["shift_x_ns"] - ra["shift_x_px"] / 13.5 * 1000.0) < 1e-6
    assert abs(ra["shift_x_ns"] - 200.0) < 8.0
    assert ra["dark_edges"]["left"] == 14
    assert ra["px_lost"]["left"] == 9          # picture starts at column 5
    assert ra["valid_box"]["x0"] == 14.0 and ra["valid_box"]["x1"] == 719.0
    assert ra["chart_cols_visible"][0] > tp_chart.CHART_BOX["left"] + 6
    assert any("left 9 px of the chart missing" in n for n in tp_locate.describe(ra))
    assert any("right" in n for n in tp_locate.describe(ra))   # 2.7 px right


TESTS = [
    test_identity_is_identity,
    test_vertical_shifts_are_found_exactly,
    test_horizontal_shift_subpixel,
    test_horizontal_scale_is_recovered,
    test_480_line_rasters_all_conventions,
    test_blank_bars_are_reported_not_fitted,
    test_lines_carrying_other_content_are_not_picture,
    test_deep_blanking_is_measured_in_full,
    test_blank_top_lines_like_es35v,
    test_levels_do_not_affect_location,
    test_noise_and_blur_tolerated,
    test_no_skew_reported_on_clean_capture_and_skew_flagged,
    test_not_a_chart_fails,
    test_to_canvas_reindexes_rows,
    test_chart_variant_is_detected,
    test_raster_report_units_and_valid_box,
]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
