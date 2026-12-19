#!/usr/bin/env python3
"""Tests for tp_fixtures.synthesize_with_ground_truth."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tp_chart
import tp_fixtures


def test_fixture_identity_ground_truth_matches_chart_catalog():
    Y, U, V, gt = tp_fixtures.synthesize_with_ground_truth()
    assert Y.shape == (486, 720)
    assert U.shape == (486, 360)
    assert V.shape == (486, 360)

    # Grid intersections — count and ids match whatever the catalog is.
    grids = gt["grid_intersections"]
    assert len(grids) == len(tp_chart.GRID_LANDMARKS)
    for lm in tp_chart.GRID_LANDMARKS:
        assert grids[lm["id"]] == (lm["ideal_x"], lm["ideal_y"])

    # 4 triangles
    tris = gt["triangles"]
    assert set(tris.keys()) == {"TL", "TR", "BL", "BR"}
    for tri in tp_chart.BOUNDARY_TRIANGLES:
        entry = tris[tri["id"]]
        assert entry["back_corner_1"] == tri["ideal_back_corner_1"]
        assert entry["back_corner_2"] == tri["ideal_back_corner_2"]
        assert entry["back_midpoint"] == tri["ideal_back_midpoint"]
        assert entry["apex"]          == tri["ideal_apex"]
        assert entry["apex_visible"] is True

    # Cross
    rc = gt["cross"]
    assert rc["center"] == (tp_chart.REGISTRATION_CROSS["ideal_x"],
                            tp_chart.REGISTRATION_CROSS["ideal_y"])

    # Circle
    cc = gt["circle"]
    assert cc["center"] == (tp_chart.BLACK_CIRCLE["ideal_cx"],
                            tp_chart.BLACK_CIRCLE["ideal_cy"])
    assert cc["radius"] == tp_chart.BLACK_CIRCLE["expected_radius_px"]


def test_fixture_shift_updates_ground_truth_and_frame():
    Y0, _, _, gt0 = tp_fixtures.synthesize_with_ground_truth()
    Y, U, V, gt = tp_fixtures.synthesize_with_ground_truth(shift=(5, 7))
    # A landmark's ground truth must shift by (5,7).
    lid = tp_chart.GRID_LANDMARKS[0]["id"]
    l1_orig = gt0["grid_intersections"][lid]
    assert gt["grid_intersections"][lid] == (l1_orig[0] + 5, l1_orig[1] + 7)
    # The pixel nearest the new position should be near black (grid
    # intersection; positions are sub-pixel).
    nx, ny = gt["grid_intersections"][lid]
    assert Y[int(ny + 0.5), int(round(nx))] < tp_chart.BLACK_Y10 + 40
    # Triangle TL back corner shifted by (5, 7).
    tl_orig = gt0["triangles"]["TL"]["back_corner_1"]
    assert gt["triangles"]["TL"]["back_corner_1"] == (tl_orig[0] + 5, tl_orig[1] + 7)
    # First 7 rows are the grey-background fill from the shift.
    assert (Y[:7, :] == tp_chart.GREY_BACKGROUND_Y10).all()
    # First 5 columns are the grey-background fill.
    assert (Y[:, :5] == tp_chart.GREY_BACKGROUND_Y10).all()


def test_fixture_rotation_updates_ground_truth_positions():
    import math
    Y, U, V, gt = tp_fixtures.synthesize_with_ground_truth(rotation_deg=1.5)
    # Rotation about picture center (360, 243). For cv2.getRotationMatrix2D
    # with positive angle theta and y-down coords, the matrix is:
    #   R = [[cos, sin, ...], [-sin, cos, ...]]
    # so a point (px, py) maps to (cx + (px-cx)*cos + (py-cy)*sin,
    #                              cy - (px-cx)*sin + (py-cy)*cos).
    theta = math.radians(1.5)
    cx, cy = 360.0, 243.0
    # Pick any landmark to test against.
    lm = tp_chart.GRID_LANDMARKS[0]
    px, py = float(lm["ideal_x"]), float(lm["ideal_y"])
    new_x = cx + (px - cx) * math.cos(theta) + (py - cy) * math.sin(theta)
    new_y = cy - (px - cx) * math.sin(theta) + (py - cy) * math.cos(theta)
    gx, gy = gt["grid_intersections"][lm["id"]]
    assert abs(gx - new_x) < 0.6, f"{lm['id']} ground truth x mismatch: {gx} vs {new_x}"
    assert abs(gy - new_y) < 0.6, f"{lm['id']} ground truth y mismatch: {gy} vs {new_y}"


def test_fixture_noise_only_changes_pixel_values():
    Y0, _, _, gt0 = tp_fixtures.synthesize_with_ground_truth()
    Y, _, _, gt = tp_fixtures.synthesize_with_ground_truth(noise_sigma=20.0)
    # Ground truth identical.
    assert gt == gt0
    # Y differs.
    diff = (Y.astype(np.int32) - Y0.astype(np.int32)).astype(np.float64)
    assert abs(diff.mean()) < 5.0, "noise should be zero-mean on average"
    assert 15.0 < diff.std() < 25.0, f"noise sigma ~20 expected, got {diff.std()}"


def test_fixture_blur_softens_edges_but_preserves_truth():
    Y0, _, _, gt0 = tp_fixtures.synthesize_with_ground_truth()
    Y, _, _, gt = tp_fixtures.synthesize_with_ground_truth(blur_sigma=1.5)
    assert gt == gt0
    # A grid-line pixel was black (Y10=64); after a 1.5σ blur over ~9 px it
    # rises but should still be substantially darker than grey.
    # Pick any grid landmark.
    lm = tp_chart.GRID_LANDMARKS[0]
    gx, gy = int(round(lm["ideal_x"])), int(lm["ideal_y"] + 0.5)
    assert Y[gy, gx] > tp_chart.BLACK_Y10
    assert Y[gy, gx] < tp_chart.GREY_BACKGROUND_Y10 - 50


def test_fixture_clip_top_invalidates_TL_TR_apexes():
    Y, _, _, gt = tp_fixtures.synthesize_with_ground_truth(clip_top=5)
    # Top 5 rows zeroed.
    assert (Y[:5, :] == 0).all()
    # TL apex was at y=3 -- now in the clipped region.
    assert gt["triangles"]["TL"]["apex_visible"] is False
    assert gt["triangles"]["TR"]["apex_visible"] is False
    # Back corners at y=30 still visible.
    tl_orig_bc1 = tp_chart.BOUNDARY_TRIANGLES[0]["ideal_back_corner_1"]
    assert gt["triangles"]["TL"]["back_corner_1"] == tl_orig_bc1
    # BL/BR unaffected.
    assert gt["triangles"]["BL"]["apex_visible"] is True
    assert gt["triangles"]["BR"]["apex_visible"] is True


def test_fixture_clip_bottom_invalidates_BL_BR_apexes():
    Y, _, _, gt = tp_fixtures.synthesize_with_ground_truth(clip_bottom=5)
    assert (Y[-5:, :] == 0).all()
    # BL apex was at y=482 -- now in the clipped region.
    assert gt["triangles"]["BL"]["apex_visible"] is False
    assert gt["triangles"]["BR"]["apex_visible"] is False
    assert gt["triangles"]["TL"]["apex_visible"] is True


def test_inject_hanging_dots_raises_hd_metric():
    import tp_synthesize, tp_artifacts
    Y, U, V = tp_synthesize.synthesize(720, 486)
    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    base = tp_artifacts.measure(Y, U, V, M)
    Y2 = Y.copy()
    tp_fixtures.inject_hanging_dots(Y2, region_id="HD_RED_TOP", amplitude_y10=80)
    bad = tp_artifacts.measure(Y2, U, V, M)
    base_pp = base["regions"]["HD_RED_TOP"]["metric_y10_pp"]
    bad_pp = bad["regions"]["HD_RED_TOP"]["metric_y10_pp"]
    assert bad_pp > base_pp + 40, f"base={base_pp:.1f}, bad={bad_pp:.1f}"


def test_inject_cross_color_raises_xc_metric():
    import tp_synthesize, tp_artifacts
    Y, U, V = tp_synthesize.synthesize(720, 486)
    M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    U2 = U.copy(); V2 = V.copy()
    tp_fixtures.inject_cross_color(U2, V2, region_id="XC_WEDGE_5MHz", chroma_amp=60)
    bad = tp_artifacts.measure(Y, U2, V2, M)
    assert bad["regions"]["XC_WEDGE_5MHz"]["chroma_rms"] > 30


# --- simulate_capture -------------------------------------------------

def _ideal():
    import tp_synthesize
    return tp_synthesize.synthesize(720, 486)


def test_simulate_capture_identity_is_ideal():
    Yi, Ui, Vi = _ideal()
    Y, U, V, t = tp_fixtures.simulate_capture()
    assert np.array_equal(Y, Yi) and np.array_equal(U, Ui) and np.array_equal(V, Vi)
    assert t["chart_rows_visible"] == [0, 485]
    assert t["lines_truncated_top"] == 0 and t["lines_truncated_bottom"] == 0
    assert t["luma_gain"] == 1.0 and t["black_offset"] == 0.0


def test_simulate_capture_vertical_shift_truncates_top():
    Yi, _, _ = _ideal()
    Y, U, V, t = tp_fixtures.simulate_capture(shift_y=-3)
    # chart row r is now at row r-3; the first three chart rows are gone
    assert np.array_equal(Y[0:483], Yi[3:486])
    assert (Y[483:] == tp_fixtures.BLANK_Y10).all()
    assert t["lines_truncated_top"] == 3
    assert t["lines_truncated_bottom"] == 0
    assert t["row_offset"] == -3


def test_simulate_capture_blank_bars():
    Y, U, V, t = tp_fixtures.simulate_capture(blank_left=11, blank_right=4,
                                              blank_top=2, blank_bottom=9)
    assert (Y[:, :11] == 64).all() and (Y[:, 716:] == 64).all()
    assert (Y[:2] == 64).all() and (Y[477:] == 64).all()
    assert (U[:, :6] == 512).all()
    assert t["blank"] == {"left": 11, "right": 4, "top": 2, "bottom": 9}
    assert t["lines_truncated_top"] == 2 and t["lines_truncated_bottom"] == 9


def test_simulate_capture_480_line_variants():
    Yi, _, _ = _ideal()
    for drop_top in (3, 4, 5):
        Y, U, V, t = tp_fixtures.simulate_capture(out_height=480, drop_top=drop_top)
        assert Y.shape == (480, 720) and U.shape == (480, 360)
        assert np.array_equal(Y, Yi[drop_top:drop_top + 480])
        assert t["row_offset"] == -drop_top
        assert t["lines_truncated_top"] == drop_top
        assert t["lines_truncated_bottom"] == 6 - drop_top


def test_simulate_capture_subpixel_horizontal_shift():
    Yi, _, _ = _ideal()
    Y, U, V, t = tp_fixtures.simulate_capture(shift_x=2.5)
    # A vertical grid line (dark dip) moves right by 2.5 px. Compare the
    # dip centroid on a row with plain grey either side of the line
    # (grid line 2 at x = 121.3, in the row of cells below the bursts).
    row_i = 502.0 - Yi[135, 110:134].astype(float)
    row_s = 502.0 - Y[135, 110:134].astype(float)
    xs = np.arange(110, 134)
    ci = (row_i.clip(0) * xs).sum() / row_i.clip(0).sum()
    cs = (row_s.clip(0) * xs).sum() / row_s.clip(0).sum()
    assert abs((cs - ci) - 2.5) < 0.15, (ci, cs)
    assert t["shift_x"] == 2.5


def test_simulate_capture_gain_and_offset():
    Yi, _, _ = _ideal()
    Y, U, V, t = tp_fixtures.simulate_capture(luma_gain=0.9, luma_offset=20)
    expect = 64 + 0.9 * (Yi.astype(float) - 64) + 20
    assert np.abs(Y.astype(float) - expect).max() <= 0.5
    assert abs(t["luma_gain"] - 0.9) < 1e-9 and abs(t["black_offset"] - 20) < 1e-9


def test_simulate_capture_setup_retained_raises_black():
    Y, U, V, t = tp_fixtures.simulate_capture(setup_retained=True)
    assert abs(t["luma_gain"] - 0.925) < 1e-9
    assert abs(t["black_offset"] - 65.7) < 1e-6
    # ideal black (64) lands near 130, ideal white (940) stays at 940
    Yi, _, _ = _ideal()
    assert abs(float(Y[Yi == 64].mean()) - 129.7) < 0.6
    assert abs(float(Y[Yi == 940].mean()) - 940.0) < 0.6


def test_simulate_capture_hard_clip():
    Y, U, V, t = tp_fixtures.simulate_capture(
        luma_gain=1.0, luma_offset=61, clip_low=64, clip_high=940,
        chroma_gain=1.3, chroma_clip=(64, 963))
    assert Y.max() == 940 and Y.min() >= 64
    assert U.max() <= 963 and U.min() >= 64 and V.max() <= 963
    assert t["clip_high"] == 940 and t["chroma_clip"] == [64, 963]


def test_simulate_capture_junk_top_lines():
    """Non-picture lines at the top of the raster replace the chart there
    and count as truncated."""
    Yi, _, _, _ = tp_fixtures.simulate_capture()
    Y, U, V, truth = tp_fixtures.simulate_capture(shift_y=-3, junk_top=2)
    assert truth["junk_top"] == 2
    assert truth["lines_truncated_top"] == 5          # 3 off-raster + 2 replaced
    assert not np.array_equal(Y[0], Yi[3]) and not np.array_equal(Y[1], Yi[4])
    assert np.array_equal(Y[2], Yi[5])
    assert (U[:2] == tp_chart.CHROMA_CENTER).all()
    assert len(np.unique(Y[0])) >= 5                  # a staircase, not blank


TESTS = [
    test_fixture_identity_ground_truth_matches_chart_catalog,
    test_fixture_shift_updates_ground_truth_and_frame,
    test_fixture_rotation_updates_ground_truth_positions,
    test_fixture_noise_only_changes_pixel_values,
    test_fixture_blur_softens_edges_but_preserves_truth,
    test_fixture_clip_top_invalidates_TL_TR_apexes,
    test_fixture_clip_bottom_invalidates_BL_BR_apexes,
    test_inject_hanging_dots_raises_hd_metric,
    test_inject_cross_color_raises_xc_metric,
    test_simulate_capture_identity_is_ideal,
    test_simulate_capture_vertical_shift_truncates_top,
    test_simulate_capture_blank_bars,
    test_simulate_capture_480_line_variants,
    test_simulate_capture_subpixel_horizontal_shift,
    test_simulate_capture_gain_and_offset,
    test_simulate_capture_setup_retained_raises_black,
    test_simulate_capture_hard_clip,
    test_simulate_capture_junk_top_lines,
]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
