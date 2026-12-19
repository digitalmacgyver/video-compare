#!/usr/bin/env python3
"""Tests for tp_chart constants and YUV math."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tp_chart


def approx(actual, expected, tol):
    return abs(actual - expected) <= tol


def test_constants_exist():
    assert tp_chart.TP_CHART_VERSION == 2
    assert tp_chart.BLACK_Y10 == 64
    assert tp_chart.WHITE_Y10 == 940
    assert tp_chart.CHROMA_CENTER == 512
    # Grey background = 50% IRE in BT.601 limited range = 64 + 0.5*876 = 502
    assert tp_chart.GREY_BACKGROUND_Y10 == 502
    # 4-step grays at 20/40/60/80% IRE
    assert tp_chart.GRAY_IDEAL_Y10 == (239.2, 414.4, 589.6, 764.8)


def test_rgb_norm_to_yuv10_black():
    y, u, v = tp_chart.rgb_norm_to_yuv10(0.0, 0.0, 0.0)
    assert approx(y, 64.0, 0.1)
    assert approx(u, 512.0, 0.1)
    assert approx(v, 512.0, 0.1)


def test_rgb_norm_to_yuv10_white():
    y, u, v = tp_chart.rgb_norm_to_yuv10(1.0, 1.0, 1.0)
    assert approx(y, 940.0, 0.1)
    assert approx(u, 512.0, 0.1)
    assert approx(v, 512.0, 0.1)


def test_rgb_norm_to_yuv10_75_yellow():
    # R=G=0.75, B=0 -> Y = 0.299*0.75 + 0.587*0.75 = 0.6645
    # Y10 = 64 + 876 * 0.6645 = 646.1
    y, u, v = tp_chart.rgb_norm_to_yuv10(0.75, 0.75, 0.0)
    assert approx(y, 646.1, 0.5)
    assert approx(u, 176.0, 1.0)   # 512 + 896 * 0.5 * (-0.6645)/0.886
    assert approx(v, 566.7, 1.0)   # 512 + 896 * 0.5 * (0.75 - 0.6645)/0.701


def test_yuv10_to_rgb8_round_trip():
    y, u, v = tp_chart.rgb_norm_to_yuv10(0.5, 0.5, 0.5)
    r8, g8, b8 = tp_chart.yuv10_to_rgb8(y, u, v)
    assert approx(r8, 128, 1)
    assert approx(g8, 128, 1)
    assert approx(b8, 128, 1)


def test_tartan_regions_count_and_ids():
    ids = [r["id"] for r in tp_chart.TARTAN_REGIONS]
    assert len(ids) == 8
    assert set(ids) == {"YEL", "CYN", "BLU", "RED",
                        "MAG", "GRN", "RED2", "CYN2"}


def test_tartan_bottom_row_75_magenta_via_rec601():
    # Bottom row is full 75% saturation, same Rec.601 math as the top row.
    # Magenta RGB = (0.75, 0, 0.75)  ->  Y10 ~= 335.3, U10 ~= 734.7, V10 ~= 793.5
    mag = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "MAG")
    e = mag["expected"]
    assert approx(e["y10"], 335.3, 0.5)
    assert approx(e["u10"], 734.7, 1.0)
    assert approx(e["v10"], 793.5, 1.0)


def test_tartan_red2_equals_top_red():
    # The bottom-row RED2 has the same color as the top-row RED (intentional:
    # creates a no-chroma-change column to contrast with adjacent transitions).
    red = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "RED")
    red2 = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "RED2")
    assert red["expected"] == red2["expected"]


def test_tartan_region_record_shape():
    for r in tp_chart.TARTAN_REGIONS:
        assert "id" in r and "name" in r and "kind" in r
        assert r["kind"] == "tartan_rect"
        x, y, w, h = r["ideal_box"]
        assert w > 0 and h > 0
        assert 0 <= x and x + w <= 720
        assert 0 <= y and y + h <= 486
        assert "expected" in r
        assert "y10" in r["expected"] and "u10" in r["expected"] and "v10" in r["expected"]
        # The measured window is the whole ideal_box, which lies inside
        # the patch with a margin for chroma transitions.
        assert r["sample"] == {"kind": "center_window", "size_frac": 1.0}
        xl, yt, xr, yb = r["extent"]
        assert x - xl >= 5 and xr - (x + w - 1) >= 5, r["id"]
        assert y - yt >= 3 and yb - (y + h - 1) >= 3, r["id"]
        assert w >= 14 and h >= 10, r["id"]


def test_tartan_75_yellow_expected():
    yel = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "YEL")
    e = yel["expected"]
    assert approx(e["y10"], 646.1, 0.5)
    assert approx(e["u10"], 176.0, 1.0)
    assert approx(e["v10"], 566.7, 1.0)


def test_gray_regions():
    assert len(tp_chart.GRAY_REGIONS) == 4
    ids = [r["id"] for r in tp_chart.GRAY_REGIONS]
    assert ids == ["G1", "G2", "G3", "G4"]
    for r, expected_y in zip(tp_chart.GRAY_REGIONS, tp_chart.GRAY_IDEAL_Y10):
        assert r["kind"] == "gray_step"
        assert approx(r["expected"]["y10"], expected_y, 0.05)
        assert r["expected"]["u10"] == 512
        assert r["expected"]["v10"] == 512
        assert r["sample"] == {"kind": "center_window", "size_frac": 1.0}
        # The strip is rows 39..48; the window keeps 2 lines clear of the
        # tartan row above and the grey below.
        x, y, w, h = r["ideal_box"]
        assert y >= 41 and y + h - 1 <= 46, r["id"]
        assert w >= 16


def test_grid_model_matches_measured_lines():
    # Vertical lines measured on the reference captures.
    for k, x in ((1, 61.84), (2, 121.26), (3, 180.69), (9, 537.57),
                 (10, 597.08), (11, 656.54)):
        assert approx(tp_chart.grid_x(k), x, 0.15), (k, tp_chart.grid_x(k))
    # Horizontal lines sit at 54j - 0.5 (rows 54j-1 and 54j).
    for j in range(10):
        assert tp_chart.grid_y(j) == 54 * j - 0.5
    assert approx(tp_chart.CHART_WIDTH_PX, 713.64, 0.01)
    # The chart's own 300 / 400 TVL bursts measure 3.783 / 5.042 MHz.
    assert approx(300 / tp_chart.TVL_PER_MHZ, 3.783, 0.01)
    assert approx(400 / tp_chart.TVL_PER_MHZ, 5.042, 0.01)


def test_cell_rect_and_int_box():
    xl, yt, xr, yb = tp_chart.cell_rect(2, 2)
    assert approx(xl, 61.84, 0.01) and approx(xr, 121.31, 0.01)
    assert yt == 53.5 and yb == 107.5
    x, y, w, h = tp_chart.int_box((2.37, 0.5, 32.1, 18.5), 6.0, 3.0)
    assert x % 2 == 0 and w % 2 == 0
    assert x >= 9 and x + w - 1 <= 26
    assert y == 4 and y + h - 1 == 15


def test_right_hand_tartan_and_gray_set():
    ids = [r["id"] for r in tp_chart.TARTAN_REGIONS_RIGHT]
    assert ids == ["R_RED", "R_GRN", "R_BLU", "R_CYN",
                   "R_GRN2", "R_MAG", "R_YEL", "R_MAG2"]
    assert [r["id"] for r in tp_chart.GRAY_REGIONS_RIGHT] == \
        ["R_G4", "R_G3", "R_G2", "R_G1"]
    left = {r["id"]: r for r in tp_chart.TARTAN_REGIONS + tp_chart.GRAY_REGIONS}
    for r in tp_chart.TARTAN_REGIONS_RIGHT + tp_chart.GRAY_REGIONS_RIGHT:
        twin = left[tp_chart.RIGHT_SET_TWIN[r["id"]]]
        assert r["expected"] == twin["expected"], r["id"]
        x, y, w, h = r["ideal_box"]
        assert x >= 598 and x + w <= 716, r["id"]


def test_grid_landmarks():
    lms = tp_chart.GRID_LANDMARKS
    # Intersections clear of the moving zone plate, the row-2 bursts, the
    # big circle's arc and the merged text boxes.
    expected_ids = ["L4", "L7", "L9", "L10", "L12", "L13", "L14"]
    assert [lm["id"] for lm in lms] == expected_ids
    for lm in lms:
        assert lm["kind"] == "grid_intersection"
        assert 0 < lm["ideal_x"] < 720
        assert 0 < lm["ideal_y"] < 486
        assert lm["search_window_px"] >= 16


def test_grid_landmark_distribution():
    for lm in tp_chart.GRID_LANDMARKS:
        assert 54 <= lm["ideal_y"] <= 432, lm
        assert 60 <= lm["ideal_x"] <= 660, lm
    ys = sorted({lm["ideal_y"] for lm in tp_chart.GRID_LANDMARKS})
    assert ys == [161.5, 215.5, 269.5, 377.5], ys
    xs = sorted({lm["ideal_x"] for lm in tp_chart.GRID_LANDMARKS})
    assert xs == [180.78, 537.6], xs


def test_ideal_picture_box():
    box = tp_chart.IDEAL_PICTURE_BOX
    assert box == {"left": 0, "top": 0, "right": 719, "bottom": 485}
    corners = tp_chart.IDEAL_PICTURE_BOX_CORNERS
    # TL, TR, BL, BR
    assert corners == [(0, 0), (719, 0), (0, 485), (719, 485)]
    cb = tp_chart.CHART_BOX
    # Blanking edges (50% points); 714 px apart = the 52.9 us active line.
    assert approx(cb["left"], 2.2, 0.01) and approx(cb["right"], 716.2, 0.01)
    assert approx((cb["right"] - cb["left"]) / 13.5, 52.89, 0.01)


def test_boundary_triangles_catalog():
    tris = tp_chart.BOUNDARY_TRIANGLES
    assert [t["id"] for t in tris] == ["TL", "TR", "BL", "BR"]
    expected_orient = {"TL": "apex_up", "TR": "apex_up",
                       "BL": "apex_down", "BR": "apex_down"}
    for t in tris:
        assert t["kind"] == "boundary_triangle"
        assert t["orientation"] == expected_orient[t["id"]]
        for key in ("ideal_back_corner_1", "ideal_back_corner_2",
                    "ideal_back_midpoint", "ideal_apex",
                    "search_window_px"):
            assert key in t, key
        bm = t["ideal_back_midpoint"]
        bc1 = t["ideal_back_corner_1"]
        bc2 = t["ideal_back_corner_2"]
        # back_midpoint is the midpoint of the two back corners.
        assert bm == ((bc1[0] + bc2[0]) / 2, (bc1[1] + bc2[1]) / 2)
        # The arrows sit on grid lines 3 and 9.
        assert bm[0] in (181, 538)
        # apex sits 16 lines from back_midpoint, on the picture edge.
        if t["orientation"] == "apex_up":
            assert t["ideal_apex"] == (bm[0], 0)
        elif t["orientation"] == "apex_down":
            assert t["ideal_apex"] == (bm[0], 485)


def test_boundary_triangles_back_corner_spacing():
    # 18 px base across the back edge (measured on the reference captures).
    for t in tp_chart.BOUNDARY_TRIANGLES:
        bc1, bc2 = t["ideal_back_corner_1"], t["ideal_back_corner_2"]
        spacing = ((bc1[0] - bc2[0]) ** 2 + (bc1[1] - bc2[1]) ** 2) ** 0.5
        assert abs(spacing - 18.0) < 0.5


def test_registration_cross_catalog():
    rc = tp_chart.REGISTRATION_CROSS
    assert rc["id"] == "RC"
    assert rc["kind"] == "registration_cross"
    assert rc["ideal_x"] == 568
    assert rc["ideal_y"] == 36
    assert rc["ideal_arm_len_px"] == 17
    assert rc["ideal_arm_len_h_px"] == 21
    assert rc["ideal_arm_thickness_px"] == 3
    assert rc["box_size_px"] == 24
    assert rc["search_window_px"] >= 32


def test_black_circle_catalog():
    bc = tp_chart.BLACK_CIRCLE
    assert bc["id"] == "BC"
    assert bc["kind"] == "black_circle"
    # Measured on all seven sources (fit rms under 0.2 px): centred on
    # the chart's centre line and between rows 242 and 243; vertical
    # semi-axis 241.6 lines, horizontal 266.1 px (10:11 PAR).
    assert abs(bc["ideal_cx"] - tp_chart.grid_x(6)) < 0.01
    assert bc["ideal_cy"] == 242.5
    assert bc["expected_radius_px"] == 241.6
    assert bc["ring_thickness_px"] == 3
    assert bc["search_band_px"] >= 10


def test_burst_regions_catalog():
    ids = [r["id"] for r in tp_chart.BURST_REGIONS]
    expected = {"BURST_3p58", "BURST_4p43", "BURST_4p286_SECAM",
                "BURST_300TVL_V", "BURST_400TVL_V",
                "BURST_300TVL_DIAG", "BURST_400TVL_DIAG",
                "WEDGE_2p0MHz", "WEDGE_2p5MHz", "WEDGE_3MHz",
                "WEDGE_3p5MHz", "WEDGE_4MHz", "WEDGE_4p5MHz",
                "WEDGE_5MHz",
                "YC_BURST_1p0MHZ", "YC_BURST_0p5MHZ", "YC_BURST_1p5MHZ"}
    assert set(ids) == expected
    assert len(ids) == len(expected)
    valid_kinds = {"burst_vertical", "burst_diagonal", "wedge_segment",
                   "chroma_burst"}
    for r in tp_chart.BURST_REGIONS:
        assert r["kind"] in valid_kinds
        assert r["frequency_MHz"] > 0
        x, y, w, h = r["ideal_box"]
        assert w > 0 and h > 0
        assert 0 <= x and x + w <= 720
        assert 0 <= y and y + h <= 486
        # 4:2:2 alignment: x and w must be even.
        assert x % 2 == 0
        assert w % 2 == 0
        if r["kind"] == "burst_diagonal":
            assert "stripe_angle_deg" in r
            assert "fy_cycles_per_line" in r
        if "extent" in r:
            xl, yt, xr, yb = r["extent"]
            assert xl <= x and x + w - 1 <= xr, r["id"]
            assert yt <= y and y + h - 1 <= yb, r["id"]


def test_burst_frequencies_are_as_captured():
    f = {r["id"]: r for r in tp_chart.BURST_REGIONS}
    # Measured on the reference captures (MHz at 13.5 MHz sampling).
    assert approx(f["BURST_3p58"]["frequency_MHz"], 3.566, 0.01)
    assert approx(f["BURST_300TVL_V"]["frequency_MHz"], 3.783, 0.01)
    assert approx(f["BURST_400TVL_V"]["frequency_MHz"], 5.042, 0.01)
    assert approx(f["BURST_4p43"]["frequency_MHz"], 4.359, 0.01)
    assert approx(f["BURST_4p286_SECAM"]["frequency_MHz"], 4.215, 0.01)
    # 400 TVL diagonal: horizontal component at the colour subcarrier.
    d = f["BURST_400TVL_DIAG"]
    assert approx(d["frequency_MHz"], 3.566, 0.01)
    assert approx(d["fy_cycles_per_line"], 0.2910, 0.001)
    d = f["BURST_300TVL_DIAG"]
    assert approx(d["frequency_MHz"], 2.675, 0.01)
    assert approx(d["fy_cycles_per_line"], -0.2183, 0.001)


def test_wedge_geometry():
    # 1.5 MHz at the top of the fan, 5.5 at its tip (as captured: 0.38%
    # lower), rising linearly; 3, 4 and 5 MHz fall just below the grid
    # lines at rows 215.5, 269.5 and 323.5.
    assert approx(tp_chart.wedge_column_freq_at_y(135), 1.49, 0.02)
    assert approx(tp_chart.wedge_column_freq_at_y(351), 5.44, 0.03)
    for mhz, row in ((3.0, 217.6), (4.0, 272.3), (5.0, 326.9)):
        assert approx(tp_chart.wedge_row_for_freq(mhz), row, 0.5)
        assert approx(tp_chart.wedge_column_freq_at_y(
            tp_chart.wedge_row_for_freq(mhz)), mhz, 1e-9)
    # The fan narrows from about 45 px to about 12 px.
    assert approx(2 * tp_chart.wedge_half_width_at_y(135), 45.4, 1.0)
    assert approx(2 * tp_chart.wedge_half_width_at_y(351), 12.4, 0.5)
    w = tp_chart.WEDGE_COLUMN
    assert w["y_top"] == 135 and w["y_bottom"] == 352
    assert w["x"] <= tp_chart.WEDGE_CENTER_X - 23
    assert w["x"] + w["width"] >= tp_chart.WEDGE_CENTER_X + 23


def test_pluge_regions():
    ids = [r["id"] for r in tp_chart.PLUGE_REGIONS]
    assert set(ids) == {"PLUGE_WHITE_OUTER", "PLUGE_WHITE_INNER",
                        "PLUGE_BLACK_OUTER", "PLUGE_BLACK_INNER", "PLUGE_GREY"}
    lv = {r["id"]: r["expected_y10"] for r in tp_chart.PLUGE_REGIONS}
    assert approx(lv["PLUGE_WHITE_OUTER"], 885.25, 0.01)
    assert lv["PLUGE_WHITE_INNER"] == 940
    assert approx(lv["PLUGE_BLACK_OUTER"], 129.7, 0.01)
    assert lv["PLUGE_BLACK_INNER"] == 64
    assert approx(lv["PLUGE_GREY"], 370.6, 0.01)
    for r in tp_chart.PLUGE_REGIONS:
        xl, yt, xr, yb = r["extent"]
        for (x, y, w, h) in r["sample_boxes"]:
            assert xl + 1.5 <= x and x + w - 1 <= xr - 1.5, r["id"]
            assert yt + 1.5 <= y and y + h - 1 <= yb - 1.5, r["id"]
            if r["id"] == "PLUGE_GREY":
                continue        # the grey box has no bars
            # Clear of the two bars.
            for bl, br in tp_chart.PLUGE_BAR_X:
                assert x > br + 2 or x + w - 1 < bl - 2, r["id"]


def test_pulse_regions_inside_cells():
    for r in tp_chart.PULSE_REGIONS:
        s = r["sample_strip"]
        xl, yt, xr, yb = r["extent"]
        assert xl <= s["x"] and s["x"] + s["width"] - 1 <= xr, r["id"]
        assert yt + 5 <= s["y"] and s["y"] + s["height"] - 1 <= yb - 5, r["id"]
        assert approx(r["pulse_center_xy"][0], 685.93, 0.01)


def test_row9_blocks():
    st = tp_chart.CHROMA_STAIRCASE_REGIONS
    assert [r["id"] for r in st] == ["MAG_33", "MAG_66", "MAG_100"]
    for r in st:
        x, y, w, h = r["box"]
        xl, yt, xr, yb = r["extent"]
        assert xl + 8 <= x and x + w - 1 <= xr - 8, r["id"]
        assert yt + 5 <= y and y + h - 1 <= yb - 5, r["id"]
        assert r["sample"]["size"] == (w, h)
    x, y, w, h = tp_chart.RED_BLOCK["ideal_box"]
    xl, yt, xr, yb = tp_chart.RED_BLOCK["extent"]
    assert xl + 8 <= x and x + w - 1 <= xr - 8


def test_artifact_regions_catalog():
    ids = [r["id"] for r in tp_chart.ARTIFACT_REGIONS]
    expected = {"HD_RED_TOP", "HD_MAGENTA_TOP", "DC_TARTAN_BELOW",
                "XC_BURST_3p58", "XC_BURST_4p43",
                "XC_BURST_300TVL", "XC_BURST_400TVL",
                "XC_BURST_300TVL_V", "XC_BURST_400TVL_V",
                "XC_WEDGE_2p0MHz", "XC_WEDGE_2p5MHz", "XC_WEDGE_3MHz",
                "XC_WEDGE_3p5MHz", "XC_WEDGE_4MHz",
                "XC_WEDGE_4p5MHz", "XC_WEDGE_5MHz",
                "XL_RED_INTERIOR", "XL_MAGENTA_INTERIOR",
                "ZP_CHROMA_LEAK", "XC_RADIAL_WEDGE", "WEDGE_HV_SYMMETRY"}
    assert set(ids) == expected
    valid_kinds = {"hanging_dots", "dot_crawl", "cross_color",
                   "cross_luma", "zone_plate_chroma_leak",
                   "wedge_hv_symmetry"}
    for r in tp_chart.ARTIFACT_REGIONS:
        assert r["artifact_kind"] in valid_kinds
        x, y, w, h = r["ideal_box"]
        assert w > 0 and h > 0
        assert 0 <= x and x + w <= 720
        assert 0 <= y and y + h <= 486
        assert x % 2 == 0 and w % 2 == 0
    box = {r["id"]: r["ideal_box"] for r in tp_chart.ARTIFACT_REGIONS}
    # Hanging-dot strips straddle the top edge (y = 439.5) of the colour
    # blocks; cross-luma boxes lie inside them.
    for rid in ("HD_RED_TOP", "HD_MAGENTA_TOP"):
        x, y, w, h = box[rid]
        assert y < 439.5 < y + h - 1
    x, y, w, h = box["XL_MAGENTA_INTERIOR"]
    assert x >= 108 + 6 and x + w - 1 <= 161 - 6


TESTS = [
    test_constants_exist,
    test_rgb_norm_to_yuv10_black,
    test_rgb_norm_to_yuv10_white,
    test_rgb_norm_to_yuv10_75_yellow,
    test_yuv10_to_rgb8_round_trip,
    test_tartan_regions_count_and_ids,
    test_tartan_bottom_row_75_magenta_via_rec601,
    test_tartan_red2_equals_top_red,
    test_tartan_region_record_shape,
    test_tartan_75_yellow_expected,
    test_gray_regions,
    test_grid_model_matches_measured_lines,
    test_cell_rect_and_int_box,
    test_right_hand_tartan_and_gray_set,
    test_grid_landmarks,
    test_grid_landmark_distribution,
    test_ideal_picture_box,
    test_boundary_triangles_catalog,
    test_boundary_triangles_back_corner_spacing,
    test_registration_cross_catalog,
    test_black_circle_catalog,
    test_burst_regions_catalog,
    test_burst_frequencies_are_as_captured,
    test_wedge_geometry,
    test_pluge_regions,
    test_pulse_regions_inside_cells,
    test_row9_blocks,
    test_artifact_regions_catalog,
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
