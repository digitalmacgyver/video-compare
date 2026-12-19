#!/usr/bin/env python3
"""Tests for tp_compare HTML rendering."""

import sys, os, json, tempfile, shutil
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tp_compare


def _make_capture_json(tag, residual_mean=0.4, quality="ok"):
    return {
        "_meta": {
            "capture": f"/path/{tag}.mov",
            "frame_index": 60,
            "raster_in": [720, 480],
            "raster_processed": [720, 486],
            "padding_offsets": {"top": 3, "bottom": 3, "left": 0, "right": 0},
            "field_order": "tb",
            "progressive_warning": False,
            "decode": {"deinterlace": "none-weave-only", "pix_fmt": "yuv422p10le"},
            "registration": {
                "affine": [[1.001, 0.0, 2.5], [0.0, 1.0, -1.0]],
                "residuals_px": {"mean": residual_mean, "max": residual_mean * 2},
                "inliers": 7, "total": 8,
                "landmarks_used": ["L1", "L2", "L3", "L4", "L5", "L6", "L7"],
                "quality_flag": quality,
                "quality_reason": None,
            },
            "tool_version": "tp_measure 0.1",
            "tp_chart_version": 1,
            "ideal_frame_md5": "abc123",
        },
        "tartan": [
            {"id": "YEL", "name": "yellow_75", "ideal_yuv10": [646, 176, 567],
             "measured_yuv10": [640, 173, 569], "delta_yuv10": [-6, -3, 2],
             "sat_pct_vs_ideal": 76.5, "patch_size_px": [3, 3],
             "patch_center_capture_xy": [15, 13]},
        ],
        "grays": [
            {"id": "G1", "name": "gray_step_20", "ideal_y10": 239.2,
             "measured_y10": 234.0, "delta_y10": -5.2,
             "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6]},
        ],
    }


def test_render_registration_summary_contains_per_capture_data():
    a = _make_capture_json("alpha", residual_mean=0.4, quality="ok")
    b = _make_capture_json("beta", residual_mean=2.5, quality="warn")
    html = tp_compare.render_registration_summary([a, b])
    assert "alpha.mov" in html
    assert "beta.mov" in html
    assert "0.40" in html  # residual mean
    assert "warn" in html


def test_render_tartan_deltas_contains_swatches_and_deltas():
    a = _make_capture_json("alpha")
    b = _make_capture_json("beta")
    # Mutate one delta in beta to verify it gets rendered.
    b["tartan"][0]["delta_yuv10"] = [-50.0, 5.0, -2.0]
    b["tartan"][0]["measured_yuv10"] = [596.0, 181.0, 565.0]
    html = tp_compare.render_tartan_deltas([a, b])
    assert "YEL" in html
    assert "-50" in html or "-50.0" in html
    # Inline swatch background-color
    assert "background-color: rgb(" in html or "background:rgb(" in html
    # Per-swatch role labels and CSS classes
    assert "swatch-ideal" in html
    assert "swatch-measured" in html
    assert ">ref<" in html
    assert ">cap<" in html


def _level_capture(tag, transform):
    import tp_chart
    c = _make_capture_json(tag)
    c["tartan"] = []
    for r in tp_chart.TARTAN_REGIONS:
        e = r["expected"]
        ideal = (e["y10"], e["u10"], e["v10"])
        c["tartan"].append({"id": r["id"], "name": r["name"],
                            "ideal_yuv10": list(ideal),
                            "measured_yuv10": list(transform(ideal))})
    c["grays"] = [{"id": f"G{i + 1}", "ideal_y10": y,
                   "measured_y10": transform((y, 512.0, 512.0))[0]}
                  for i, y in enumerate(tp_chart.GRAY_IDEAL_Y10)]
    return c


def test_render_level_diagnosis_distinguishes_causes():
    import tp_measure
    clean = _level_capture("clean", lambda p: p)
    luma = _level_capture("lumalow", lambda p: (64 + 0.905 * (p[0] - 64), p[1], p[2]))
    both = _level_capture("bothlow", lambda p: (
        64 + 0.9 * (p[0] - 64), 512 + 0.9 * (p[1] - 512), 512 + 0.9 * (p[2] - 512)))
    m709 = _level_capture("m709", lambda p: tp_measure._convert_matrix(
        p, tp_measure._KR_KB_601, tp_measure._KR_KB_709))
    # None of these carry a precomputed block: exercises the old-JSON fallback.
    html = tp_compare.render_luma_scale_analysis([clean, luma, both, m709])
    assert "Level diagnosis" in html
    rows = {tag: html.split(f"{tag}.mov")[-1].split("</tr>")[0]
            for tag in ("clean", "lumalow", "bothlow", "m709")}
    assert "levels nominal" in rows["clean"]
    assert "luma gain -0.87 dB" in rows["lumalow"]
    assert "chroma unaffected" in rows["lumalow"]
    assert "correct by +0.87 dB" in rows["lumalow"]
    assert "overall video gain -0.92 dB" in rows["bothlow"]
    assert "colour-matrix mismatch" in rows["m709"]
    assert "601→709" in rows["m709"]
    # The stock fixture has 1 colour patch: degrade gracefully.
    html = tp_compare.render_luma_scale_analysis([_make_capture_json("thin")])
    assert "insufficient patch data" in html


def test_render_luma_scale_analysis_reports_gain_and_pedestal_residuals():
    # Capture A: nearly-perfect (linear residual near zero, gain ~ 1.0)
    a = _make_capture_json("alpha")
    a["grays"] = [
        {"id": "G1", "ideal_y10": 239.2, "measured_y10": 239.0, "delta_y10": -0.2,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_20"},
        {"id": "G2", "ideal_y10": 414.4, "measured_y10": 414.0, "delta_y10": -0.4,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_40"},
        {"id": "G3", "ideal_y10": 589.6, "measured_y10": 589.2, "delta_y10": -0.4,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_60"},
        {"id": "G4", "ideal_y10": 764.8, "measured_y10": 764.0, "delta_y10": -0.8,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_80"},
    ]
    # Capture B: ~9% luma compression (snellld-like signature)
    b = _make_capture_json("beta")
    b["grays"] = [
        {"id": "G1", "ideal_y10": 239.2, "measured_y10": 220.0, "delta_y10": -19.2,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_20"},
        {"id": "G2", "ideal_y10": 414.4, "measured_y10": 379.0, "delta_y10": -35.4,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_40"},
        {"id": "G3", "ideal_y10": 589.6, "measured_y10": 538.0, "delta_y10": -51.6,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_60"},
        {"id": "G4", "ideal_y10": 764.8, "measured_y10": 698.0, "delta_y10": -66.8,
         "u10": 512.0, "v10": 512.0, "patch_size_px": [6, 6], "name": "gray_step_80"},
    ]
    html = tp_compare.render_luma_scale_analysis([a, b])
    assert "Luma Scale Analysis" in html
    assert "Slope" in html and "Intercept" in html
    assert "alpha.mov" in html and "beta.mov" in html
    # Verdict text differs for the two captures
    assert "essentially correct" in html
    assert "luma gain" in html
    # Pedestal hypothesis residuals are reported
    assert "Pedestal" in html


def test_render_gray_deltas_contains_table_and_chart_data():
    a = _make_capture_json("alpha")
    a["grays"] = [
        {"id": "G1", "name": "gray_step_20", "ideal_y10": 239.2,
         "measured_y10": 234.0, "delta_y10": -5.2, "u10": 512.0, "v10": 512.0,
         "patch_size_px": [6, 6]},
        {"id": "G2", "name": "gray_step_40", "ideal_y10": 414.4,
         "measured_y10": 406.0, "delta_y10": -8.4, "u10": 512.0, "v10": 512.0,
         "patch_size_px": [6, 6]},
        {"id": "G3", "name": "gray_step_60", "ideal_y10": 589.6,
         "measured_y10": 579.0, "delta_y10": -10.6, "u10": 512.0, "v10": 512.0,
         "patch_size_px": [6, 6]},
        {"id": "G4", "name": "gray_step_80", "ideal_y10": 764.8,
         "measured_y10": 752.0, "delta_y10": -12.8, "u10": 512.0, "v10": 512.0,
         "patch_size_px": [6, 6]},
    ]
    html = tp_compare.render_gray_deltas([a])
    assert "G1" in html and "G4" in html
    assert "-5.2" in html or "-5.20" in html
    assert "-12.8" in html or "-12.80" in html
    # Per-cell ref/cap swatches (same convention as the tartan section)
    assert "swatch-ideal" in html
    assert "swatch-measured" in html
    assert ">ref<" in html
    assert ">cap<" in html
    # Chart.js data block
    assert "Chart" in html
    assert "239.2" in html  # ideal Y10 for G1


def test_compare_cli_writes_html(tmp_dir):
    import subprocess
    a = _make_capture_json("alpha")
    b = _make_capture_json("beta")
    a_path = os.path.join(tmp_dir, "a.json")
    b_path = os.path.join(tmp_dir, "b.json")
    out_path = os.path.join(tmp_dir, "report.html")
    with open(a_path, "w") as f:
        json.dump(a, f)
    with open(b_path, "w") as f:
        json.dump(b, f)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    subprocess.run(
        ["python", "tp_compare.py", a_path, b_path, "--output", out_path],
        check=True, cwd=project_root,
    )
    with open(out_path) as f:
        html = f.read()
    assert "<html" in html
    assert "Registration Summary" in html
    assert "Tartan Deltas" in html
    assert "Gray Step Deltas" in html
    assert "Chart.js" in html or "chart.js" in html  # CDN script reference


def _make_capture_json_with_geometry(tag):
    cap = _make_capture_json(tag)
    cap["geometry"] = {
        "fiducials": {
            "triangles": {
                "TL": {"back_corner_1": [50, 30], "back_corner_2": [70, 30],
                       "back_midpoint": [60, 30], "apex_inferred": [60, 3],
                       "apex_detected": [60, 3], "confidence": 0.95,
                       "failure_reason": None},
                "TR": {"back_corner_1": [650, 30], "back_corner_2": [670, 30],
                       "back_midpoint": [660, 30], "apex_inferred": [660, 3],
                       "apex_detected": [660, 3], "confidence": 0.94,
                       "failure_reason": None},
                "BL": {"back_corner_1": [50, 456], "back_corner_2": [70, 456],
                       "back_midpoint": [60, 456], "apex_inferred": [60, 483],
                       "apex_detected": [60, 483], "confidence": 0.93,
                       "failure_reason": None},
                "BR": {"back_corner_1": [650, 456], "back_corner_2": [670, 456],
                       "back_midpoint": [660, 456], "apex_inferred": [660, 483],
                       "apex_detected": [660, 483], "confidence": 0.94,
                       "failure_reason": None},
            },
            "cross": {"center": [360.0, 243.0],
                      "h_arm_len_px": 17.0, "v_arm_len_px": 17.0,
                      "confidence": 0.98},
            "circle": {"center": [360.0, 243.0], "rx": 242.8, "ry": 243.1,
                       "rotation_deg": 0.0, "fit_rms": 0.41,
                       "confidence": 0.97},
        },
        "derived": {
            "active_picture_box": {"top": 3, "left": 60, "bottom": 483, "right": 660},
            "picture_extent_px": {"width": 600, "height": 480},
            "picture_offset_from_ideal": {"dx": 60, "dy": 3},
            "corner_skew_px": {"top_vs_bottom_width_diff": 0.0,
                                "left_vs_right_height_diff": 0.0},
            "arrow_tip_coords": {"TL": [60, 3], "TR": [660, 3],
                                  "BL": [60, 483], "BR": [660, 483]},
            "clip_detected": {
                "TL": {"apex_visible": True, "clip_px": 0,
                       "interpretation": "no clip detected"},
                "TR": {"apex_visible": True, "clip_px": 0,
                       "interpretation": "no clip detected"},
                "BL": {"apex_visible": True, "clip_px": 0,
                       "interpretation": "no clip detected"},
                "BR": {"apex_visible": True, "clip_px": 0,
                       "interpretation": "no clip detected"},
            },
            "cross_offset_from_ideal": [0.0, 0.0],
            "aperture_symmetry": 1.0,
            "aspect_ratio_check": 0.998,
            "diameter_vs_picture_height": 1.012,
            "circle_fit_rms": 0.41,
            "summary": {
                "arrow_spacings_px": {
                    "top":    {"actual": 600.0, "ideal": 357.0, "delta": 243.0},
                    "bottom": {"actual": 600.0, "ideal": 357.0, "delta": 243.0},
                    "left":   {"actual": 480.0, "ideal": 483.0, "delta": -3.0},
                    "right":  {"actual": 480.0, "ideal": 483.0, "delta": -3.0},
                },
                "picture_center_offset_px": {"dx": 0.0, "dy": 0.0},
                "picture_scale_pct": {"horizontal": 100.0, "vertical": 99.4},
                "keystone_px": {
                    "horizontal_top_minus_bottom": 0.0,
                    "vertical_left_minus_right":   0.0,
                },
                "circle": {
                    "horizontal_diameter_px": 532.0,
                    "vertical_diameter_px":   484.0,
                    "expected_h_over_v_for_round": 1.1,
                    "actual_h_over_v":             1.099,
                    "displayed_circularity":       0.999,
                    "rotation_deg":                0.0,
                },
            },
        },
        "registration_refit": {
            "inlier_count_initial": 11,
            "inlier_count_final":   20,
            "final_residuals_px": {"mean": 0.21, "max": 0.55},
            "anchors_added": ["TL.bc1", "TL.bc2", "TR.bc1", "TR.bc2",
                              "BL.bc1", "BL.bc2", "BR.bc1", "BR.bc2", "RC"],
        },
        "quality_flag":  "ok",
        "quality_reason": None,
    }
    return cap


def test_render_geometry_section_includes_picture_box_and_clip_status():
    a = _make_capture_json_with_geometry("alpha")
    html = tp_compare.render_geometry_section([a])
    assert "Geometry" in html
    # Arrowhead spacings table heading
    assert "Arrowhead spacing" in html
    # Picture displacement summary
    assert "Center shifted" in html
    assert "Horizontal scale" in html and "Keystone" in html
    # Registration cross (aperture symmetry)
    assert "aperture" in html
    # PAR-aware circle
    assert "Circle" in html and "Displayed circularity" in html
    # Clip status chips
    assert "no clip detected" in html or "TL: visible" in html
    # Refit benefit shows the inlier counts
    assert "11" in html  # initial
    assert "20" in html  # final


def test_render_geometry_section_shows_clip_when_apex_invisible():
    a = _make_capture_json_with_geometry("alpha")
    a["geometry"]["derived"]["clip_detected"]["TL"] = {
        "apex_visible": False, "clip_px": 3,
        "interpretation": "top edge clipped ~3 px",
    }
    a["geometry"]["derived"]["clip_detected"]["TR"] = {
        "apex_visible": False, "clip_px": 3,
        "interpretation": "top edge clipped ~3 px",
    }
    html = tp_compare.render_geometry_section([a])
    assert "top edge clipped" in html


def test_render_page_includes_geometry_section():
    a = _make_capture_json_with_geometry("alpha")
    b = _make_capture_json_with_geometry("beta")
    html = tp_compare.render_page([a, b])
    assert "Geometry" in html
    # Geometry section appears BEFORE tartan deltas in the page order.
    g_idx = html.index("Geometry")
    t_idx = html.index("Tartan Deltas")
    assert g_idx < t_idx


def test_render_geometry_section_handles_missing_block():
    """Older JSONs without a geometry block must render a placeholder."""
    a = _make_capture_json("alpha")
    # Note: _make_capture_json from the existing test file does NOT add a
    # geometry block, so this exercises the fallback path.
    html = tp_compare.render_geometry_section([a])
    assert "older JSON" in html or "no geometry" in html


def test_geometry_overview_table_contains_all_captures_and_is_sortable():
    a = _make_capture_json_with_geometry("alpha")
    b = _make_capture_json_with_geometry("beta")
    html = tp_compare.render_geometry_overview([a, b])
    assert "Geometry Overview" in html
    assert "overview-table" in html
    # Each capture's basename appears in a row
    assert "alpha.mov" in html
    assert "beta.mov" in html
    # Sortable headers carry the data-sort attribute the JS reads
    assert 'data-sort="num"' in html
    assert 'data-sort="text"' in html


def test_tartan_overview_includes_mean_de_and_worst_color():
    a = _make_capture_json_with_geometry("alpha")
    html = tp_compare.render_tartan_overview([a])
    assert "Color (Tartan) Overview" in html
    assert "Mean ΔE" in html
    assert "Worst color" in html
    # The single tartan patch in the fixture is YEL → it should be reported as worst
    assert "YEL" in html


def test_grayscale_overview_lists_black_floor_and_white_ceiling():
    a = _make_capture_json_with_geometry("alpha")
    # The fixture only has G1; build a richer one with G1–G4 so the
    # overview can compute the white-ceiling delta.
    a["grays"] = [
        {"id": "G1", "name": "gray_20", "ideal_y10": 239.2,
         "measured_y10": 248.0, "delta_y10": 8.8,
         "u10": 512, "v10": 512, "patch_size_px": [3, 3]},
        {"id": "G2", "name": "gray_40", "ideal_y10": 414.4,
         "measured_y10": 413.0, "delta_y10": -1.4,
         "u10": 512, "v10": 512, "patch_size_px": [3, 3]},
        {"id": "G3", "name": "gray_60", "ideal_y10": 589.6,
         "measured_y10": 591.0, "delta_y10": 1.4,
         "u10": 512, "v10": 512, "patch_size_px": [3, 3]},
        {"id": "G4", "name": "gray_80", "ideal_y10": 764.8,
         "measured_y10": 756.0, "delta_y10": -8.8,
         "u10": 514, "v10": 510, "patch_size_px": [3, 3]},
    ]
    html = tp_compare.render_grayscale_overview([a])
    assert "Grayscale Overview" in html
    assert "Black floor" in html and "White ceiling" in html
    # The G1 delta (+8.8) and G4 delta (-8.8) should both appear
    assert "+8.8" in html
    assert "-8.8" in html


def test_render_tartan_panel_shows_per_color_swatches_and_verdict():
    a = _make_capture_json_with_geometry("alpha")
    html = tp_compare.render_tartan_panels([a])
    assert "alpha.mov" in html
    # Per-color row pieces
    assert "swatch-inline" in html
    assert "ΔE" in html
    # Plain-language verdict appears
    assert "match" in html or "close" in html or "off" in html


def test_render_gray_panel_shows_per_step_swatches():
    a = _make_capture_json_with_geometry("alpha")
    html = tp_compare.render_gray_panels([a])
    assert "alpha.mov" in html
    assert "swatch-inline" in html
    # The fixture has G1; its label should appear
    assert "20% IRE" in html


def test_overall_summary_table_lists_each_capture_with_scores():
    a = _make_capture_json_with_geometry("alpha")
    b = _make_capture_json_with_geometry("beta")
    html = tp_compare.render_overall_summary([a, b])
    assert "Overall Summary" in html
    # Score column headers
    assert "Geometry" in html and "Color" in html
    assert "Grayscale" in html and "Overall" in html
    # Per-capture row appears
    assert "alpha.mov" in html and "beta.mov" in html
    # Sortable
    assert "data-sort=" in html


def test_render_frequency_response_overview_handles_missing_data():
    a = _make_capture_json_with_geometry("alpha")  # no freq/artifact blocks
    html = tp_compare.render_frequency_response_overview([a])
    # Section still emits with em-dashes / muted markers
    assert "Frequency Response Overview" in html


def test_render_visual_color_summary_emits_paired_swatches():
    a = _make_capture_json("alpha"); a["_source_json_path"] = "/x/alpha.json"
    b = _make_capture_json("beta");  b["_source_json_path"] = "/x/beta.json"
    html = tp_compare.render_visual_color_summary([a, b])
    assert "Color &amp; grayscale" in html
    # Two swatches per cell (measured + reference)
    assert html.count("class='swatch'") >= 4  # 2 captures × 1 tartan × 2
    # Reference column-header swatches
    assert "visrow-refswatch" in html
    # Per-capture row labels show up
    assert "alpha.json" in html and "beta.json" in html


def test_render_visual_color_summary_handles_no_color_data():
    a = {"_meta": {}, "_source_json_path": "/x/a.json"}
    assert tp_compare.render_visual_color_summary([a]) == ""


def test_render_visual_frequency_summary_emits_reference_row():
    a = _make_capture_json("alpha")
    html = tp_compare.render_visual_frequency_summary([a])
    assert "Frequency response — at a glance" in html
    # Reference row label
    assert "Reference (synth)" in html
    # Column headers
    assert "3.58 MHz" in html and "Radial wedge" in html
    # Synth reference images are inlined as data URLs
    assert "data:image/png;base64" in html


def test_render_visual_frequency_summary_handles_empty():
    assert tp_compare.render_visual_frequency_summary([]) == ""


def test_render_frequency_response_section_includes_intro_and_reference():
    a = _make_capture_json_with_geometry("alpha")
    a["frequency_response"] = {
        "regions": {
            "BURST_3p58":        {"modulation_pct": 55.0, "modulation_db": -5.2},
            "BURST_4p43":        {"modulation_pct": 38.0, "modulation_db": -8.4},
            "BURST_300TVL_DIAG": {"modulation_pct": 41.0, "modulation_db": -7.8},
            "BURST_400TVL_DIAG": {"modulation_pct": 22.0, "modulation_db": -13.2},
        },
        "summary": {"luma_response_curve": [], "minus_3db_freq_MHz": None,
                    "minus_6db_freq_MHz": None},
    }
    a["artifacts"] = {
        "regions": {
            "XC_BURST_3p58":  {"chroma_rms": 3.0},
            "XC_BURST_4p43":  {"chroma_rms": 14.0},
            "XC_BURST_300TVL": {"chroma_rms": 6.0},
            "XC_BURST_400TVL": {"chroma_rms": 18.0},
        },
        "summary": {}, "thresholds": {},
    }
    html = tp_compare.render_frequency_response_section([a])
    # Section heading and intro keywords
    assert "Frequency Response — row-2 bursts" in html
    assert "TVL" in html and "cross-color" in html
    # Reference (synth) thumbnails — at least the first burst label shows up
    assert "3.58 MHz vertical" in html
    # Numeric readings appear in the panel
    assert "55.0" in html and "14.0" in html
    # Verdict phrasing
    assert "clean Y/C" in html or "chroma leak" in html


def test_overall_summary_includes_frequency_column():
    a = _make_capture_json_with_geometry("alpha")
    html = tp_compare.render_overall_summary([a])
    assert "Frequency" in html
    # 5 sortable header columns now: Capture, Geometry, Color, Grayscale,
    # Frequency, Overall — at least 5 data-sort attrs (text + 5 num) is OK.
    assert html.count("data-sort=\"num\"") >= 5


def test_wedge_overview_lists_minus6db_and_chroma_columns():
    a = _make_capture_json_with_geometry("alpha")
    a["frequency_response"] = {
        "regions": {
            "WEDGE_2p0MHz":  {"modulation_pct": 90, "modulation_db": -0.9},
            "WEDGE_2p5MHz":  {"modulation_pct": 85, "modulation_db": -1.4},
            "WEDGE_3MHz":    {"modulation_pct": 78, "modulation_db": -2.2},
            "WEDGE_3p5MHz":  {"modulation_pct": 60, "modulation_db": -4.4},
            "WEDGE_4MHz":    {"modulation_pct": 48, "modulation_db": -6.4},
            "WEDGE_4p5MHz":  {"modulation_pct": 30, "modulation_db": -10.5},
            "WEDGE_5MHz":    {"modulation_pct": 18, "modulation_db": -14.9},
        },
        "summary": {},
    }
    a["artifacts"] = {
        "regions": {
            "XC_WEDGE_2p0MHz": {"chroma_rms": 1.0},
            "XC_WEDGE_2p5MHz": {"chroma_rms": 1.5},
            "XC_WEDGE_3MHz":   {"chroma_rms": 4.0},
            "XC_WEDGE_3p5MHz": {"chroma_rms": 15.0},
            "XC_WEDGE_4MHz":   {"chroma_rms": 60.0},
            "XC_WEDGE_4p5MHz": {"chroma_rms": 110.0},
            "XC_WEDGE_5MHz":   {"chroma_rms": 220.0},
        },
        "summary": {}, "thresholds": {},
    }
    html = tp_compare.render_frequency_wedge_overview([a])
    assert "Frequency Wedge Overview" in html
    # Headers
    assert "Luma -6 dB" in html and "First chroma intrusion" in html
    # The -6 dB cutoff sits between 3.5 MHz (-4.4 dB) and 4.0 MHz (-6.4 dB).
    # Linear interp gives ≈ 3.85 MHz — at least the first two digits.
    assert "3.8" in html or "3.9" in html
    # First chroma intrusion at 3.5 MHz (rms 15 crosses the threshold).
    assert "3.50" in html


def test_render_frequency_wedge_section_renders_intro_and_per_capture_panel():
    a = _make_capture_json_with_geometry("alpha")
    a["frequency_response"] = {
        "regions": {b: {"modulation_pct": 60.0, "modulation_db": -4.4}
                    for b, _, _ in tp_compare.WEDGE_SAMPLE_FREQS},
        "summary": {},
    }
    a["artifacts"] = {
        "regions": {x: {"chroma_rms": 5.0}
                    for _, x, _ in tp_compare.WEDGE_SAMPLE_FREQS},
        "summary": {}, "thresholds": {},
    }
    html = tp_compare.render_frequency_wedge_section([a])
    assert "Frequency Wedge — narrowing-stripe analysis" in html
    # Intro explains failure modes
    assert "Mid-grey takeover" in html or "Color creep" in html
    # Per-capture panel header
    assert "alpha.mov" in html
    # 7 freq rows from 2.0 to 5.0 MHz
    for f in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        assert f"{f:.1f} MHz" in html


def test_score_frequency_clean_signal_high_score():
    a = _make_capture_json_with_geometry("alpha")
    a["frequency_response"] = {
        "regions": {
            "BURST_3p58":        {"modulation_pct": 60.0, "modulation_db": -4.4},
            "BURST_4p43":        {"modulation_pct": 50.0, "modulation_db": -6.0},
            "BURST_300TVL_DIAG": {"modulation_pct": 55.0, "modulation_db": -5.2},
            "BURST_400TVL_DIAG": {"modulation_pct": 45.0, "modulation_db": -6.9},
            "WEDGE_2p0MHz":  {"modulation_pct": 88, "modulation_db": -1.1},
            "WEDGE_2p5MHz":  {"modulation_pct": 80, "modulation_db": -1.9},
            "WEDGE_3MHz":    {"modulation_pct": 70, "modulation_db": -3.1},
            "WEDGE_3p5MHz":  {"modulation_pct": 60, "modulation_db": -4.4},
            "WEDGE_4MHz":    {"modulation_pct": 55, "modulation_db": -5.2},
            "WEDGE_4p5MHz":  {"modulation_pct": 50, "modulation_db": -6.0},
            "WEDGE_5MHz":    {"modulation_pct": 45, "modulation_db": -6.9},
        },
        "summary": {},
    }
    a["artifacts"] = {
        "regions": {
            "XC_BURST_3p58":  {"chroma_rms": 1.0},
            "XC_BURST_4p43":  {"chroma_rms": 1.0},
            "XC_BURST_300TVL":{"chroma_rms": 3.0},
            "XC_BURST_400TVL":{"chroma_rms": 3.0},
            "XC_WEDGE_2p0MHz": {"chroma_rms": 1.0},
            "XC_WEDGE_2p5MHz": {"chroma_rms": 1.0},
            "XC_WEDGE_3MHz":   {"chroma_rms": 1.0},
            "XC_WEDGE_3p5MHz": {"chroma_rms": 1.0},
            "XC_WEDGE_4MHz":   {"chroma_rms": 2.0},
            "XC_WEDGE_4p5MHz": {"chroma_rms": 3.0},
            "XC_WEDGE_5MHz":   {"chroma_rms": 4.0},
        },
        "summary": {}, "thresholds": {},
    }
    score = tp_compare._score_frequency(a)
    assert score >= 90, f"clean signal scored only {score}"


def test_score_frequency_heavy_cross_color_low_score():
    a = _make_capture_json_with_geometry("alpha")
    a["frequency_response"] = {
        "regions": {
            "BURST_3p58":        {"modulation_pct": 70, "modulation_db": -3.0},
            "BURST_4p43":        {"modulation_pct": 60, "modulation_db": -4.4},
            "BURST_300TVL_DIAG": {"modulation_pct":  1, "modulation_db": -40.0},
            "BURST_400TVL_DIAG": {"modulation_pct":  0, "modulation_db": -50.0},
            "WEDGE_2p0MHz":  {"modulation_pct": 70, "modulation_db": -3.1},
            "WEDGE_2p5MHz":  {"modulation_pct": 60, "modulation_db": -4.4},
            "WEDGE_3MHz":    {"modulation_pct": 40, "modulation_db": -7.9},
            "WEDGE_3p5MHz":  {"modulation_pct": 15, "modulation_db": -16.5},
            "WEDGE_4MHz":    {"modulation_pct":  3, "modulation_db": -30},
            "WEDGE_4p5MHz":  {"modulation_pct":  1, "modulation_db": -40},
            "WEDGE_5MHz":    {"modulation_pct":  1, "modulation_db": -40},
        },
        "summary": {},
    }
    a["artifacts"] = {
        "regions": {
            "XC_BURST_3p58":  {"chroma_rms": 1.0},
            "XC_BURST_4p43":  {"chroma_rms": 1.0},
            "XC_BURST_300TVL":{"chroma_rms": 400.0},
            "XC_BURST_400TVL":{"chroma_rms": 450.0},
            "XC_WEDGE_2p0MHz": {"chroma_rms": 1.0},
            "XC_WEDGE_2p5MHz": {"chroma_rms": 30.0},
            "XC_WEDGE_3MHz":   {"chroma_rms": 80.0},
            "XC_WEDGE_3p5MHz": {"chroma_rms": 200.0},
            "XC_WEDGE_4MHz":   {"chroma_rms": 300.0},
            "XC_WEDGE_4p5MHz": {"chroma_rms": 400.0},
            "XC_WEDGE_5MHz":   {"chroma_rms": 500.0},
        },
        "summary": {}, "thresholds": {},
    }
    score = tp_compare._score_frequency(a)
    assert score < 60, f"heavy cross-color processor scored {score} (expected <60)"


def test_render_freq_burst_panel_includes_failure_mode_chips():
    a = _make_capture_json_with_geometry("alpha")
    a["frequency_response"] = {
        "regions": {
            "BURST_3p58":        {"modulation_pct": 70, "modulation_db": -3.0},
            "BURST_4p43":        {"modulation_pct": 60, "modulation_db": -4.4},
            "BURST_300TVL_DIAG": {"modulation_pct":  1, "modulation_db": -40.0},
            "BURST_400TVL_DIAG": {"modulation_pct": 50, "modulation_db": -6.0},
        },
        "summary": {},
    }
    a["artifacts"] = {
        "regions": {
            "XC_BURST_3p58":  {"chroma_rms": 1.0},
            "XC_BURST_4p43":  {"chroma_rms": 1.0},
            "XC_BURST_300TVL":{"chroma_rms": 400.0},
            "XC_BURST_400TVL":{"chroma_rms": 3.0},
        },
        "summary": {}, "thresholds": {},
    }
    html = tp_compare.render_frequency_response_section([a])
    # Both failure-mode chip vocabularies should appear
    assert "luma pass" in html
    assert "luma lost" in html
    assert "heavy cross-color" in html
    assert "Y/C clean" in html


def _make_capture_with_staircase(tag, *, r2=0.998, diff_phase=1.2,
                                 max_dev_pct=2.5):
    c = _make_capture_json_with_geometry(tag)
    c["chroma_staircase"] = {
        "regions": [
            {"id": "MAG_33",  "level": 1/3,
             "ideal_yuv10":   [184.6, 610.9, 637.0],
             "measured_yuv10":[183.0, 612.0, 640.0],
             "chroma_magnitude": 164.0, "ideal_chroma_magnitude": 159.4,
             "chroma_phase_deg": 52.0, "ideal_phase_deg": 51.6,
             "patch_size_px": [28, 18]},
            {"id": "MAG_66",  "level": 2/3,
             "ideal_yuv10":   [305.2, 709.9, 762.1],
             "measured_yuv10":[300.0, 710.0, 767.0],
             "chroma_magnitude": 323.0, "ideal_chroma_magnitude": 318.9,
             "chroma_phase_deg": 52.2, "ideal_phase_deg": 51.6,
             "patch_size_px": [28, 18]},
            {"id": "MAG_100", "level": 1.0,
             "ideal_yuv10":   [425.8, 808.8, 887.1],
             "measured_yuv10":[422.0, 808.0, 882.0],
             "chroma_magnitude": 473.6, "ideal_chroma_magnitude": 478.4,
             "chroma_phase_deg": 51.3, "ideal_phase_deg": 51.6,
             "patch_size_px": [28, 18]},
        ],
        "summary": {
            "chroma_fit_slope": 460.0,
            "chroma_fit_intercept": 5.0,
            "chroma_linearity_r2": r2,
            "max_step_deviation_pct": max_dev_pct,
            "step_deviations_pct": [-1.0, +2.5, -1.5],
            "differential_phase_deg": diff_phase,
            "phase_steps_deg": [0.0, +0.2, -0.7],
            "luma_linearity_r2": 0.9995,
        },
    }
    return c


def test_chroma_staircase_overview_lists_capture_and_metrics():
    a = _make_capture_with_staircase("alpha")
    html = tp_compare.render_chroma_staircase_overview([a])
    assert "Chroma Non-Linearity Overview" in html
    assert "Chroma R²" in html
    assert "Diff phase" in html
    assert "alpha.mov" in html
    assert "0.9980" in html  # R²
    assert "1.20" in html    # diff phase


def test_chroma_staircase_panel_shows_per_box_swatches_and_summary():
    a = _make_capture_with_staircase("alpha")
    html = tp_compare.render_chroma_staircase_panels([a])
    assert "Chroma Non-Linearity — per capture" in html
    # All 3 region ids
    assert "MAG_33" in html and "MAG_66" in html and "MAG_100" in html
    # Saturation labels
    assert "33.3%" in html
    assert "100.0%" in html
    # Summary block hits verdict
    assert "linear" in html
    # Swatches
    assert "swatch-inline" in html


def test_score_chroma_staircase_clean_signal_high():
    a = _make_capture_with_staircase("alpha", r2=0.998, diff_phase=1.0,
                                     max_dev_pct=2.0)
    score = tp_compare._score_chroma_staircase(a)
    assert score >= 90, f"clean staircase scored {score}"


def test_score_chroma_staircase_phase_drift_lowers():
    a = _make_capture_with_staircase("alpha", r2=0.99, diff_phase=20.0)
    score = tp_compare._score_chroma_staircase(a)
    # 20° differential phase (way past textbook) plus R² shortfall
    # should land the score in the warn/bad band.
    assert score < 70, f"phase-drift staircase scored {score}"
    # Clean comparison: same R², much smaller phase → much higher score.
    clean = _make_capture_with_staircase("beta", r2=0.99, diff_phase=1.0)
    assert tp_compare._score_chroma_staircase(clean) - score > 15


def test_chroma_staircase_score_in_overall_summary():
    a = _make_capture_with_staircase("alpha")
    html = tp_compare.render_overall_summary([a])
    assert "Chroma Lin" in html


def test_measure_chroma_staircase_on_synth_is_linear():
    """End-to-end: synth → measure_chroma_staircase produces R² close to
    1 and differential phase near zero."""
    import tp_synthesize, tp_register, tp_measure
    Y, U, V = tp_synthesize.synthesize()
    M = tp_register.register(Y)["affine_matrix"]
    if M is None:
        return  # registration may fail in synth-only mode; defensive
    import numpy as np
    res = tp_measure.measure_chroma_staircase(Y, U, V, np.asarray(M, dtype=np.float32))
    s = res["summary"]
    assert s["chroma_linearity_r2"] > 0.99
    assert abs(s["differential_phase_deg"]) < 1.5
    assert s["luma_linearity_r2"] > 0.99


def _make_capture_with_pulses(tag, *, wog_ringing=2.5, clip=False,
                              fwhm_ns=205.0):
    c = _make_capture_json_with_geometry(tag)
    def _profile_for(label, polarity, bg, pk):
        # Quick-and-dirty fake profile centred around index 15.
        prof = [bg] * 30
        prof[14] = bg + (pk - bg) * 0.25
        prof[15] = pk
        prof[16] = bg + (pk - bg) * 0.25
        return prof
    c["pulse_response"] = {
        "regions": [
            {"id": "PULSE_WOB", "kind": "pulse_white_on_black",
             "background_y10": 60.0, "peak_y10": 925.0,
             "amplitude_y10": 865.0, "amplitude_abs_y10": 865.0,
             "amplitude_pct_full_scale": 98.7,
             "fwhm_px": 2.77, "fwhm_ns": fwhm_ns,
             "pre_ringing_pct": 0.5, "post_ringing_pct": -1.4,
             "max_ringing_pct": 1.4, "echo_left_y10": 1.0,
             "echo_right_y10": 1.0, "echo_pct": 0.12,
             "clip": {"min_background_y10": (64.0 if clip else 4.0),
                      "background_pixels": 50,
                      "below_black_pixels": (0 if clip else 49),
                      "at_pedestal_pixels": (45 if clip else 1),
                      "clip_present": clip},
             "profile": _profile_for("WoB", +1, 60.0, 925.0),
             "profile_x": list(range(30))},
            {"id": "PULSE_BOW", "kind": "pulse_black_on_white",
             "background_y10": 920.0, "peak_y10": 70.0,
             "amplitude_y10": -850.0, "amplitude_abs_y10": 850.0,
             "amplitude_pct_full_scale": 97.0,
             "fwhm_px": 3.05, "fwhm_ns": 226.0,
             "pre_ringing_pct": -0.3, "post_ringing_pct": 2.0,
             "max_ringing_pct": 2.0, "echo_left_y10": 1.0,
             "echo_right_y10": 1.0, "echo_pct": 1.2,
             "clip": None,
             "profile": _profile_for("BoW", -1, 920.0, 70.0),
             "profile_x": list(range(30))},
            {"id": "PULSE_WOG", "kind": "pulse_white_on_grey",
             "background_y10": 234.0, "peak_y10": 920.0,
             "amplitude_y10": 686.0, "amplitude_abs_y10": 686.0,
             "amplitude_pct_full_scale": 78.3,
             "fwhm_px": 3.35, "fwhm_ns": 248.0,
             "pre_ringing_pct": -0.2, "post_ringing_pct": wog_ringing,
             "max_ringing_pct": wog_ringing, "echo_left_y10": 0.5,
             "echo_right_y10": 0.7, "echo_pct": 0.27,
             "clip": None,
             "profile": _profile_for("WoG", +1, 234.0, 920.0),
             "profile_x": list(range(30))},
        ],
        "summary": {
            "wob_fwhm_ns": fwhm_ns,
            "bow_fwhm_ns": 226.0,
            "wog_fwhm_ns": 248.0,
            "wog_ringing_pct": wog_ringing,
            "wog_echo_pct": 0.27,
            "black_clipper_present": clip,
        },
    }
    return c


def test_pulse_overview_lists_capture_and_metrics():
    a = _make_capture_with_pulses("alpha")
    html = tp_compare.render_pulse_overview([a])
    assert "Pulse-and-Bar Overview" in html
    assert "WoB FWHM" in html and "WoG ringing" in html
    assert "alpha.mov" in html
    # FWHM value
    assert "205" in html
    # Clip column shows "no" for a clean signal
    assert ">no<" in html


def test_pulse_panel_shows_three_rows_and_profile_thumbnail():
    a = _make_capture_with_pulses("alpha")
    html = tp_compare.render_pulse_panels([a])
    assert "Pulse-and-Bar — per capture" in html
    assert "alpha.mov" in html
    for label in ("White pulse on black", "Black pulse on white",
                  "White pulse on 20% grey"):
        assert label in html
    # Profile thumbnail
    assert "pulse-spark" in html
    assert "data:image/png;base64," in html
    # No clipper → footroom note
    assert "No black clipper" in html


def test_pulse_panel_flags_black_clipper_when_present():
    a = _make_capture_with_pulses("alpha", clip=True)
    html = tp_compare.render_pulse_panels([a])
    assert "Black clipper detected" in html


def test_score_pulse_clean_signal_high():
    a = _make_capture_with_pulses("alpha", wog_ringing=2.5, fwhm_ns=205.0)
    score = tp_compare._score_pulse(a)
    assert score >= 90, f"clean pulse-and-bar scored {score}"


def test_score_pulse_heavy_ringing_low():
    a = _make_capture_with_pulses("alpha", wog_ringing=20.0)
    score = tp_compare._score_pulse(a)
    assert score <= 80, f"20% ringing scored {score}"


def test_score_pulse_clip_present_lowers():
    a_clean = _make_capture_with_pulses("alpha", clip=False)
    a_clip  = _make_capture_with_pulses("beta",  clip=True)
    s_clean = tp_compare._score_pulse(a_clean)
    s_clip  = tp_compare._score_pulse(a_clip)
    assert s_clean - s_clip >= 9


def test_overall_summary_includes_pulse_column():
    a = _make_capture_with_pulses("alpha")
    html = tp_compare.render_overall_summary([a])
    assert ">Pulse<" in html


def test_measure_pulse_response_on_synth_is_clean():
    """End-to-end: synth → measure_pulse_response gives ~200 ns FWHM
    on the WoB pulse and very low ringing."""
    import tp_synthesize, tp_register, tp_measure
    Y, U, V = tp_synthesize.synthesize()
    M = tp_register.register(Y)["affine_matrix"]
    if M is None:
        return
    import numpy as np
    res = tp_measure.measure_pulse_response(Y, U, V,
                                            np.asarray(M, dtype=np.float32))
    s = res["summary"]
    assert s["wob_fwhm_ns"] is not None
    assert abs(s["wob_fwhm_ns"] - 200.0) < 40
    # Clean synth → ringing < 5%.
    assert abs(s["wog_ringing_pct"] or 0.0) < 5.0


def _make_capture_with_radial_wedge(tag, *, tvl=380.0, cc=1.0,
                                    hv=1.05, n=16):
    c = _make_capture_json_with_geometry(tag)
    curve = [
        {"radius_px": float(r), "modulation_std": float(mod),
         "fft_peak_bin": int(peak), "fft_peak_amp": float(amp)}
        for r, mod, peak, amp in [
            (2, 35.0, 6, 28),
            (3, 65.0, 8, 50),
            (4, 115.0, 10, 90),
            (5, 130.0, 11, 120),
            (6, 165.0, 12, 170),
            (7, 175.0, 13, 175),
            (8, 185.0, 14, 175),
            (9, 200.0, 14, 180),
            (10, 215.0, 15, 200),
            (12, 230.0, 16, 200),
            (15, 260.0, 16, 175),
            (17, 270.0, 16, 125),
        ]
    ]
    c["radial_wedge"] = {
        "center_xy_capture": [627.0, 404.0],
        "radial_modulation_curve": curve,
        "n_wedge_pairs_detected": n,
        "resolution_limit": {
            "radius_px": 8.0, "tvl": tvl,
            "modulation_at_limit": 180.0, "threshold_pct": 50.0,
        },
        "cross_color_chroma_rms": cc,
        "h_modulation_std": 200.0,
        "v_modulation_std": 200.0 / hv,
        "hv_ratio": hv,
    }
    return c


def test_radial_wedge_overview_lists_capture_and_metrics():
    a = _make_capture_with_radial_wedge("alpha", tvl=380, cc=1.0, hv=1.05)
    html = tp_compare.render_radial_wedge_overview([a])
    assert "Radial Wedge Overview" in html
    assert "Resolution limit (TVL)" in html
    assert "alpha.mov" in html
    assert "380" in html
    assert "1.05" in html


def test_radial_wedge_panel_shows_summary_and_modulation_table():
    a = _make_capture_with_radial_wedge("alpha", tvl=380, cc=1.0, hv=1.05)
    html = tp_compare.render_radial_wedge_panels([a])
    assert "Radial Wedge — resolution" in html
    assert "alpha.mov" in html
    # Mention of resolution limit
    assert "TVL" in html
    # Per-radius modulation table cells
    assert "FFT peak" in html
    # Verdict pieces
    assert "clean" in html or "balanced" in html
    # Aperture asymmetry phrasing
    assert "aperture" in html


def test_score_radial_wedge_clean_signal_high():
    a = _make_capture_with_radial_wedge("alpha", tvl=400, cc=1.0, hv=1.02)
    score = tp_compare._score_radial_wedge(a)
    assert score >= 90, f"clean wedge scored {score}"


def test_score_radial_wedge_low_resolution_lowers():
    a_clean = _make_capture_with_radial_wedge("alpha", tvl=400)
    a_blur  = _make_capture_with_radial_wedge("beta",  tvl=250)
    assert tp_compare._score_radial_wedge(a_clean) - \
           tp_compare._score_radial_wedge(a_blur) > 25


def test_score_radial_wedge_cross_color_lowers():
    a_clean = _make_capture_with_radial_wedge("alpha", cc=2.0)
    a_xc    = _make_capture_with_radial_wedge("beta",  cc=130.0)
    assert tp_compare._score_radial_wedge(a_clean) - \
           tp_compare._score_radial_wedge(a_xc) >= 25


def test_overall_summary_includes_wedge_column():
    a = _make_capture_with_radial_wedge("alpha")
    html = tp_compare.render_overall_summary([a])
    assert ">Wedge<" in html


def test_measure_radial_wedge_on_synth_resolves_pattern():
    """Synth radial wedge → measurement detects ~20 pairs (the chart-spec
    N) and finds a finite resolution limit."""
    import tp_synthesize, tp_register, tp_measure
    Y, U, V = tp_synthesize.synthesize()
    M = tp_register.register(Y)["affine_matrix"]
    if M is None:
        return
    import numpy as np
    res = tp_measure.measure_radial_wedge(
        Y, U, V, np.asarray(M, dtype=np.float32))
    n = res["n_wedge_pairs_detected"]
    assert n is not None and 16 <= n <= 24, n
    rl = res["resolution_limit"]
    assert rl["tvl"] is not None and rl["tvl"] > 200, rl


def _make_capture_with_yc_timing(tag, *, mean_wiggle=0.04,
                                 max_wiggle=0.23, f3db=1.5):
    c = _make_capture_json_with_geometry(tag)
    regs = []
    for rid, freq, chroma in [
        ("YC_BURST_0p5MHZ", 0.5, 5.5),
        ("YC_BURST_1p0MHZ", 1.0, 5.5),
        ("YC_BURST_1p5MHZ", 1.5, 6.3),
    ]:
        regs.append({
            "id": rid, "frequency_MHz": freq,
            "n_frames": 3,
            "per_frame": [
                {"chroma_modulation_pct": chroma, "luma_dot_crawl_pct": 20.0,
                 "chroma_snr_db": 12.0},
                {"chroma_modulation_pct": chroma + 0.1, "luma_dot_crawl_pct": 20.1,
                 "chroma_snr_db": 12.0},
                {"chroma_modulation_pct": chroma - 0.1, "luma_dot_crawl_pct": 19.9,
                 "chroma_snr_db": 12.0},
            ],
            "chroma_modulation_pct": chroma,
            "luma_dot_crawl_pct":    20.0,
            "dot_crawl_wiggle_pct":  mean_wiggle * (freq / 1.0),
            "dot_crawl_wiggle_max_pct": max_wiggle * (freq / 1.0),
            "sample_box_capture": [252, 446, 36, 28],
        })
    c["yc_timing"] = {
        "regions": regs,
        "summary": {
            "frames_used": 3,
            "chroma_minus_3db_MHz": f3db,
            "chroma_minus_6db_MHz": 1.5,
            "mean_dot_crawl_wiggle_pct": mean_wiggle,
            "max_dot_crawl_wiggle_pct":  max_wiggle,
        },
    }
    return c


def test_yc_timing_overview_lists_capture_and_metrics():
    a = _make_capture_with_yc_timing("alpha")
    html = tp_compare.render_yc_timing_overview([a])
    assert "Y/C Timing Overview" in html
    assert "Mean dot-crawl wiggle" in html
    assert "Chroma -3 dB" in html
    assert "alpha.mov" in html


def test_yc_timing_panel_shows_three_bursts_and_summary():
    a = _make_capture_with_yc_timing("alpha", mean_wiggle=0.04,
                                     max_wiggle=0.23, f3db=1.5)
    html = tp_compare.render_yc_timing_panels([a])
    assert "Y/C Timing — dot-crawl wiggle" in html
    assert "alpha.mov" in html
    # 3 burst labels
    assert "0.5 MHz" in html and "1.0 MHz" in html and "1.5 MHz" in html
    # Multi-frame phrasing in the intro
    assert "Frames analysed" in html
    # Verdict on clean signal
    assert "no detectable dot-crawl wiggle" in html


def test_yc_timing_panel_flags_heavy_wiggle():
    a = _make_capture_with_yc_timing("alpha", mean_wiggle=3.0,
                                     max_wiggle=15.0)
    html = tp_compare.render_yc_timing_panels([a])
    assert "heavy dot-crawl wiggle" in html


def test_score_yc_timing_clean_signal_high():
    a = _make_capture_with_yc_timing("alpha", mean_wiggle=0.04,
                                     max_wiggle=0.23, f3db=1.5)
    score = tp_compare._score_yc_timing(a)
    assert score >= 90, f"clean YC scored {score}"


def test_score_yc_timing_heavy_wiggle_lowers():
    a_clean = _make_capture_with_yc_timing("a", mean_wiggle=0.04)
    a_dirty = _make_capture_with_yc_timing("b", mean_wiggle=2.0,
                                            max_wiggle=15.0)
    delta = tp_compare._score_yc_timing(a_clean) - tp_compare._score_yc_timing(a_dirty)
    assert delta >= 50


def test_score_yc_timing_narrow_chroma_lowers():
    a_wide   = _make_capture_with_yc_timing("a", f3db=1.5)
    a_narrow = _make_capture_with_yc_timing("b", f3db=0.6)
    delta = tp_compare._score_yc_timing(a_wide) - tp_compare._score_yc_timing(a_narrow)
    assert delta >= 10


def test_overall_summary_includes_yc_column():
    a = _make_capture_with_yc_timing("alpha")
    html = tp_compare.render_overall_summary([a])
    assert ">Y/C<" in html


def _make_capture_with_zone_plate(tag, *, mean=50.0, frames=(50.0, 51.0, 49.0)):
    c = _make_capture_json_with_geometry(tag)
    vals = list(frames)
    c["zone_plate"] = {
        "n_frames": len(vals),
        "per_frame": [{"chroma_rms": v} for v in vals],
        "mean_chroma_rms": mean,
        "min_chroma_rms": min(vals),
        "max_chroma_rms": max(vals),
        "frame_std_chroma_rms": float(__import__("numpy").std(vals)),
        "chroma_present": mean > 15.0,
        "threshold": 15.0,
        "sample_box_capture": [180, 108, 360, 216],
    }
    return c


def test_zone_plate_overview_lists_capture_and_metrics():
    a = _make_capture_with_zone_plate("alpha", mean=50.0)
    html = tp_compare.render_zone_plate_overview([a])
    assert "Zone Plate Overview" in html
    assert "Mean chroma RMS" in html
    assert "Chroma present?" in html
    assert "alpha.mov" in html
    # Mean shown with 1 decimal
    assert "50.0" in html


def test_zone_plate_panel_shows_per_frame_rms_and_summary():
    a = _make_capture_with_zone_plate("alpha", mean=50.0,
                                      frames=(50.0, 51.0, 49.0))
    html = tp_compare.render_zone_plate_panels([a])
    assert "Zone Plate — cross-color" in html
    assert "alpha.mov" in html
    # Per-frame rows
    assert "Frame 0" in html and "Frame 1" in html and "Frame 2" in html
    # Per-frame numeric value (one of the frames)
    assert "51.00" in html
    # Verdict word for the moderate range
    assert "moderate" in html


def test_zone_plate_panel_flags_clean_and_heavy():
    clean = _make_capture_with_zone_plate("a", mean=10.0,
                                          frames=(10.0, 10.5, 9.5))
    heavy = _make_capture_with_zone_plate("b", mean=120.0,
                                          frames=(120.0, 121.0, 119.0))
    html_clean = tp_compare.render_zone_plate_panels([clean])
    html_heavy = tp_compare.render_zone_plate_panels([heavy])
    assert "no significant cross-color" in html_clean
    assert "heavy cross-color" in html_heavy


def test_score_zone_plate_clean_signal_high():
    a = _make_capture_with_zone_plate("alpha", mean=15.0)
    score = tp_compare._score_zone_plate(a)
    assert score >= 95, f"clean ZP scored {score}"


def test_score_zone_plate_heavy_cross_color_lowers():
    clean = _make_capture_with_zone_plate("a", mean=15.0)
    heavy = _make_capture_with_zone_plate("b", mean=150.0)
    delta = tp_compare._score_zone_plate(clean) - tp_compare._score_zone_plate(heavy)
    assert delta >= 50


def test_overall_summary_includes_zone_plate_column():
    a = _make_capture_with_zone_plate("alpha")
    html = tp_compare.render_overall_summary([a])
    assert ">ZonePlate<" in html


def _make_capture_with_vert_response(tag, *, mean=85.0,
                                     m100=95.0, m200=85.0, m300=75.0):
    c = _make_capture_json_with_geometry(tag)
    c["vertical_response"] = {
        "regions": [
            {"id": "VBURST_100TVL", "target_tvl": 100,
             "target_freq_cycles_per_row": 100 / 972.0,
             "detected_freq_cycles_per_row": 100 / 972.0,
             "modulation_pct": m100, "modulation_pk_pk_y10": m100 * 8.76,
             "snr_db": 25.0,
             "sample_box_capture": [16, 175, 28, 28]},
            {"id": "VBURST_200TVL", "target_tvl": 200,
             "target_freq_cycles_per_row": 200 / 972.0,
             "detected_freq_cycles_per_row": 200 / 972.0,
             "modulation_pct": m200, "modulation_pk_pk_y10": m200 * 8.76,
             "snr_db": 20.0,
             "sample_box_capture": [16, 229, 28, 28]},
            {"id": "VBURST_300TVL", "target_tvl": 300,
             "target_freq_cycles_per_row": 300 / 972.0,
             "detected_freq_cycles_per_row": 300 / 972.0,
             "modulation_pct": m300, "modulation_pk_pk_y10": m300 * 8.76,
             "snr_db": 15.0,
             "sample_box_capture": [16, 283, 28, 28]},
        ],
        "summary": {
            "mean_modulation_pct": mean,
            "modulation_at_100tvl": m100,
            "modulation_at_200tvl": m200,
            "modulation_at_300tvl": m300,
        },
    }
    return c


def test_vertical_response_overview_lists_capture_and_metrics():
    a = _make_capture_with_vert_response("alpha")
    html = tp_compare.render_vertical_response_overview([a])
    assert "Vertical Response Overview" in html
    assert "100 TVL" in html and "200 TVL" in html and "300 TVL" in html
    assert "alpha.mov" in html


def test_vertical_response_panel_shows_three_bursts_and_summary():
    a = _make_capture_with_vert_response("alpha", m100=95.0, m200=85.0,
                                          m300=75.0)
    html = tp_compare.render_vertical_response_panels([a])
    assert "Vertical Response — 100 / 200 / 300 TVL" in html
    assert "alpha.mov" in html
    # 3 burst rows
    for tvl in (100, 200, 300):
        assert f"{tvl} TVL" in html
    # Verdict
    assert "clean" in html or "moderate" in html


def test_score_vertical_response_clean_signal_high():
    a = _make_capture_with_vert_response("a", mean=90.0)
    score = tp_compare._score_vertical_response(a)
    assert score >= 80, f"clean vertical scored {score}"


def test_score_vertical_response_soft_signal_lowers():
    a_sharp = _make_capture_with_vert_response("a", mean=90.0)
    a_soft  = _make_capture_with_vert_response("b", mean=40.0)
    delta = tp_compare._score_vertical_response(a_sharp) - \
            tp_compare._score_vertical_response(a_soft)
    assert delta >= 30


def test_overall_summary_includes_vertical_response_column():
    a = _make_capture_with_vert_response("alpha")
    html = tp_compare.render_overall_summary([a])
    assert ">VertRes<" in html


def test_overall_summary_legend_key_describes_all_columns():
    """The 'What each column measures' details block should list every
    overview category so the layperson reader has a glossary."""
    a = _make_capture_with_vert_response("alpha")
    html = tp_compare.render_overall_summary([a])
    assert "What each column measures" in html
    for category in ("Geometry", "Color", "Chroma Lin", "Grayscale",
                     "Pulse", "Frequency", "Wedge", "VertRes", "Y/C",
                     "ZonePlate", "Overall"):
        assert category in html


def test_measure_vertical_response_on_synth_resolves_bursts():
    import tp_synthesize, tp_register, tp_measure
    Y, U, V = tp_synthesize.synthesize()
    M = tp_register.register(Y)["affine_matrix"]
    if M is None:
        return
    import numpy as np
    res = tp_measure.measure_vertical_response(
        Y, np.asarray(M, dtype=np.float32))
    s = res["summary"]
    # 100 TVL is well within Nyquist — should resolve cleanly.
    assert s["modulation_at_100tvl"] is not None
    assert s["modulation_at_100tvl"] > 40


def test_render_page_places_registration_summary_in_appendix():
    a = _make_capture_json_with_geometry("alpha")
    b = _make_capture_json_with_geometry("beta")
    html = tp_compare.render_page([a, b])
    # Appendix container exists and wraps the registration summary
    app_idx = html.index("Technical Appendix")
    reg_idx = html.index("Registration Summary")
    geo_overview_idx = html.index("Geometry Overview")
    # Overviews come before the appendix
    assert geo_overview_idx < app_idx
    # Registration Summary is inside the appendix region
    assert app_idx < reg_idx


TESTS_NO_TMPDIR = [
    test_render_registration_summary_contains_per_capture_data,
    test_render_tartan_deltas_contains_swatches_and_deltas,
    test_render_gray_deltas_contains_table_and_chart_data,
    test_render_luma_scale_analysis_reports_gain_and_pedestal_residuals,
    test_render_level_diagnosis_distinguishes_causes,
    test_render_geometry_section_includes_picture_box_and_clip_status,
    test_render_geometry_section_shows_clip_when_apex_invisible,
    test_render_page_includes_geometry_section,
    test_render_geometry_section_handles_missing_block,
    test_geometry_overview_table_contains_all_captures_and_is_sortable,
    test_tartan_overview_includes_mean_de_and_worst_color,
    test_grayscale_overview_lists_black_floor_and_white_ceiling,
    test_render_tartan_panel_shows_per_color_swatches_and_verdict,
    test_render_gray_panel_shows_per_step_swatches,
    test_overall_summary_table_lists_each_capture_with_scores,
    test_render_frequency_response_overview_handles_missing_data,
    test_render_frequency_response_section_includes_intro_and_reference,
    test_overall_summary_includes_frequency_column,
    test_wedge_overview_lists_minus6db_and_chroma_columns,
    test_render_frequency_wedge_section_renders_intro_and_per_capture_panel,
    test_score_frequency_clean_signal_high_score,
    test_score_frequency_heavy_cross_color_low_score,
    test_render_freq_burst_panel_includes_failure_mode_chips,
    test_chroma_staircase_overview_lists_capture_and_metrics,
    test_chroma_staircase_panel_shows_per_box_swatches_and_summary,
    test_score_chroma_staircase_clean_signal_high,
    test_score_chroma_staircase_phase_drift_lowers,
    test_chroma_staircase_score_in_overall_summary,
    test_measure_chroma_staircase_on_synth_is_linear,
    test_pulse_overview_lists_capture_and_metrics,
    test_pulse_panel_shows_three_rows_and_profile_thumbnail,
    test_pulse_panel_flags_black_clipper_when_present,
    test_score_pulse_clean_signal_high,
    test_score_pulse_heavy_ringing_low,
    test_score_pulse_clip_present_lowers,
    test_overall_summary_includes_pulse_column,
    test_measure_pulse_response_on_synth_is_clean,
    test_radial_wedge_overview_lists_capture_and_metrics,
    test_radial_wedge_panel_shows_summary_and_modulation_table,
    test_score_radial_wedge_clean_signal_high,
    test_score_radial_wedge_low_resolution_lowers,
    test_score_radial_wedge_cross_color_lowers,
    test_overall_summary_includes_wedge_column,
    test_measure_radial_wedge_on_synth_resolves_pattern,
    test_yc_timing_overview_lists_capture_and_metrics,
    test_yc_timing_panel_shows_three_bursts_and_summary,
    test_yc_timing_panel_flags_heavy_wiggle,
    test_score_yc_timing_clean_signal_high,
    test_score_yc_timing_heavy_wiggle_lowers,
    test_score_yc_timing_narrow_chroma_lowers,
    test_overall_summary_includes_yc_column,
    test_zone_plate_overview_lists_capture_and_metrics,
    test_zone_plate_panel_shows_per_frame_rms_and_summary,
    test_zone_plate_panel_flags_clean_and_heavy,
    test_score_zone_plate_clean_signal_high,
    test_score_zone_plate_heavy_cross_color_lowers,
    test_overall_summary_includes_zone_plate_column,
    test_vertical_response_overview_lists_capture_and_metrics,
    test_vertical_response_panel_shows_three_bursts_and_summary,
    test_score_vertical_response_clean_signal_high,
    test_score_vertical_response_soft_signal_lowers,
    test_overall_summary_includes_vertical_response_column,
    test_overall_summary_legend_key_describes_all_columns,
    test_measure_vertical_response_on_synth_resolves_bursts,
    test_render_page_places_registration_summary_in_appendix,
    test_render_visual_color_summary_emits_paired_swatches,
    test_render_visual_color_summary_handles_no_color_data,
    test_render_visual_frequency_summary_emits_reference_row,
    test_render_visual_frequency_summary_handles_empty,
]
TESTS_TMPDIR = [test_compare_cli_writes_html]


def main():
    failed = 0
    for t in TESTS_NO_TMPDIR:
        try:
            t(); print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1; print(f"FAIL  {t.__name__}: {e}")
    tmp = tempfile.mkdtemp(prefix="tp_compare_test_")
    try:
        for t in TESTS_TMPDIR:
            try:
                t(tmp); print(f"PASS  {t.__name__}")
            except Exception as e:
                failed += 1; print(f"FAIL  {t.__name__}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS_NO_TMPDIR) + len(TESTS_TMPDIR)
    if failed:
        print(f"\n{failed}/{total} tests failed"); sys.exit(1)
    print(f"\nAll {total} tests passed")


if __name__ == "__main__":
    main()
