#!/usr/bin/env python3
"""Tests for tp_levels (levels, clipping, normalisation) and tp_tolerances."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import tp_chart
import tp_fixtures
import tp_levels
import tp_measure
import tp_synthesize
import tp_tolerances


def _analyse(Y, U, V):
    Yc, Uc, Vc, loc, _ = tp_measure.locate_and_place(Y, U, V)
    assert loc["quality_flag"] in ("ok", "degraded"), loc["quality_reason"]
    frames = [(Yc, Uc, Vc)]
    M, ra = loc["affine_matrix"], loc["raster"]
    colour_patches = [tp_measure.sample_patch(frames, r, M, ra)
                      for r in tp_chart.TARTAN_REGIONS + tp_chart.TARTAN_REGIONS_RIGHT]
    gray_patches = [tp_measure.sample_patch(frames, r, M, ra)
                    for r in tp_chart.GRAY_REGIONS + tp_chart.GRAY_REGIONS_RIGHT]
    colors = tp_measure.combine_colors(colour_patches)
    grays = tp_measure.combine_gray_levels(gray_patches)
    return tp_levels.analyse(frames, M, ra, colors, grays, loc["chart_variant"])


def _levels(**kw):
    Y, U, V, truth = tp_fixtures.simulate_capture(**kw)
    return _analyse(Y, U, V), truth


def _verdicts(lv):
    return {k: v["verdict"] for k, v in lv["clipping"].items()}


# ---------------------------------------------------------------------
# as delivered
# ---------------------------------------------------------------------

def test_ideal_chart_has_unity_levels_and_no_alerts():
    lv, _ = _levels()
    l, c = lv["luma"], lv["chroma"]
    assert abs(l["gain_pct"]) < 0.2, l["gain_pct"]
    assert abs(l["black_ire"]) < 0.1, l["black_ire"]
    assert abs(l["white_code"] - 940) < 2
    assert l["linearity_max_pct"] < 0.2
    assert not l["setup_retained"]
    assert abs(c["gain_pct"]) < 0.3 and abs(c["hue_deg"]) < 0.2, c
    assert _verdicts(lv) == {"white": "none", "black": "none", "chroma": "none"}
    assert lv["alerts"] == [] and lv["headroom_notes"] == []
    assert lv["risk_direction"] == []
    assert all(p["status"] == "ok" for p in lv["points"]), \
        [(p["id"], p["status"]) for p in lv["points"]]
    assert len(lv["points"]) == 13          # 4 greys + 9 level references
    assert max(n["vector_error_pct"] for n in lv["colors_normalised"]) < 0.3


def test_low_gain_is_an_error_but_not_clipping():
    """A dim capture (like snellld) loses nothing."""
    lv, _ = _levels(luma_gain=0.90)
    l = lv["luma"]
    assert abs(l["gain_pct"] + 10.0) < 0.3, l["gain_pct"]
    assert abs(l["black_ire"]) < 0.2
    assert _verdicts(lv)["white"] == "none" and _verdicts(lv)["black"] == "none"
    assert lv["alerts"] == [] and lv["headroom_notes"] == []
    assert tp_tolerances.grade("luma_gain_pct", l["gain_pct"]) == "bad"
    # more room above white than a unity-gain pipeline, not less
    assert lv["clipping"]["white"]["max_source_pct"] > 115.0


def test_excess_gain_without_clipping_reports_headroom_only():
    """The user's example: 5% gain clips nothing on a chart that peaks at
    100%, but anything above 100/1.05 of the recordable range would go."""
    lv, _ = _levels(luma_gain=1.05)
    w = lv["clipping"]["white"]
    assert w["verdict"] == "none" and w["alert"] is None
    assert lv["alerts"] == []
    assert not w["ceiling_observed"] and w["ceiling_code"] == 1019.0
    assert abs(w["max_source_pct"] - (1019 - 64) / (1.05 * 876) * 100) < 0.4
    assert abs(w["recordable_range_kept_pct"] - 100 / 1.05) < 0.4, w
    assert w["headroom_note"] and "95." in w["headroom_note"], w["headroom_note"]
    assert lv["headroom_notes"] == [w["headroom_note"]]
    assert lv["risk_direction"] == ["white"]


def test_setup_retained_is_named():
    lv, _ = _levels(setup_retained=True)
    l = lv["luma"]
    assert l["setup_retained"]
    assert abs(l["black_ire"] - 7.5) < 0.3, l["black_ire"]
    assert abs(l["gain_pct"] + 7.5) < 0.3
    assert any("setup" in a and "not removed" in a for a in lv["alerts"]), lv["alerts"]
    assert tp_tolerances.grade("black_level_ire", l["black_ire"]) == "bad"
    # setup alone lands white on 940: nothing is clipped
    assert _verdicts(lv)["white"] == "none"


# ---------------------------------------------------------------------
# clipping
# ---------------------------------------------------------------------

def test_white_clipping_like_es35v():
    """Setup retained, near-unity gain, hard clip at 940."""
    lv, truth = _levels(setup_retained=True, luma_gain=1.045, clip_high=940)
    l, w = lv["luma"], lv["clipping"]["white"]
    gain = 0.925 * 1.045
    white = 64 + gain * 876 + 0.075 * 876 * 1.045
    # the fit ignores the clipped end
    assert abs(l["gain"] - gain) < 0.004, l["gain"]
    assert abs(l["white_code"] - white) < 3, l["white_code"]
    assert w["verdict"] == "clipping"
    assert w["pair_ratio"] < 0.5
    assert w["ceiling_observed"] and abs(w["ceiling_code"] - 940) < 1
    lost = (white - 940) / (gain * 876) * 100
    assert abs(w["range_lost_pct"] - lost) < 0.5, (w["range_lost_pct"], lost)
    assert abs(w["max_source_pct"] - (100 - lost)) < 0.5
    assert "white is clipped at code 940" in w["alert"]
    assert lv["clipping"]["black"]["verdict"] == "none"
    assert len(lv["alerts"]) == 2            # setup, then the clip


def test_black_clipping():
    lv, _ = _levels(luma_offset=-40, clip_low=64)
    b = lv["clipping"]["black"]
    assert abs(lv["luma"]["black_code"] - 24) < 2
    assert b["verdict"] == "clipping" and b["pair_ratio"] < 0.5
    assert b["floor_observed"] and abs(b["floor_code"] - 64) < 1
    assert abs(b["min_source_pct"] - 40 / 876 * 100) < 0.4
    assert "black is clipped at code 64" in b["alert"]
    assert lv["clipping"]["white"]["verdict"] == "none"
    assert lv["risk_direction"] == ["black"]


def test_partial_compression_is_graded_between():
    lv, _ = _levels(clip_high=925)
    w = lv["clipping"]["white"]
    assert w["verdict"] == "compressed", w
    assert 0.5 < w["pair_ratio"] < 0.8
    assert "compressed" in w["alert"]
    assert tp_tolerances.CLIP_GRADE[w["verdict"]] == "warn"


def test_clipping_without_the_pluge_falls_back_on_the_end_patches():
    """With the PLUGE blanked off the left, the pulse backgrounds still
    show a clipped white."""
    lv, _ = _levels(setup_retained=True, luma_gain=1.045, clip_high=940,
                    blank_left=176)
    by = {p["id"]: p for p in lv["points"]}
    assert by["PLUGE_WHITE_INNER"]["measured_y10"] is None
    assert by["PLUGE_WHITE_INNER"]["status"] == "out_of_frame"
    assert by["PLUGE_WHITE_INNER"]["reasons"]
    w = lv["clipping"]["white"]
    assert w["pair_ratio"] is None
    assert w["verdict"] == "clipping" and w["shortfall_pct"] > 3.0


# ---------------------------------------------------------------------
# chroma
# ---------------------------------------------------------------------

def test_chroma_gain_and_hue_are_recovered():
    lv, _ = _levels(chroma_gain=0.85)
    assert abs(lv["chroma"]["gain_pct"] + 15.0) < 0.5, lv["chroma"]["gain_pct"]
    assert abs(lv["chroma"]["hue_deg"]) < 0.3
    assert lv["clipping"]["chroma"]["verdict"] == "none"
    assert tp_tolerances.grade("chroma_gain_pct", lv["chroma"]["gain_pct"]) == "bad"

    Y, U, V, _ = tp_fixtures.simulate_capture()
    th = math.radians(6.0)
    du, dv = U.astype(np.float64) - 512, V.astype(np.float64) - 512
    U2 = np.round(512 + du * math.cos(th) - dv * math.sin(th)).astype(U.dtype)
    V2 = np.round(512 + du * math.sin(th) + dv * math.cos(th)).astype(V.dtype)
    lv = _analyse(Y, U2, V2)
    assert abs(lv["chroma"]["hue_deg"] - 6.0) < 0.3, lv["chroma"]["hue_deg"]
    assert abs(lv["chroma"]["gain_pct"]) < 0.5
    assert tp_tolerances.grade("hue_deg", lv["chroma"]["hue_deg"]) == "bad"
    # with the rotation taken out the colours are right
    assert max(n["vector_error_pct"] for n in lv["colors_normalised"]) < 0.5


def test_chroma_clipping_like_dvsc():
    """30% excess chroma gain with U and V limited to 64..960."""
    lv, _ = _levels(chroma_gain=1.30, chroma_clip=(64, 960))
    c, k = lv["chroma"], lv["clipping"]["chroma"]
    assert abs(c["gain_pct"] - 30.0) < 1.5, c["gain_pct"]   # true gain, not the clipped one
    assert k["verdict"] == "clipping"
    clipped = {(x["id"], x["plane"]) for x in k["clipped_components"]}
    assert ("RED_100", "V") in clipped, clipped
    assert abs(k["max_saturation_pct"] - 100 / 1.30) < 2.0, k["max_saturation_pct"]
    assert "chroma is clipped at code 960" in k["alert"] and "RED_100" in k["alert"]
    assert c["limits"]["v"]["high"]["evidence"] == "clipped patch"
    assert lv["alerts"] == [k["alert"]]


def test_modest_chroma_gain_is_not_called_clipping():
    lv, _ = _levels(chroma_gain=1.08)
    assert lv["clipping"]["chroma"]["verdict"] == "none"
    assert lv["clipping"]["chroma"]["alert"] is None


# ---------------------------------------------------------------------
# normalisation
# ---------------------------------------------------------------------

def test_normalisation_removes_the_global_level_error():
    lv, _ = _levels(luma_gain=0.90, luma_offset=20, chroma_gain=0.85)
    for n in lv["colors_normalised"]:
        assert n["vector_error_pct"] < 0.5, n
        assert abs(n["luma_error_pct"]) < 0.5, n
        assert max(abs(d) for d in n["delta_normalised_yuv10"]) < 4.0, n
    assert len(lv["colors_normalised"]) == 6


def test_levels_do_not_depend_on_picture_position_or_truncation():
    ref, _ = _levels(luma_gain=0.96, luma_offset=12, chroma_gain=1.05)
    lv, _ = _levels(luma_gain=0.96, luma_offset=12, chroma_gain=1.05,
                    shift_y=-5, shift_x=1.6, blank_bottom=4, blank_left=9)
    assert abs(lv["luma"]["gain_pct"] - ref["luma"]["gain_pct"]) < 0.15
    assert abs(lv["luma"]["black_ire"] - ref["luma"]["black_ire"]) < 0.15
    assert abs(lv["chroma"]["gain_pct"] - ref["chroma"]["gain_pct"]) < 0.4
    assert _verdicts(lv) == _verdicts(ref)


def test_noise_does_not_invent_clipping():
    lv, _ = _levels(noise_sigma=6.0)
    assert abs(lv["luma"]["gain_pct"]) < 0.4
    assert _verdicts(lv) == {"white": "none", "black": "none", "chroma": "none"}
    assert lv["alerts"] == []


def test_dvd_variant_uses_its_own_staircase():
    """The DVD chart's row-9 steps are blue, not magenta."""
    src = tp_synthesize.synthesize(720, 486, variant="dvd")
    lv, _ = _levels(source=src)
    probes = {p["id"]: p for p in lv["chroma_probes"]}
    blue = tp_chart.rgb_norm_to_yuv10(0.0, 0.0, 1.0)
    np.testing.assert_allclose(probes["MAG_100"]["ideal_yuv10"], blue, atol=0.01)
    np.testing.assert_allclose(probes["MAG_100"]["measured_yuv10"], blue, atol=2.0)
    assert lv["clipping"]["chroma"]["verdict"] == "none"
    names = [r["name"] for r in tp_chart.chroma_staircase_regions("dvd")]
    assert names == ["blue_33", "blue_67", "blue_100"], names
    assert tp_chart.chroma_staircase_regions("standard")[2]["name"] == "magenta_100"


def test_unmeasurable_levels_return_no_fit_not_garbage():
    assert tp_levels.analyse_luma([]) is None
    pts = [{"id": "G1", "pct": 20.0, "role": "mid", "ideal_y10": 239.2,
            "measured_y10": 240.0, "status": "ok", "reasons": []}]
    assert tp_levels.analyse_luma(pts) is None


# ---------------------------------------------------------------------
# catalog and tolerance table
# ---------------------------------------------------------------------

def test_level_points_are_flat_on_the_ideal_chart():
    Y, _, _ = tp_synthesize.synthesize(720, 486)
    for p in tp_chart.LUMA_LEVEL_POINTS:
        for x, y, w, h in p["boxes"]:
            win = Y[y:y + h, x:x + w].astype(np.float64)
            assert win.std() == 0.0, (p["id"], (x, y, w, h))
            assert abs(win.mean() - p["expected_y10"]) < 1.0, (p["id"], win.mean())
    roles = [p["role"] for p in tp_chart.LUMA_LEVEL_POINTS]
    for role in ("black", "near_black", "mid", "near_white", "white"):
        assert role in roles


def test_tolerance_bands():
    g = tp_tolerances.grade
    assert g("luma_gain_pct", 1.9) == "good" and g("luma_gain_pct", -1.9) == "good"
    assert g("luma_gain_pct", -3.0) == "warn" and g("luma_gain_pct", 5.1) == "bad"
    assert g("black_level_ire", 0.9) == "good" and g("black_level_ire", -2.4) == "warn"
    assert g("black_level_ire", 7.5) == "bad"
    assert g("chroma_gain_pct", 4.0) == "good" and g("chroma_gain_pct", 9.0) == "warn"
    assert g("hue_deg", -1.5) == "good" and g("hue_deg", 4.0) == "warn"
    assert g("ringing_2t_pct", 1.0) == "good" and g("ringing_2t_pct", 6.0) == "bad"
    assert g("luma_minus6db_mhz", 5.0) == "good" and g("luma_minus6db_mhz", 3.5) == "warn"
    assert g("luma_minus6db_mhz", 2.0) == "bad"
    assert g("luma_gain_pct", None) is None and g("luma_gain_pct", float("nan")) is None
    assert g("no_such_band", 1.0) is None
    for name in tp_tolerances.BANDS:
        assert tp_tolerances.describe(name)
    assert set(tp_tolerances.CLIP_GRADE) == {"none", "at_risk", "compressed", "clipping"}


TESTS = [
    test_ideal_chart_has_unity_levels_and_no_alerts,
    test_low_gain_is_an_error_but_not_clipping,
    test_excess_gain_without_clipping_reports_headroom_only,
    test_setup_retained_is_named,
    test_white_clipping_like_es35v,
    test_black_clipping,
    test_partial_compression_is_graded_between,
    test_clipping_without_the_pluge_falls_back_on_the_end_patches,
    test_chroma_gain_and_hue_are_recovered,
    test_chroma_clipping_like_dvsc,
    test_modest_chroma_gain_is_not_called_clipping,
    test_normalisation_removes_the_global_level_error,
    test_levels_do_not_depend_on_picture_position_or_truncation,
    test_noise_does_not_invent_clipping,
    test_dvd_variant_uses_its_own_staircase,
    test_unmeasurable_levels_return_no_fit_not_garbage,
    test_level_points_are_flat_on_the_ideal_chart,
    test_tolerance_bands,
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
