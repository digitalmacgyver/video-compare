#!/usr/bin/env python3
"""Tests for tp_artifacts: the Y/C separation measurements (measure_yc)."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import tp_artifacts
import tp_chart
import tp_classify
import tp_fixtures
import tp_freq
import tp_synthesize

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
SPAN = 876.0


def _box(region_id):
    return tp_artifacts._box_of(region_id)


def _frames(n=1):
    return [tuple(p.copy() for p in tp_synthesize.synthesize(720, 486))
            for _ in range(n)]


def _yc(frames, raster=None, span=SPAN, chroma_gain=None, variant="standard"):
    res = tp_freq.measure_resolution(frames, IDENTITY, raster, 1.0, span)
    return tp_artifacts.measure_yc(frames, IDENTITY, raster, span, chroma_gain,
                                   res, variant)


def _raster(y0=0.0, y1=485.0):
    return {"valid_box": {"x0": 0.0, "x1": 719.0, "y0": y0, "y1": y1},
            "px_lost": {"left": 0, "right": 0},
            "lines_lost": {"top": int(y0), "bottom": int(485 - y1)}}


def test_ideal_chart_has_no_decoder_artefacts():
    yc = _yc(_frames())
    xc, loss, xl = yc["cross_color"], yc["luma_loss"], yc["cross_luma"]
    assert yc["applicable"]
    assert len(xc["regions"]) == 8
    assert all(r["status"] == "ok" and r["chroma_pct"] < 0.1 for r in xc["regions"])
    assert xc["floor_pct"] < 0.1
    assert abs(loss["diagonal_300tvl_db"]) < 0.2 and abs(loss["diagonal_400tvl_db"]) < 0.2
    assert abs(loss["burst_3p58_db"]) < 0.2
    assert loss["notch_depth_db"] < 0.2
    assert xl["flat_color_pct"] < 0.2 and xl["hanging_dots_pct"] < 0.2
    # the synthesized chart has no zone plate: say so, do not report zero
    assert xc["zone_plate"]["status"] == "not_found"
    assert xc["moving_pct"] is None


def test_cross_colour_is_a_percentage_of_a_full_colour():
    """A constant chroma offset of (120, 90) codes is 150 codes of
    colour: 33.5% of a 100% colour."""
    frames = _frames()
    _, U, V = frames[0]
    tp_fixtures.inject_chroma_offset(U, V, _box("BURST_400TVL_DIAG"), 120, 90)
    yc = _yc(frames)
    xc = yc["cross_color"]
    assert abs(xc["static_diagonal_pct"] - 150 / 448 * 100) < 0.5, xc["static_diagonal_pct"]
    assert xc["static_diagonal_region"] == "400 TVL diagonal burst"
    assert xc["static_vertical_pct"] < 0.1
    # a capture with 20% excess chroma gain renders the same colour 20% larger
    yc = _yc(frames, chroma_gain=1.2)
    assert abs(yc["cross_color"]["static_diagonal_pct"] - 150 / 448 / 1.2 * 100) < 0.5
    # the vertical-stripe bursts are separate
    frames = _frames()
    tp_fixtures.inject_chroma_offset(frames[0][1], frames[0][2], _box("BURST_3p58"), 60, 0)
    xc = _yc(frames)["cross_color"]
    assert abs(xc["static_vertical_pct"] - 60 / 448 * 100) < 0.5
    assert xc["static_vertical_region"] == "3.58 MHz burst"
    assert xc["static_diagonal_pct"] < 0.1


def test_luma_lost_on_the_diagonal_bursts():
    frames = _frames()
    Y = frames[0][0]
    xl, yt, xr, yb = next(r for r in tp_chart.BURST_REGIONS
                          if r["id"] == "BURST_300TVL_DIAG")["extent"]
    x0, x1, y0, y1 = int(xl) + 1, int(xr), int(yt) + 1, int(yb)
    win = Y[y0:y1, x0:x1].astype(np.float64)
    Y[y0:y1, x0:x1] = np.rint(502 + 0.25 * (win - 502)).astype(Y.dtype)
    loss = _yc(frames)["luma_loss"]
    assert abs(loss["diagonal_300tvl_db"] - 20 * math.log10(0.25)) < 0.3, loss
    assert abs(loss["diagonal_400tvl_db"]) < 0.2
    assert abs(loss["worst_diagonal_db"] - loss["diagonal_300tvl_db"]) < 1e-9


def test_notch_in_the_wedge_is_found():
    """A luma notch at the subcarrier: the 3.58 MHz burst (many cycles)
    shows its full depth; the five-cycle fan shows a shallower dip in the
    right place."""
    frames = _frames()
    Y = frames[0][0]
    spec = np.fft.rfft(Y.astype(np.float64), axis=1)
    f = np.fft.rfftfreq(Y.shape[1], d=1.0 / tp_chart.NTSC_SAMPLE_RATE_MHZ)
    spec *= 1.0 - 0.8 * np.exp(-((f - 3.58) / 0.45) ** 2)
    frames[0] = (np.clip(np.rint(np.fft.irfft(spec, Y.shape[1], axis=1)), 0, 1023)
                 .astype(Y.dtype), frames[0][1], frames[0][2])
    loss = _yc(frames)["luma_loss"]
    assert abs(loss["burst_3p58_db"] - 20 * math.log10(0.2)) < 1.5, loss
    assert loss["notch_depth_db"] > 6.0, loss
    assert abs(loss["notch_mhz"] - 3.58) < 0.2, loss


def test_subcarrier_in_luma_flat_colour_and_edges():
    amp = 30.0                                   # codes; 60 peak to peak
    want = 2 * amp / SPAN * 100.0
    frames = _frames(2)
    for i, (Y, _, _) in enumerate(frames):       # dot crawl inverts every frame
        tp_fixtures.inject_subcarrier_luma(Y, _box("XL_RED_INTERIOR"), amp,
                                           phase=math.pi * i)
    xl = _yc(frames)["cross_luma"]
    assert abs(xl["flat_color_pct"] - want) < 0.4, xl
    assert xl["hanging_dots_pct"] < 0.5
    assert xl["floor_pct"] < 0.1

    # Hanging dots sit on the two lines either side of the colour edge.
    frames = _frames(2)
    x, y, w, h = _box("HD_RED_TOP")
    for i, (Y, _, _) in enumerate(frames):
        tp_fixtures.inject_subcarrier_luma(Y, (x, 439, w, 2), amp, phase=math.pi * i)
    xl = _yc(frames)["cross_luma"]
    assert abs(xl["hanging_dots_pct"] - want) < 0.4, xl
    assert xl["flat_color_pct"] < 0.5


def test_moving_zone_plate_is_followed():
    frames = _frames(3)
    centres = [200.0, 204.0, 208.0]
    for (Y, U, V), cy in zip(frames, centres):
        tp_fixtures.draw_zone_plate(Y, cy)
        tp_fixtures.inject_chroma_offset(U, V, (188, int(cy) - 70, 164, 140), 80, 60)
    xc = _yc(frames)["cross_color"]
    zp = xc["zone_plate"]
    assert zp["status"] == "ok" and zp["moving"]
    assert abs(zp["travel_lines"] - 8.0) < 1.0, zp
    for got, want in zip(zp["center_y"], centres):
        assert abs(got - want) < 1.0, (got, want)
    assert abs(xc["moving_pct"] - 100 / 448 * 100) < 2.0, xc["moving_pct"]

    # A plate that does not move is not evidence about motion.
    frames = _frames(3)
    for Y, U, V in frames:
        tp_fixtures.draw_zone_plate(Y, 240.0)
        tp_fixtures.inject_chroma_offset(U, V, (188, 170, 164, 140), 80, 60)
    xc = _yc(frames)["cross_color"]
    assert xc["zone_plate"]["moving"] is False and xc["moving_pct"] is None
    assert abs(xc["zone_plate"]["chroma_pct"] - 100 / 448 * 100) < 2.0


def test_levels_do_not_change_the_percentages():
    frames = _frames(2)
    for i, (Y, U, V) in enumerate(frames):
        tp_fixtures.inject_chroma_offset(U, V, _box("BURST_300TVL_DIAG"), 100, 0)
        tp_fixtures.inject_subcarrier_luma(Y, _box("XL_RED_INTERIOR"), 30.0,
                                           phase=math.pi * i)
    ref = _yc(frames)
    dim = [(np.rint(64 + 0.8 * (Y.astype(np.float64) - 64)).astype(Y.dtype),
            np.rint(512 + 0.9 * (U.astype(np.float64) - 512)).astype(U.dtype),
            np.rint(512 + 0.9 * (V.astype(np.float64) - 512)).astype(V.dtype))
           for Y, U, V in frames]
    yc = _yc(dim, span=0.8 * SPAN, chroma_gain=0.9)
    assert abs(yc["cross_color"]["static_diagonal_pct"]
               - ref["cross_color"]["static_diagonal_pct"]) < 0.5
    assert abs(yc["cross_luma"]["flat_color_pct"]
               - ref["cross_luma"]["flat_color_pct"]) < 0.3
    assert abs(yc["luma_loss"]["diagonal_400tvl_db"]) < 0.2


def test_regions_out_of_picture_are_not_measured():
    yc = _yc(_frames(), raster=_raster(y0=110.0))        # row 2 is gone
    xc = yc["cross_color"]
    by = {r["key"]: r for r in xc["regions"]}
    assert by["diagonal_300tvl"]["status"] == "out_of_frame"
    assert by["diagonal_300tvl"]["chroma_pct"] is None
    assert xc["static_diagonal_pct"] is None
    assert by["burst_4p22"]["status"] == "ok"            # row 8 survives
    assert yc["luma_loss"]["worst_diagonal_db"] is None
    out = tp_classify.classify_yc(yc)                    # and nothing breaks
    assert out["decoder_class"] in tp_classify.LABELS


def test_dvd_source_is_not_applicable():
    frames = [tp_synthesize.synthesize(720, 486, variant="dvd")]
    yc = _yc(frames, variant="dvd")
    assert yc["applicable"] is False and "component" in yc["reason"]
    assert yc["cross_color"]["static_diagonal_pct"] < 0.1      # still measured
    out = tp_classify.classify_yc(yc)
    assert out["decoder_class"] == "not_applicable"


TESTS = [
    test_ideal_chart_has_no_decoder_artefacts,
    test_cross_colour_is_a_percentage_of_a_full_colour,
    test_luma_lost_on_the_diagonal_bursts,
    test_notch_in_the_wedge_is_found,
    test_subcarrier_in_luma_flat_colour_and_edges,
    test_moving_zone_plate_is_followed,
    test_levels_do_not_change_the_percentages,
    test_regions_out_of_picture_are_not_measured,
    test_dvd_source_is_not_applicable,
]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {str(e)[:500]}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
