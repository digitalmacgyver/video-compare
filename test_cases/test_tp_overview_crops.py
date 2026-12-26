#!/usr/bin/env python3
"""Tests for tp_overview_crops: the crops of chart features the report
shows beside its tables, and the same crops from the ideal chart."""

import sys, os, json, shutil, tempfile
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import numpy as np

import tp_fixtures
import tp_measure
import tp_overview_crops as oc
import tp_report
import tp_synthesize
from test_tp_measure import _write_synthesized_prores

IDENTITY = np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
STRIPS = ("LEVELS", "CHROMA_BURSTS", "PULSES", "VERTICAL")
SINGLES = ("BURST_3p58", "BURST_300TVL_DIAG", "BURST_400TVL_DIAG", "RADIAL_WEDGE")


def _shifted(dx):
    M = IDENTITY.copy()
    M[0, 2] = dx
    return M


def test_every_crop_has_a_suffix_and_an_ideal():
    suffixes = oc.output_suffixes()
    assert set(suffixes) == set(STRIPS) | set(SINGLES)
    assert len(set(suffixes.values())) == len(suffixes)
    assert all(s.startswith("_overview_") and s.endswith(".png") for s in suffixes.values())
    ideal = oc.ideal()
    assert set(ideal) == set(suffixes)
    for key, image in ideal.items():
        assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3, key
        assert min(image.shape[:2]) > 40, (key, image.shape)


def test_scale_is_a_whole_number():
    """4x for one box, 3x for a row of three, so the report can show each
    image at its own size."""
    crops = oc._crops()
    ideal = oc.ideal()
    for key in SINGLES:
        (_, _, w, h), = crops[key][1]
        assert ideal[key].shape[:2] == (round(h) * 4, round(w) * 4), key
    for key in STRIPS:
        boxes = crops[key][1]
        assert len(boxes) == 3, key
        width = sum(round(b[2]) for b in boxes) + 2 * oc._GAP_PX
        height = max(round(b[3]) for b in boxes)
        assert ideal[key].shape[:2] == (height * 3, width * 3), (key, ideal[key].shape)


def test_ideal_crops_show_the_features():
    ideal = oc.ideal()
    gray = lambda img: img.astype(float).mean(axis=2)
    # PLUGE: a white cell, a gray cell, a black cell
    lv = gray(ideal["LEVELS"])
    third = lv.shape[1] // 3
    means = [lv[20:-20, k * third + 30:(k + 1) * third - 30].mean() for k in range(3)]
    assert means[0] > 180 and 60 < means[1] < 130 and means[2] < 60, means
    # the 100% square stands out of its 94% surround, the 0% square of its 7.5% one
    h = lv.shape[0]
    assert lv[h // 2, third // 2] > lv[12, third // 2] + 8
    assert lv[h // 2, 2 * third + third // 2] < lv[12, 2 * third + third // 2] - 8
    # color bursts are colored; the others are not
    spread = lambda img: float((img.max(axis=2).astype(int) - img.min(axis=2)).mean())
    assert spread(ideal["CHROMA_BURSTS"]) > 80
    for key in ("LEVELS", "PULSES", "VERTICAL", "BURST_3p58"):
        assert spread(ideal[key]) < 6, (key, spread(ideal[key]))
    # pulses: on gray, on black, on white, each with a line down its middle
    pu = gray(ideal["PULSES"])
    third = pu.shape[1] // 3
    backs = [pu[:, k * third + 12:k * third + 40].mean() for k in range(3)]
    assert backs[1] < 10 < backs[0] < 100 and backs[2] > 245, backs
    mid = [pu[:, k * third + third // 2 - 9:k * third + third // 2 + 9] for k in range(3)]
    assert mid[0].max() > 240 and mid[1].max() > 240 and mid[2].min() < 15
    # vertical bursts: stripes get finer from left to right
    ve = gray(ideal["VERTICAL"])
    third = ve.shape[1] // 3
    flips = [int((np.diff(np.sign(ve[:, k * third + third // 2] - 128)) != 0).sum())
             for k in range(3)]
    assert flips[0] < flips[1] < flips[2], flips


def test_crops_follow_the_picture():
    """A capture whose picture sits 2 px right gives the same crops as the
    ideal chart once its affine says so, and different ones without."""
    Y, U, V, _ = tp_fixtures.simulate_capture(shift_x=2.0)
    ideal = oc.ideal()
    placed = oc._cut(Y, U, V, _shifted(2.0))
    unplaced = oc._cut(Y, U, V, IDENTITY)
    for key in ideal:
        assert placed[key].shape == ideal[key].shape, key
        err = np.abs(placed[key].astype(int) - ideal[key]).mean()
        assert err < 1.0, (key, err)
    for key in ("BURST_3p58", "PULSES", "CHROMA_BURSTS"):
        err = np.abs(unplaced[key].astype(int) - ideal[key]).mean()
        assert err > 5.0, (key, err)


def test_boxes_off_the_frame_are_cut_short_or_left_out():
    Y, U, V = tp_synthesize.synthesize()
    ideal = oc.ideal()
    # 10 px lost on the left: the vertical bursts start at x = 6.5
    part = oc._cut(Y, U, V, _shifted(-10.0))["VERTICAL"]
    assert part.shape[0] == ideal["VERTICAL"].shape[0]
    assert part.shape[1] < ideal["VERTICAL"].shape[1]
    # everything off the frame: a small black image, not an error
    gone = oc._cut(Y, U, V, _shifted(-2000.0))
    for key, image in gone.items():
        assert image.shape == (4, 4, 3) and not image.any(), key


def test_sidecars_are_written_for_a_measured_capture():
    tmp = tempfile.mkdtemp(prefix="tp_overview_test_")
    try:
        cap = os.path.join(tmp, "ideal.mov")
        _write_synthesized_prores(cap, 720, 486, frames=3)
        path = os.path.join(tmp, "ideal_stage2.json")
        with open(path, "w") as f:
            json.dump(tp_measure.measure(cap, 0), f, default=float)
        written = tp_report.write_sidecars(cap, path, 0)
        stem = os.path.join(tmp, "ideal")
        assert sorted(written) == sorted(stem + s for s in tp_report.sidecar_suffixes())
        assert all(os.path.getsize(p) > 100 for p in written)
        for key in STRIPS:
            assert stem + oc.output_suffixes()[key] in written, key
        # the capture is the ideal chart through a codec: its crops match
        crops = oc.build(cap, path, 0)
        ideal = oc.ideal()
        for key in STRIPS:
            assert crops[key].shape == ideal[key].shape, key
            err = np.abs(crops[key].astype(int) - ideal[key]).mean()
            assert err < 4.0, (key, err)
        # and their difference images are all but black, each the size of its crop
        import cv2
        for key, suffix in oc.output_suffixes().items():
            diff = cv2.imread(stem + oc.difference_suffix(suffix))
            assert diff is not None and diff.shape == ideal[key].shape, key
            assert diff.mean() < 4.0, (key, diff.mean())
        assert cv2.imread(stem + "_wedge_diff.png").shape == cv2.imread(stem + "_wedge.png").shape
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --- difference from the ideal --------------------------------------

def _measurement(dx=0.0, gain=1.0, black=None, chroma_gain=1.0):
    return {"_meta": {"registration": {"affine": [[1.0, 0.0, dx], [0.0, 1.0, 0.0]]},
                      "chart_variant": "standard"},
            "levels": {"luma": {"gain": gain,
                                "black_code": tp_chart_black() if black is None else black},
                       "chroma": {"gain": chroma_gain}}}


def tp_chart_black():
    import tp_chart
    return float(tp_chart.BLACK_Y10)


def _processed(dx=0.0, gain=1.0, setup=0.0, chroma_gain=1.0):
    """The ideal chart as a processor might deliver it: moved `dx` pixels
    to the right, with a gain and a black-level error."""
    import tp_chart
    Y, U, V = (p.astype(np.float32) for p in tp_synthesize.synthesize())
    Y = tp_chart.BLACK_Y10 + setup + gain * (Y - tp_chart.BLACK_Y10)
    U = tp_chart.CHROMA_CENTER + chroma_gain * (U - tp_chart.CHROMA_CENTER)
    V = tp_chart.CHROMA_CENTER + chroma_gain * (V - tp_chart.CHROMA_CENTER)
    def move(plane, by):
        """An exact shift along the line, by the phase of each frequency."""
        if not by:
            return plane
        f = np.fft.rfftfreq(plane.shape[1])
        return np.fft.irfft(np.fft.rfft(plane, axis=1) * np.exp(-2j * np.pi * f * by),
                            n=plane.shape[1], axis=1).astype(np.float32)
    return move(Y, dx), move(U, dx / 2), move(V, dx / 2)


def test_the_ideal_chart_differs_from_itself_by_nothing():
    Y, U, V = tp_synthesize.synthesize()
    assert oc.difference_frame(Y, U, V, _measurement()).max() == 0
    diffs = oc.differences(Y, U, V, _measurement())
    ideal = oc.ideal()
    assert set(diffs) == set(ideal)
    for key, image in diffs.items():
        assert image.shape == ideal[key].shape and image.dtype == np.uint8, key
        # the gaps between the boxes of a strip keep the report's surface color
        assert set(np.unique(image.reshape(-1, 3), axis=0).sum(axis=1)) <= {0, sum(oc._GAP_BGR)}, key
    for suffix in oc.output_suffixes().values():
        assert oc.difference_suffix(suffix) == suffix[:-4] + "_diff.png"


def test_a_capture_is_moved_onto_the_chart_without_losing_fine_stripes():
    """Stripes at the top of the frequency wedge (5.5 MHz, 0.41 cycles a
    pixel) come back at full height after a fractional shift."""
    import cv2
    x = np.arange(720, dtype=np.float64)
    wave = lambda at: 128 + 60 * np.sin(2 * np.pi * 0.41 * at) + 40 * np.sin(2 * np.pi * 0.07 * at)
    for scale, shift in ((1.0, 2.4), (1.0, -0.5), (0.9963, 3.66)):
        M = np.asarray([[scale, 0.0, shift], [0.0, 1.0, 0.0]])
        capture = np.repeat(wave((x - shift) / scale)[None, :, None], 4, axis=0)
        capture = np.repeat(capture, 3, axis=2).astype(np.float32)
        moved, covered = oc._onto_chart(capture, M)
        inside = slice(40, 680)
        err = np.abs(moved[:, inside, :] - wave(x)[None, inside, None]).max()
        assert err < 1.0, (scale, shift, err)                 # of a 60-code stripe
        assert covered[:, inside].all() and covered.shape == (4, 720)
    # a short kernel is not good enough for this: OpenCV's Lanczos loses several codes
    lanczos = cv2.warpAffine(capture, M, (720, 4), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
    assert np.abs(lanczos[:, inside, :] - wave(x)[None, inside, None]).max() > 4.0


def test_position_is_matched_to_a_fraction_of_a_pixel_before_differencing():
    """Half a pixel of offset alone would light up every fine stripe."""
    import tp_wedge_crops
    Y, U, V = _processed(dx=2.4)
    x0, y0, x1, y1 = tp_wedge_crops._wedge_box_on_chart()
    fine = slice(y1 - 40, y1), slice(x0 + 12, x1 - 12)       # 5 MHz and up
    matched = oc.difference_frame(Y, U, V, _measurement(dx=2.4))[fine]
    whole_pixels = oc.difference_frame(Y, U, V, _measurement(dx=2.0))[fine]
    # the drawn chart's stripes end abruptly, which no real signal does; that
    # is what is left here
    assert matched.mean() < 6.0, matched.mean()
    assert whole_pixels.mean() > 8 * matched.mean(), whole_pixels.mean()
    # the wedge picture and its difference are the same size, scale strip included
    diff = tp_wedge_crops.difference(Y, U, V, _measurement(dx=2.4))
    assert diff.shape == tp_wedge_crops.ideal().shape
    assert diff[:, :(x1 - x0) * 4].mean() < 4.0


def test_a_feature_is_nudged_onto_the_chart_before_differencing():
    """The measured position is a fit to the whole chart; a third of a
    pixel out at one feature would light up its finest stripes."""
    import tp_wedge_crops
    Y, U, V = _processed(dx=2.35)
    stated = np.asarray([[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]])      # 0.35 px short
    bgr = oc._capture_bgr(Y, U, V, None, False)
    ideal = oc._ideal_bgr(720, 486, "standard")
    x0, y0, x1, y1 = tp_wedge_crops._wedge_box_on_chart()
    box = (x0, y0, x1 - x0, y1 - y0)
    nudged, by = oc.box_difference(bgr, ideal, stated, box)
    left, none = oc.box_difference(bgr, ideal, stated, box, refine=False)
    assert abs(by - 0.35) <= 0.03 and none == 0.0, by
    assert nudged.shape == left.shape == (y1 - y0, x1 - x0, 3)
    assert nudged.mean() < 0.4 * left.mean(), (nudged.mean(), left.mean())
    # no further than the reach: a feature that is somewhere else stays put
    far = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])          # 2.35 px out
    _, by = oc.box_difference(bgr, ideal, far, box)
    assert abs(by) <= oc.REFINE_REACH_PX
    # a plain patch says nothing about position and is left where it is
    flat = next((x, y, 30, 20) for y in range(100, 400, 5) for x in range(60, 640, 5)
                if ideal[y:y + 20, x - 20:x + 50].std() == 0)      # no edge within reach
    assert oc.box_difference(bgr, ideal, stated, flat)[1] == 0.0
    # the wedge picture uses it
    data = _measurement(dx=2.0)
    assert tp_wedge_crops.difference(Y, U, V, data)[:, :(x1 - x0) * 4].mean() < 4.0
    # a box off the canvas gives nothing to show
    assert oc.box_difference(bgr, ideal, stated, (800, 10, 20, 20))[0].size == 0


def test_levels_are_matched_everywhere_but_in_the_levels_crop():
    Y, U, V = _processed(gain=0.85, setup=60.0, chroma_gain=0.8)
    data = _measurement(gain=0.85, black=tp_chart_black() + 60.0, chroma_gain=0.8)
    diffs = oc.differences(Y, U, V, data)
    for key in set(diffs) - set(oc.AS_DELIVERED):
        assert diffs[key].mean() < 3.0, (key, diffs[key].mean())
    assert oc.AS_DELIVERED == ("LEVELS",)
    assert diffs["LEVELS"].mean() > 10.0, diffs["LEVELS"].mean()
    # a measurement with no level fit leaves the picture as delivered
    bare = {"_meta": data["_meta"]}
    assert oc.differences(Y, U, V, bare)["RADIAL_WEDGE"].mean() > 6.0


def test_canvas_the_capture_does_not_cover_is_not_drawn_as_a_difference():
    Y, U, V = _processed(dx=30.0)
    frame = oc.difference_frame(Y, U, V, _measurement(dx=30.0))
    assert frame.shape == (486, 720, 3)
    # the picture sits 30 px to the right, so the chart's last 30 px are off the capture
    assert (frame[:, -29:] == np.asarray(oc._GAP_BGR, dtype=np.uint8)).all()
    assert frame[:, 100:600].mean() < 3.0


TESTS = [
    test_every_crop_has_a_suffix_and_an_ideal,
    test_scale_is_a_whole_number,
    test_ideal_crops_show_the_features,
    test_crops_follow_the_picture,
    test_boxes_off_the_frame_are_cut_short_or_left_out,
    test_sidecars_are_written_for_a_measured_capture,
    test_the_ideal_chart_differs_from_itself_by_nothing,
    test_a_capture_is_moved_onto_the_chart_without_losing_fine_stripes,
    test_position_is_matched_to_a_fraction_of_a_pixel_before_differencing,
    test_a_feature_is_nudged_onto_the_chart_before_differencing,
    test_levels_are_matched_everywhere_but_in_the_levels_crop,
    test_canvas_the_capture_does_not_cover_is_not_drawn_as_a_difference,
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
