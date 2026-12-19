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
    grey = lambda img: img.astype(float).mean(axis=2)
    # PLUGE: a white cell, a grey cell, a black cell
    lv = grey(ideal["LEVELS"])
    third = lv.shape[1] // 3
    means = [lv[20:-20, k * third + 30:(k + 1) * third - 30].mean() for k in range(3)]
    assert means[0] > 180 and 60 < means[1] < 130 and means[2] < 60, means
    # the 100% square stands out of its 94% surround, the 0% square of its 7.5% one
    h = lv.shape[0]
    assert lv[h // 2, third // 2] > lv[12, third // 2] + 8
    assert lv[h // 2, 2 * third + third // 2] < lv[12, 2 * third + third // 2] - 8
    # colour bursts are coloured; the others are not
    spread = lambda img: float((img.max(axis=2).astype(int) - img.min(axis=2)).mean())
    assert spread(ideal["CHROMA_BURSTS"]) > 80
    for key in ("LEVELS", "PULSES", "VERTICAL", "BURST_3p58"):
        assert spread(ideal[key]) < 6, (key, spread(ideal[key]))
    # pulses: on grey, on black, on white, each with a line down its middle
    pu = grey(ideal["PULSES"])
    third = pu.shape[1] // 3
    backs = [pu[:, k * third + 12:k * third + 40].mean() for k in range(3)]
    assert backs[1] < 10 < backs[0] < 100 and backs[2] > 245, backs
    mid = [pu[:, k * third + third // 2 - 9:k * third + third // 2 + 9] for k in range(3)]
    assert mid[0].max() > 240 and mid[1].max() > 240 and mid[2].min() < 15
    # vertical bursts: stripes get finer from left to right
    ve = grey(ideal["VERTICAL"])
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
        stem = os.path.splitext(path)[0]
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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


TESTS = [
    test_every_crop_has_a_suffix_and_an_ideal,
    test_scale_is_a_whole_number,
    test_ideal_crops_show_the_features,
    test_crops_follow_the_picture,
    test_boxes_off_the_frame_are_cut_short_or_left_out,
    test_sidecars_are_written_for_a_measured_capture,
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
