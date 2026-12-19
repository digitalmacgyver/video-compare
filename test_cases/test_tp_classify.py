#!/usr/bin/env python3
"""Tests for tp_classify: the decoder-type guess from Y/C measurements.

The cases mirror what the six real captures and a notch decoder show."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tp_classify


def _yc(diag=0.4, vert=0.4, moving=None, floor=0.2, diag_loss=-0.1, notch=0.0,
        flat=0.3, hanging=0.5, luma_floor=(0.1, 0.2), applicable=True):
    return {
        "applicable": applicable,
        "reason": None if applicable else "digital component source",
        "cross_color": {"floor_pct": floor, "static_diagonal_pct": diag,
                        "static_vertical_pct": vert, "moving_pct": moving},
        "luma_loss": {"worst_diagonal_db": diag_loss, "notch_depth_db": notch},
        "cross_luma": {"floor_pct": luma_floor[0],
                       "floor_strongest_row_pct": luma_floor[1],
                       "flat_color_pct": flat, "hanging_dots_pct": hanging},
    }


def _cls(**kw):
    return tp_classify.classify_yc(_yc(**kw))


def test_plain_line_comb_like_dps():
    out = _cls(diag=93.4, vert=0.3, moving=39.0, diag_loss=-24.1, hanging=10.7)
    assert out["decoder_class"] == "comb_2d" and out["confidence"] > 0.9
    assert "plain line comb" in out["detail"]
    assert out["label"] == "2D (line) comb"
    assert out["evidence"]["rule_fired"] == "comb_2d_rule"


def test_adaptive_line_comb_like_iq():
    out = _cls(diag=99.3, vert=0.2, moving=52.7, diag_loss=-64.8, hanging=0.23)
    assert out["decoder_class"] == "comb_2d"
    assert "adaptive comb" in out["detail"]


def test_frame_comb_like_es35v():
    out = _cls(diag=0.8, vert=0.9, floor=0.8, moving=37.7, diag_loss=-0.1)
    assert out["decoder_class"] == "comb_3d" and out["confidence"] > 0.9
    assert "moving zone plate" in out["detail"]
    # the runner-up differs only in the moving term
    cands = out["evidence"]["candidate_confidences"]
    assert list(cands)[0] == "comb_3d" and cands["component"] < cands["comb_3d"]


def test_notch_decoder():
    out = _cls(diag=45.0, vert=30.0, moving=40.0, diag_loss=-8.0, notch=12.0,
               flat=5.0)
    assert out["decoder_class"] == "notch" and out["confidence"] > 0.9
    assert out["label"] == "notch filter"


def test_component_path_when_motion_is_clean_too():
    out = _cls(diag=0.3, vert=0.3, moving=0.4)
    assert out["decoder_class"] == "component" and out["confidence"] > 0.9


def test_clean_still_patterns_without_a_moving_one_are_not_guessed():
    out = _cls(diag=0.3, vert=0.3, moving=None)
    assert out["decoder_class"] == "clean_static"
    assert "cannot be told apart" in out["detail"]


def test_one_failed_term_does_not_veto_a_rule():
    """A line comb with some colour on a vertical burst as well is still
    a line comb, with less confidence. (The old geometric mean with its
    clamp gave 0.01 and 'undetermined'.)"""
    out = _cls(diag=93.0, vert=6.0, moving=39.0, diag_loss=-24.0)
    assert out["decoder_class"] == "comb_2d"
    assert 0.7 <= out["confidence"] < 1.0, out["confidence"]


def test_ambiguous_measurements_are_undetermined():
    out = _cls(diag=7.2, vert=4.2, moving=4.2, diag_loss=-2.9, notch=2.0)
    assert out["decoder_class"] == "undetermined"
    assert out["confidence"] < tp_classify.MIN_CONFIDENCE
    assert out["evidence"]["rule_fired"] is None
    assert set(out["evidence"]["candidate_confidences"]) == \
        {"notch", "comb_2d", "comb_3d", "component"}


def test_noise_floor_is_taken_off_before_judging():
    """0.8% chroma everywhere is this capture's noise, not cross-colour."""
    noisy = _cls(diag=4.0, vert=4.0, floor=3.8, moving=30.0)
    assert noisy["decoder_class"] == "comb_3d"
    m = noisy["evidence"]["contributing_metrics"]
    assert abs(m["xc_diagonal_pct"] - 0.2) < 1e-9


def test_missing_measurements_are_skipped_not_fatal():
    out = _cls(diag=None, vert=None, moving=None, diag_loss=None, notch=None,
               flat=None, hanging=None)
    assert out["decoder_class"] == "undetermined"
    out = _cls(diag=None, vert=0.3, moving=30.0, diag_loss=None)
    assert out["decoder_class"] in tp_classify.LABELS


def test_not_applicable_source():
    out = _cls(applicable=False)
    assert out["decoder_class"] == "not_applicable"
    assert out["detail"] == "digital component source"
    assert tp_classify.classify_yc(None)["decoder_class"] == "not_applicable"


TESTS = [
    test_plain_line_comb_like_dps,
    test_adaptive_line_comb_like_iq,
    test_frame_comb_like_es35v,
    test_notch_decoder,
    test_component_path_when_motion_is_clean_too,
    test_clean_still_patterns_without_a_moving_one_are_not_guessed,
    test_one_failed_term_does_not_veto_a_rule,
    test_ambiguous_measurements_are_undetermined,
    test_noise_floor_is_taken_off_before_judging,
    test_missing_measurements_are_skipped_not_fatal,
    test_not_applicable_source,
]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {str(e)[:400]}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
