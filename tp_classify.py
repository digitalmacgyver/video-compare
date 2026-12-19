"""Decoder-type guess from the Y/C separation measurements.

Each way of separating luma from chroma leaves a different signature on
the chart (tp_artifacts.measure_yc):

  notch       a band-stop filter in luma at the subcarrier. Vertical
              stripes near 3.58 MHz are lost from luma and come out as
              colour; subcarrier dots crawl through flat colour.
  comb_2d     a line comb. Vertical stripes pass untouched, but diagonal
              detail near the subcarrier is taken for chroma: the diagonal
              bursts lose their luma and turn into colour. A plain line
              comb also leaves hanging dots on horizontal colour edges;
              an adaptive one does not.
  comb_3d     a frame comb. A still picture separates almost perfectly,
              so the static patterns are clean; the travelling zone plate
              is not still, and colour appears on it.
  component   nothing a composite decoder does is visible, static or
              moving: the signal was probably never composite.
  clean_static  the still patterns are clean and no moving pattern was
              measured, so a frame comb and a component path cannot be
              told apart.

Each rule is the plain average of its terms, every term a confidence in
[0, 1] that ramps between a "no" and a "yes" value. One failed term
lowers a rule; it cannot veto it. The guess is informative only: it
labels the artefacts already reported, it does not grade the capture.
"""
from __future__ import annotations
from typing import Any, Dict, Optional

# (no, yes): the term is 0 at `no`, 1 at `yes`, linear between. With
# no > yes the term rewards small values.
RAMPS = {
    # cross-colour, % of a 100% colour, above the chroma noise floor
    "xc_diagonal_high":  (10.0, 40.0),
    "xc_diagonal_low":   (5.0, 1.5),
    "xc_vertical_high":  (5.0, 20.0),
    "xc_vertical_low":   (5.0, 1.0),
    "xc_moving_high":    (5.0, 15.0),
    "xc_moving_low":     (5.0, 1.5),
    # luma lost, dB
    "diag_loss_present": (-3.0, -10.0),
    "diag_loss_absent":  (-3.0, -1.0),
    "notch_present":     (3.0, 10.0),
    "notch_absent":      (3.0, 1.0),
    # subcarrier in flat colour, % of span above the floor
    "dot_crawl_present": (1.0, 4.0),
}
HANGING_DOTS_PCT = 2.0      # above the floor: a plain line comb
MIN_CONFIDENCE = 0.5

LABELS = {
    "notch": "notch filter",
    "comb_2d": "2D (line) comb",
    "comb_3d": "3D (frame) comb",
    "component": "no composite decoding seen",
    "clean_static": "clean on still patterns (frame comb or component)",
    "undetermined": "undetermined",
    "not_applicable": "not applicable",
}


def _ramp(value: Optional[float], name: str) -> Optional[float]:
    if value is None:
        return None
    no, yes = RAMPS[name]
    t = (value - no) / (yes - no)
    return float(min(1.0, max(0.0, t)))


def _mean(terms) -> float:
    vals = [t for t in terms if t is not None]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _above(value: Optional[float], floor: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return max(0.0, value - (floor or 0.0))


def classify_yc(yc: Dict[str, Any]) -> Dict[str, Any]:
    """Guess the decoder type from a tp_artifacts.measure_yc block."""
    if not yc or not yc.get("applicable", True):
        return {
            "decoder_class": "not_applicable",
            "label": LABELS["not_applicable"],
            "detail": (yc or {}).get("reason"),
            "confidence": 0.0,
            "evidence": {"rule_fired": None, "candidate_confidences": {},
                         "contributing_metrics": {}},
        }
    xc, loss, xl = yc["cross_color"], yc["luma_loss"], yc["cross_luma"]
    floor = xc.get("floor_pct")
    m = {
        "xc_diagonal_pct": _above(xc.get("static_diagonal_pct"), floor),
        "xc_vertical_pct": _above(xc.get("static_vertical_pct"), floor),
        "xc_moving_pct": _above(xc.get("moving_pct"), floor),
        "diagonal_loss_db": loss.get("worst_diagonal_db"),
        "notch_depth_db": loss.get("notch_depth_db"),
        "dot_crawl_pct": _above(xl.get("flat_color_pct"), xl.get("floor_pct")),
        "hanging_dots_pct": _above(xl.get("hanging_dots_pct"),
                                   xl.get("floor_strongest_row_pct")),
    }
    scores = {
        "notch": _mean([
            _ramp(m["xc_vertical_pct"], "xc_vertical_high"),
            _ramp(m["notch_depth_db"], "notch_present"),
            _ramp(m["dot_crawl_pct"], "dot_crawl_present"),
        ]),
        "comb_2d": _mean([
            _ramp(m["xc_diagonal_pct"], "xc_diagonal_high"),
            _ramp(m["diagonal_loss_db"], "diag_loss_present"),
            _ramp(m["xc_vertical_pct"], "xc_vertical_low"),
            _ramp(m["notch_depth_db"], "notch_absent"),
        ]),
        "comb_3d": _mean([
            _ramp(m["xc_diagonal_pct"], "xc_diagonal_low"),
            _ramp(m["diagonal_loss_db"], "diag_loss_absent"),
            _ramp(m["xc_vertical_pct"], "xc_vertical_low"),
            _ramp(m["xc_moving_pct"], "xc_moving_high"),
        ]),
        "component": _mean([
            _ramp(m["xc_diagonal_pct"], "xc_diagonal_low"),
            _ramp(m["diagonal_loss_db"], "diag_loss_absent"),
            _ramp(m["xc_vertical_pct"], "xc_vertical_low"),
            _ramp(m["xc_moving_pct"], "xc_moving_low"),
        ]),
    }
    # Without a moving pattern a frame comb and a component path look
    # the same; say so rather than pick one.
    moving_known = m["xc_moving_pct"] is not None
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best, conf = ranked[0]
    detail = None
    if conf < MIN_CONFIDENCE:
        best = "undetermined"
    elif best in ("comb_3d", "component") and not moving_known:
        best = "clean_static"
        detail = ("no moving pattern was measured, so a frame comb and a "
                  "component path cannot be told apart")
    elif best == "comb_2d":
        hd = m["hanging_dots_pct"]
        if hd is not None:
            detail = ("hanging dots on horizontal colour edges: a plain line comb"
                      if hd > HANGING_DOTS_PCT else
                      "no hanging dots: an adaptive comb")
    elif best == "comb_3d":
        detail = "clean on still patterns, colour on the moving zone plate"
    return {
        "decoder_class": best,
        "label": LABELS[best],
        "detail": detail,
        "confidence": float(conf),
        "evidence": {
            "rule_fired": None if best == "undetermined" else f"{best}_rule",
            "candidate_confidences": {k: float(v) for k, v in ranked},
            "contributing_metrics": m,
        },
        "thresholds_used": {k: list(v) for k, v in RAMPS.items()},
    }
