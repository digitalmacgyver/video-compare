#!/usr/bin/env python3
"""tp_locate: find where the SW2 chart sits in a captured raster.

Capture devices differ from one another by where they put the picture,
not by how they distort it: a whole number of lines up or down, a
fraction of a pixel sideways, and at most a fraction of a percent of
horizontal scale (analog against digitally stored chart). They do not
rotate, skew or stretch the picture vertically. The locator therefore
fits exactly that:

    capture_row = chart_row + row_offset                   (whole lines)
    capture_x   = CX + shift_x + scale_x * (chart_x - CX)  (sub-pixel)

Rotation / skew is estimated only as a diagnostic and is never used to
place a measurement window.

Method
  1. Darkness maps: each pixel as a fraction of the way from the frame's
     gray background to its black, so the fit is independent of the
     capture's levels.
  2. Row offset: correlate the per-row mean darkness with the ideal
     chart's over whole-line shifts. The grid lines every 54 rows make
     this sharp; the tartan, pulses and PLUGE make it unambiguous.
  3. Horizontal shift and scale: sub-pixel centroid of every vertical
     grid-line segment (one per cell row where the line exists), then a
     robust straight-line fit of measured against chart position.
  4. Self-checks: fit residual, number of segments, margin of the row
     correlation, and correlation of the whole frame with the ideal.

The result also carries a raster report: what part of the chart is
actually present in the capture.

CLI:
    python tp_locate.py capture.mov [--frame N]
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np

import tp_chart

CX = 359.5                 # center of the 720-sample line; scale pivot
MAX_ROW_SEARCH = 40
MAX_COL_SEARCH = 24
DARK_THRESHOLD = 0.75      # darkness above which a pixel counts as dark
EDGE_DARK_FRACTION = 0.97  # a row / column this dark is blanking or border
SEGMENT_HALF_WINDOW = 7

# Picture extent: a row / column near an edge is picture only if it
# matches the placed ideal chart. Mismatch is the median absolute
# difference in darkness; the looser limits apply on the chart's own
# border lines, whose soft profile varies a little between devices.
EDGE_GOOD_RUN_ROWS = 6      # this many matching rows in a row: picture
EDGE_GOOD_RUN_COLS = 8
ROW_MISMATCH = 0.20
ROW_MISMATCH_BORDER = 0.40
COL_MISMATCH = 0.25
COL_MISMATCH_BORDER = 0.50

RESIDUAL_OK_PX = 0.35
MIN_SEGMENTS_OK = 12
MIN_SEGMENTS = 4
CORRELATION_OK = 0.60
CORRELATION_FAIL = 0.30
SKEW_OK_PX_PER_100_LINES = 0.30


# ---------------------------------------------------------------------
# darkness maps and ideal profiles
# ---------------------------------------------------------------------

def darkness(Y: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Map luma to 0 (gray background) .. 1 (black). Returns
    (D, gray_level, black_level). Levels come from the frame itself: the
    gray background is its most common value and black its darkest
    substantial population, so gain and offset errors drop out."""
    y = Y.astype(np.float32)
    gray = float(np.median(y))
    black = float(np.percentile(y, 1.0))
    span = max(gray - black, 1.0)
    D = np.clip((gray - y) / span, 0.0, 1.0)
    return D, gray, black


_IDEAL_CACHE: Dict[str, Any] = {}


def _ideal() -> Dict[str, Any]:
    if not _IDEAL_CACHE:
        import tp_synthesize
        Yi, _, _ = tp_synthesize.synthesize(720, 486)
        D, _, _ = darkness(Yi)
        _IDEAL_CACHE["Y"] = Yi
        _IDEAL_CACHE["D"] = D
        _IDEAL_CACHE["row_dark"] = D[:, 8:712].mean(axis=1)
    return _IDEAL_CACHE


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-9 else 0.0


# ---------------------------------------------------------------------
# step 2: whole-line vertical offset
# ---------------------------------------------------------------------

def _find_row_offset(D: np.ndarray) -> Tuple[Optional[int], float, float]:
    """Return (row_offset, best_ncc, margin). capture_row = chart_row +
    row_offset. margin is best minus the best score at any other shift
    more than one line away."""
    h = D.shape[0]
    cap = D[:, 8:712].mean(axis=1)
    ideal = _ideal()["row_dark"]
    scores = {}
    for s in range(-MAX_ROW_SEARCH, MAX_ROW_SEARCH + 1):
        c0 = max(0, s)
        c1 = min(h, 486 + s)
        if c1 - c0 < 200:
            continue
        scores[s] = _ncc(cap[c0:c1], ideal[c0 - s:c1 - s])
    if not scores:
        return None, 0.0, 0.0
    best = max(scores, key=lambda k: scores[k])
    others = [v for k, v in scores.items() if abs(k - best) > 1]
    margin = scores[best] - (max(others) if others else 0.0)
    return int(best), float(scores[best]), float(margin)


# ---------------------------------------------------------------------
# canvas: the capture re-indexed by chart row
# ---------------------------------------------------------------------

def to_canvas(Y: np.ndarray, U: np.ndarray, V: np.ndarray, row_offset: int):
    """Re-index a capture by chart row: returns 486-row planes in which
    chart row r is row r, plus a boolean array marking which rows hold
    captured picture. Rows the capture does not contain are filled with
    the gray background / neutral chroma and marked False."""
    h = Y.shape[0]
    Yc = np.full((486, Y.shape[1]), tp_chart.GRAY_BACKGROUND_Y10, dtype=Y.dtype)
    Uc = np.full((486, U.shape[1]), tp_chart.CHROMA_CENTER, dtype=U.dtype)
    Vc = np.full((486, V.shape[1]), tp_chart.CHROMA_CENTER, dtype=V.dtype)
    rows_present = np.zeros(486, dtype=bool)
    r0 = max(0, -row_offset)
    r1 = min(486, h - row_offset)
    if r1 > r0:
        Yc[r0:r1] = Y[r0 + row_offset:r1 + row_offset]
        Uc[r0:r1] = U[r0 + row_offset:r1 + row_offset]
        Vc[r0:r1] = V[r0 + row_offset:r1 + row_offset]
        rows_present[r0:r1] = True
    return Yc, Uc, Vc, rows_present


# ---------------------------------------------------------------------
# step 3: horizontal shift and scale
# ---------------------------------------------------------------------

def _coarse_shift_x(Dc: np.ndarray, rows_ok: np.ndarray) -> int:
    cap = Dc[rows_ok].mean(axis=0)
    ideal = _ideal()["D"][rows_ok].mean(axis=0)
    best, best_score = 0, -2.0
    w = cap.shape[0]
    for dx in range(-MAX_COL_SEARCH, MAX_COL_SEARCH + 1):
        c0 = max(0, dx)
        c1 = min(w, w + dx)
        score = _ncc(cap[c0:c1], ideal[c0 - dx:c1 - dx])
        if score > best_score:
            best, best_score = dx, score
    return best


def _segment_centroid(Dc, rows, x_expected) -> Optional[Tuple[float, float]]:
    """Sub-pixel center of a vertical grid-line segment. The profile is
    the median over the segment's rows, which removes anything that
    crosses the line (the big circle, text). Returns (x, depth) or None
    when there is no clean, isolated dip."""
    w = Dc.shape[1]
    xe = int(round(x_expected))
    x0 = max(0, xe - SEGMENT_HALF_WINDOW)
    x1 = min(w, xe + SEGMENT_HALF_WINDOW + 1)
    if x1 - x0 < 2 * SEGMENT_HALF_WINDOW + 1:
        return None
    prof = np.median(Dc[rows, x0:x1], axis=0)
    i = int(np.argmax(prof))
    depth = float(prof[i])
    if depth < 0.5:
        return None
    # The dip must be isolated: gray within the window on both sides.
    if i < 3 or i > len(prof) - 4:
        return None
    if prof[:i - 2].min() > 0.2 or prof[i + 3:].min() > 0.2:
        return None
    lo, hi = i, i
    while lo > 0 and prof[lo - 1] > 0.1:
        lo -= 1
    while hi < len(prof) - 1 and prof[hi + 1] > 0.1:
        hi += 1
    if hi - lo + 1 > 8:
        return None             # too wide to be a 2T grid line
    wts = prof[lo:hi + 1]
    xs = np.arange(x0 + lo, x0 + hi + 1, dtype=np.float64)
    return float((wts * xs).sum() / wts.sum()), depth


def _measure_segments(Dc, rows_present, dx_coarse):
    """Centroid of every vertical grid-line segment that exists. Returns
    a list of (chart_x, measured_x, row_center)."""
    out = []
    for k in range(1, tp_chart.GRID_COLS):      # lines 0 and 12 are picture edges
        xk = tp_chart.grid_x(k)
        for r in range(1, tp_chart.GRID_ROWS + 1):
            if (r, k) in tp_chart.GRID_NO_VLINE:
                continue
            y0 = int(tp_chart.grid_y(r - 1) + 0.5) + 4
            y1 = int(tp_chart.grid_y(r) + 0.5) - 4
            rows = np.arange(y0, y1)
            rows = rows[rows_present[rows]]
            if rows.size < 16:
                continue
            got = _segment_centroid(Dc, rows, xk + dx_coarse)
            if got is None:
                continue
            out.append((xk, got[0], float(rows.mean())))
    return out


def _fit_horizontal(segments, dx_coarse):
    """Robust fit of measured_x = CX + shift + scale * (chart_x - CX).
    Returns a dict with shift, scale, rms, n_used, n_found, skew."""
    n_found = len(segments)
    if n_found < MIN_SEGMENTS:
        return {"shift_x": float(dx_coarse), "scale_x": 1.0, "rms_px": None,
                "n_used": 0, "n_found": n_found, "skew_px_per_100_lines": None,
                "scale_fitted": False}
    a = np.array(segments, dtype=np.float64)
    xc = a[:, 0] - CX
    ym = a[:, 1] - CX
    yy = a[:, 2]
    keep = np.ones(len(a), dtype=bool)
    span = xc.max() - xc.min()
    fit_scale = n_found >= 8 and span > 300.0
    shift, scale = float(np.median(ym - xc)), 1.0
    for _ in range(6):
        if fit_scale and keep.sum() >= 6:
            A = np.stack([np.ones(keep.sum()), xc[keep]], axis=1)
            shift, scale = (float(v) for v in
                            np.linalg.lstsq(A, ym[keep], rcond=None)[0])
        else:
            scale = 1.0
            shift = float(np.median(ym[keep] - xc[keep]))
        res = ym - (shift + scale * xc)
        sigma = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        new_keep = np.abs(res) <= max(0.4, 3.0 * sigma)
        if new_keep.sum() < MIN_SEGMENTS or (new_keep == keep).all():
            break
        keep = new_keep
    res = ym - (shift + scale * xc)
    rms = float(np.sqrt((res[keep] ** 2).mean()))
    skew = None
    if keep.sum() >= 8 and np.ptp(yy[keep]) > 150:
        slope = float(np.polyfit(yy[keep] - 243.0, res[keep], 1)[0])
        skew = slope * 100.0
    return {"shift_x": shift, "scale_x": scale, "rms_px": rms,
            "n_used": int(keep.sum()), "n_found": n_found,
            "skew_px_per_100_lines": skew, "scale_fitted": bool(fit_scale)}


# ---------------------------------------------------------------------
# step 4: checks and raster report
# ---------------------------------------------------------------------

def _place_ideal(shift_x: float, scale_x: float) -> np.ndarray:
    """The ideal chart's darkness map as the fitted model places it on
    the canvas. Outside the chart is blanking (dark)."""
    import cv2
    M = np.float32([[scale_x, 0.0, CX + shift_x - scale_x * CX], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(_ideal()["D"], M, (720, 486), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)


def _ideal_correlation(Dc, rows_present, Di) -> float:
    """Correlation between the capture and the placed ideal chart, over
    everything except the moving zone plate."""
    mask = np.zeros((486, 720), dtype=bool)
    mask[rows_present, 8:712] = True
    zx, zy, zw, zh = tp_chart.ZONE_PLATE["travel_box"]
    mask[zy:zy + zh, zx - 4:zx + zw + 4] = False
    if mask.sum() < 10000:
        return 0.0
    return _ncc(Dc[mask], Di[mask])


def _lost_run(bad: np.ndarray, good_run: int) -> int:
    """How many leading entries are lost: one past the last bad entry
    seen before `good_run` good ones in a row. Stops at half the length."""
    lost = 0
    good = 0
    for i in range(len(bad) // 2):
        if bad[i]:
            lost = i + 1
            good = 0
        else:
            good += 1
            if good >= good_run:
                break
    return lost


def _picture_extent(Dc, rows_present, Di, shift_x, scale_x):
    """Which chart rows and capture columns hold chart picture.

    A capture can lose picture at its edges in three ways: the chart row
    falls outside the raster, the device blanks it, or the device puts
    something else there (a vertical-interval test signal, a half line).
    All three show up the same way: the row does not match the chart.
    From each edge the search walks inward past every mismatching row or
    column and stops at the first solid run of matching ones, so a loss
    of any depth is found and nothing in the interior is examined.

    Returns (first_row, last_row, first_col, last_col, row_bad)."""
    diff = np.abs(Dc - Di)
    row_mis = np.median(diff[:, 16:704], axis=1)
    thr = np.full(486, ROW_MISMATCH)
    thr[[0, 1, 2, 483, 484, 485]] = ROW_MISMATCH_BORDER
    row_bad = (~rows_present) | (row_mis > thr)
    first_row = _lost_run(row_bad, EDGE_GOOD_RUN_ROWS)
    last_row = 485 - _lost_run(row_bad[::-1], EDGE_GOOD_RUN_ROWS)

    w = Dc.shape[1]
    r0 = min(first_row + 2, 240)
    r1 = max(last_row - 1, 246)
    col_mis = np.median(diff[r0:r1], axis=0)
    thr_c = np.full(w, COL_MISMATCH)
    for edge in ("left", "right"):
        xb = CX + shift_x + scale_x * (tp_chart.CHART_BOX[edge] - CX)
        lo = max(0, int(np.floor(xb - 3)))
        hi = min(w, int(np.ceil(xb + 3)) + 1)
        thr_c[lo:hi] = COL_MISMATCH_BORDER
    col_bad = col_mis > thr_c
    first_col = _lost_run(col_bad, EDGE_GOOD_RUN_COLS)
    last_col = w - 1 - _lost_run(col_bad[::-1], EDGE_GOOD_RUN_COLS)
    return first_row, last_row, first_col, last_col, row_bad


def detect_variant(Yc: np.ndarray, rows_present: np.ndarray, shift_x: float,
                   scale_x: float, gray: float, black: float) -> str:
    """Which chart variant a located capture shows. The standard chart
    draws its boundary arrows black on gray; the DVD variant draws them
    white in a black box. Looks at the middle of each arrow's base."""
    votes = {"standard": 0, "dvd": 0}
    span = max(gray - black, 1.0)
    for tri in tp_chart.BOUNDARY_TRIANGLES:
        cx, back_y = tri["ideal_back_midpoint"]
        x = int(round(CX + shift_x + scale_x * (cx - CX)))
        toward_apex = -1 if tri["orientation"] == "apex_up" else 1
        rows = [int(back_y) + toward_apex * k for k in (4, 5, 6)]
        rows = [r for r in rows if 0 <= r < 486 and rows_present[r]]
        if not rows or not (2 <= x < Yc.shape[1] - 2):
            continue
        level = float(np.median(Yc[rows, x - 2:x + 3]))
        if level > gray + 0.5 * span:
            votes["dvd"] += 1
        elif level < gray - 0.5 * span:
            votes["standard"] += 1
    return "dvd" if votes["dvd"] > votes["standard"] else "standard"


def _edge_run(flags) -> int:
    n = 0
    for f in flags:
        if not f:
            break
        n += 1
    return n


def _raster_report(D, Dc, rows_present, Di, row_offset, shift_x, scale_x) -> Dict[str, Any]:
    """What part of the chart the capture holds. D is the darkness map of
    the capture in its own rows, Dc the same on the canvas, Di the placed
    ideal."""
    h, w = D.shape
    dark = D > DARK_THRESHOLD
    # Dark rows / columns at each edge of the raster (blanking, or the
    # chart's own black border). Descriptive only.
    row_dark = dark[:, 16:704].mean(axis=1) >= EDGE_DARK_FRACTION
    top = _edge_run(row_dark)
    bottom = _edge_run(row_dark[::-1])
    inner = slice(min(top + 2, h - 1), max(h - bottom - 2, top + 3))
    col_dark = dark[inner].mean(axis=0) >= EDGE_DARK_FRACTION
    left = _edge_run(col_dark)
    right = _edge_run(col_dark[::-1])

    first_row, last_row, first_col, last_col, _ = _picture_extent(
        Dc, rows_present, Di, shift_x, scale_x)

    # Why each missing chart row is missing.
    def classify(rows):
        off = blanked = other = 0
        for r in rows:
            cr = r + row_offset                 # row in the capture
            if cr < 0 or cr >= h:
                off += 1
            elif row_dark[cr]:
                blanked += 1
            else:
                other += 1
        return off, blanked, other

    off_t, blank_t, other_t = classify(range(0, first_row))
    off_b, blank_b, other_b = classify(range(last_row + 1, 486))

    def to_capture_x(x):
        return CX + shift_x + scale_x * (x - CX)

    def to_chart_x(c):
        return CX + (c - CX - shift_x) / scale_x

    # Columns of the chart (its border line included) that are not shown.
    chart_first_col = max(0, int(np.ceil(to_capture_x(tp_chart.CHART_BOX["left"]))))
    chart_last_col = min(w - 1, int(np.floor(to_capture_x(tp_chart.CHART_BOX["right"]))))
    lost_left = max(0, first_col - chart_first_col)
    lost_right = max(0, chart_last_col - last_col)

    return {
        "raster": [int(w), int(h)],
        "row_offset": int(row_offset),
        "shift_y_lines": int(row_offset),
        "shift_x_px": float(shift_x),
        "shift_x_ns": float(shift_x / tp_chart.NTSC_SAMPLE_RATE_MHZ * 1000.0),
        "scale_x": float(scale_x),
        "field_parity_swapped": bool(row_offset % 2),
        "dark_edges": {"left": int(left), "right": int(right),
                       "top": int(top), "bottom": int(bottom)},
        "lines_lost": {"top": int(first_row), "bottom": int(485 - last_row)},
        "lines_off_raster": {"top": int(off_t), "bottom": int(off_b)},
        "lines_blanked": {"top": int(blank_t), "bottom": int(blank_b)},
        "lines_other_content": {"top": int(other_t), "bottom": int(other_b)},
        "px_lost": {"left": int(lost_left), "right": int(lost_right)},
        "chart_rows_visible": [int(first_row), int(last_row)],
        "chart_cols_visible": [
            float(max(tp_chart.CHART_BOX["left"], to_chart_x(first_col))),
            float(min(tp_chart.CHART_BOX["right"], to_chart_x(last_col)))],
        # Canvas rectangle holding chart picture: chart rows, capture columns.
        "valid_box": {"x0": float(first_col), "x1": float(last_col),
                      "y0": float(first_row), "y1": float(last_row)},
    }


# ---------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------

def locate(Y: np.ndarray) -> Dict[str, Any]:
    """Locate the chart in a capture's luma plane (any height up to 526
    lines, 720 wide). Returns a dict:

      row_offset, shift_x, scale_x   the placement model
      chart_variant                  "standard" or "dvd" (tp_chart.CHART_VARIANTS)
      affine_matrix                  2x3, maps chart coords to CANVAS
                                     coords (see to_canvas): horizontal
                                     terms only, rows are already aligned
      quality_flag / quality_reason  ok | degraded | failed
      checks                         the numbers behind the flag
      raster                         the raster report
    """
    if Y.shape[1] != 720:
        raise ValueError(f"unexpected width {Y.shape[1]}; expected 720")
    D, gray, black = darkness(Y)
    result: Dict[str, Any] = {
        "method": "picture_locator", "chart_variant": None,
        "row_offset": None, "shift_x": None, "scale_x": None,
        "affine_matrix": None, "quality_flag": "failed",
        "quality_reason": None, "checks": {}, "raster": None,
        "levels": {"gray": gray, "black": black},
    }
    if gray - black < 60:
        result["quality_reason"] = "no chart: frame has no gray/black contrast"
        return result

    row_offset, row_ncc, row_margin = _find_row_offset(D)
    if row_offset is None:
        result["quality_reason"] = "raster too small to hold the chart"
        return result
    Dc, _, _, rows_present = to_canvas(D, D[:, ::2], D[:, ::2], row_offset)
    Yc, _, _, _ = to_canvas(Y, Y[:, ::2], Y[:, ::2], row_offset)
    # to_canvas fills absent rows with luma gray; in a darkness map that
    # must be 0 (gray).
    Dc = Dc.astype(np.float32)
    Dc[~rows_present] = 0.0

    dx = _coarse_shift_x(Dc, rows_present)
    segments = _measure_segments(Dc, rows_present, dx)
    fit = _fit_horizontal(segments, dx)
    shift_x, scale_x = fit["shift_x"], fit["scale_x"]
    Di = _place_ideal(shift_x, scale_x)
    corr = _ideal_correlation(Dc, rows_present, Di)

    checks = {
        "row_correlation": row_ncc,
        "row_correlation_margin": row_margin,
        "segments_found": fit["n_found"],
        "segments_used": fit["n_used"],
        "residual_rms_px": fit["rms_px"],
        "scale_fitted": fit["scale_fitted"],
        "skew_px_per_100_lines": fit["skew_px_per_100_lines"],
        "ideal_correlation": corr,
    }
    reasons_fail = []
    reasons_degraded = []
    if fit["n_used"] < MIN_SEGMENTS:
        reasons_fail.append(f"only {fit['n_used']} grid-line segments found")
    if corr < CORRELATION_FAIL:
        reasons_fail.append(f"frame does not match the chart (correlation {corr:.2f})")
    if row_margin < 0.05:
        reasons_fail.append("vertical position ambiguous")
    if fit["n_used"] < MIN_SEGMENTS_OK:
        reasons_degraded.append(f"{fit['n_used']} grid-line segments (want {MIN_SEGMENTS_OK})")
    if fit["rms_px"] is not None and fit["rms_px"] > RESIDUAL_OK_PX:
        reasons_degraded.append(f"grid-line residual {fit['rms_px']:.2f} px")
    if corr < CORRELATION_OK:
        reasons_degraded.append(f"correlation with ideal {corr:.2f}")
    skew = fit["skew_px_per_100_lines"]
    if skew is not None and abs(skew) > SKEW_OK_PX_PER_100_LINES:
        reasons_degraded.append(f"picture skew {skew:+.2f} px per 100 lines")

    if reasons_fail:
        flag, reason = "failed", "; ".join(reasons_fail)
    elif reasons_degraded:
        flag, reason = "degraded", "; ".join(reasons_degraded)
    else:
        flag, reason = "ok", None

    result.update({
        "chart_variant": detect_variant(Yc, rows_present, shift_x, scale_x,
                                        gray, black),
        "row_offset": int(row_offset),
        "shift_x": float(shift_x),
        "scale_x": float(scale_x),
        "affine_matrix": np.array(
            [[scale_x, 0.0, CX + shift_x - scale_x * CX], [0.0, 1.0, 0.0]],
            dtype=np.float64),
        "quality_flag": flag,
        "quality_reason": reason,
        "checks": checks,
        "raster": _raster_report(D, Dc, rows_present, Di, row_offset,
                                 shift_x, scale_x),
    })
    result["raster"]["skew_px_per_100_lines"] = skew
    return result


def describe(raster: Dict[str, Any]) -> list:
    """Plain-language notes about the picture position, for reports."""
    notes = []
    lost = raster["lines_lost"]
    off = raster["lines_off_raster"]
    blanked = raster["lines_blanked"]
    other = raster.get("lines_other_content", {"top": 0, "bottom": 0})
    for edge in ("top", "bottom"):
        if lost[edge]:
            parts = []
            if off[edge]:
                parts.append(f"{off[edge]} off-raster")
            if blanked[edge]:
                parts.append(f"{blanked[edge]} blanked")
            if other[edge]:
                parts.append(f"{other[edge]} carrying other content")
            notes.append(f"{edge} {lost[edge]} chart line"
                         f"{'s' if lost[edge] != 1 else ''} missing ({', '.join(parts)})")
    for edge in ("left", "right"):
        if raster["px_lost"][edge]:
            notes.append(f"{edge} {raster['px_lost'][edge]} px of the chart missing")
    s = raster["row_offset"]
    if s and raster["raster"][1] == 486:
        notes.append(f"picture {abs(s)} line{'s' if abs(s) != 1 else ''} "
                     f"{'low' if s > 0 else 'high'}")
    if abs(raster["shift_x_px"]) >= 0.5:
        notes.append(f"picture {abs(raster['shift_x_px']):.1f} px "
                     f"{'right' if raster['shift_x_px'] > 0 else 'left'}")
    if abs(raster["scale_x"] - 1.0) >= 0.002:
        notes.append(f"horizontal scale {raster['scale_x']:.4f}")
    return notes


def position_notes(meta: Dict[str, Any]) -> list:
    """Everything a reader should know of where a capture's picture sits,
    from its measurement file's _meta: describe(), an unusual frame size,
    reversed fields and a position found with less confidence. Empty when
    the picture is in place and whole."""
    raster = meta.get("raster")
    notes = describe(raster) if raster else []
    size = meta.get("raster_in") or (raster or {}).get("raster")
    if size and tuple(size) != (720, 486):
        notes.insert(0, f"{size[0]}\u00d7{size[1]} frame")
    if raster and raster.get("field_parity_swapped") and size and size[1] == 486:
        notes.append("field parity reversed")
    flag = (meta.get("registration") or {}).get("quality_flag")
    if flag not in (None, "ok"):
        notes.append(f"position found with less confidence ({flag})")
    return notes


def _main():
    import argparse
    import json
    import tp_measure
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("capture")
    ap.add_argument("--frame", type=int, default=0)
    args = ap.parse_args()
    Y, _, _, _ = tp_measure.extract_frame(args.capture, args.frame)
    r = locate(Y)
    r["affine_matrix"] = (r["affine_matrix"].tolist()
                          if r["affine_matrix"] is not None else None)
    print(json.dumps(r, indent=2))
    if r["raster"]:
        for n in describe(r["raster"]):
            print("note:", n)


if __name__ == "__main__":
    _main()
