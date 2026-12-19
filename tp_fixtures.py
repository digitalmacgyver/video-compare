"""tp_fixtures: test-only fixture generator with ground-truth fiducial
positions for Stage 2 detector validation.

NOT imported by production code. Tests import this to validate per-
detector accuracy against per-variant thresholds (see Stage 2 design
spec).
"""

from __future__ import annotations
from typing import Any, Dict, Tuple
import numpy as np

import tp_chart
import tp_synthesize


def _build_identity_ground_truth() -> Dict[str, Any]:
    """Ground truth for the ideal frame at identity (no degradation)."""
    grids = {
        lm["id"]: (lm["ideal_x"], lm["ideal_y"])
        for lm in tp_chart.GRID_LANDMARKS
    }
    triangles = {}
    for tri in tp_chart.BOUNDARY_TRIANGLES:
        triangles[tri["id"]] = {
            "back_corner_1": tri["ideal_back_corner_1"],
            "back_corner_2": tri["ideal_back_corner_2"],
            "back_midpoint": tri["ideal_back_midpoint"],
            "apex":          tri["ideal_apex"],
            "apex_visible":  True,
        }
    cross = {
        "center": (tp_chart.REGISTRATION_CROSS["ideal_x"],
                   tp_chart.REGISTRATION_CROSS["ideal_y"]),
    }
    circle = {
        "center": (tp_chart.BLACK_CIRCLE["ideal_cx"],
                   tp_chart.BLACK_CIRCLE["ideal_cy"]),
        "radius": tp_chart.BLACK_CIRCLE["expected_radius_px"],
    }
    return {
        "grid_intersections": grids,
        "triangles": triangles,
        "cross": cross,
        "circle": circle,
    }


def _shift_planes(Y, U, V, dx, dy):
    """Roll planes by (dx, dy) with grey-background fill on the exposed
    rows/columns. dx is in Y-coords (full-rate); chroma dx is dx // 2 since
    yuv422p10le subsamples horizontally."""
    grey_y = tp_chart.GREY_BACKGROUND_Y10
    grey_c = tp_chart.CHROMA_CENTER

    def _shift(plane, dx_p, dy_p, fill):
        h, w = plane.shape
        out = np.full_like(plane, fill)
        sx0 = max(0, -dx_p); sx1 = min(w, w - dx_p)
        sy0 = max(0, -dy_p); sy1 = min(h, h - dy_p)
        dx0 = max(0, dx_p); dy0 = max(0, dy_p)
        out[dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = plane[sy0:sy1, sx0:sx1]
        return out

    Y = _shift(Y, dx, dy, grey_y)
    U = _shift(U, dx // 2, dy, grey_c)
    V = _shift(V, dx // 2, dy, grey_c)
    return Y, U, V


def _apply_shift_to_ground_truth(gt, dx, dy):
    """Translate every ground-truth position by (dx, dy)."""
    def _t(pt):
        return (pt[0] + dx, pt[1] + dy)
    out = {
        "grid_intersections": {k: _t(v) for k, v in gt["grid_intersections"].items()},
        "triangles": {},
        "cross": {"center": _t(gt["cross"]["center"])},
        "circle": {
            "center": _t(gt["circle"]["center"]),
            "radius": gt["circle"]["radius"],
        },
    }
    for tid, t in gt["triangles"].items():
        out["triangles"][tid] = {
            "back_corner_1": _t(t["back_corner_1"]),
            "back_corner_2": _t(t["back_corner_2"]),
            "back_midpoint": _t(t["back_midpoint"]),
            "apex":          _t(t["apex"]),
            "apex_visible":  t["apex_visible"],
        }
    return out


def _rotation_matrix_about_center(theta_deg, cx=360.0, cy=243.0):
    """2D rotation matrix as a 2x3 affine for use with cv2.warpAffine and
    for transforming ground-truth points. Uses cv2's convention: positive
    angle rotates the image CCW on screen (y-down)."""
    import cv2
    return cv2.getRotationMatrix2D((cx, cy), theta_deg, 1.0)


def _rotate_planes(Y, U, V, theta_deg):
    import cv2
    grey_y = int(tp_chart.GREY_BACKGROUND_Y10)
    grey_c = int(tp_chart.CHROMA_CENTER)
    h, w = Y.shape
    M = _rotation_matrix_about_center(theta_deg, cx=w / 2.0, cy=h / 2.0)
    Y2 = cv2.warpAffine(Y, M, (w, h), borderMode=cv2.BORDER_CONSTANT,
                        borderValue=grey_y, flags=cv2.INTER_LINEAR)
    h2, w2 = U.shape
    Mc = _rotation_matrix_about_center(theta_deg, cx=w2 / 2.0, cy=h2 / 2.0)
    U2 = cv2.warpAffine(U, Mc, (w2, h2), borderMode=cv2.BORDER_CONSTANT,
                        borderValue=grey_c, flags=cv2.INTER_LINEAR)
    V2 = cv2.warpAffine(V, Mc, (w2, h2), borderMode=cv2.BORDER_CONSTANT,
                        borderValue=grey_c, flags=cv2.INTER_LINEAR)
    return Y2, U2, V2


def _apply_rotation_to_ground_truth(gt, theta_deg, cx=360.0, cy=243.0):
    M = _rotation_matrix_about_center(theta_deg, cx, cy)
    def _t(pt):
        x, y = pt
        nx = M[0, 0] * x + M[0, 1] * y + M[0, 2]
        ny = M[1, 0] * x + M[1, 1] * y + M[1, 2]
        return (float(nx), float(ny))
    out = {
        "grid_intersections": {k: _t(v) for k, v in gt["grid_intersections"].items()},
        "triangles": {},
        "cross": {"center": _t(gt["cross"]["center"])},
        "circle": {
            "center": _t(gt["circle"]["center"]),
            "radius": gt["circle"]["radius"],
        },
    }
    for tid, t in gt["triangles"].items():
        out["triangles"][tid] = {
            "back_corner_1": _t(t["back_corner_1"]),
            "back_corner_2": _t(t["back_corner_2"]),
            "back_midpoint": _t(t["back_midpoint"]),
            "apex":          _t(t["apex"]),
            "apex_visible":  t["apex_visible"],
        }
    return out


def _add_noise(Y, sigma, rng=None):
    if rng is None:
        rng = np.random.default_rng(seed=12345)
    noise = rng.normal(0.0, sigma, size=Y.shape).astype(np.float32)
    out = Y.astype(np.float32) + noise
    np.clip(out, 0, 1023, out=out)
    return out.astype(Y.dtype)


def _blur_y(Y, sigma):
    import cv2
    k = int(round(6 * sigma)) | 1
    if k < 3:
        k = 3
    return cv2.GaussianBlur(Y, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)


def _apply_clip_to_planes(Y, U, V, clip_top, clip_bottom, clip_left, clip_right):
    h, w = Y.shape
    if clip_top > 0:
        Y[:clip_top, :] = 0
        U[:clip_top, :] = 0
        V[:clip_top, :] = 0
    if clip_bottom > 0:
        Y[h - clip_bottom:, :] = 0
        U[h - clip_bottom:, :] = 0
        V[h - clip_bottom:, :] = 0
    if clip_left > 0:
        Y[:, :clip_left] = 0
        U[:, :clip_left // 2] = 0
        V[:, :clip_left // 2] = 0
    if clip_right > 0:
        Y[:, w - clip_right:] = 0
        U[:, (w - clip_right) // 2:] = 0
        V[:, (w - clip_right) // 2:] = 0
    return Y, U, V


def _apply_clip_to_ground_truth(gt, clip_top, clip_bottom, clip_left, clip_right,
                                width, height):
    out = dict(gt)
    new_tris = {}
    for tid, t in gt["triangles"].items():
        ax, ay = t["apex"]
        visible = t["apex_visible"]
        if visible:
            if clip_top > 0 and ay < clip_top:
                visible = False
            elif clip_bottom > 0 and ay >= height - clip_bottom:
                visible = False
            elif clip_left > 0 and ax < clip_left:
                visible = False
            elif clip_right > 0 and ax >= width - clip_right:
                visible = False
        new_tris[tid] = dict(t, apex_visible=visible)
    out["triangles"] = new_tris
    return out


def synthesize_with_ground_truth(
    width: int = 720,
    height: int = 486,
    shift: Tuple[int, int] = (0, 0),
    rotation_deg: float = 0.0,
    noise_sigma: float = 0.0,
    blur_sigma: float = 0.0,
    clip_top: int = 0,
    clip_bottom: int = 0,
    clip_left: int = 0,
    clip_right: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    Y, U, V = tp_synthesize.synthesize(width, height)
    gt = _build_identity_ground_truth()
    if rotation_deg != 0.0:
        Y, U, V = _rotate_planes(Y, U, V, rotation_deg)
        gt = _apply_rotation_to_ground_truth(gt, rotation_deg,
                                             cx=width / 2.0, cy=height / 2.0)
    dx, dy = shift
    if dx != 0 or dy != 0:
        Y, U, V = _shift_planes(Y, U, V, dx, dy)
        gt = _apply_shift_to_ground_truth(gt, dx, dy)
    if blur_sigma > 0:
        Y = _blur_y(Y, blur_sigma)
    if noise_sigma > 0:
        Y = _add_noise(Y, noise_sigma)
    if clip_top or clip_bottom or clip_left or clip_right:
        Y, U, V = _apply_clip_to_planes(Y, U, V, clip_top, clip_bottom,
                                        clip_left, clip_right)
        gt = _apply_clip_to_ground_truth(gt, clip_top, clip_bottom,
                                         clip_left, clip_right, width, height)
    return Y, U, V, gt


# =====================================================================
# Stage 3 degradation helpers (artifact-injection for tests)
# =====================================================================

def _artifact_region(region_id):
    for r in tp_chart.ARTIFACT_REGIONS:
        if r["id"] == region_id:
            return r
    raise KeyError(region_id)


def inject_hanging_dots(Y, region_id, amplitude_y10=80):
    """Overlay a sinusoidal Y modulation at the NTSC SC frequency over the
    named ARTIFACT_REGIONS box. Simulates the cross-luma a line-comb
    decoder injects at vertical chroma transitions."""
    r = _artifact_region(region_id)
    x, y, w, h = r["ideal_box"]
    period = tp_chart.NTSC_SAMPLE_RATE_MHZ / 3.58
    xs = np.arange(w, dtype=np.float32)
    pattern = (amplitude_y10 * np.sin(2.0 * np.pi * xs / period)).astype(np.int32)
    region = Y[y:y + h, x:x + w].astype(np.int32) + pattern[None, :]
    Y[y:y + h, x:x + w] = np.clip(region, 0, 1023).astype(np.uint16)


def inject_cross_color(U, V, region_id, chroma_amp=60):
    """Add chroma offset into U and V over the named region (half-x crop).
    Simulates the cross-color a notch decoder produces inside luma-only
    burst regions."""
    r = _artifact_region(region_id)
    x, y, w, h = r["ideal_box"]
    ux0 = x // 2; ux1 = (x + w) // 2
    U[y:y + h, ux0:ux1] = np.clip(
        U[y:y + h, ux0:ux1].astype(np.int32) + chroma_amp, 0, 1023
    ).astype(np.uint16)
    V[y:y + h, ux0:ux1] = np.clip(
        V[y:y + h, ux0:ux1].astype(np.int32) + chroma_amp, 0, 1023
    ).astype(np.uint16)


def draw_zone_plate(Y, center_y, center_x=None):
    """Draw a luma zone plate disc (the synthesized chart leaves the
    travelling one out) centred at (center_x, center_y)."""
    zp = tp_chart.ZONE_PLATE
    cx = zp["center_x"] if center_x is None else center_x
    rx, ry = zp["radius_x_px"], zp["radius_y_lines"]
    h, w = Y.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    u, v = (xx - cx) / rx, (yy - center_y) / ry
    inside = u * u + v * v <= 1.0
    mid = 0.5 * (tp_chart.BLACK_Y10 + tp_chart.WHITE_Y10)
    amp = 0.5 * (tp_chart.WHITE_Y10 - tp_chart.BLACK_Y10)
    plate = mid + amp * np.cos(np.pi * 9.0 * (u * u + v * v))
    Y[inside] = np.rint(plate[inside]).astype(Y.dtype)
    return inside


def inject_chroma_offset(U, V, box, du, dv):
    """Add a constant chroma offset over a luma-coordinate box
    (x, y, w, h): colour where the chart has none."""
    x, y, w, h = box
    c0, c1 = x // 2, (x + w + 1) // 2
    for plane, d in ((U, du), (V, dv)):
        win = plane[y:y + h, c0:c1].astype(np.int32) + int(d)
        plane[y:y + h, c0:c1] = np.clip(win, 0, 1023).astype(plane.dtype)


def inject_subcarrier_luma(Y, box, amplitude, phase=0.0):
    """Add a sinusoid at the colour subcarrier frequency to luma over a
    box (x, y, w, h): what a decoder leaves when chroma leaks into luma."""
    x, y, w, h = box
    xs = np.arange(x, x + w, dtype=np.float64)
    wave = amplitude * np.cos(2.0 * np.pi * 3.579545 / tp_chart.NTSC_SAMPLE_RATE_MHZ
                              * xs + phase)
    win = Y[y:y + h, x:x + w].astype(np.float64) + wave[None, :]
    Y[y:y + h, x:x + w] = np.clip(np.rint(win), 0, 1023).astype(Y.dtype)


# =====================================================================
# Capture simulation (picture position, blanking, levels, clipping)
# =====================================================================
#
# Real capture devices differ from the ideal chart mainly by where they
# put the picture in the raster (whole-line vertical shifts, small
# horizontal shifts, blank bars, 480- vs 486-line rasters) and by their
# levels (gain, black level, retained NTSC setup, hard clipping). This
# helper applies those to the ideal frame and returns the ground truth,
# so tests can assert that measurements are unaffected by position and
# that level faults are reported for what they are.

BLANK_Y10 = tp_chart.BLACK_Y10
SETUP_FRACTION = 0.075   # NTSC-M setup: black sits at 7.5 IRE


def _translate_plane(plane, dx, dy, fill, scale_x=1.0, pivot_x=None):
    """Shift a plane by (dx, dy), optionally scaling it horizontally about
    pivot_x. dy must be whole lines; dx may be fractional (linear
    interpolation). Exposed samples are set to fill."""
    h, w = plane.shape
    if scale_x != 1.0:
        import cv2
        if pivot_x is None:
            pivot_x = (w - 1) / 2.0
        M = np.float32([[scale_x, 0, pivot_x + dx - scale_x * pivot_x],
                        [0, 1, dy]])
        out = cv2.warpAffine(plane.astype(np.float32), M, (w, h),
                             flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT,
                             borderValue=float(fill))
        return np.clip(np.rint(out), 0, 1023).astype(plane.dtype)
    if float(dx).is_integer():
        dxi = int(dx)
        out = np.full_like(plane, fill)
        sx0 = max(0, -dxi); sx1 = min(w, w - dxi)
        sy0 = max(0, -dy);  sy1 = min(h, h - dy)
        if sx1 > sx0 and sy1 > sy0:
            out[max(0, dy):max(0, dy) + (sy1 - sy0),
                max(0, dxi):max(0, dxi) + (sx1 - sx0)] = plane[sy0:sy1, sx0:sx1]
        return out
    import cv2
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(plane.astype(np.float32), M, (w, h),
                         flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=float(fill))
    return np.clip(np.rint(out), 0, 1023).astype(plane.dtype)


def simulate_capture(
    shift_x: float = 0.0,
    shift_y: int = 0,
    scale_x: float = 1.0,
    blank_left: int = 0,
    blank_right: int = 0,
    blank_top: int = 0,
    blank_bottom: int = 0,
    junk_top: int = 0,
    out_height: int = 486,
    drop_top: int = None,
    luma_gain: float = 1.0,
    luma_offset: float = 0.0,
    setup_retained: bool = False,
    chroma_gain: float = 1.0,
    clip_low: float = None,
    clip_high: float = None,
    chroma_clip: Tuple[float, float] = None,
    noise_sigma: float = 0.0,
    source: Tuple[np.ndarray, np.ndarray, np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Ideal chart as a capture device might deliver it.

    Order of operations, as in a real pipeline: levels, clipping, picture
    position, blanking, raster crop, noise.

    shift_x / shift_y: picture displacement in the 486-line raster
        (positive = right / down). shift_y is whole lines.
    scale_x: horizontal scale about the centre of the line (x = 359.5),
        e.g. 0.9962 for the digitally stored chart.
    blank_*: samples at each edge forced to blanking level (black).
    junk_top: the first N lines of the output raster carry something that
        is not the chart (a vertical-interval test signal), as some
        devices pass through.
    out_height: 486, or 480 for a cropped raster. drop_top is how many of
        the (486 - out_height) removed lines come off the top; default
        half of them.
    luma_gain / luma_offset: Y' = black + gain * (Y - black) + offset.
    setup_retained: the device did not remove NTSC setup (gain 0.925,
        black raised by 7.5% of the range), applied before gain/offset.
    chroma_gain: scales U and V about the chroma centre.
    clip_low / clip_high: hard luma clip codes.
    chroma_clip: (low, high) hard clip codes for U and V.

    Returns (Y, U, V, truth). truth holds the effective luma gain and
    black offset, the clip codes, the shifts, blank edges and the range
    of chart rows that survive in the output.
    """
    if source is None:
        Y, U, V = tp_synthesize.synthesize(720, 486)
    else:
        Y, U, V = (p.copy() for p in source)
    dtype = Y.dtype
    black = float(tp_chart.BLACK_Y10)
    span = float(tp_chart.Y_RANGE)
    centre = float(tp_chart.CHROMA_CENTER)

    # --- levels ---
    gain_eff = 1.0
    off_eff = 0.0
    if setup_retained:
        gain_eff *= (1.0 - SETUP_FRACTION)
        off_eff += SETUP_FRACTION * span
    gain_eff *= luma_gain
    off_eff = off_eff * luma_gain + luma_offset
    Yf = black + gain_eff * (Y.astype(np.float64) - black) + off_eff
    Uf = centre + chroma_gain * (U.astype(np.float64) - centre)
    Vf = centre + chroma_gain * (V.astype(np.float64) - centre)

    # --- clipping ---
    if clip_low is not None:
        Yf = np.maximum(Yf, clip_low)
    if clip_high is not None:
        Yf = np.minimum(Yf, clip_high)
    if chroma_clip is not None:
        Uf = np.clip(Uf, chroma_clip[0], chroma_clip[1])
        Vf = np.clip(Vf, chroma_clip[0], chroma_clip[1])
    Y = np.clip(np.rint(Yf), 0, 1023).astype(dtype)
    U = np.clip(np.rint(Uf), 0, 1023).astype(dtype)
    V = np.clip(np.rint(Vf), 0, 1023).astype(dtype)

    # --- picture position ---
    shift_y = int(shift_y)
    if shift_x != 0 or shift_y != 0 or scale_x != 1.0:
        Y = _translate_plane(Y, shift_x, shift_y, BLANK_Y10, scale_x, 359.5)
        U = _translate_plane(U, shift_x / 2.0, shift_y, tp_chart.CHROMA_CENTER,
                             scale_x, 359.5 / 2.0)
        V = _translate_plane(V, shift_x / 2.0, shift_y, tp_chart.CHROMA_CENTER,
                             scale_x, 359.5 / 2.0)

    # --- blanking ---
    h, w = Y.shape
    if blank_top:
        Y[:blank_top] = BLANK_Y10; U[:blank_top] = centre; V[:blank_top] = centre
    if blank_bottom:
        Y[h - blank_bottom:] = BLANK_Y10
        U[h - blank_bottom:] = centre; V[h - blank_bottom:] = centre
    if blank_left:
        Y[:, :blank_left] = BLANK_Y10
        U[:, :(blank_left + 1) // 2] = centre; V[:, :(blank_left + 1) // 2] = centre
    if blank_right:
        Y[:, w - blank_right:] = BLANK_Y10
        U[:, (w - blank_right) // 2:] = centre; V[:, (w - blank_right) // 2:] = centre

    # --- raster crop ---
    removed = 486 - int(out_height)
    if removed < 0:
        raise ValueError("out_height cannot exceed 486")
    if drop_top is None:
        drop_top = removed // 2
    if not 0 <= drop_top <= removed:
        raise ValueError("drop_top must be between 0 and 486 - out_height")
    if removed:
        Y = Y[drop_top:drop_top + out_height].copy()
        U = U[drop_top:drop_top + out_height].copy()
        V = V[drop_top:drop_top + out_height].copy()

    # --- non-picture lines at the top of the raster ---
    if junk_top:
        xs = np.arange(Y.shape[1])
        stair = BLANK_Y10 + (xs // 60 % 6) * 110          # 6-step staircase
        stair = np.where((xs > 400) & (xs < 660), BLANK_Y10, stair)
        Y[:junk_top] = stair.astype(Y.dtype)[None, :]
        U[:junk_top] = centre
        V[:junk_top] = centre

    # --- noise ---
    if noise_sigma > 0:
        Y = _add_noise(Y, noise_sigma)

    # Chart row r lands on output row r + shift_y - drop_top. It survives
    # if that row exists and is not blanked.
    first_out = max(0, blank_top - drop_top, junk_top)
    last_out = min(out_height - 1, 485 - blank_bottom - drop_top)
    row_offset = shift_y - drop_top
    first_chart = max(0, first_out - row_offset)
    last_chart = min(485, last_out - row_offset)
    truth = {
        "raster": [720, int(out_height)],
        "shift_x": float(shift_x),
        "shift_y": int(shift_y),
        "scale_x": float(scale_x),
        "drop_top": int(drop_top),
        "row_offset": int(row_offset),
        "blank": {"left": int(blank_left), "right": int(blank_right),
                  "top": int(blank_top), "bottom": int(blank_bottom)},
        "junk_top": int(junk_top),
        "chart_rows_visible": [int(first_chart), int(last_chart)],
        "lines_truncated_top": int(first_chart),
        "lines_truncated_bottom": int(485 - last_chart),
        "luma_gain": float(gain_eff),
        "black_offset": float(off_eff),
        "chroma_gain": float(chroma_gain),
        "clip_low": clip_low,
        "clip_high": clip_high,
        "chroma_clip": list(chroma_clip) if chroma_clip is not None else None,
        "setup_retained": bool(setup_retained),
    }
    return Y, U, V, truth
