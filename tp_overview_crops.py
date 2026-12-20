"""tp_overview_crops: cut the chart features each report section is
about out of a located capture, as small PNG sidecars the report shows
beside its tables.

Outputs (per capture, alongside the _stage2.json):
  <stem>_overview_burst_3p58.png      3.58 MHz burst
  <stem>_overview_burst_300TVL.png    300 TVL diagonal burst
  <stem>_overview_burst_400TVL.png    400 TVL diagonal burst
  <stem>_overview_radial.png          radial wedge
  <stem>_overview_levels.png          PLUGE white, gray and black
  <stem>_overview_chroma_bursts.png   0.5 / 1.0 / 1.5 MHz color bursts
  <stem>_overview_pulses.png          2T pulses on gray, on black, on white
  <stem>_overview_vertical.png        100 / 200 / 300 TVL vertical bursts

Each image is one or more chart boxes side by side, nearest-neighbor
upscaled BGR8 (4x for a single box, 3x for a row of three), no
annotation. The report shows them at that size: scaling fine stripes by
anything but a whole number draws a pattern that is not in the capture. The boxes are chart coordinates placed
through the capture's own affine, so a crop follows the picture where
the capture put it. `ideal()` cuts the same boxes out of the synthesized
chart for the report's reference figure.

Each crop also has a difference image (<crop stem>_diff.png): the
absolute difference between the capture and the ideal chart, black where
they agree. The capture is first moved onto the chart to a fraction of a
pixel, feature by feature, because a third of a pixel of offset alone
would light up every fine stripe, and, for every crop but the levels one, brought to the chart's
black and white levels and color gain, so that what is left is what
happened to the detail and a level error is not drawn into every picture.
"""
from __future__ import annotations
import json
from typing import Dict, List, Tuple

import numpy as np

import tp_chart
import tp_measure
import tp_synthesize


_UPSCALE = 4
_UPSCALE_STRIP = 3                # for images of several boxes
_GAP_PX = 2                       # between the boxes of one image, before upscaling
_GAP_BGR = (38, 32, 29)           # the report's surface color
_PAD_PX = 3                       # surround shown beyond a feature's extent


def _by_id(regions, rid: str):
    for r in regions:
        if r["id"] == rid:
            return r
    raise KeyError(f"region {rid} not found")


def _extent_box(region, pad_x: int = _PAD_PX, pad_y: int = _PAD_PX):
    """A feature's extent grown to whole pixels, plus a surround. Extents
    end on half pixels; a box that started on one would move a pixel with
    the least change in a capture's position."""
    x0, y0, x1, y1 = region["extent"]
    x0, y0 = int(np.floor(x0)) - pad_x, int(np.floor(y0)) - pad_y
    x1, y1 = int(np.ceil(x1)) + pad_x, int(np.ceil(y1)) + pad_y
    return (x0, y0, x1 - x0, y1 - y0)


def _pulse_box(region, inset: int = 4):
    x, y, w, h = region["cell_box"]
    return (x + inset, y + inset, w - 2 * inset, h - 2 * inset)


def _crops() -> Dict[str, Tuple[str, List[Tuple[float, float, float, float]]]]:
    """key -> (sidecar suffix, chart boxes (x, y, w, h) left to right)."""
    burst = lambda rid: _by_id(tp_chart.BURST_REGIONS, rid)
    out = {
        "BURST_3p58":        ("_overview_burst_3p58.png",
                              [burst("BURST_3p58")["ideal_box"]]),
        "BURST_300TVL_DIAG": ("_overview_burst_300TVL.png",
                              [burst("BURST_300TVL_DIAG")["ideal_box"]]),
        "BURST_400TVL_DIAG": ("_overview_burst_400TVL.png",
                              [burst("BURST_400TVL_DIAG")["ideal_box"]]),
        "RADIAL_WEDGE":      ("_overview_radial.png",
                              [tp_chart.RADIAL_WEDGE["cell_box"]]),
        # Each PLUGE cell holds a patch 6% inside the end of the range with
        # the end itself in its center: a center that cannot be told from
        # its surround is an end that has been clipped.
        "LEVELS":            ("_overview_levels.png",
                              [_extent_box(_by_id(tp_chart.PLUGE_REGIONS, rid))
                               for rid in ("PLUGE_WHITE_OUTER", "PLUGE_GRAY",
                                           "PLUGE_BLACK_OUTER")]),
        "CHROMA_BURSTS":     ("_overview_chroma_bursts.png",
                              [_extent_box(burst(rid), pad_y=0)
                               for rid in ("YC_BURST_0p5MHZ", "YC_BURST_1p0MHZ",
                                           "YC_BURST_1p5MHZ")]),
        "PULSES":            ("_overview_pulses.png",
                              [_pulse_box(_by_id(tp_chart.PULSE_REGIONS, rid))
                               for rid in ("PULSE_WOG", "PULSE_WOB", "PULSE_BOW")]),
        "VERTICAL":          ("_overview_vertical.png",
                              [_extent_box(_by_id(tp_chart.VERTICAL_BURST_REGIONS, rid), 0, 0)
                               for rid in ("VBURST_100TVL", "VBURST_200TVL",
                                           "VBURST_300TVL")]),
    }
    return out


def output_suffixes() -> Dict[str, str]:
    """Mapping of crop key -> sidecar filename suffix."""
    return {key: suffix for key, (suffix, _) in _crops().items()}


def _apply_affine_pt(M, x: float, y: float) -> Tuple[float, float]:
    return (float(M[0, 0] * x + M[0, 1] * y + M[0, 2]),
            float(M[1, 0] * x + M[1, 1] * y + M[1, 2]))


def _project_box_to_capture(M, x, y, w, h, frame_shape):
    """The chart box in capture pixels: its top-left corner placed through
    the affine, its size as on the chart (so every capture's crop of a
    box has the same size), clamped to the frame."""
    px, py = _apply_affine_pt(M, x, y)
    H, W = frame_shape[:2]
    left, top = int(round(px)), int(round(py))
    x0 = max(0, left)
    y0 = max(0, top)
    x1 = min(W, left + int(round(w)))
    y1 = min(H, top + int(round(h)))
    return x0, y0, x1, y1


def _strip(bgr: np.ndarray, M, boxes) -> np.ndarray:
    """The boxes cut out of `bgr` and set side by side, upscaled. A box
    that falls off the frame is left out; with none left the result is a
    small black image."""
    import cv2
    parts = []
    for x, y, w, h in boxes:
        x0, y0, x1, y1 = _project_box_to_capture(M, x, y, w, h, bgr.shape)
        if x1 > x0 and y1 > y0:
            parts.append(bgr[y0:y1, x0:x1])
    if not parts:
        return np.zeros((4, 4, 3), dtype=np.uint8)
    height = max(p.shape[0] for p in parts)
    gap = np.empty((height, _GAP_PX, 3), dtype=np.uint8)
    gap[:] = _GAP_BGR
    cols = []
    for k, p in enumerate(parts):
        if k:
            cols.append(gap)
        if p.shape[0] < height:
            fill = np.empty((height - p.shape[0], p.shape[1], 3), dtype=np.uint8)
            fill[:] = _GAP_BGR
            p = np.vstack([p, fill])
        cols.append(p)
    strip = np.hstack(cols)
    k = _UPSCALE if len(boxes) == 1 else _UPSCALE_STRIP
    return cv2.resize(strip, (strip.shape[1] * k, strip.shape[0] * k),
                      interpolation=cv2.INTER_NEAREST)


# ---------------------------------------------------------------------
# difference from the ideal chart
# ---------------------------------------------------------------------

# Crops whose subject is the levels themselves: compared as delivered.
AS_DELIVERED = ("LEVELS",)


def difference_suffix(suffix: str) -> str:
    """The sidecar suffix of the difference image that goes with a crop."""
    return suffix[:-len(".png")] + "_diff.png"


def level_matched(Y, U, V, data):
    """The planes with the capture's fitted black level, luma gain and
    chroma gain taken out (float). Planes come back unchanged where the
    measurement has no usable fit."""
    luma = ((data or {}).get("levels") or {}).get("luma") or {}
    chroma = ((data or {}).get("levels") or {}).get("chroma") or {}
    Y, U, V = (np.asarray(p, dtype=np.float32) for p in (Y, U, V))
    gain, black = luma.get("gain"), luma.get("black_code")
    if gain and black is not None and gain > 0.2:
        Y = tp_chart.BLACK_Y10 + (Y - black) / gain
    cgain = chroma.get("gain")
    if cgain and cgain > 0.2:
        U = tp_chart.CHROMA_CENTER + (U - tp_chart.CHROMA_CENTER) / cgain
        V = tp_chart.CHROMA_CENTER + (V - tp_chart.CHROMA_CENTER) / cgain
    return Y, U, V


_SINC_HALF_TAPS = 24
REFINE_REACH_PX = 1.0             # how far a feature may be nudged to sit on the chart
_REFINE_MIN_GAIN = 0.02           # a nudge has to lower the difference by this share
_REFINE_MIN_STEP = 0.25           # and by this much, in 8-bit levels


def _resample_lines(lines: np.ndarray, at: np.ndarray) -> np.ndarray:
    """`lines` (rows, width, ...) read at the fractional columns `at`,
    each line with a long windowed sinc. That is flat to the top of the
    chart's frequency wedge; a short kernel (OpenCV's Lanczos) takes a
    tenth off the finest stripes for a fractional shift, which would show
    as a difference the capture does not have."""
    w = lines.shape[1]
    base = np.floor(at).astype(int)
    taps = np.arange(-_SINC_HALF_TAPS + 1, _SINC_HALF_TAPS + 1)
    offset = at[:, None] - (base[:, None] + taps[None, :])       # (columns, taps)
    weight = np.sinc(offset) * np.cos(0.5 * np.pi * offset / _SINC_HALF_TAPS) ** 2
    weight /= weight.sum(axis=1, keepdims=True)
    index = np.clip(base[:, None] + taps[None, :], 0, w - 1)
    out = np.zeros((lines.shape[0], len(at)) + lines.shape[2:], dtype=np.float64)
    shape = (1, len(at)) + (1,) * (lines.ndim - 2)
    for t in range(len(taps)):                    # one tap at a time: no (rows, cols, taps) array
        out += lines[:, index[:, t]] * weight[:, t].reshape(shape)
    return out


def _horizontal_only(M: np.ndarray) -> bool:
    return (abs(M[0, 1]) < 1e-9 and abs(M[1, 0]) < 1e-9 and abs(M[1, 1] - 1) < 1e-9
            and abs(M[1, 2]) < 1e-9)


def _onto_chart(image: np.ndarray, M: np.ndarray):
    """The capture resampled onto chart pixels, and which chart pixels it
    covers. `M` places a chart point in the capture. A capture is moved
    and scaled along the line only (see _resample_lines); any other
    placement falls back to OpenCV's Lanczos warp."""
    h, w = image.shape[:2]
    if not _horizontal_only(M):
        import cv2
        moved = cv2.warpAffine(image, M, (w, h),
                               flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        covered = cv2.warpAffine(np.ones((h, w), dtype=np.uint8), M, (w, h),
                                 flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
        return moved, covered
    at = M[0, 0] * np.arange(w, dtype=np.float64) + M[0, 2]     # where each chart pixel is
    covered = np.broadcast_to((at >= 0) & (at <= w - 1), (h, w))
    return _resample_lines(image, at).astype(np.float32), covered


def _capture_bgr(Y, U, V, data, match_levels: bool) -> np.ndarray:
    """The capture as the report shows it (BGR, 0..255, float), with its
    levels matched to the chart's first if asked."""
    if match_levels:
        Y, U, V = level_matched(Y, U, V, data)
    planes = [np.clip(np.rint(p), 0, 1023).astype(np.uint16) for p in (Y, U, V)]
    return tp_synthesize._yuv422p10_to_bgr8(*planes).astype(np.float32)


_IDEAL_BGR: Dict[Tuple[int, int, str], np.ndarray] = {}


def _ideal_bgr(w: int, h: int, variant: str) -> np.ndarray:
    key = (w, h, variant)
    if key not in _IDEAL_BGR:
        Y, U, V = tp_synthesize.synthesize(w, h, variant=variant)
        _IDEAL_BGR[key] = tp_synthesize._yuv422p10_to_bgr8(Y, U, V).astype(np.float32)
    return _IDEAL_BGR[key]


def _placement(data):
    meta = (data or {}).get("_meta") or {}
    M = np.asarray((meta.get("registration") or {}).get("affine")
                   or [[1, 0, 0], [0, 1, 0]], dtype=np.float64)
    return M, meta.get("chart_variant") or "standard"


def _absolute(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.abs(np.clip(a, 0, 255) - b)), 0, 255).astype(np.uint8)


def difference_frame(Y, U, V, data, match_levels: bool = True) -> np.ndarray:
    """|capture - ideal chart| over the whole canvas as BGR8, in chart
    coordinates, with the capture placed by its measured position alone.
    `Y, U, V` are the capture on the chart canvas (tp_measure.canvas_for)
    and `data` its measurement. Canvas the capture does not cover is
    painted the report's surface color."""
    M, variant = _placement(data)
    bgr = _capture_bgr(Y, U, V, data, match_levels)
    h, w = bgr.shape[:2]
    moved, covered = _onto_chart(bgr, M)
    diff = _absolute(moved, _ideal_bgr(w, h, variant))
    diff[~covered] = _GAP_BGR
    return diff


def _whole_box(box, frame_shape) -> Tuple[int, int, int, int]:
    """A chart box (x, y, w, h) as whole pixels (x0, y0, x1, y1) on the
    canvas, the way the crops themselves are cut."""
    x, y, w, h = box
    H, W = frame_shape[:2]
    x0, y0 = int(round(x)), int(round(y))
    return (max(0, x0), max(0, y0), min(W, x0 + int(round(w))), min(H, y0 + int(round(h))))


def box_difference(bgr: np.ndarray, ideal: np.ndarray, M: np.ndarray, box,
                   refine: bool = True) -> Tuple[np.ndarray, float]:
    """(|capture - ideal| over one chart box, the nudge applied in px).

    The measured position is a fit to the whole chart and can be a few
    tenths of a pixel out at any one feature, and a third of a pixel is
    enough to light up the finest stripes. So each box is nudged along
    the line, by up to REFINE_REACH_PX, to where it differs least from
    the chart; position is not what these pictures are about. A box is
    left where it is unless the nudge lowers the difference."""
    x0, y0, x1, y1 = _whole_box(box, bgr.shape)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0, 3), dtype=np.uint8), 0.0
    target = ideal[y0:y1, x0:x1]
    if not _horizontal_only(M):
        moved, covered = _onto_chart(bgr, M)
        out = _absolute(moved[y0:y1, x0:x1], target)
        out[~covered[y0:y1, x0:x1]] = _GAP_BGR
        return out, 0.0
    lines = bgr[y0:y1]
    columns = np.arange(x0, x1, dtype=np.float64)
    place = lambda nudge: _resample_lines(lines, M[0, 0] * columns + M[0, 2] + nudge)
    error = lambda nudge: float(np.abs(place(nudge) - target).mean())
    nudge = 0.0
    if refine:
        resting = error(0.0)
        coarse = np.arange(-REFINE_REACH_PX, REFINE_REACH_PX + 1e-9, 0.1)
        best = min(coarse, key=error)
        fine = np.arange(best - 0.08, best + 0.081, 0.02)
        best = float(min(fine, key=error))
        gain = resting - error(best)
        if (abs(best) <= REFINE_REACH_PX and gain > _REFINE_MIN_GAIN * resting
                and gain > _REFINE_MIN_STEP):
            nudge = best
    out = _absolute(place(nudge), target)
    at = M[0, 0] * columns + M[0, 2] + nudge
    out[:, (at < 0) | (at > bgr.shape[1] - 1)] = _GAP_BGR
    return out, nudge


def _assemble(parts: List[np.ndarray], n_boxes: int) -> np.ndarray:
    """Pieces set side by side with a gap and enlarged, as _strip does."""
    import cv2
    parts = [p for p in parts if p.size]
    if not parts:
        return np.zeros((4, 4, 3), dtype=np.uint8)
    height = max(p.shape[0] for p in parts)
    gap = np.empty((height, _GAP_PX, 3), dtype=np.uint8)
    gap[:] = _GAP_BGR
    cols = []
    for k, p in enumerate(parts):
        if k:
            cols.append(gap)
        if p.shape[0] < height:
            fill = np.empty((height - p.shape[0], p.shape[1], 3), dtype=np.uint8)
            fill[:] = _GAP_BGR
            p = np.vstack([p, fill])
        cols.append(p)
    strip = np.hstack(cols)
    k = _UPSCALE if n_boxes == 1 else _UPSCALE_STRIP
    return cv2.resize(strip, (strip.shape[1] * k, strip.shape[0] * k),
                      interpolation=cv2.INTER_NEAREST)


def differences(Y, U, V, data) -> Dict[str, np.ndarray]:
    """{crop key: difference image}, each the size of the ideal crop."""
    M, variant = _placement(data)
    matched = _capture_bgr(Y, U, V, data, True)
    delivered = _capture_bgr(Y, U, V, data, False)
    ideal = _ideal_bgr(matched.shape[1], matched.shape[0], variant)
    out = {}
    for key, (_, boxes) in _crops().items():
        bgr = delivered if key in AS_DELIVERED else matched
        out[key] = _assemble([box_difference(bgr, ideal, M, box)[0] for box in boxes],
                             len(boxes))
    return out


def _cut(Y, U, V, M) -> Dict[str, np.ndarray]:
    bgr = tp_synthesize._yuv422p10_to_bgr8(Y, U, V)
    return {key: _strip(bgr, M, boxes) for key, (_, boxes) in _crops().items()}


def build(capture_path: str, json_path: str,
          frame_index: int = 60) -> Dict[str, np.ndarray]:
    """Return {crop key: bgr8 image} for one measured capture."""
    with open(json_path) as f:
        data = json.load(f)
    M = np.asarray(data["_meta"]["registration"]["affine"], dtype=np.float32)
    Y_raw, U_raw, V_raw, _ = tp_measure.extract_frame(capture_path, frame_index)
    Y, U, V = tp_measure.canvas_for(Y_raw, U_raw, V_raw, data)
    return _cut(Y, U, V, M)


def build_with_differences(capture_path: str, json_path: str, frame_index: int = 60
                           ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """({crop key: image}, {crop key: difference image}) from one read
    of the capture."""
    with open(json_path) as f:
        data = json.load(f)
    M = np.asarray(data["_meta"]["registration"]["affine"], dtype=np.float32)
    Y_raw, U_raw, V_raw, _ = tp_measure.extract_frame(capture_path, frame_index)
    Y, U, V = tp_measure.canvas_for(Y_raw, U_raw, V_raw, data)
    return _cut(Y, U, V, M), differences(Y, U, V, data)


def ideal(variant: str = "standard") -> Dict[str, np.ndarray]:
    """The same crops from the synthesized chart: what each should show."""
    Y, U, V = tp_synthesize.synthesize(variant=variant)
    return _cut(Y, U, V, np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32))


def _main():
    import argparse
    import os
    import cv2
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("capture", help="capture file (mov/avi/...)")
    p.add_argument("json",    help="per-capture _stage2.json from tp_measure")
    p.add_argument("--outdir", required=True,
                   help="directory to write sidecar PNGs (uses json stem)")
    p.add_argument("--frame", type=int, default=60)
    args = p.parse_args()
    stem = os.path.splitext(os.path.basename(args.json))[0]
    crops, diffs = build_with_differences(args.capture, args.json, args.frame)
    suffixes = output_suffixes()
    for key, img in crops.items():
        for image, suffix in ((img, suffixes[key]),
                              (diffs[key], difference_suffix(suffixes[key]))):
            out = os.path.join(args.outdir, stem + suffix)
            cv2.imwrite(out, image)
            print(f"wrote {out} ({image.shape[1]}x{image.shape[0]})")


if __name__ == "__main__":
    _main()
