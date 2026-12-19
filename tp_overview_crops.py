"""tp_overview_crops: cut the chart features each report section is
about out of a located capture, as small PNG sidecars the report shows
beside its tables.

Outputs (per capture, alongside the _stage2.json):
  <stem>_overview_burst_3p58.png      3.58 MHz burst
  <stem>_overview_burst_300TVL.png    300 TVL diagonal burst
  <stem>_overview_burst_400TVL.png    400 TVL diagonal burst
  <stem>_overview_radial.png          radial wedge
  <stem>_overview_levels.png          PLUGE white, grey and black
  <stem>_overview_chroma_bursts.png   0.5 / 1.0 / 1.5 MHz colour bursts
  <stem>_overview_pulses.png          2T pulses on grey, on black, on white
  <stem>_overview_vertical.png        100 / 200 / 300 TVL vertical bursts

Each image is one or more chart boxes side by side, nearest-neighbour
upscaled BGR8 (4x for a single box, 3x for a row of three), no
annotation. The report shows them at that size: scaling fine stripes by
anything but a whole number draws a pattern that is not in the capture. The boxes are chart coordinates placed
through the capture's own affine, so a crop follows the picture where
the capture put it. `ideal()` cuts the same boxes out of the synthesized
chart for the report's reference figure.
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
_GAP_BGR = (38, 32, 29)           # the report's surface colour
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
        # the end itself in its centre: a centre that cannot be told from
        # its surround is an end that has been clipped.
        "LEVELS":            ("_overview_levels.png",
                              [_extent_box(_by_id(tp_chart.PLUGE_REGIONS, rid))
                               for rid in ("PLUGE_WHITE_OUTER", "PLUGE_GREY",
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
    crops = build(args.capture, args.json, args.frame)
    suffixes = output_suffixes()
    for key, img in crops.items():
        out = os.path.join(args.outdir, stem + suffixes[key])
        cv2.imwrite(out, img)
        print(f"wrote {out} ({img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    _main()
