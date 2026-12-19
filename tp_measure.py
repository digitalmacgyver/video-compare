#!/usr/bin/env python3
"""tp_measure: per-capture SW2 measurement.

Pipeline: probe -> extract single frame (no deinterlace) -> pad to 720x486 ->
register against ideal -> sample tartan + gray patches -> write JSON.

CLI:
    python tp_measure.py <capture> --frame N --output cap.json
"""

from __future__ import annotations
import json
import os
import subprocess
from typing import Optional, Any, Dict, Tuple

import numpy as np

import common  # existing module
import tp_chart
import tp_register


_TOOL_VERSION = "tp_measure 0.1"


def _probe_stream(capture_path: str) -> Tuple[str, str]:
    """(field_order, codec_name) of the first video stream."""
    probe_cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=field_order,codec_name",
        "-of", "default=nw=1", capture_path,
    ]
    probe_out = subprocess.check_output(probe_cmd, text=True)
    field_order = "unknown"
    codec_name = "unknown"
    for line in probe_out.strip().splitlines():
        k, _, v = line.partition("=")
        if k == "field_order":
            field_order = v.strip() or "unknown"
        elif k == "codec_name":
            codec_name = v.strip() or "unknown"
    return field_order, codec_name


def extract_frames(
    capture_path: str, frame_index: int = 60, n_frames: int = 1,
) -> Tuple[list, Dict[str, Any]]:
    """Decode up to `n_frames` consecutive yuv422p10le frames starting at
    `frame_index`, in one ffmpeg pass. Returns ([(Y, U, V), ...], meta).
    Fewer frames are returned when the file ends early; at least one is
    required.

    Uses ffmpeg with NO deinterlace filter: interlaced sources are weaved
    (lines as-stored).
    """
    width, height = common.probe_video(capture_path)
    field_order, codec_name = _probe_stream(capture_path)
    first = int(frame_index)
    last = first + max(1, int(n_frames)) - 1
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", capture_path,
        "-vf", f"select=between(n\\,{first}\\,{last})",
        "-vsync", "0",
        "-frames:v", str(last - first + 1),
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    y_size = width * height
    u_size = (width // 2) * height
    frame_bytes = (y_size + u_size + u_size) * 2
    got = len(raw) // frame_bytes
    if got < 1 or len(raw) % frame_bytes:
        raise RuntimeError(
            f"ffmpeg returned {len(raw)} bytes; expected a multiple of "
            f"{frame_bytes} for {width}x{height} yuv422p10le"
        )
    frames = []
    for i in range(got):
        arr = np.frombuffer(raw, dtype=np.uint16, count=frame_bytes // 2,
                            offset=i * frame_bytes)
        Y = arr[:y_size].reshape(height, width).copy()
        U = arr[y_size:y_size + u_size].reshape(height, width // 2).copy()
        V = arr[y_size + u_size:].reshape(height, width // 2).copy()
        frames.append((Y, U, V))

    meta: Dict[str, Any] = {
        "capture": capture_path,
        "frame_index": first,
        "frames_read": got,
        "raster_in": [width, height],
        "field_order": field_order,
        "codec_name": codec_name,
        "progressive_warning": (field_order == "progressive"),
        "decode": {
            "deinterlace": "none-weave-only",
            "pix_fmt": "yuv422p10le",
        },
    }
    return frames, meta


def extract_frame(
    capture_path: str, frame_index: int = 60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Decode a single yuv422p10le frame from `capture_path` at `frame_index`."""
    frames, meta = extract_frames(capture_path, frame_index, 1)
    meta.pop("frames_read", None)
    Y, U, V = frames[0]
    return Y, U, V, meta


def pad_to_486(
    Y: np.ndarray, U: np.ndarray, V: np.ndarray,
    row_offset: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Place a capture on the 486-line chart canvas: chart row r becomes
    row r. Rows the capture does not contain are filled with the grey
    background. No horizontal padding (NTSC active is always 720 wide;
    mismatches raise).

    row_offset is the capture row of chart row 0, as found by
    tp_locate.locate(); when omitted the frame is located here. If the
    chart cannot be found the frame is centred, as a last resort.
    """
    import tp_locate
    height = Y.shape[0]
    width = Y.shape[1]
    if width != 720:
        raise ValueError(f"unexpected width {width}; expected 720")
    if height > 486 + 2 * tp_locate.MAX_ROW_SEARCH:
        raise ValueError(f"height {height} is not an NTSC SD raster")
    if row_offset is None:
        found = tp_locate.locate(Y)
        row_offset = found["row_offset"]
        if row_offset is None:
            row_offset = -((486 - height) // 2)
    Yc, Uc, Vc, present = tp_locate.to_canvas(Y, U, V, int(row_offset))
    rows = np.where(present)[0]
    top = int(rows[0]) if rows.size else 0
    bottom = int(485 - rows[-1]) if rows.size else 0
    return Yc, Uc, Vc, {
        "top": top, "bottom": bottom, "left": 0, "right": 0,
        "row_offset": int(row_offset),
    }


def canvas_for(Y, U, V, data: Optional[Dict[str, Any]] = None):
    """Place a capture on the chart canvas the way a measurement JSON did
    (its recorded row offset), so sidecar images line up with the numbers.
    Without a recorded offset the frame is located afresh."""
    reg = ((data or {}).get("_meta") or {}).get("registration") or {}
    Yc, Uc, Vc, _ = pad_to_486(Y, U, V, reg.get("row_offset"))
    return Yc, Uc, Vc


def _apply_affine(M: np.ndarray, x: float, y: float) -> Tuple[float, float]:
    a, b, tx = M[0]
    c, d, ty = M[1]
    return float(a * x + b * y + tx), float(c * x + d * y + ty)


# =====================================================================
# Region validity
# =====================================================================
#
# A measurement window is only as good as the picture under it. The
# raster report says which chart rows and capture columns hold chart
# picture; every region is checked against that before it is measured.
#
#   ok            the whole window is picture
#   partial       part of the window is picture; level patches are
#                 measured on that part, other features are flagged
#   out_of_frame  none of it is picture (or too little to measure)
#   contaminated  the window is picture but fails a self-check, so its
#                 number is not to be trusted

# Next to an edge where picture was lost, stay clear of the transition
# (overshoot, and chroma that takes several pixels to settle).
EDGE_GUARD_PX = 4.0
EDGE_GUARD_LINES = 1.0
MIN_PATCH_COVERAGE = 0.25
MIN_PATCH_PIXELS = 24


def usable_area(raster: Optional[Dict[str, Any]]) -> Tuple[float, float, float, float]:
    """Inclusive canvas bounds (x0, x1, y0, y1) that measurements may use.
    With no raster report the whole canvas is usable."""
    if not raster:
        return 0.0, 719.0, 0.0, 485.0
    vb = raster["valid_box"]
    x0 = vb["x0"] + (EDGE_GUARD_PX if raster["px_lost"]["left"] else 0.0)
    x1 = vb["x1"] - (EDGE_GUARD_PX if raster["px_lost"]["right"] else 0.0)
    y0 = vb["y0"] + (EDGE_GUARD_LINES if raster["lines_lost"]["top"] else 0.0)
    y1 = vb["y1"] - (EDGE_GUARD_LINES if raster["lines_lost"]["bottom"] else 0.0)
    return x0, x1, y0, y1


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def region_validity(box, affine, raster: Optional[Dict[str, Any]],
                    min_coverage: float = MIN_PATCH_COVERAGE) -> Dict[str, Any]:
    """Check a region against the picture the capture actually holds.

    box is (x, y, w, h) in chart coordinates; affine maps chart to canvas.
    Returns status, coverage (fraction of the window that is usable
    picture), reasons (plain language, one per edge that cuts it) and
    window = [x0, y0, x1, y1], the usable part in canvas pixels (end
    exclusive)."""
    import math
    x, y, w, h = box
    M = np.asarray(affine, dtype=np.float64)
    cx0 = int(round(M[0, 0] * x + M[0, 2]))
    cx1 = cx0 + max(1, int(round(M[0, 0] * w)))
    cy0 = int(round(M[1, 1] * y + M[1, 2]))
    cy1 = cy0 + max(1, int(round(M[1, 1] * h)))
    ax0, ax1, ay0, ay1 = usable_area(raster)
    ux0 = max(cx0, int(math.ceil(ax0)))
    ux1 = min(cx1, int(math.floor(ax1)) + 1)
    uy0 = max(cy0, int(math.ceil(ay0)))
    uy1 = min(cy1, int(math.floor(ay1)) + 1)
    area = (cx1 - cx0) * (cy1 - cy0)
    usable = max(0, ux1 - ux0) * max(0, uy1 - uy0)
    coverage = usable / area if area else 0.0

    reasons = []
    if raster:
        lost, px = raster["lines_lost"], raster["px_lost"]
        if uy0 > cy0 or (usable == 0 and cy1 - 1 < ay0):
            reasons.append(f"top {_plural(lost['top'], 'chart line')} missing")
        if uy1 < cy1 or (usable == 0 and cy0 > ay1):
            reasons.append(f"bottom {_plural(lost['bottom'], 'chart line')} missing")
        if ux0 > cx0 or (usable == 0 and cx1 - 1 < ax0):
            reasons.append(f"left {px['left']} px of the chart missing")
        if ux1 < cx1 or (usable == 0 and cx0 > ax1):
            reasons.append(f"right {px['right']} px of the chart missing")

    if usable == 0 or coverage < min_coverage:
        status = "out_of_frame"
        if usable and not reasons:
            reasons.append("too little of the region is in the picture")
    elif coverage < 0.999:
        status = "partial"
    else:
        status = "ok"
    return {
        "status": status,
        "coverage": float(coverage),
        "reasons": reasons,
        "window": [int(ux0), int(uy0), int(max(ux0, ux1)), int(max(uy0, uy1))],
    }


def _region_box(region: Dict[str, Any]):
    """The (x, y, w, h) a region is measured in."""
    for key in ("ideal_box", "sample_box", "box", "sample_strip", "cell_box",
                "travel_box"):
        if key in region:
            box = region[key]
            if isinstance(box, dict):
                return (box["x"], box["y"], box["width"], box["height"])
            return tuple(box)
    if "extent" in region:
        xl, yt, xr, yb = region["extent"]
        return (xl, yt, xr - xl, yb - yt)
    raise KeyError(f"region {region.get('id')} has no box")


def all_region_validity(affine, raster) -> Dict[str, Dict[str, Any]]:
    """Validity of every catalogued measurement region, by id."""
    out: Dict[str, Dict[str, Any]] = {}
    groups = (
        tp_chart.TARTAN_REGIONS, tp_chart.TARTAN_REGIONS_RIGHT,
        tp_chart.GRAY_REGIONS, tp_chart.GRAY_REGIONS_RIGHT,
        tp_chart.BURST_REGIONS, tp_chart.VERTICAL_BURST_REGIONS,
        tp_chart.CHROMA_STAIRCASE_REGIONS, [tp_chart.RED_BLOCK],
        tp_chart.PULSE_REGIONS, tp_chart.PLUGE_REGIONS,
        [tp_chart.RADIAL_WEDGE], tp_chart.ARTIFACT_REGIONS,
        [dict(tp_chart.ZONE_PLATE, id="ZONE_PLATE")],
    )
    for group in groups:
        for region in group:
            v = region_validity(_region_box(region), affine, raster,
                                min_coverage=0.0)
            v.pop("window")
            out[region["id"]] = v
    return out


def worst_validity(validity: Dict[str, Dict[str, Any]], ids) -> Dict[str, Any]:
    """Summarise several regions' validity: the worst status, the lowest
    coverage and the union of reasons."""
    order = {"ok": 0, "partial": 1, "out_of_frame": 2}
    status, coverage, reasons = "ok", 1.0, []
    for rid in ids:
        v = validity.get(rid)
        if v is None:
            continue
        if order[v["status"]] > order[status]:
            status = v["status"]
        coverage = min(coverage, v["coverage"])
        for r in v["reasons"]:
            if r not in reasons:
                reasons.append(r)
    return {"status": status, "coverage": float(coverage), "reasons": reasons}


# =====================================================================
# Level patches (tartan colours and gray steps)
# =====================================================================
#
# Each patch is flat, so the measurement is simple; what matters is that
# it cannot be quietly wrong. The window is the catalogued inset of the
# patch, clipped to the usable picture. The value is the interquartile
# mean (immune to a quarter of the window being something else), averaged
# over several frames. Self-checks then decide whether to trust it:
#
#   uniformity  the window must be one flat population
#   agreement   the chart carries every colour and grey level two or
#               three times (left and right sets); they must agree

NONUNIFORM_Y_CODES = 16.0     # a pixel this far from the median is "other"
NONUNIFORM_C_CODES = 24.0
MAX_NONUNIFORM_Y = 0.25       # more than this fraction of "other": not flat
MAX_NONUNIFORM_C = 0.40
PATCH_AGREE_Y = 12.0          # codes between patches of the same colour
PATCH_AGREE_C = 16.0
N_LEVEL_FRAMES = 5


def _iqm(a: np.ndarray) -> float:
    """Interquartile mean."""
    v = np.sort(np.asarray(a, dtype=np.float64).ravel())
    k = v.size // 4
    return float(v[k:v.size - k].mean())


def _robust_sd(a: np.ndarray) -> float:
    v = np.asarray(a, dtype=np.float64).ravel()
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def _nonuniform(a: np.ndarray, limit: float) -> float:
    v = np.asarray(a, dtype=np.float64).ravel()
    return float((np.abs(v - np.median(v)) > limit).mean())


def _saturation_pct(measured, expected) -> Optional[float]:
    c = tp_chart.CHROMA_CENTER
    ideal = ((expected[1] - c) ** 2 + (expected[2] - c) ** 2) ** 0.5
    if ideal <= 1e-6:
        return None
    got = ((measured[1] - c) ** 2 + (measured[2] - c) ** 2) ** 0.5
    return float(got / ideal * 100.0)


def sample_patch(frames, region: Dict[str, Any], affine,
                 raster: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Measure one level patch.

    frames is a list of (Y, U, V) canvases (one or more frames of the
    same capture); affine maps chart to canvas coords; raster is the
    locator's raster report (None = the whole canvas is picture).
    """
    e = region["expected"]
    expected = [e["y10"], e["u10"], e["v10"]]
    v = region_validity(region["ideal_box"], affine, raster)
    x0, y0, x1, y1 = v["window"]
    out: Dict[str, Any] = {
        "id": region["id"],
        "name": region["name"],
        "ideal_yuv10": expected,
        "measured_yuv10": None,
        "delta_yuv10": None,
        "sat_pct_vs_ideal": None,
        "status": v["status"],
        "coverage": v["coverage"],
        "reasons": list(v["reasons"]),
        "patch_size_px": [x1 - x0, y1 - y0],
        "window_capture": [x0, y0, x1, y1],
        "patch_center_capture_xy": [(x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0],
        "n_frames": 0,
        "spread_yuv10": None,
        "nonuniform_frac_yuv": None,
        "temporal_std_yuv10": None,
    }
    # Chroma is co-sited with even luma samples.
    c0 = (x0 + 1) // 2
    c1 = (x1 - 1) // 2 + 1
    if (v["status"] == "out_of_frame" or (x1 - x0) * (y1 - y0) < MIN_PATCH_PIXELS
            or c1 <= c0):
        out["status"] = "out_of_frame"
        if not out["reasons"]:
            out["reasons"].append("too little of the region is in the picture")
        return out

    means, spreads, nonuni = [], [], []
    for Y, U, V in frames:
        yp = Y[y0:y1, x0:x1]
        up = U[y0:y1, c0:c1]
        vp = V[y0:y1, c0:c1]
        means.append([_iqm(yp), _iqm(up), _iqm(vp)])
        spreads.append([_robust_sd(yp), _robust_sd(up), _robust_sd(vp)])
        nonuni.append([_nonuniform(yp, NONUNIFORM_Y_CODES),
                       _nonuniform(up, NONUNIFORM_C_CODES),
                       _nonuniform(vp, NONUNIFORM_C_CODES)])
    means = np.asarray(means)
    measured = [float(x) for x in means.mean(axis=0)]
    out["measured_yuv10"] = measured
    out["delta_yuv10"] = [measured[i] - expected[i] for i in range(3)]
    out["sat_pct_vs_ideal"] = _saturation_pct(measured, expected)
    out["n_frames"] = len(frames)
    out["spread_yuv10"] = [float(x) for x in np.median(np.asarray(spreads), axis=0)]
    out["nonuniform_frac_yuv"] = [float(x) for x in np.median(np.asarray(nonuni), axis=0)]
    if len(frames) > 1:
        out["temporal_std_yuv10"] = [float(x) for x in means.std(axis=0)]

    # Self-check: one flat population. For a gray step only luma is the
    # measurement; chroma disturbance there is reported, not disqualifying.
    ny, nu, nv = out["nonuniform_frac_yuv"]
    is_gray = region.get("kind") == "gray_step"
    if ny > MAX_NONUNIFORM_Y:
        out["status"] = "contaminated"
        out["reasons"].append(
            f"window is not uniform: {ny * 100:.0f}% of luma samples differ")
    elif not is_gray and max(nu, nv) > MAX_NONUNIFORM_C:
        out["status"] = "contaminated"
        out["reasons"].append(
            f"window is not uniform: {max(nu, nv) * 100:.0f}% of chroma samples differ")
    return out


def sample_region(
    Y: np.ndarray, U: np.ndarray, V: np.ndarray,
    region: Dict[str, Any], affine: np.ndarray,
    raster: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Measure one level patch from a single frame (see sample_patch)."""
    return sample_patch([(Y, U, V)], region, affine, raster)


def _gray_entry(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Reshape a sampled gray-step patch into the gray-list form."""
    m = patch["measured_yuv10"]
    out = {
        "id": patch["id"],
        "name": patch["name"],
        "ideal_y10": patch["ideal_yuv10"][0],
        "measured_y10": None if m is None else m[0],
        "delta_y10": None if m is None else m[0] - patch["ideal_yuv10"][0],
        "u10": None if m is None else m[1],
        "v10": None if m is None else m[2],
    }
    for key in ("status", "coverage", "reasons", "patch_size_px",
                "window_capture", "n_frames", "spread_yuv10",
                "nonuniform_frac_yuv", "temporal_std_yuv10"):
        out[key] = patch[key]
    return out


def _combine_patches(patches: list, gray: bool) -> Dict[str, Any]:
    """One result for a colour (or grey level) from all its patches.

    Fully visible patches are preferred to partial ones. When the
    patches used disagree by more than noise the result is flagged
    contaminated: something is wrong with at least one of them and
    there is no telling which."""
    usable = [p for p in patches
              if p["measured_yuv10"] is not None
              and p["status"] in ("ok", "partial")]
    full = [p for p in usable if p["status"] == "ok"]
    used = full or usable
    reasons: list = []
    measured = None
    spread = None
    if used:
        vals = np.asarray([p["measured_yuv10"] for p in used])
        measured = [float(x) for x in vals.mean(axis=0)]
        status = "ok" if full else "partial"
        if len(usable) > 1:
            allv = np.asarray([p["measured_yuv10"] for p in usable])
            spread = [float(x) for x in (allv.max(axis=0) - allv.min(axis=0))]
            if spread[0] > PATCH_AGREE_Y:
                status = "contaminated"
                reasons.append(f"patches disagree by {spread[0]:.0f} codes in luma")
            elif not gray and max(spread[1:]) > PATCH_AGREE_C:
                status = "contaminated"
                reasons.append(
                    f"patches disagree by {max(spread[1:]):.0f} codes in chroma")
        if status == "partial":
            for p in used:
                for r in p["reasons"]:
                    if r not in reasons:
                        reasons.append(r)
    else:
        # Nothing usable: say why, from the patches themselves.
        status = ("contaminated"
                  if any(p["status"] == "contaminated" for p in patches)
                  else "out_of_frame")
        for p in patches:
            for r in p["reasons"]:
                if r not in reasons:
                    reasons.append(r)
    return {
        "measured_yuv10": measured,
        "status": status,
        "reasons": reasons,
        "patch_range_yuv10": spread,
        "patches": [{"id": p["id"], "status": p["status"],
                     "coverage": p["coverage"], "used": p in used}
                    for p in patches],
    }


def combine_colors(patches: list) -> list:
    """Group sampled tartan patches (both sets) by colour."""
    out = []
    names = []
    for p in patches:
        if p["name"] not in names:
            names.append(p["name"])
    for name in names:
        group = [p for p in patches if p["name"] == name]
        c = _combine_patches(group, gray=False)
        ideal = group[0]["ideal_yuv10"]
        m = c["measured_yuv10"]
        out.append({
            "id": name.rsplit("_", 1)[0],
            "name": name,
            "ideal_yuv10": ideal,
            "measured_yuv10": m,
            "delta_yuv10": None if m is None else [m[i] - ideal[i] for i in range(3)],
            "sat_pct_vs_ideal": None if m is None else _saturation_pct(m, ideal),
            "status": c["status"],
            "reasons": c["reasons"],
            "patch_range_yuv10": c["patch_range_yuv10"],
            "patches": c["patches"],
        })
    return out


def combine_gray_levels(patches: list) -> list:
    """Group sampled gray-step patches (both sets) by level; ids G1..G4."""
    out = []
    for step in (1, 2, 3, 4):
        name = f"gray_step_{step * 20}"
        group = [p for p in patches if p["name"] == name]
        if not group:
            continue
        c = _combine_patches(group, gray=True)
        ideal = group[0]["ideal_yuv10"]
        m = c["measured_yuv10"]
        out.append({
            "id": f"G{step}",
            "name": name,
            "ideal_y10": ideal[0],
            "measured_y10": None if m is None else m[0],
            "delta_y10": None if m is None else m[0] - ideal[0],
            "u10": None if m is None else m[1],
            "v10": None if m is None else m[2],
            "status": c["status"],
            "reasons": c["reasons"],
            "patch_range_yuv10": c["patch_range_yuv10"],
            "patches": c["patches"],
        })
    return out


def _attach_validity(block, validity: Dict[str, Dict[str, Any]]) -> None:
    """Add a `validity` entry to each region of a measurement block
    (regions as a dict keyed by id, or a list of dicts with ids), and a
    block-level summary of the worst case."""
    if not isinstance(block, dict) or "regions" not in block:
        return
    regions = block["regions"]
    items = (regions.items() if isinstance(regions, dict)
             else [(r.get("id"), r) for r in regions])
    ids = []
    for rid, entry in items:
        if isinstance(entry, dict) and rid in validity:
            entry["validity"] = validity[rid]
            ids.append(rid)
    block["validity"] = worst_validity(validity, ids)


def _trusted(entries: list) -> list:
    """Entries whose numbers may be used in a fit."""
    return [e for e in entries or []
            if e.get("status", "ok") in ("ok", "partial")]


import hashlib
import sys


def _ideal_for_md5():
    import tp_synthesize
    return tp_synthesize.synthesize(720, 486)


def _ideal_frame_md5() -> str:
    Y, U, V = _ideal_for_md5()
    h = hashlib.md5()
    h.update(Y.tobytes())
    h.update(U.tobytes())
    h.update(V.tobytes())
    return h.hexdigest()


def fit_gray_ramp(grays: list) -> Dict[str, Any]:
    """Fit measured Y10 = slope * ideal_Y10 + intercept across the 4 gray steps,
    plus report RMS residuals against two classical NTSC pedestal-mismatch
    hypotheses. Returns a JSON-serializable dict; or None if input is malformed.

    The pedestal hypotheses assume the chart is the canonical NTSC-M SW2
    generated with 7.5 IRE setup. The 4 gray boxes are then at
    {26, 44.5, 62.5, 81} IRE in the analog signal.

      Mode A: decoder ignores setup but signal has it
              -> Y_meas = 64 + v_IRE/100 * 876
      Mode B: decoder expects setup but signal has none (PAL/NTSC-J)
              -> Y_meas = 64 + (v_IRE_no_setup - 7.5)/92.5 * 876
                 with v_IRE_no_setup in {20, 40, 60, 80}
    """
    import math
    if len(grays) != 4:
        return None
    by_id = {g["id"]: g for g in grays}
    pairs = []
    for gid in ("G1", "G2", "G3", "G4"):
        if gid not in by_id:
            return None
        g = by_id[gid]
        if g.get("measured_y10") is None:
            return None
        pairs.append((g["ideal_y10"], g["measured_y10"]))
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    den = sum((xs[i] - mx) ** 2 for i in range(n))
    if den <= 0:
        return None
    slope = num / den
    intercept = my - slope * mx
    gain_pct_loss = (1.0 - slope) * 100.0
    pred_black = slope * 64 + intercept
    pred_white = slope * 940 + intercept

    def _rms(predicted):
        return math.sqrt(sum((ys[i] - predicted[i]) ** 2 for i in range(n)) / n)

    pred_linear = [slope * xs[i] + intercept for i in range(n)]
    pred_mode_a = [64 + v / 100.0 * 876 for v in (26, 44.5, 62.5, 81)]
    pred_mode_b = [64 + (v - 7.5) / 92.5 * 876 for v in (20, 40, 60, 80)]
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "gain_pct_loss": float(gain_pct_loss),
        "predicted_y10_at_black": float(pred_black),
        "predicted_y10_at_white": float(pred_white),
        "rms_linear": float(_rms(pred_linear)),
        "rms_pedestal_a": float(_rms(pred_mode_a)),
        "rms_pedestal_b": float(_rms(pred_mode_b)),
    }


# --- Signal-level diagnosis (gain / matrix / gamma hypotheses) ---------------
# Ported from the one-off sw2_analysis hypothesis test: given the tartan and
# gray patch measurements, decide WHY levels are off rather than just by how
# much. Everything is derived from the per-patch JSON fields, so tp_compare
# can recompute it for older JSONs that lack the block.

_KR_KB_601 = (0.299, 0.114)
_KR_KB_709 = (0.2126, 0.0722)


def _yuv10_to_rgb_norm(y10, u10, v10, kr_kb):
    """Limited-range 10-bit YUV -> unclamped R'G'B' for the given matrix."""
    kr, kb = kr_kb
    kg = 1.0 - kr - kb
    y = (y10 - tp_chart.BLACK_Y10) / tp_chart.Y_RANGE
    cb = (u10 - tp_chart.CHROMA_CENTER) / 896.0
    cr = (v10 - tp_chart.CHROMA_CENTER) / 896.0
    r = y + 2.0 * (1.0 - kr) * cr
    b = y + 2.0 * (1.0 - kb) * cb
    g = (y - kr * r - kb * b) / kg
    return r, g, b


def _rgb_norm_to_yuv10(r, g, b, kr_kb):
    kr, kb = kr_kb
    y = kr * r + (1.0 - kr - kb) * g + kb * b
    return (
        tp_chart.BLACK_Y10 + tp_chart.Y_RANGE * y,
        tp_chart.CHROMA_CENTER + 896.0 * 0.5 * (b - y) / (1.0 - kb),
        tp_chart.CHROMA_CENTER + 896.0 * 0.5 * (r - y) / (1.0 - kr),
    )


def _convert_matrix(yuv10, src, dst):
    """What a (mis)applied src->dst colour-matrix conversion does to a code
    triple: decode with `src` coefficients, re-encode with `dst`."""
    return _rgb_norm_to_yuv10(*_yuv10_to_rgb_norm(*yuv10, src), dst)


def _fit_levels(pred_colors, meas_colors, gray_pairs):
    """Best luma gain+offset and complex chroma gain mapping `pred` -> `meas`.

    Luma uses the gray steps plus the colour patches; chroma uses the colour
    patches only. Returns the fit plus the combined YUV RMS residual over the
    colour patches (10-bit codes)."""
    xs = np.array([p[0] for p in gray_pairs] + [p[0] for p in pred_colors])
    ys = np.array([p[1] for p in gray_pairs] + [m[0] for m in meas_colors])
    slope, intercept = np.polyfit(xs, ys, 1)
    luma_res = ys - (slope * xs + intercept)
    c0 = tp_chart.CHROMA_CENTER
    zp = np.array([complex(p[1] - c0, p[2] - c0) for p in pred_colors])
    zm = np.array([complex(m[1] - c0, m[2] - c0) for m in meas_colors])
    c = np.sum(zm * np.conj(zp)) / np.sum(np.abs(zp) ** 2)
    chroma_res = zm - c * zp
    n_gray = len(gray_pairs)
    rms_yuv = float(np.sqrt(np.mean(luma_res[n_gray:] ** 2
                                    + np.abs(chroma_res) ** 2)))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "luma_rms": float(np.sqrt(np.mean(luma_res ** 2))),
        "chroma_gain": float(abs(c)),
        "hue_deg": float(np.degrees(np.angle(c))),
        "chroma_rms": float(np.sqrt(np.mean(np.abs(chroma_res) ** 2))),
        "rms_yuv": rms_yuv,
    }


def _db(ratio):
    return float(20.0 * np.log10(ratio)) if ratio > 0 else None


def diagnose_levels(tartan: list, grays: list) -> Dict[str, Any]:
    """Explain level errors from the tartan + gray patches.

    Fits luma gain/offset (gray steps + colour patches) and a complex chroma
    gain (saturation + hue rotation), then scores competing explanations:

      matrix  - Rec.601 (correct) vs a 601->709 conversion vs a 709->601
                conversion somewhere in the chain. Each hypothesis gets its
                own free gain fit, so a plain gain error cannot masquerade as
                a matrix error. Gray patches are matrix-invariant.
      gamma   - power-law fit of the gray ramp about black; a transfer-curve
                error bends the ramp, a gain error does not.

    Returns a JSON-serializable dict, or None when there is too little data.
    """
    colors = [(t["ideal_yuv10"], t["measured_yuv10"]) for t in tartan or []
              if t.get("ideal_yuv10") and t.get("measured_yuv10")
              and not any(v != v for v in t["measured_yuv10"])]
    gray_pairs = [(g["ideal_y10"], g["measured_y10"]) for g in grays or []
                  if g.get("ideal_y10") is not None
                  and g.get("measured_y10") is not None
                  and g["measured_y10"] == g["measured_y10"]]
    if len(colors) < 3 or len(gray_pairs) < 2:
        return None
    ideal = [c[0] for c in colors]
    meas = [c[1] for c in colors]

    hypotheses = {
        "rec601": ideal,
        "conv_601_to_709": [_convert_matrix(p, _KR_KB_601, _KR_KB_709) for p in ideal],
        "conv_709_to_601": [_convert_matrix(p, _KR_KB_709, _KR_KB_601) for p in ideal],
    }
    fits = {k: _fit_levels(pred, meas, gray_pairs) for k, pred in hypotheses.items()}
    base = fits["rec601"]
    luma_db = _db(base["slope"])
    chroma_db = _db(base["chroma_gain"])

    # Gamma: (Y-black)/range measured = g * ideal^gamma, fitted in log-log.
    gamma = None
    gx = np.array([(p[0] - tp_chart.BLACK_Y10) / tp_chart.Y_RANGE for p in gray_pairs])
    gy = np.array([(p[1] - tp_chart.BLACK_Y10) / tp_chart.Y_RANGE for p in gray_pairs])
    if len(gray_pairs) >= 3 and np.all(gx > 0) and np.all(gy > 0):
        exponent, log_g = np.polyfit(np.log(gx), np.log(gy), 1)
        pred_pow = np.exp(log_g) * gx ** exponent
        g_slope, g_int = np.polyfit(gx, gy, 1)
        gamma = {
            "exponent": float(exponent),
            "rms_power_law": float(np.sqrt(np.mean((gy - pred_pow) ** 2)) * tp_chart.Y_RANGE),
            "rms_linear": float(np.sqrt(np.mean((gy - (g_slope * gx + g_int)) ** 2)) * tp_chart.Y_RANGE),
        }

    return {
        "n_color_patches": len(colors),
        "n_gray_patches": len(gray_pairs),
        "luma": {
            "gain": base["slope"],
            "gain_db": luma_db,
            "offset_at_black_y10": base["slope"] * tp_chart.BLACK_Y10
                                   + base["intercept"] - tp_chart.BLACK_Y10,
            "rms": base["luma_rms"],
        },
        "chroma": {
            "gain": base["chroma_gain"],
            "gain_db": chroma_db,
            "hue_deg": base["hue_deg"],
            "rms": base["chroma_rms"],
        },
        "matrix": {
            "rms_yuv": {k: f["rms_yuv"] for k, f in fits.items()},
            "best": min(fits, key=lambda k: fits[k]["rms_yuv"]),
        },
        "gamma": gamma,
    }


def _ser_pt(p):
    if p is None:
        return None
    return [float(p[0]), float(p[1])]


def _build_geometry_block(reg_full):
    """Convert the in-memory geometry from register_with_geometry into the
    JSON shape documented in the Stage 2 design spec."""
    geom = reg_full.get("geometry")
    if geom is None:
        return None
    initial = reg_full["initial"]
    final = reg_full["final"]

    tris_out = {}
    for tid, t in geom["fiducials"]["triangles"].items():
        if t is None:
            tris_out[tid] = None
            continue
        tris_out[tid] = {
            "back_corner_1": _ser_pt(t["back_corner_1"]),
            "back_corner_2": _ser_pt(t["back_corner_2"]),
            "back_midpoint": _ser_pt(t["back_midpoint"]),
            "apex_inferred": _ser_pt(t["apex_inferred"]),
            "apex_detected": _ser_pt(t["apex_detected"]),
            "confidence":    float(t["confidence"]),
            "failure_reason": None,
        }
    cross_out = None
    rc = geom["fiducials"]["cross"]
    if rc is not None:
        cross_out = {
            "center": [float(rc["x"]), float(rc["y"])],
            "h_arm_len_px": float(rc["h_arm_len_px"]),
            "v_arm_len_px": float(rc["v_arm_len_px"]),
            "confidence":   float(rc["confidence"]),
        }
    circle_out = None
    bc = geom["fiducials"]["circle"]
    if bc is not None:
        circle_out = {
            "center":      [float(bc["cx"]), float(bc["cy"])],
            "rx":          float(bc["rx"]),
            "ry":          float(bc["ry"]),
            "rx_horizontal_px": float(bc.get("rx_horizontal_px", 0.0)),
            "ry_vertical_px":   float(bc.get("ry_vertical_px", 0.0)),
            "rotation_deg": float(bc["rotation_deg"]),
            "fit_rms":     float(bc["fit_rms"]),
            "confidence":  float(bc["confidence"]),
        }

    derived = geom["derived"]
    derived_out = {}
    for key in ("active_picture_box", "picture_extent_px",
                "picture_offset_from_ideal", "corner_skew_px",
                "cross_offset_from_ideal",
                "aperture_symmetry", "aspect_ratio_check",
                "diameter_vs_picture_height", "circle_fit_rms",
                "summary"):
        derived_out[key] = derived.get(key)
    if derived.get("arrow_tip_coords"):
        derived_out["arrow_tip_coords"] = {
            k: _ser_pt(v) for k, v in derived["arrow_tip_coords"].items()
        }
    else:
        derived_out["arrow_tip_coords"] = None
    derived_out["clip_detected"] = derived.get("clip_detected")

    quality_flag, quality_reason = _compute_geometry_quality(geom, final)

    return {
        "fiducials": {"triangles": tris_out, "cross": cross_out, "circle": circle_out},
        "derived":   derived_out,
        "registration_refit": {
            "inlier_count_initial": int(initial.get("inliers", 0)),
            "inlier_count_final":   int(final.get("inliers", 0)),
            "final_residuals_px":   final["residuals_px"],
            "anchors_added":        reg_full.get("anchors_added", []),
        },
        "quality_flag":   quality_flag,
        "quality_reason": quality_reason,
    }


def _compute_geometry_quality(geom, final):
    """Map Stage 2 detection counts + refit residuals to a quality flag.

    The black circle's ring is elliptical on real NTSC captures (10:11 PAR),
    and our circular detector reports inflated fit_rms even when triangles
    and cross are perfectly registered. So the circle is informational only
    -- it does not gate the flag. Gating is by triangle/cross presence and
    the final-fit mean residual.
    """
    tris = geom["fiducials"]["triangles"]
    detected_count = sum(1 for t in tris.values() if t is not None)
    cross_ok = geom["fiducials"]["cross"] is not None
    mean_res = final["residuals_px"]["mean"]

    if detected_count < 2 and not cross_ok:
        return "failed", "cross missing and <2 triangles detected"
    if detected_count < 3 or not cross_ok:
        return "partial", f"only {detected_count}/4 triangles, cross={cross_ok}"
    if mean_res < 1.0:
        return "ok", None
    if mean_res < 2.0:
        return "warn", f"mean residual {mean_res:.2f} px above 1.0 px ok threshold"
    return "failed", f"mean residual {mean_res:.2f} px above 2.0 px warn threshold"


def _sample_box_yuv(Y, U, V, region, affine):
    """Sample a single staircase box (no expected/sat_pct logic — those
    are derived later from the linear-fit). Returns
    (mean_Y10, mean_U10, mean_V10, patch_size_px)."""
    import math
    x, y, w, h = region["box"]
    cx, cy = x + w / 2.0, y + h / 2.0
    cx_cap, cy_cap = _apply_affine(affine, cx, cy)
    half_w = max(2, w // 2)
    half_h = max(2, h // 2)
    x0 = max(0, int(round(cx_cap)) - half_w)
    x1 = min(Y.shape[1], int(round(cx_cap)) + half_w)
    y0 = max(0, int(round(cy_cap)) - half_h)
    y1 = min(Y.shape[0], int(round(cy_cap)) + half_h)
    yp = Y[y0:y1, x0:x1].astype(np.float64)
    cx0, cx1 = x0 // 2, max(x0 // 2 + 1, x1 // 2)
    up = U[y0:y1, cx0:cx1].astype(np.float64)
    vp = V[y0:y1, cx0:cx1].astype(np.float64)
    return (
        float(yp.mean()) if yp.size else float("nan"),
        float(up.mean()) if up.size else float("nan"),
        float(vp.mean()) if vp.size else float("nan"),
        [x1 - x0, y1 - y0],
    )


def measure_chroma_staircase(Y, U, V, affine, variant="standard") -> Dict[str, Any]:
    """Sample the three staircase boxes (33/66/100% magenta; blue on the
    DVD chart) and compute the chroma non-linearity + differential phase
    metrics.

    Returns a dict shaped for tp_compare to consume:

        regions: per-box mean YUV, chroma magnitude/phase, ideal vs
                 measured, phase delta vs the lowest-level box.
        summary: linear-fit slope/intercept/R^2 on chroma magnitude
                 vs intended level, max step deviation in %, and
                 differential phase = max - min phase across boxes
                 (degrees).
    """
    import math
    regions_out = []
    levels, mags, phases = [], [], []
    ys, us, vs = [], [], []
    for r in tp_chart.chroma_staircase_regions(variant):
        y10, u10, v10, patch_px = _sample_box_yuv(Y, U, V, r, affine)
        du = u10 - tp_chart.CHROMA_CENTER
        dv = v10 - tp_chart.CHROMA_CENTER
        chroma_mag = float((du * du + dv * dv) ** 0.5)
        phase_deg = float(math.degrees(math.atan2(dv, du)))
        ideal_y10, ideal_u10, ideal_v10 = r["ideal_yuv10"]
        ideal_du = ideal_u10 - tp_chart.CHROMA_CENTER
        ideal_dv = ideal_v10 - tp_chart.CHROMA_CENTER
        ideal_mag = float((ideal_du * ideal_du + ideal_dv * ideal_dv) ** 0.5)
        ideal_phase = float(math.degrees(math.atan2(ideal_dv, ideal_du)))
        regions_out.append({
            "id":            r["id"],
            "name":          r["name"],
            "level":         r["level"],
            "ideal_yuv10":   [ideal_y10, ideal_u10, ideal_v10],
            "measured_yuv10":[y10, u10, v10],
            "chroma_magnitude":       chroma_mag,
            "ideal_chroma_magnitude": ideal_mag,
            "chroma_phase_deg":       phase_deg,
            "ideal_phase_deg":        ideal_phase,
            "patch_size_px":          patch_px,
        })
        levels.append(r["level"])
        mags.append(chroma_mag)
        phases.append(phase_deg)
        ys.append(y10); us.append(u10); vs.append(v10)

    # Linear fit: chroma_magnitude = slope * level + intercept.
    levels_arr = np.asarray(levels, dtype=np.float64)
    mags_arr   = np.asarray(mags,   dtype=np.float64)
    n = len(levels)
    if n >= 2:
        slope, intercept = np.polyfit(levels_arr, mags_arr, 1)
        pred = slope * levels_arr + intercept
        ss_res = float(((mags_arr - pred) ** 2).sum())
        ss_tot = float(((mags_arr - mags_arr.mean()) ** 2).sum())
        r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
        # Per-step deviation as % of full-scale chroma magnitude.
        full_scale = float(slope)  # 100% box predicted chroma = slope + intercept ≈ slope
        deviations = [(float(m - p) / full_scale * 100.0
                       if full_scale > 1e-6 else float("nan"))
                      for m, p in zip(mags_arr, pred)]
        max_dev_pct = float(max(abs(d) for d in deviations
                                if not (d != d)))  # skip NaN
    else:
        slope = intercept = r_squared = float("nan")
        deviations = []
        max_dev_pct = float("nan")

    diff_phase = float(max(phases) - min(phases)) if phases else float("nan")
    # Also surface the per-step phase delta vs the first box (33%).
    phase_step_deg = [float(p - phases[0]) for p in phases] if phases else []

    # Linear fit on luma — does the staircase preserve linear luma
    # ramping? (Y - BLACK_Y10) should scale with level too.
    ys_arr = np.asarray(ys, dtype=np.float64)
    lum_above_black = ys_arr - tp_chart.BLACK_Y10
    if n >= 2:
        y_slope, y_int = np.polyfit(levels_arr, lum_above_black, 1)
        y_pred = y_slope * levels_arr + y_int
        ss_res_y = float(((lum_above_black - y_pred) ** 2).sum())
        ss_tot_y = float(((lum_above_black - lum_above_black.mean()) ** 2).sum())
        y_r2 = float(1.0 - ss_res_y / ss_tot_y) if ss_tot_y > 0 else float("nan")
    else:
        y_r2 = float("nan")

    return {
        "regions": regions_out,
        "summary": {
            "chroma_fit_slope":     float(slope),
            "chroma_fit_intercept": float(intercept),
            "chroma_linearity_r2":  r_squared,
            "max_step_deviation_pct": max_dev_pct,
            "step_deviations_pct":  [float(d) for d in deviations],
            "differential_phase_deg": diff_phase,
            "phase_steps_deg":      phase_step_deg,
            "luma_linearity_r2":    y_r2,
        },
    }


def _profile_through_pulse(Y, region, affine):
    """Extract a 1D horizontal luma profile through the pulse cell.

    The strip described by `region['sample_strip']` is mapped through
    the affine, then averaged vertically (mean across the rows of the
    strip) to give a noise-reduced 1D profile vs x. Returns the
    profile + the x-axis values + the projected pulse-center x.
    """
    s = region["sample_strip"]
    x, y = s["x"], s["y"]
    w, h = s["width"], s["height"]
    # Project the cell corners through the affine and take an axis-
    # aligned bounding box. The pulse pattern is horizontal so a small
    # vertical shear is tolerable.
    x0c, y0c = _apply_affine(affine, x, y)
    x1c, y1c = _apply_affine(affine, x + w, y + h)
    cx_strip = (x0c + x1c) / 2.0
    cy_strip = (y0c + y1c) / 2.0
    half_w = w // 2
    half_h = h // 2
    sx0 = max(0, int(round(cx_strip - half_w)))
    sx1 = min(Y.shape[1], int(round(cx_strip + half_w)))
    sy0 = max(0, int(round(cy_strip - half_h)))
    sy1 = min(Y.shape[0], int(round(cy_strip + half_h)))
    if sx1 <= sx0 or sy1 <= sy0:
        return None, None, None
    strip = Y[sy0:sy1, sx0:sx1].astype(np.float64)
    profile = strip.mean(axis=0)
    xs = np.arange(sx0, sx0 + profile.shape[0], dtype=np.float64)
    pcx, pcy = region["pulse_center_xy"]
    pcx_cap, _ = _apply_affine(affine, pcx, pcy)
    return profile, xs, float(pcx_cap)


def _interp_half_crossing(profile, xs, peak_idx, half_value, direction):
    """Linearly interpolate where the profile crosses `half_value`.

    `direction` is +1 (search forward / right of peak) or -1 (search
    backward / left). Returns the fractional x at the crossing, or
    None if no crossing in 30 px.
    """
    n = profile.shape[0]
    is_positive_pulse = profile[peak_idx] > half_value
    i = peak_idx
    for _ in range(30):
        j = i + direction
        if j < 0 or j >= n:
            return None
        if (is_positive_pulse and profile[j] <= half_value) or \
           (not is_positive_pulse and profile[j] >= half_value):
            # Crossing between i and j.
            denom = profile[j] - profile[i]
            if abs(denom) < 1e-9:
                return float(xs[j])
            t = (half_value - profile[i]) / denom
            return float(xs[i] + t * (xs[j] - xs[i]))
        i = j
    return None


def _measure_one_pulse(Y, region, affine):
    profile, xs, pcx_cap = _profile_through_pulse(Y, region, affine)
    if profile is None or profile.size < 10:
        return {"id": region["id"], "error": "out_of_frame"}

    # Identify pulse polarity from the region spec. Use a tighter
    # center window (±5 px around the projected pulse center) to find
    # the extremum even when the background is busy.
    polarity = region["pulse_polarity"]
    center_x = pcx_cap
    center_mask = np.abs(xs - center_x) <= 5.0
    if not center_mask.any():
        return {"id": region["id"], "error": "pulse_outside_strip"}
    center_idxs = np.where(center_mask)[0]
    if polarity > 0:
        peak_local_i = int(center_idxs[np.argmax(profile[center_mask])])
    else:
        peak_local_i = int(center_idxs[np.argmin(profile[center_mask])])
    peak_value = float(profile[peak_local_i])
    peak_x     = float(xs[peak_local_i])

    # Background = median of pixels far from the pulse (|dx| > 8 px).
    far_mask = np.abs(xs - center_x) > 8.0
    if far_mask.sum() < 4:
        return {"id": region["id"], "error": "no_background"}
    background = float(np.median(profile[far_mask]))

    amplitude_signed = peak_value - background
    amplitude_abs    = float(abs(amplitude_signed))
    half_value       = background + amplitude_signed / 2.0

    # FWHM via linear interpolation on the 50% crossings.
    x_left  = _interp_half_crossing(profile, xs, peak_local_i, half_value, direction=-1)
    x_right = _interp_half_crossing(profile, xs, peak_local_i, half_value, direction=+1)
    fwhm_px = (x_right - x_left) if (x_left is not None and x_right is not None) else None
    fwhm_ns = (fwhm_px / tp_chart.NTSC_SAMPLE_RATE_MHZ * 1000.0
               if fwhm_px is not None else None)

    # Ringing: max deviation from background in the pre-pulse and
    # post-pulse "wake" regions (3..12 px from the peak), expressed
    # as a % of the pulse amplitude. Bias the sign so a same-direction
    # excursion as the pulse is reported positive (overshoot), and
    # the opposite is negative (undershoot).
    def _wake_deviation(left, right):
        m = ((xs >= left) & (xs <= right))
        if not m.any():
            return None
        wake = profile[m] - background
        # Pick the most-extreme sample (signed) — magnitude is what we
        # actually display, but we also keep the sign for verdict logic.
        idx = int(np.argmax(np.abs(wake)))
        signed = float(wake[idx])
        return signed
    pre_dev  = _wake_deviation(center_x - 12, center_x - 3)
    post_dev = _wake_deviation(center_x + 3,  center_x + 12)
    def _pct(d):
        if d is None or amplitude_abs < 1e-6:
            return None
        # Same direction as the main pulse → positive ringing %.
        # Opposite direction (undershoot) → negative.
        sign = 1.0 if (d * polarity) >= 0 else -1.0
        return float(sign * abs(d) / amplitude_abs * 100.0)
    pre_ring_pct  = _pct(pre_dev)
    post_ring_pct = _pct(post_dev)
    max_ring_pct  = max(
        (abs(p) for p in (pre_ring_pct, post_ring_pct) if p is not None),
        default=None,
    )

    # Echo: any deviation further out (|dx| ∈ [15, 25]).
    def _echo_max(side):
        if side > 0:
            m = (xs >= center_x + 15) & (xs <= center_x + 25)
        else:
            m = (xs <= center_x - 15) & (xs >= center_x - 25)
        if not m.any():
            return None
        ec = profile[m] - background
        return float(np.max(np.abs(ec)))
    echo_left  = _echo_max(-1)
    echo_right = _echo_max(+1)
    echo_pct = (max(echo_left or 0.0, echo_right or 0.0) / amplitude_abs * 100.0
                if amplitude_abs > 1e-6 else None)

    # Black-clipper detection — only meaningful on the black-background
    # cell. Count footroom (Y<64), at-pedestal (Y in [63, 65]), and
    # above-black (Y>65) pixels in the strip excluding the pulse.
    clip_block = None
    if region["kind"] == "pulse_white_on_black":
        # Use only "far from pulse" pixels — the rest of the cell is
        # supposed to be flat black background.
        bg_mask = (np.abs(xs - center_x) > 5.0)
        bg_vals = profile[bg_mask]
        n_total = int(bg_vals.size)
        n_below = int((bg_vals < tp_chart.BLACK_Y10).sum())
        n_at    = int(((bg_vals >= tp_chart.BLACK_Y10 - 1)
                       & (bg_vals <= tp_chart.BLACK_Y10 + 1)).sum())
        min_bg = float(bg_vals.min()) if bg_vals.size else None
        # A clipper pins values at exactly BLACK_Y10 with no footroom.
        # Treat "min ≥ BLACK_Y10 − 1 AND no footroom" as clip-present.
        clip_present = bool(min_bg is not None and min_bg >= tp_chart.BLACK_Y10 - 1
                            and n_below == 0)
        clip_block = {
            "min_background_y10": min_bg,
            "background_pixels":  n_total,
            "below_black_pixels": n_below,
            "at_pedestal_pixels": n_at,
            "clip_present":       clip_present,
        }

    return {
        "id":                region["id"],
        "kind":              region["kind"],
        "background_y10":    background,
        "peak_y10":          peak_value,
        "amplitude_y10":     amplitude_signed,
        "amplitude_abs_y10": amplitude_abs,
        "amplitude_pct_full_scale": float(amplitude_abs
                                          / (tp_chart.WHITE_Y10 - tp_chart.BLACK_Y10)
                                          * 100.0),
        "fwhm_px":           fwhm_px,
        "fwhm_ns":           fwhm_ns,
        "pre_ringing_pct":   pre_ring_pct,
        "post_ringing_pct":  post_ring_pct,
        "max_ringing_pct":   max_ring_pct,
        "echo_left_y10":     echo_left,
        "echo_right_y10":    echo_right,
        "echo_pct":          echo_pct,
        "clip":              clip_block,
        "profile":           [float(v) for v in profile.tolist()],
        "profile_x":         [float(v) for v in xs.tolist()],
    }


RADIAL_SAMPLES = 256            # points round each ring
RADIAL_STEP_LINES = 0.5
RADIAL_LIMIT_FRACTION = 0.5     # "resolved" = at least half the full amplitude


def _radial_rings(Y, cx_cap, cy_cap, r_inner, r_outer, n_pairs,
                  par=1.0, scale_x=1.0, span=876.0):
    """Sample rings round the star and measure the spoke modulation on
    each: all round, and separately where the spokes run near vertical
    (horizontal detail: the top and bottom quadrants) and near
    horizontal (vertical detail: the left and right quadrants).

    Radii are in lines. The star is drawn with the chart's pixel aspect
    ratio, so a ring is an ellipse `par` times wider in pixels.
    Modulation is the peak-to-peak amplitude of the n_pairs-per-turn
    component, as a percentage of span."""
    import scipy.ndimage as ndi
    H, W = Y.shape
    Yf = Y.astype(np.float64)
    thetas = np.linspace(0.0, 2.0 * np.pi, RADIAL_SAMPLES, endpoint=False)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    A = np.stack([np.ones_like(thetas), np.cos(n_pairs * thetas),
                  np.sin(n_pairs * thetas)], axis=1)
    quad_h = np.abs(sin_t) >= np.sin(np.pi / 4)      # top and bottom
    quad_v = ~quad_h                                 # left and right

    def fit_pp(mask, samples):
        sol, *_ = np.linalg.lstsq(A[mask], samples[mask], rcond=None)
        return 2.0 * float(np.hypot(sol[1], sol[2]))

    rings = []
    r = float(r_inner)
    while r <= r_outer - 2.0 + 1e-9:                 # stay clear of the rim
        xs = cx_cap + r * par * scale_x * cos_t
        ys = cy_cap + r * sin_t
        if (xs.min() >= 0.5 and xs.max() < W - 0.5
                and ys.min() >= 0.5 and ys.max() < H - 0.5):
            samples = ndi.map_coordinates(Yf, [ys, xs], order=3, mode="nearest")
            mags = np.abs(np.fft.rfft(samples - samples.mean())) * 2.0 / RADIAL_SAMPLES
            upper = min(len(mags) - 1, int(2 * n_pairs))
            peak = int(np.argmax(mags[1:upper + 1])) + 1
            rings.append({
                "radius": r,
                "tvl": n_pairs * tp_chart.CHART_HEIGHT_LINES / (np.pi * r),
                "std": float(samples.std()),
                "peak_bin": peak, "peak_amp": float(mags[peak]),
                "all": fit_pp(np.ones_like(quad_h), samples) / span * 100.0,
                "h": fit_pp(quad_h, samples) / span * 100.0,
                "v": fit_pp(quad_v, samples) / span * 100.0,
            })
        r += RADIAL_STEP_LINES
    return rings


def _radial_limit(rings, key, n_pairs):
    """Walk inward from the rim: the radius at which the modulation first
    falls below RADIAL_LIMIT_FRACTION of full amplitude, interpolated.
    Finer detail lies further in, so this is the finest detail resolved."""
    threshold = RADIAL_LIMIT_FRACTION * 100.0
    out = {"radius_px": None, "tvl": None, "modulation_at_limit": None,
           "threshold_pct": threshold, "limit": None}
    if not rings:
        return out
    inward = sorted(rings, key=lambda g: -g["radius"])
    if inward[0][key] < threshold:
        out.update({"radius_px": inward[0]["radius"], "tvl": inward[0]["tvl"],
                    "modulation_at_limit": inward[0][key], "limit": "below_range"})
        return out
    for prev, cur in zip(inward, inward[1:]):
        if cur[key] < threshold:
            t = (prev[key] - threshold) / (prev[key] - cur[key])
            r = prev["radius"] + t * (cur["radius"] - prev["radius"])
            out.update({"radius_px": float(r),
                        "tvl": float(n_pairs * tp_chart.CHART_HEIGHT_LINES / (np.pi * r)),
                        "modulation_at_limit": threshold})
            return out
    last = inward[-1]                    # resolved all the way to the hub
    out.update({"radius_px": last["radius"], "tvl": last["tvl"],
                "modulation_at_limit": last[key], "limit": "beyond_range"})
    return out


def measure_radial_wedge(Y, U, V, affine, span=None, scale_x=1.0,
                         variant="standard") -> Dict[str, Any]:
    """The radial wedge (Siemens star) in cell (8,11): a cross-check on
    the frequency wedge that also shows vertical resolution.

    Reports the finest detail resolved all round, for horizontal detail
    and for vertical detail (TV lines, walking inward from the rim), the
    spoke count found, and the chroma the decoder made out of the star
    (cross-colour)."""
    rw = tp_chart.radial_wedge(variant)
    n_pairs = int(rw["n_wedge_pairs"])
    if not span or span <= 0:
        span = float(tp_chart.Y_RANGE)
    cx, cy = rw["center_xy"]
    cx_cap, cy_cap = _apply_affine(affine, cx, cy)
    H, W = Y.shape
    rings = _radial_rings(Y, cx_cap, cy_cap, rw["inner_radius_px"],
                          rw["outer_radius_px"], n_pairs,
                          par=float(rw.get("par_x_over_y", 1.0)),
                          scale_x=scale_x, span=span)

    # Spoke count: the commonest strongest bin over the outer half, where
    # the spokes are coarse and nothing aliases.
    n_detected = None
    outer = [g["peak_bin"] for g in rings[len(rings) // 2:]]
    if outer:
        n_detected = int(max(set(outer), key=outer.count))

    limit = _radial_limit(rings, "all", n_pairs)
    limit_h = _radial_limit(rings, "h", n_pairs)
    limit_v = _radial_limit(rings, "v", n_pairs)

    # Cross-colour: chroma RMS over the star, in the capture's position.
    sx, sy, sw, sh = rw["sample_box"]
    sx_cap, _ = _apply_affine(affine, sx, sy)
    sx0 = max(0, int(round(sx_cap))); sy0 = max(0, int(round(sy)))
    sx1 = min(W, sx0 + sw);           sy1 = min(H, sy0 + sh)
    chroma_rms = None
    if sx1 > sx0 and sy1 > sy0:
        ux0 = sx0 // 2; ux1 = max(ux0 + 1, sx1 // 2)
        du = U[sy0:sy1, ux0:ux1].astype(np.float32) - tp_chart.CHROMA_CENTER
        dv = V[sy0:sy1, ux0:ux1].astype(np.float32) - tp_chart.CHROMA_CENTER
        chroma_rms = float(np.sqrt((du * du + dv * dv).mean()))

    # Horizontal against vertical detail over the coarse outer half.
    h_mod = v_mod = hv_ratio = None
    coarse = rings[len(rings) // 2:]
    if coarse:
        h_mod = float(np.mean([g["h"] for g in coarse]))
        v_mod = float(np.mean([g["v"] for g in coarse]))
        if v_mod > 1e-6:
            hv_ratio = h_mod / v_mod

    return {
        "center_xy_capture":      [float(cx_cap), float(cy_cap)],
        "radial_modulation_curve": [
            {"radius_px": g["radius"], "tvl": float(g["tvl"]),
             "modulation_pct": g["all"],
             "modulation_h_pct": g["h"], "modulation_v_pct": g["v"],
             "modulation_std": g["std"],
             "fft_peak_bin": g["peak_bin"], "fft_peak_amp": g["peak_amp"]}
            for g in rings
        ],
        "n_wedge_pairs":          n_pairs,
        "n_wedge_pairs_detected": n_detected,
        "resolution_limit": limit,
        "resolution_limit_horizontal": limit_h,
        "resolution_limit_vertical": limit_v,
        "cross_color_chroma_rms": chroma_rms,
        "h_modulation_pct":       h_mod,
        "v_modulation_pct":       v_mod,
        "h_modulation_std":       h_mod,
        "v_modulation_std":       v_mod,
        "hv_ratio":               hv_ratio,
    }


YC_TIMING_BURST_IDS = ("YC_BURST_0p5MHZ", "YC_BURST_1p0MHZ",
                       "YC_BURST_1p5MHZ")


def measure_yc_timing(capture_path: str, frame_index: int,
                      affine, n_frames: int = 3,
                      row_offset: Optional[int] = None,
                      frames: Optional[list] = None) -> Dict[str, Any]:
    """Sample the three YC chroma bursts across `n_frames` successive
    frames and produce the metrics the report needs:

      - Per-burst single-frame chroma magnitude (the existing tp_freq
        measurement, re-evaluated locally so we get the same numbers
        on every frame).
      - Per-burst dot-crawl wiggle = mean pixel-wise std-dev of Y
        across the N frames inside the burst box. A decoder that
        injects SC-phase-locked cross-luma at chroma transitions
        produces a "dot crawl" pattern that advances ≈ 162° per
        frame on NTSC, so the same pixel oscillates frame-to-frame.
        Static patterns give a near-zero std.
      - Chroma rolloff (-3 dB / -6 dB) interpolated from the 0.5 /
        1.0 / 1.5 MHz chroma magnitudes (proxy for chroma bandwidth).

    Uses the same affine for all frames — the SW2 chart is static
    across the few-frame window we sample, and the YC region sits in
    the chart interior where any sub-frame jitter is negligible.
    """
    import math
    import tp_freq
    if frames is not None:
        # Canvases already read by the caller.
        frames = list(frames[:n_frames])
    else:
        frames = []
        for delta in range(n_frames):
            try:
                Y_raw, U_raw, V_raw, _ = extract_frame(capture_path,
                                                       frame_index + delta)
                Yp, Up, Vp, _ = pad_to_486(Y_raw, U_raw, V_raw, row_offset)
                frames.append((Yp, Up, Vp))
            except Exception:
                break
    if not frames:
        return {"regions": [], "summary": {}}

    contrast = float(tp_chart.WHITE_Y10 - tp_chart.BLACK_Y10)
    regions_out = []
    chroma_curve = []   # (freq_MHz, chroma_modulation_pct from frame 0)
    for rid in YC_TIMING_BURST_IDS:
        region_spec = next(r for r in tp_chart.BURST_REGIONS if r["id"] == rid)
        box_ideal = region_spec["ideal_box"]
        box_cap = tp_freq._sample_box_capture(affine, box_ideal)
        per_frame = []
        y_crops = []
        for Y, U, V in frames:
            entry = tp_freq._measure_chroma_burst(region_spec, Y, U, V, box_cap)
            per_frame.append({
                "chroma_modulation_pct": entry["chroma_modulation_pct"],
                "luma_dot_crawl_pct":    entry["luma_dot_crawl_pct"],
                "chroma_snr_db":         entry["chroma_snr_db"],
            })
            x, y, w, h = box_cap
            x0 = max(0, x); y0 = max(0, y)
            x1 = min(Y.shape[1], x + w); y1 = min(Y.shape[0], y + h)
            if x1 > x0 and y1 > y0:
                y_crops.append(Y[y0:y1, x0:x1].astype(np.float64))
        # Dot-crawl wiggle: pixel-wise std across frames.
        wiggle_pct = None
        wiggle_max_pct = None
        if len(y_crops) >= 2:
            # All crops must have the same shape (same affine, same box).
            shape = y_crops[0].shape
            if all(c.shape == shape for c in y_crops):
                stack = np.stack(y_crops, axis=0)
                per_pixel_std = stack.std(axis=0)
                wiggle_mean = float(per_pixel_std.mean())
                wiggle_max  = float(per_pixel_std.max())
                wiggle_pct     = float(wiggle_mean / contrast * 100.0)
                wiggle_max_pct = float(wiggle_max  / contrast * 100.0)
        # Frame 0 numbers serve as the single-frame headline value;
        # the per_frame list keeps the raw per-frame data for the panel.
        chroma_mod_f0 = per_frame[0]["chroma_modulation_pct"]
        dot_crawl_f0  = per_frame[0]["luma_dot_crawl_pct"]
        regions_out.append({
            "id":              rid,
            "frequency_MHz":   region_spec["frequency_MHz"],
            "n_frames":        len(frames),
            "per_frame":       per_frame,
            "chroma_modulation_pct":     chroma_mod_f0,
            "luma_dot_crawl_pct":        dot_crawl_f0,
            "dot_crawl_wiggle_pct":      wiggle_pct,
            "dot_crawl_wiggle_max_pct":  wiggle_max_pct,
            "sample_box_capture":        list(box_cap),
        })
        chroma_curve.append((region_spec["frequency_MHz"], chroma_mod_f0))

    # Chroma rolloff: take the max chroma % across the curve as the
    # reference (the chart's chroma bandwidth at the easiest probe);
    # interpolate to find where the chroma drops to 70.8 % (−3 dB)
    # or 50 % (−6 dB) of that reference.
    def _crossing(target_pct):
        if len(chroma_curve) < 2:
            return None
        ref = max(p for _, p in chroma_curve)
        if ref <= 0:
            return None
        thresh = ref * target_pct
        prev_f, prev_p = chroma_curve[0]
        if prev_p < thresh:
            return None
        for f, p in chroma_curve[1:]:
            if p < thresh:
                if p == prev_p:
                    return float(f)
                t = (prev_p - thresh) / (prev_p - p)
                return float(prev_f + t * (f - prev_f))
            prev_f, prev_p = f, p
        return float(chroma_curve[-1][0])  # still above threshold at the top

    minus_3db = _crossing(10 ** (-3.0 / 20.0))   # ≈ 0.708
    minus_6db = _crossing(10 ** (-6.0 / 20.0))   # ≈ 0.501

    # Mean wiggle across the 3 bursts — single composite that fits in
    # the overall summary table.
    wiggles = [r["dot_crawl_wiggle_pct"] for r in regions_out
               if r["dot_crawl_wiggle_pct"] is not None]
    mean_wiggle = float(sum(wiggles) / len(wiggles)) if wiggles else None
    max_wiggle  = float(max(wiggles)) if wiggles else None

    return {
        "regions": regions_out,
        "summary": {
            "frames_used":          len(frames),
            "chroma_minus_3db_MHz": minus_3db,
            "chroma_minus_6db_MHz": minus_6db,
            "mean_dot_crawl_wiggle_pct": mean_wiggle,
            "max_dot_crawl_wiggle_pct":  max_wiggle,
        },
    }


def measure_vertical_response(Y, affine) -> Dict[str, Any]:
    """Sample the slightly-oblique horizontal-stripe bursts in cells
    (4..6, 1) and report per-cell luma modulation as a probe of the
    decoder's vertical-axis resolution.

    Per cell: project the chart-spec box, FFT each column of the box
    (vertical line through the burst), pick the magnitude in a narrow
    band around the expected vertical frequency (TVL / 486 cycles
    per row), then average the magnitudes across columns. Because
    the bursts are oblique, each column has a different phase but
    the FFT magnitudes are phase-independent — averaging preserves
    the signal.
    """
    contrast = float(tp_chart.WHITE_Y10 - tp_chart.BLACK_Y10)
    regions_out = []
    for r in tp_chart.VERTICAL_BURST_REGIONS:
        x, y, w, h = r["ideal_box"]
        cx, cy = _apply_affine(affine, x + w / 2.0, y + h / 2.0)
        x0 = max(0, int(round(cx - w / 2.0)))
        y0 = max(0, int(round(cy - h / 2.0)))
        x1 = min(Y.shape[1], x0 + w)
        y1 = min(Y.shape[0], y0 + h)
        if x1 <= x0 or y1 <= y0:
            regions_out.append({
                "id": r["id"], "target_tvl": r["target_tvl"],
                "modulation_pct": None, "error": "out_of_frame",
            })
            continue
        win = Y[y0:y1, x0:x1].astype(np.float64)
        n_rows = win.shape[0]
        if n_rows < 8:
            regions_out.append({
                "id": r["id"], "target_tvl": r["target_tvl"],
                "modulation_pct": None, "error": "window_too_small",
            })
            continue
        freq_cpr = r["freq_cycles_per_row"]
        freqs = np.fft.rfftfreq(n_rows, d=1.0)
        tol = max(0.04, 0.25 * freq_cpr)
        band = np.abs(freqs - freq_cpr) <= tol
        if not band.any():
            band = np.zeros_like(freqs, dtype=bool)
            band[int(np.argmin(np.abs(freqs - freq_cpr)))] = True
        # Per-column FFT magnitude in the band; average across columns.
        peak_amps = []
        detected_freqs = []
        for c in range(win.shape[1]):
            line = win[:, c]
            line_dm = line - line.mean()
            spec = np.fft.rfft(line_dm)
            mags = np.abs(spec) * 2.0 / n_rows
            band_mags = mags[band]
            band_freqs = freqs[band]
            i_local = int(np.argmax(band_mags))
            peak_amps.append(float(band_mags[i_local] * 2.0))  # → peak-to-peak
            detected_freqs.append(float(band_freqs[i_local]))
        mean_amp = float(np.mean(peak_amps))
        mod_pct = float(mean_amp / contrast * 100.0)
        detected_freq = float(np.mean(detected_freqs))
        # SNR: compare peak amplitude with the median magnitude across all
        # non-DC bins from a single representative column.
        center_col = win[:, win.shape[1] // 2] - win[:, win.shape[1] // 2].mean()
        full_spec = np.abs(np.fft.rfft(center_col)) * 2.0 / n_rows
        noise = float(np.median(full_spec[1:])) if len(full_spec) > 1 else 0.0
        if noise > 0:
            snr_db = float(20.0 * np.log10(mean_amp / noise))
        else:
            snr_db = float("inf")
        regions_out.append({
            "id":              r["id"],
            "target_tvl":      r["target_tvl"],
            "target_freq_cycles_per_row": freq_cpr,
            "detected_freq_cycles_per_row": detected_freq,
            "modulation_pct":  mod_pct,
            "modulation_pk_pk_y10": mean_amp,
            "snr_db":          snr_db,
            "sample_box_capture": [x0, y0, x1 - x0, y1 - y0],
        })

    valid = [r for r in regions_out if r.get("modulation_pct") is not None]
    if not valid:
        return {"regions": regions_out, "summary": {}}
    pcts = [r["modulation_pct"] for r in valid]
    summary = {
        "mean_modulation_pct": float(sum(pcts) / len(pcts)),
        "modulation_at_100tvl": next(
            (r["modulation_pct"] for r in valid if r["target_tvl"] == 100),
            None),
        "modulation_at_200tvl": next(
            (r["modulation_pct"] for r in valid if r["target_tvl"] == 200),
            None),
        "modulation_at_300tvl": next(
            (r["modulation_pct"] for r in valid if r["target_tvl"] == 300),
            None),
    }
    return {"regions": regions_out, "summary": summary}


def measure_zone_plate(capture_path: str, frame_index: int,
                       affine, n_frames: int = 3,
                       row_offset: Optional[int] = None,
                       frames: Optional[list] = None) -> Dict[str, Any]:
    """Measure chroma RMS over the moving-zone-plate region (cells
    3..6, 4..9) and average across `n_frames` successive frames.

    The zone plate is a moving luma-only pattern. Any chroma here is
    decoder-injected cross-color from high-frequency luma. Because
    the pattern moves between frames, the chroma RMS varies frame-to-
    frame; averaging gives a stable estimate of how much chroma the
    decoder is producing on this content.
    """
    region = next(r for r in tp_chart.ARTIFACT_REGIONS
                  if r["id"] == "ZP_CHROMA_LEAK")
    box_ideal = region["ideal_box"]
    # Project the box through the affine.
    x, y, w, h = box_ideal
    cx, cy = _apply_affine(affine, x + w / 2.0, y + h / 2.0)
    box_cap = (int(round(cx - w / 2.0)),
               int(round(cy - h / 2.0)),
               int(w), int(h))

    threshold = 15.0  # matches tp_artifacts.THRESHOLDS["T_zp_threshold"]
    per_frame = []
    for delta in range(n_frames):
        if frames is not None:
            if delta >= len(frames):
                break
            Yp, Up, Vp = frames[delta]
        else:
            try:
                Y_raw, U_raw, V_raw, _ = extract_frame(capture_path,
                                                       frame_index + delta)
                Yp, Up, Vp, _ = pad_to_486(Y_raw, U_raw, V_raw, row_offset)
            except Exception:
                break
        bx, by, bw, bh = box_cap
        x0 = max(0, bx); y0 = max(0, by)
        x1 = min(Yp.shape[1], bx + bw); y1 = min(Yp.shape[0], by + bh)
        if x1 <= x0 or y1 <= y0:
            continue
        ux0 = x0 // 2; ux1 = max(ux0 + 1, x1 // 2)
        u_win = Up[y0:y1, ux0:ux1].astype(np.float32)
        v_win = Vp[y0:y1, ux0:ux1].astype(np.float32)
        du = u_win - tp_chart.CHROMA_CENTER
        dv = v_win - tp_chart.CHROMA_CENTER
        crms = float(np.sqrt((du * du + dv * dv).mean()))
        per_frame.append({"chroma_rms": crms})

    if not per_frame:
        return {
            "regions_used": 1,
            "n_frames":     0,
            "per_frame":    [],
            "mean_chroma_rms": None,
            "max_chroma_rms":  None,
            "min_chroma_rms":  None,
            "frame_std_chroma_rms": None,
            "chroma_present": None,
            "threshold":      threshold,
            "sample_box_capture": list(box_cap),
        }

    vals = [pf["chroma_rms"] for pf in per_frame]
    mean_rms = float(sum(vals) / len(vals))
    max_rms  = float(max(vals))
    min_rms  = float(min(vals))
    std_rms  = float(np.std(vals)) if len(vals) > 1 else None
    return {
        "n_frames":            len(per_frame),
        "per_frame":           per_frame,
        "mean_chroma_rms":     mean_rms,
        "max_chroma_rms":      max_rms,
        "min_chroma_rms":      min_rms,
        "frame_std_chroma_rms": std_rms,
        "chroma_present":      bool(mean_rms > threshold),
        "threshold":           threshold,
        "sample_box_capture":  list(box_cap),
    }


def measure_pulse_response(Y, U, V, affine) -> Dict[str, Any]:
    """Sample the three 2T pulse cells (white-on-black, black-on-white,
    white-on-grey) and return per-cell amplitude, FWHM, ringing, echo,
    and (on the black-background cell) black-clipper detection.

    The returned dict carries a `regions` list + a `summary` block with
    the headline numbers used by the overview table.
    """
    regions_out = [_measure_one_pulse(Y, r, affine) for r in tp_chart.PULSE_REGIONS]
    by_id = {r["id"]: r for r in regions_out if "error" not in r}

    summary = {
        "wob_fwhm_ns":   None,
        "bow_fwhm_ns":   None,
        "wog_fwhm_ns":   None,
        "wog_ringing_pct": None,
        "wog_echo_pct":  None,
        "black_clipper_present": None,
    }
    wob = by_id.get("PULSE_WOB"); bow = by_id.get("PULSE_BOW")
    wog = by_id.get("PULSE_WOG")
    if wob and wob.get("fwhm_ns") is not None:
        summary["wob_fwhm_ns"] = wob["fwhm_ns"]
    if bow and bow.get("fwhm_ns") is not None:
        summary["bow_fwhm_ns"] = bow["fwhm_ns"]
    if wog and wog.get("fwhm_ns") is not None:
        summary["wog_fwhm_ns"] = wog["fwhm_ns"]
    if wog:
        summary["wog_ringing_pct"] = wog.get("max_ringing_pct")
        summary["wog_echo_pct"]    = wog.get("echo_pct")
    if wob and wob.get("clip"):
        summary["black_clipper_present"] = wob["clip"]["clip_present"]

    return {"regions": regions_out, "summary": summary}


LANDMARK_AGREEMENT_PX = 1.0


def _landmark_cross_check(M_locator, landmark_fit) -> Dict[str, Any]:
    """Compare the picture locator's placement with the independent
    landmark fit, at the landmarks themselves (where that fit is
    supported). Disagreement means one of them is wrong."""
    M_lm = landmark_fit.get("affine_matrix")
    if M_lm is None:
        return {"available": False, "agrees": None, "max_disagreement_px": None,
                "reason": landmark_fit.get("quality_reason")}
    worst = 0.0
    for lm in tp_chart.GRID_LANDMARKS:
        ax, ay = _apply_affine(np.asarray(M_locator), lm["ideal_x"], lm["ideal_y"])
        bx, by = _apply_affine(np.asarray(M_lm), lm["ideal_x"], lm["ideal_y"])
        worst = max(worst, float(np.hypot(ax - bx, ay - by)))
    return {"available": True, "agrees": bool(worst <= LANDMARK_AGREEMENT_PX),
            "max_disagreement_px": worst, "reason": None}


def locate_and_place(Y, U, V):
    """Locate the chart in a capture and place the capture on the chart
    canvas. Returns (Y_c, U_c, V_c, location, padding); raises
    RuntimeError when the chart cannot be found."""
    import tp_locate
    loc = tp_locate.locate(Y)
    if loc["affine_matrix"] is None:
        raise RuntimeError(loc.get("quality_reason") or "chart not found")
    Y_c, U_c, V_c, padding = pad_to_486(Y, U, V, loc["row_offset"])
    return Y_c, U_c, V_c, loc, padding


def measure(capture_path: str, frame_index: int) -> Dict[str, Any]:
    raw_frames, meta = extract_frames(capture_path, frame_index, N_LEVEL_FRAMES)
    Y, U, V = raw_frames[0]

    if meta["progressive_warning"]:
        print(
            f"WARNING: source field_order={meta['field_order']} indicates "
            f"progressive scan; SW2 analysis assumes interlaced source.",
            file=sys.stderr,
        )

    try:
        Y_p, U_p, V_p, loc, padding = locate_and_place(Y, U, V)
    except RuntimeError as e:
        raise RuntimeError(f"registration failed for {capture_path}: {e}")
    meta["raster_processed"] = [720, 486]
    meta["padding_offsets"] = padding
    meta["raster"] = loc["raster"]
    M = loc["affine_matrix"]
    row_offset = loc["row_offset"]

    # The landmark fit and the fiducials no longer place anything: they
    # are measured features, and an independent check on the locator.
    variant = loc["chart_variant"]
    meta["chart_variant"] = variant
    reg_full = tp_register.register_with_geometry(Y_p, M_placement=M,
                                                  variant=variant)
    cross_check = _landmark_cross_check(M, reg_full["initial"])
    flag, reason = loc["quality_flag"], loc["quality_reason"]
    if cross_check["available"] and not cross_check["agrees"] and flag == "ok":
        flag = "degraded"
        reason = (f"landmark fit disagrees with the picture locator by "
                  f"{cross_check['max_disagreement_px']:.1f} px")
    checks = loc["checks"]
    meta["registration"] = {
        "method": loc["method"],
        "affine": np.asarray(M).tolist(),
        "row_offset": int(row_offset),
        "shift_x_px": float(loc["shift_x"]),
        "scale_x": float(loc["scale_x"]),
        "residuals_px": {"mean": checks["residual_rms_px"],
                         "max": checks["residual_rms_px"]},
        "inliers": checks["segments_used"],
        "total": checks["segments_found"],
        "checks": checks,
        "landmarks_used": reg_full["initial"].get("landmarks_used", []),
        "landmark_check": cross_check,
        "quality_flag": flag,
        "quality_reason": reason,
    }
    reg = {"quality_flag": flag}

    # The chart is static, so every frame read sits on the same canvas.
    frames = [(Y_p, U_p, V_p)]
    for Yr, Ur, Vr in raw_frames[1:]:
        Yc, Uc, Vc, _ = pad_to_486(Yr, Ur, Vr, row_offset)
        frames.append((Yc, Uc, Vc))
    raster = loc["raster"]
    validity = all_region_validity(M, raster)

    # Level patches: both sets, several frames, then one result per colour
    # and per grey level.
    tartan = [sample_patch(frames, r, M, raster) for r in tp_chart.TARTAN_REGIONS]
    tartan_right = [sample_patch(frames, r, M, raster)
                    for r in tp_chart.TARTAN_REGIONS_RIGHT]
    gray_patches = [sample_patch(frames, r, M, raster) for r in tp_chart.GRAY_REGIONS]
    gray_patches_right = [sample_patch(frames, r, M, raster)
                          for r in tp_chart.GRAY_REGIONS_RIGHT]
    grays = [_gray_entry(p) for p in gray_patches]
    grays_right = [_gray_entry(p) for p in gray_patches_right]
    colors = combine_colors(tartan + tartan_right)
    gray_levels = combine_gray_levels(gray_patches + gray_patches_right)

    meta["ideal_frame_md5"] = _ideal_frame_md5()
    meta["tp_chart_version"] = tp_chart.TP_CHART_VERSION
    meta["tool_version"] = _TOOL_VERSION

    luma_scale = fit_gray_ramp(_trusted(gray_levels))
    # Levels come first: gain, black level, what is clipped, and the
    # colours with the level error taken out.
    import tp_levels
    levels = tp_levels.analyse(frames, M, raster, colors, gray_levels, variant)

    geometry_block = _build_geometry_block(reg_full)
    # Luma resolution, relative to the capture's own black-to-white span.
    import tp_freq
    span = (levels["luma"]["gain"] * float(tp_chart.Y_RANGE)
            if levels.get("luma") else None)
    resolution = tp_freq.measure_resolution(frames, np.asarray(M, dtype=np.float64),
                                            raster, float(loc["scale_x"]), span)
    stage3 = _measure_stage3(Y_p, U_p, V_p, M, reg["quality_flag"], resolution)
    # Y/C separation, and the decoder type it points to.
    import tp_artifacts
    import tp_classify
    chroma_gain = levels["chroma"]["gain"] if levels.get("chroma") else None
    yc_separation = tp_artifacts.measure_yc(
        frames, np.asarray(M, dtype=np.float64), raster, span, chroma_gain,
        resolution, variant)
    decoder_class = tp_classify.classify_yc(yc_separation)
    chroma_staircase = measure_chroma_staircase(Y_p, U_p, V_p, M, variant)
    pulse_response = measure_pulse_response(Y_p, U_p, V_p, M)
    radial_wedge = measure_radial_wedge(Y_p, U_p, V_p, M, span=span,
                                        scale_x=float(loc["scale_x"]),
                                        variant=variant)
    yc_timing = measure_yc_timing(capture_path, frame_index, M, n_frames=3,
                                  row_offset=row_offset, frames=frames)
    zone_plate = measure_zone_plate(capture_path, frame_index, M, n_frames=3,
                                    row_offset=row_offset, frames=frames)
    vertical_response = measure_vertical_response(Y_p, M)

    # Say, next to every measurement, whether its region was all picture.
    for block in (stage3["frequency_response"], stage3["artifacts"],
                  chroma_staircase, pulse_response, yc_timing,
                  vertical_response):
        _attach_validity(block, validity)
    radial_wedge["validity"] = validity["RADIAL_WEDGE"]
    resolution["validity"] = {"status": resolution["status"],
                              "coverage": resolution["coverage"]}
    zone_plate["validity"] = validity["ZONE_PLATE"]

    return {
        "_meta": meta,
        "region_validity": validity,
        "colors": colors,
        "gray_levels": gray_levels,
        "tartan": tartan,
        "tartan_right": tartan_right,
        "grays": grays,
        "grays_right": grays_right,
        "levels": levels,
        "resolution": resolution,
        "luma_scale": luma_scale,
        "level_diagnosis": diagnose_levels(_trusted(colors), _trusted(gray_levels)),
        "geometry": geometry_block,
        "frequency_response": stage3["frequency_response"],
        "artifacts":          stage3["artifacts"],
        "yc_separation":      yc_separation,
        "decoder_class":      decoder_class,
        "chroma_staircase":   chroma_staircase,
        "pulse_response":     pulse_response,
        "radial_wedge":       radial_wedge,
        "yc_timing":          yc_timing,
        "zone_plate":         zone_plate,
        "vertical_response":  vertical_response,
    }


def _measure_stage3(Y, U, V, affine, registration_quality_flag, resolution=None):
    """Per-region frequency response and artifact tables (the layout the
    report's detail tables read). Each is None on registration failure
    or per-stage exception."""
    out = {"frequency_response": None, "artifacts": None}
    if affine is None or registration_quality_flag == "failed":
        return out
    try:
        import tp_freq
        out["frequency_response"] = tp_freq.measure(Y, U, V, affine, resolution)
    except Exception as e:
        out["frequency_response"] = {"error": str(e)}
    try:
        import tp_artifacts
        out["artifacts"] = tp_artifacts.measure(Y, U, V, affine)
    except Exception as e:
        out["artifacts"] = {"error": str(e)}
    return out


def _main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("capture", help="path to capture (mov/avi/mkv/...)")
    p.add_argument("--frame", type=int, default=60, help="frame index (default 60)")
    p.add_argument("--output", required=True, help="output JSON path")
    p.add_argument("--no-overlay", action="store_true",
                   help="skip writing the sibling _overlay.png")
    args = p.parse_args()
    data = measure(args.capture, args.frame)
    with open(args.output, "w") as f:
        json.dump(data, f, indent=2, default=float)
    print(
        f"wrote {args.output}: "
        f"registration={data['_meta']['registration']['quality_flag']}, "
        f"row_offset={data['_meta']['registration']['row_offset']:+d}, "
        f"shift_x={data['_meta']['registration']['shift_x_px']:+.2f}px, "
        f"scale_x={data['_meta']['registration']['scale_x']:.4f}"
    )
    import tp_locate
    for note in tp_locate.describe(data["_meta"]["raster"]):
        print(f"  note: {note}")
    lv = data.get("levels") or {}
    if lv.get("luma"):
        luma, chroma = lv["luma"], lv.get("chroma")
        line = (f"  levels: luma gain {luma['gain_pct']:+.1f}%, "
                f"black {luma['black_ire']:+.1f} IRE")
        if chroma:
            line += (f", chroma gain {chroma['gain_pct']:+.1f}%, "
                     f"hue {chroma['hue_deg']:+.1f} deg")
        print(line)
    res = data.get("resolution") or {}
    if res.get("curve"):
        r42 = res["response_at"]["4.2"]["response_db"]
        print(f"  resolution: -6 dB at {res['minus_6db']['text']}"
              + (f", {r42:+.1f} dB at 4.2 MHz" if r42 is not None else ""))
    yc = data.get("yc_separation") or {}
    dc = data.get("decoder_class") or {}
    if yc.get("applicable"):
        xc = yc["cross_color"]
        parts = []
        if xc.get("static_diagonal_pct") is not None:
            parts.append(f"cross-colour {xc['static_diagonal_pct']:.0f}% static")
        if xc.get("moving_pct") is not None:
            parts.append(f"{xc['moving_pct']:.0f}% moving")
        print(f"  Y/C separation: {', '.join(parts) or 'not measured'}; "
              f"decoder guess: {dc.get('label', '?')}")
    elif yc:
        print("  Y/C separation: not applicable")
    for alert in lv.get("alerts", []):
        print(f"  ALERT: {alert}")
    for note in lv.get("headroom_notes", []):
        print(f"  note: {note}")
    if not args.no_overlay:
        stem = os.path.splitext(args.output)[0]
        try:
            import tp_sample_overlay
            import cv2
            bgr = tp_sample_overlay.annotate(args.capture, args.output, args.frame)
            overlay_path = stem + "_overlay.png"
            cv2.imwrite(overlay_path, bgr)
            print(f"wrote {overlay_path} ({bgr.shape[1]}x{bgr.shape[0]})")
        except Exception as e:
            print(f"WARNING: overlay PNG generation failed: {e}", file=sys.stderr)
        try:
            import tp_fiducial_crops
            import cv2
            fids_bgr = tp_fiducial_crops.build(args.capture, args.output, args.frame)
            fids_path = stem + "_fiducials.png"
            cv2.imwrite(fids_path, fids_bgr)
            print(f"wrote {fids_path} ({fids_bgr.shape[1]}x{fids_bgr.shape[0]})")
        except Exception as e:
            print(f"WARNING: fiducial-crops PNG generation failed: {e}", file=sys.stderr)
        try:
            import tp_wedge_crops
            import cv2
            wedge_bgr = tp_wedge_crops.build(args.capture, args.output, args.frame)
            wedge_path = stem + "_wedge.png"
            cv2.imwrite(wedge_path, wedge_bgr)
            print(f"wrote {wedge_path} ({wedge_bgr.shape[1]}x{wedge_bgr.shape[0]})")
        except Exception as e:
            print(f"WARNING: wedge-crops PNG generation failed: {e}", file=sys.stderr)
        try:
            import tp_radial_wedge_crops
            import cv2
            rw_bgr = tp_radial_wedge_crops.build(args.capture, args.output, args.frame)
            rw_path = stem + "_radial_wedge.png"
            cv2.imwrite(rw_path, rw_bgr)
            print(f"wrote {rw_path} ({rw_bgr.shape[1]}x{rw_bgr.shape[0]})")
        except Exception as e:
            print(f"WARNING: radial-wedge-crops PNG generation failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    _main()
