"""Y/C separation of an SW2 capture: what a composite decoder leaves behind.

measure_yc() reports cross-colour, luma lost near the subcarrier and
subcarrier left in luma, each relative to the capture's own levels.
tp_classify turns the result into a guess at the decoder type.
"""
from __future__ import annotations
import numpy as np

import tp_chart


# =====================================================================
# Y/C separation (composite decoding quality)
# =====================================================================
#
# A composite decoder has to split one signal back into luma and chroma,
# and every way of doing it leaves a signature on this chart:
#
#   cross-colour   luma detail near the subcarrier decoded as colour.
#                  Measured where the chart has no colour at all: the
#                  diagonal and vertical-stripe bursts, the radial wedge
#                  (all static) and the travelling zone plate (moving).
#   luma loss      the same detail missing from luma: the diagonal bursts
#                  and any notch in the wedge response near 3.58 MHz.
#   cross-luma     subcarrier left in luma: inside flat saturated colour
#                  (dot crawl) and on the lines either side of a
#                  horizontal colour edge (hanging dots).
#
# Static against moving matters: a frame (3D) comb is clean on a still
# picture and falls back to something simpler where the picture moves.
#
# Everything is relative to the capture's own levels: chroma as a
# percentage of a 100% colour (448 codes x fitted chroma gain), luma as a
# percentage of the black-to-white span. Chroma noise is measured on
# plain grey and reported as the floor.

FSC_MHZ = 3.579545
CHROMA_FULL_CODES = 448.0
ZP_DISC_FRACTION = 0.9          # share of the disc radius that is measured
ZP_MIN_ACTIVITY_PCT = 5.0       # luma std (% of span) that says the disc is there
ZP_MOVING_LINES = 1.0           # centre travel that counts as motion
NOTCH_BAND_MHZ = (3.2, 4.0)
NOTCH_SHOULDERS_MHZ = ((2.7, 3.1), (4.1, 4.5))

_STATIC_XC_REGIONS = [
    # (key, label, catalog region id, pattern)
    ("diagonal_300tvl", "300 TVL diagonal burst", "BURST_300TVL_DIAG", "diagonal"),
    ("diagonal_400tvl", "400 TVL diagonal burst", "BURST_400TVL_DIAG", "diagonal"),
    ("burst_3p58", "3.58 MHz burst", "BURST_3p58", "vertical"),
    ("burst_300tvl", "300 TVL burst", "BURST_300TVL_V", "vertical"),
    ("burst_4p22", "4.22 MHz burst", "BURST_4p286_SECAM", "vertical"),
    ("burst_4p36", "4.36 MHz burst", "BURST_4p43", "vertical"),
    ("burst_400tvl", "400 TVL burst", "BURST_400TVL_V", "vertical"),
]


def _usable_window(box, affine, raster):
    """Integer capture window [x0, y0, x1, y1) of a chart box, clipped to
    the usable picture, and the share of the box that survived."""
    import tp_measure
    ux0, ux1, uy0, uy1 = tp_measure.usable_area(raster)
    x, y, w, h = box
    xa = float(affine[0][0] * x + affine[0][2])
    x0 = max(int(round(xa)), int(np.ceil(ux0)))
    x1 = min(int(round(xa)) + int(w), int(np.floor(ux1)) + 1)
    y0 = max(int(y), int(np.ceil(uy0)))
    y1 = min(int(y) + int(h), int(np.floor(uy1)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None, 0.0
    return (x0, y0, x1, y1), (x1 - x0) * (y1 - y0) / float(w * h)


def _chroma_rms_window(U, V, win):
    x0, y0, x1, y1 = win
    c0, c1 = x0 // 2, max(x0 // 2 + 1, x1 // 2)
    du = U[y0:y1, c0:c1].astype(np.float64) - tp_chart.CHROMA_CENTER
    dv = V[y0:y1, c0:c1].astype(np.float64) - tp_chart.CHROMA_CENTER
    return float(np.sqrt((du * du + dv * dv).mean()))


def _chroma_pct(frames, box, affine, raster, chroma_full):
    """Chroma RMS in a box as a percentage of a 100% colour, averaged
    over the frames. Returns (pct, status)."""
    win, cover = _usable_window(box, affine, raster)
    if win is None or cover < 0.5:
        return None, "out_of_frame"
    vals = [_chroma_rms_window(U, V, win) for _, U, V in frames]
    return float(np.mean(vals)) / chroma_full * 100.0, ("ok" if cover > 0.999
                                                        else "partial")


def _subcarrier_luma_pct(frames, box, affine, raster, span):
    """Peak-to-peak luma at the subcarrier frequency in a box, per row,
    as a percentage of span: (median row, strongest row), each averaged
    over the frames. Dot crawl changes phase every frame, so the frames
    are fitted one at a time and never averaged first."""
    import tp_freq
    win, cover = _usable_window(box, affine, raster)
    if win is None or cover < 0.5 or win[2] - win[0] < 12:
        return None, None, "out_of_frame"
    x0, y0, x1, y1 = win
    xs = np.arange(x1 - x0, dtype=np.float64)
    cpp = FSC_MHZ / tp_chart.NTSC_SAMPLE_RATE_MHZ
    med, top = [], []
    for Y, _, _ in frames:
        _, pp, _ = tp_freq.fit_sine_rows(Y[y0:y1, x0:x1].astype(np.float64),
                                         xs - xs.mean(), cpp)
        med.append(float(np.median(pp)))
        top.append(float(pp.max()))
    return (float(np.mean(med)) / span * 100.0, float(np.mean(top)) / span * 100.0,
            "ok" if cover > 0.999 else "partial")


def _box_of(region_id):
    for group in (tp_chart.BURST_REGIONS, tp_chart.ARTIFACT_REGIONS):
        for r in group:
            if r["id"] == region_id:
                return r["ideal_box"]
    raise KeyError(region_id)


def measure_zone_plate_chroma(frames, affine, raster, span, chroma_full):
    """Cross-colour on the travelling zone plate.

    The disc is found in every frame from where the luma is busy, and
    chroma is read inside it, so the figure does not depend on where the
    disc happens to be or on how much plain grey surrounds it."""
    zp = tp_chart.ZONE_PLATE
    out = {"status": "ok", "chroma_pct": None, "moving": None,
           "travel_lines": None, "center_y": [], "per_frame_pct": []}
    win, cover = _usable_window(zp["travel_box"], affine, raster)
    if win is None or cover < 0.9:
        out["status"] = "out_of_frame"
        return out
    x0, y0, x1, y1 = win
    cx = float(affine[0][0] * zp["center_x"] + affine[0][2])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    for Y, U, V in frames:
        lum = Y[y0:y1, x0:x1].astype(np.float64)
        act = np.abs(lum - np.median(lum)).mean(axis=1)
        if act.sum() <= 0:
            continue
        cy = float((act * np.arange(y0, y1)).sum() / act.sum())
        inside = (((xx - cx) / (ZP_DISC_FRACTION * zp["radius_x_px"])) ** 2
                  + ((yy - cy) / (ZP_DISC_FRACTION * zp["radius_y_lines"])) ** 2) <= 1.0
        if lum[inside].std() / span * 100.0 < ZP_MIN_ACTIVITY_PCT:
            continue                                  # no disc in this frame
        c0, c1 = x0 // 2, x0 // 2 + (x1 - x0) // 2
        du = np.repeat(U[y0:y1, c0:c1].astype(np.float64), 2, axis=1) \
            - tp_chart.CHROMA_CENTER
        dv = np.repeat(V[y0:y1, c0:c1].astype(np.float64), 2, axis=1) \
            - tp_chart.CHROMA_CENTER
        m = inside[:, :du.shape[1]]
        rms = float(np.sqrt((du[m] ** 2 + dv[m] ** 2).mean()))
        out["center_y"].append(cy)
        out["per_frame_pct"].append(rms / chroma_full * 100.0)
    if not out["per_frame_pct"]:
        out["status"] = "not_found"
        return out
    out["chroma_pct"] = float(np.mean(out["per_frame_pct"]))
    out["travel_lines"] = float(max(out["center_y"]) - min(out["center_y"]))
    out["moving"] = bool(out["travel_lines"] > ZP_MOVING_LINES)
    return out


def _wedge_notch(curve):
    """Depth of any dip in the wedge response near the subcarrier,
    against a straight line between the shoulders either side."""
    def band(lo, hi):
        return [c for c in curve if lo <= c["mhz"] <= hi]
    left, right = band(*NOTCH_SHOULDERS_MHZ[0]), band(*NOTCH_SHOULDERS_MHZ[1])
    inside = band(*NOTCH_BAND_MHZ)
    if not left or not right or not inside:
        return {"depth_db": None, "mhz": None}
    fl = float(np.mean([c["mhz"] for c in left]))
    al = float(np.mean([c["amplitude_pct"] for c in left]))
    fr = float(np.mean([c["mhz"] for c in right]))
    ar = float(np.mean([c["amplitude_pct"] for c in right]))
    worst = None
    for c in inside:
        expect = al + (ar - al) * (c["mhz"] - fl) / (fr - fl)
        ratio = max(c["amplitude_pct"], 1e-3) / max(expect, 1e-3)
        if worst is None or ratio < worst[0]:
            worst = (ratio, c["mhz"])
    depth = max(0.0, -20.0 * float(np.log10(worst[0])))
    return {"depth_db": depth, "mhz": float(worst[1])}


def measure_yc(frames, affine, raster=None, span=None, chroma_gain=None,
               resolution=None, variant="standard"):
    """The Y/C separation block: see the section comment above.

    resolution: the tp_freq.measure_resolution result for the same
    frames (the luma-loss figures are read from it)."""
    if not span or span <= 0:
        span = float(tp_chart.Y_RANGE)
    chroma_full = CHROMA_FULL_CODES * (chroma_gain if chroma_gain and chroma_gain > 0
                                       else 1.0)
    applicable = variant != "dvd"
    out = {
        "applicable": applicable,
        "reason": (None if applicable else
                   "digital component source: the chart was never composite-"
                   "encoded, so there is nothing to separate"),
        "span_codes": float(span),
        "chroma_full_codes": float(chroma_full),
    }

    # ---- chroma noise floor, on plain grey ----
    floor, _ = _chroma_pct(frames, tp_chart.BACKGROUND_BOXES[1], affine, raster,
                           chroma_full)
    floor = floor or 0.0

    # ---- cross-colour, static ----
    regions = []
    for key, label, rid, pattern in _STATIC_XC_REGIONS:
        pct, status = _chroma_pct(frames, _box_of(rid), affine, raster, chroma_full)
        regions.append({"key": key, "label": label, "pattern": pattern,
                        "chroma_pct": pct, "status": status})
    pct, status = _chroma_pct(frames, tp_chart.RADIAL_WEDGE["sample_box"], affine,
                              raster, chroma_full)
    regions.append({"key": "radial_wedge", "label": "radial wedge",
                    "pattern": "radial", "chroma_pct": pct, "status": status})

    def worst(pattern):
        vals = [(r["chroma_pct"], r["label"]) for r in regions
                if r["pattern"] == pattern and r["chroma_pct"] is not None]
        return max(vals) if vals else (None, None)

    diag, diag_where = worst("diagonal")
    vert, vert_where = worst("vertical")
    zone = measure_zone_plate_chroma(frames, affine, raster, span, chroma_full)
    out["cross_color"] = {
        "floor_pct": floor,
        "regions": regions,
        "static_diagonal_pct": diag, "static_diagonal_region": diag_where,
        "static_vertical_pct": vert, "static_vertical_region": vert_where,
        "radial_wedge_pct": regions[-1]["chroma_pct"],
        "moving_pct": zone["chroma_pct"] if zone["moving"] else None,
        "zone_plate": zone,
    }

    # ---- luma lost near the subcarrier ----
    loss = {"diagonal_300tvl_db": None, "diagonal_400tvl_db": None,
            "burst_3p58_db": None, "notch_depth_db": None, "notch_mhz": None}
    if resolution:
        by = {b["id"]: b for b in resolution.get("bursts", [])}
        for key, rid in (("diagonal_300tvl_db", "BURST_300TVL_DIAG"),
                         ("diagonal_400tvl_db", "BURST_400TVL_DIAG"),
                         ("burst_3p58_db", "BURST_3p58")):
            b = by.get(rid)
            if b and b.get("amplitude_pct") is not None:
                loss[key] = 20.0 * float(np.log10(max(b["amplitude_pct"], 1e-3) / 100.0))
        notch = _wedge_notch(resolution.get("curve") or [])
        loss["notch_depth_db"], loss["notch_mhz"] = notch["depth_db"], notch["mhz"]
    diags = [v for v in (loss["diagonal_300tvl_db"], loss["diagonal_400tvl_db"])
             if v is not None]
    loss["worst_diagonal_db"] = min(diags) if diags else None
    out["luma_loss"] = loss

    # ---- subcarrier left in luma ----
    f_med, f_top, _ = _subcarrier_luma_pct(frames, tp_chart.BACKGROUND_BOXES[1],
                                           affine, raster, span)
    flat, edges = [], []
    for rid in ("XL_RED_INTERIOR", "XL_MAGENTA_INTERIOR"):
        med, _, status = _subcarrier_luma_pct(frames, _box_of(rid), affine, raster, span)
        flat.append({"id": rid, "pct": med, "status": status})
    for rid in ("HD_RED_TOP", "HD_MAGENTA_TOP"):
        _, top, status = _subcarrier_luma_pct(frames, _box_of(rid), affine, raster, span)
        edges.append({"id": rid, "pct": top, "status": status})

    def best(entries):
        vals = [e["pct"] for e in entries if e["pct"] is not None]
        return max(vals) if vals else None

    out["cross_luma"] = {
        "floor_pct": f_med, "floor_strongest_row_pct": f_top,
        "flat_color_pct": best(flat), "flat_color_regions": flat,
        "hanging_dots_pct": best(edges), "edge_regions": edges,
    }
    return out
