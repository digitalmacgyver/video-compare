#!/usr/bin/env python3
"""tp_levels: luma and chroma levels of an SW2 capture, and what was clipped.

A level error matters twice. It is a correction somebody has to apply
(gain, black level, saturation, hue), and it is a sign that the pipeline
may be destroying information at the end of the range the error points
toward. A capture that is merely dim can be fixed; one that has pinned
the top 6% of its range at one code cannot.

So this module answers, in order:

  1. As delivered: luma gain, black level (codes and IRE), linearity;
     chroma gain and hue. A black level near +7.5 IRE is named for what
     it is: NTSC setup that was not removed.

  2. Clipping, as two separate alerts per end (white, black, chroma):
       actual     chart content was destroyed in this capture. Evidence:
                  the PLUGE near-white (93.75 / 100 %) or near-black
                  (7.5 / 0 %) pair has collapsed, or the white / black
                  patches fall short of where the fitted line puts them.
       headroom   what would clip if the source used more of the range
                  than this chart does: the highest (lowest) source level
                  that survives, from the fitted gain and black level and
                  the clip ceiling (floor). Example: 5% excess gain clips
                  nothing on a chart that peaks at 100%, but source
                  levels above 103.8% would be lost where a unity-gain
                  pipeline passes 109%.

  3. Normalised values: every colour with the fitted luma gain / black
     level and chroma gain / hue removed, so that the colour-accuracy
     figures downstream do not count the same level error again.

Source levels are in percent of the nominal range: 0% is reference black
(code 64), 100% reference white (code 940); 10-bit video can carry -6.8%
to 109.0% (codes 4..1019).
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np

import tp_chart

BLACK = float(tp_chart.BLACK_Y10)            # 64
RANGE = float(tp_chart.Y_RANGE)              # 876
CENTRE = float(tp_chart.CHROMA_CENTER)       # 512
CHROMA_FULL = 448.0                          # 100% colour excursion (64..960)
HARD_MIN, HARD_MAX = 4.0, 1019.0             # legal 10-bit video codes

# A capture is "clipping" at an end when the clip-detector pair there has
# lost more than half its separation, or the end patch falls short of the
# fitted line by more than 3% of the range; "compressed" at the lesser
# limits. Both are relative to the capture's own gain.
PAIR_CLIPPING = 0.50
PAIR_COMPRESSED = 0.80
SHORTFALL_CLIPPING_PCT = 3.0
SHORTFALL_COMPRESSED_PCT = 1.5
# Headroom worth mentioning: more than this much of the range above
# white (below black) lost compared with a unity-gain pipeline.
HEADROOM_NOTE_PCT = 2.0
# A chroma component is pinned when it sits this close to the most
# extreme value its plane reaches, and clipped when the fitted gain puts
# it further beyond than this share of a 100% colour.
PINNED_CODES = 6.0
CHROMA_SHORTFALL_CLIPPING_PCT = 3.0
# Extremes are read this far inside the usable picture, clear of the
# blanking edges.
INTERIOR_INSET_PX = 8
INTERIOR_INSET_LINES = 3
# Black level this far above reference, with gain near unity, is NTSC
# setup (7.5 IRE) left in.
SETUP_IRE_RANGE = (5.0, 10.0)


def pct_of_range(code: float) -> float:
    """A luma code as percent of the nominal range (64 = 0, 940 = 100)."""
    return (code - BLACK) / RANGE * 100.0


# ---------------------------------------------------------------------
# sampling the level references
# ---------------------------------------------------------------------

def sample_level_points(frames, affine, raster) -> List[Dict[str, Any]]:
    """Measure every luma level reference (tp_chart.LUMA_LEVEL_POINTS)."""
    import tp_measure
    out = []
    for point in tp_chart.LUMA_LEVEL_POINTS:
        values, coverage, reasons, windows = [], [], [], []
        for box in point["boxes"]:
            v = tp_measure.region_validity(box, affine, raster, min_coverage=0.5)
            coverage.append(v["coverage"])
            for r in v["reasons"]:
                if r not in reasons:
                    reasons.append(r)
            if v["status"] == "out_of_frame":
                continue
            x0, y0, x1, y1 = v["window"]
            if (x1 - x0) * (y1 - y0) < 12:
                continue
            windows.append([int(x0), int(y0), int(x1), int(y1)])
            values.append(float(np.mean(
                [tp_measure._iqm(Y[y0:y1, x0:x1]) for Y, _, _ in frames])))
        measured = float(np.mean(values)) if values else None
        if measured is None:
            status = "out_of_frame"
        elif min(coverage) < 0.999 or len(values) < len(point["boxes"]):
            status = "partial"
        else:
            status = "ok"
        out.append({
            "id": point["id"], "pct": point["pct"], "role": point["role"],
            "ideal_y10": point["expected_y10"], "measured_y10": measured,
            "status": status, "reasons": reasons if status != "ok" else [],
            "windows_capture": windows,
        })
    return out


def _gray_points(gray_levels) -> List[Dict[str, Any]]:
    out = []
    for g in gray_levels or []:
        ok = g.get("status") in ("ok", "partial") and g.get("measured_y10") is not None
        out.append({
            "id": g["id"], "pct": pct_of_range(g["ideal_y10"]), "role": "mid",
            "ideal_y10": g["ideal_y10"],
            "measured_y10": g["measured_y10"] if ok else None,
            "status": g.get("status", "ok"), "reasons": g.get("reasons", []),
        })
    return out


# ---------------------------------------------------------------------
# luma: gain, black level, linearity
# ---------------------------------------------------------------------

def _fit_line(points) -> Optional[Tuple[float, float]]:
    """measured = black + gain * (ideal - 64). Returns (gain, black)."""
    xs = np.array([p["ideal_y10"] - BLACK for p in points], dtype=np.float64)
    ys = np.array([p["measured_y10"] for p in points], dtype=np.float64)
    if len(xs) < 2 or np.ptp(xs) < 100:
        return None
    gain, black = np.polyfit(xs, ys, 1)
    return float(gain), float(black)


def _role_mean(points, role) -> Optional[float]:
    vals = [p["measured_y10"] for p in points
            if p["role"] == role and p["measured_y10"] is not None]
    return float(np.mean(vals)) if vals else None


def analyse_luma(points: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Fit the luma transfer line through the mid-range references and
    describe the capture's levels as delivered."""
    mid = [p for p in points if p["role"] == "mid" and p["measured_y10"] is not None]
    fit = _fit_line(mid)
    if fit is None:
        return None
    gain, black = fit
    white = black + gain * RANGE
    for p in points:
        p["predicted_y10"] = black + gain * (p["ideal_y10"] - BLACK)
        p["residual_y10"] = (None if p["measured_y10"] is None
                             else p["measured_y10"] - p["predicted_y10"])
        p["used_in_fit"] = p in mid
    res = np.array([p["residual_y10"] for p in mid])
    span = max(gain * RANGE, 1.0)
    black_ire = (black - BLACK) / RANGE * 100.0
    gain_pct = (gain - 1.0) * 100.0

    setup = SETUP_IRE_RANGE[0] <= black_ire <= SETUP_IRE_RANGE[1]
    notes = []
    if setup:
        notes.append(
            f"black sits at +{black_ire:.1f} IRE: NTSC setup (7.5 IRE) was not removed")
    elif black_ire <= -SETUP_IRE_RANGE[0]:
        notes.append(
            f"black sits at {black_ire:.1f} IRE: setup was subtracted from a "
            f"signal that did not carry it")
    return {
        "gain": gain,
        "gain_pct": gain_pct,
        "gain_db": 20.0 * math.log10(gain) if gain > 0 else None,
        "black_code": black,
        "black_ire": black_ire,
        "white_code": white,
        "white_pct": pct_of_range(white),
        "setup_retained": bool(setup),
        "fit_points": [p["id"] for p in mid],
        "fit_rms_codes": float(np.sqrt((res ** 2).mean())),
        "linearity_max_pct": float(np.abs(res).max() / span * 100.0),
        "measured_black_code": _role_mean(points, "black"),
        "measured_white_code": _role_mean(points, "white"),
        "notes": notes,
    }


# ---------------------------------------------------------------------
# luma clipping: actual and headroom
# ---------------------------------------------------------------------

def _end_verdict(pair_ratio, shortfall_pct) -> str:
    worst = "none"
    if pair_ratio is not None:
        if pair_ratio < PAIR_CLIPPING:
            return "clipping"
        if pair_ratio < PAIR_COMPRESSED:
            worst = "compressed"
    if shortfall_pct is not None:
        if shortfall_pct > SHORTFALL_CLIPPING_PCT:
            return "clipping"
        if shortfall_pct > SHORTFALL_COMPRESSED_PCT:
            worst = "compressed"
    return worst


def _picture_interior(plane, raster, chroma=False):
    """The plane's samples well inside the usable picture."""
    import tp_measure
    x0, x1, y0, y1 = (int(v) for v in tp_measure.usable_area(raster))
    x0, x1 = x0 + INTERIOR_INSET_PX, x1 - INTERIOR_INSET_PX
    y0, y1 = y0 + INTERIOR_INSET_LINES, y1 - INTERIOR_INSET_LINES
    if chroma:
        x0, x1 = (x0 + 1) // 2, x1 // 2
    return plane[y0:y1 + 1, x0:x1 + 1]


def _luma_extremes(frames, raster) -> Tuple[Optional[int], Optional[int]]:
    """Lowest and highest luma codes with any real population in the
    picture (at least 3 samples)."""
    Y = _picture_interior(frames[0][0], raster)
    hist = np.bincount(Y.ravel(), minlength=1024)
    present = np.nonzero(hist >= 3)[0]
    if present.size == 0:
        return None, None
    return int(present[0]), int(present[-1])


def analyse_luma_clipping(points, luma, frames, raster) -> Dict[str, Any]:
    gain, black = luma["gain"], luma["black_code"]
    span = max(gain * RANGE, 1.0)
    by = {p["id"]: p for p in points}
    obs_min, obs_max = _luma_extremes(frames, raster)

    def measured(pid):
        p = by.get(pid)
        return None if p is None else p["measured_y10"]

    def pair(inner_id, outer_id, sign):
        a, b = measured(inner_id), measured(outer_id)
        if a is None or b is None:
            return None, None, None
        sep = sign * (a - b)
        expected = gain * abs(by[inner_id]["ideal_y10"] - by[outer_id]["ideal_y10"])
        return sep, expected, (sep / expected if expected > 0 else None)

    out: Dict[str, Any] = {}

    # ---- white ----
    sep, exp, ratio = pair("PLUGE_WHITE_INNER", "PLUGE_WHITE_OUTER", +1)
    m_white = luma["measured_white_code"]
    shortfall = None if m_white is None else (luma["white_code"] - m_white) / span * 100.0
    verdict = _end_verdict(ratio, shortfall)
    observed = verdict != "none" and m_white is not None
    ceiling = m_white if observed else HARD_MAX
    max_source = (ceiling - black) / span * 100.0
    unity_max = pct_of_range(HARD_MAX)
    lost = max(0.0, 100.0 - max_source) if observed else 0.0
    white = {
        "verdict": verdict,
        "pair_separation_codes": sep,
        "pair_expected_codes": exp,
        "pair_ratio": ratio,
        "shortfall_pct": shortfall,
        "ceiling_code": float(ceiling),
        "ceiling_observed": bool(observed),
        "highest_code_seen": obs_max,
        "range_lost_pct": float(lost),
        "max_source_pct": float(max_source),
        "max_source_code": float(BLACK + (ceiling - black) / gain),
        "unity_max_source_pct": float(unity_max),
        # Share of the range above black a unity-gain pipeline records
        # that still fits (100 / 1.05 = 95.2% for 5% excess gain).
        "recordable_range_kept_pct": float(min(100.0, max_source / unity_max * 100.0)),
        "alert": None,
        "headroom_note": None,
    }
    if verdict == "clipping":
        white["alert"] = (
            f"white is clipped at code {ceiling:.0f}: source levels above "
            f"{max_source:.1f}% are lost ({lost:.1f}% of the range)")
    elif verdict == "compressed":
        white["alert"] = (
            f"white is compressed near code {ceiling:.0f}: detail above "
            f"{max_source:.1f}% is reduced")
    elif max_source < unity_max - HEADROOM_NOTE_PCT:
        white["headroom_note"] = (
            f"white is not clipped on the chart, but source levels above "
            f"{max_source:.1f}% would be: {white['recordable_range_kept_pct']:.1f}% "
            f"of the recordable range (unity gain passes {unity_max:.1f}%)")
    out["white"] = white

    # ---- black ----
    sep, exp, ratio = pair("PLUGE_BLACK_OUTER", "PLUGE_BLACK_INNER", +1)
    m_black = luma["measured_black_code"]
    excess = None if m_black is None else (m_black - black) / span * 100.0
    verdict = _end_verdict(ratio, excess)
    observed = verdict != "none" and m_black is not None
    floor = m_black if observed else HARD_MIN
    min_source = (floor - black) / span * 100.0
    unity_min = pct_of_range(HARD_MIN)
    lost = max(0.0, min_source) if observed else 0.0
    blk = {
        "verdict": verdict,
        "pair_separation_codes": sep,
        "pair_expected_codes": exp,
        "pair_ratio": ratio,
        "shortfall_pct": excess,
        "floor_code": float(floor),
        "floor_observed": bool(observed),
        "lowest_code_seen": obs_min,
        "range_lost_pct": float(lost),
        "min_source_pct": float(min_source),
        "min_source_code": float(BLACK + (floor - black) / gain),
        "unity_min_source_pct": float(unity_min),
        "alert": None,
        "headroom_note": None,
    }
    if verdict == "clipping":
        blk["alert"] = (
            f"black is clipped at code {floor:.0f}: source levels below "
            f"{min_source:.1f}% are lost ({lost:.1f}% of the range)")
    elif verdict == "compressed":
        blk["alert"] = (
            f"black is compressed near code {floor:.0f}: detail below "
            f"{min_source:.1f}% is reduced")
    elif min_source > unity_min + HEADROOM_NOTE_PCT:
        blk["headroom_note"] = (
            f"black is not clipped on the chart, but source levels below "
            f"{min_source:.1f}% would be (unity gain passes {unity_min:.1f}%)")
    out["black"] = blk
    return out


# ---------------------------------------------------------------------
# chroma: gain, hue, clipping
# ---------------------------------------------------------------------

def _chroma_extremes(frames, raster) -> Dict[str, Any]:
    """Per plane: the lowest and highest codes with any real population
    in the picture, and whether values pile up there (many samples on
    the extreme code and few just inside it: a clip limit)."""
    out: Dict[str, Any] = {}
    for name, plane in (("u", frames[0][1]), ("v", frames[0][2])):
        c = _picture_interior(plane, raster, chroma=True)
        hist = np.bincount(c.ravel(), minlength=1024)
        present = np.nonzero(hist >= 3)[0]
        entry = {"lowest_seen": None, "highest_seen": None,
                 "pile_up_low": False, "pile_up_high": False}
        if present.size:
            lo, hi = int(present[0]), int(present[-1])
            entry["lowest_seen"], entry["highest_seen"] = lo, hi
            n_lo = int(hist[max(0, lo - 1):lo + 2].sum())
            entry["pile_up_low"] = bool(
                n_lo >= 30 and n_lo >= 1.5 * hist[lo + 2:lo + 10].sum())
            n_hi = int(hist[hi - 1:hi + 2].sum())
            entry["pile_up_high"] = bool(
                n_hi >= 30 and n_hi >= 1.5 * hist[max(0, hi - 9):hi - 1].sum())
        out[name] = entry
    return out


def _fit_complex_gain(rows) -> Tuple[float, float]:
    """Least-squares complex chroma gain from component equations.
    rows: (du_ideal, dv_ideal, measured_component, which) with which in
    ("u", "v"). Returns (a, b) where c_meas = (a + jb) * c_ideal."""
    A, y = [], []
    for du, dv, m, which in rows:
        if which == "u":
            A.append([du, -dv])
        else:
            A.append([dv, du])
        y.append(m)
    sol, *_ = np.linalg.lstsq(np.asarray(A, float), np.asarray(y, float), rcond=None)
    return float(sol[0]), float(sol[1])


def analyse_chroma(colors, probes, frames, raster) -> Optional[Dict[str, Any]]:
    """Chroma gain and hue from the 75% colours, and whether chroma is
    being clipped.

    colors: the combined colour results; probes: saturated patches
    ({"id", "ideal_yuv10", "measured_yuv10"}) used only as clip detectors.

    A component (U or V of one patch) is clipped when it sits on the most
    extreme value that plane reaches anywhere in the picture and the
    fitted gain puts it well beyond. Clipped components are left out of
    the fit, so a clipping capture still gets its true gain."""
    extremes = _chroma_extremes(frames, raster)
    patches = []
    for c in colors or []:
        if c.get("status") in ("ok", "partial") and c.get("measured_yuv10"):
            patches.append((c["id"], c["ideal_yuv10"], c["measured_yuv10"], True))
    n_fit = len(patches)
    for p in probes or []:
        if p.get("measured_yuv10"):
            patches.append((p["id"], p["ideal_yuv10"], p["measured_yuv10"], False))
    if n_fit < 3:
        return None

    def at_extreme(value, which, positive):
        seen = extremes[which]["highest_seen" if positive else "lowest_seen"]
        return seen is not None and abs(value - seen) <= PINNED_CODES

    comps = []      # one per patch component
    for pid, ideal, meas, fit in patches:
        du, dv = ideal[1] - CENTRE, ideal[2] - CENTRE
        for which, m in (("u", meas[1] - CENTRE), ("v", meas[2] - CENTRE)):
            comps.append({"id": pid, "plane": which, "du": du, "dv": dv,
                          "measured": m, "fit": fit, "excluded": False,
                          "pinned": at_extreme(m + CENTRE, which, m > 0)})

    a = b = None
    for _ in range(4):
        rows = [(c["du"], c["dv"], c["measured"], c["plane"])
                for c in comps if c["fit"] and not c["excluded"]]
        if len(rows) < 4:
            break
        a, b = _fit_complex_gain(rows)
        full = math.hypot(a, b) * CHROMA_FULL
        changed = False
        for c in comps:
            pred = (a * c["du"] - b * c["dv"]) if c["plane"] == "u" \
                else (b * c["du"] + a * c["dv"])
            c["predicted"] = pred
            c["shortfall_pct"] = (abs(pred) - abs(c["measured"])) / full * 100.0
            c["clipped"] = bool(c["pinned"]
                                and c["shortfall_pct"] > CHROMA_SHORTFALL_CLIPPING_PCT)
            if c["clipped"] and c["fit"] and not c["excluded"]:
                c["excluded"] = True
                changed = True
        if not changed:
            break
    if a is None:
        return None

    gain = math.hypot(a, b)
    hue = math.degrees(math.atan2(b, a))
    used = [c for c in comps if c["fit"] and not c["excluded"]]
    rms = float(np.sqrt(np.mean([(c["measured"] - c["predicted"]) ** 2 for c in used])))
    clipped = [c for c in comps if c.get("clipped")]

    # Where each plane stops: a clipped patch shows the limit directly; a
    # pile-up at an extreme no patch reaches shows it on transients (a
    # flat patch that is itself the extreme is not a pile-up); otherwise
    # only the format's own limits apply.
    limits: Dict[str, Any] = {}
    dists = []
    observed = False
    for which in ("u", "v"):
        ex = extremes[which]
        entry = {}
        for end, positive, hard in (("low", False, HARD_MIN), ("high", True, HARD_MAX)):
            here = [c["measured"] + CENTRE for c in clipped
                    if c["plane"] == which and (c["measured"] > 0) == positive]
            if here:
                code, how = float(np.mean(here)), "clipped patch"
            elif ex["pile_up_" + end] and not any(
                    c["pinned"] and c["plane"] == which
                    and (c["measured"] > 0) == positive for c in comps):
                code = float(ex["highest_seen" if positive else "lowest_seen"])
                how = "pile-up"
            else:
                code, how = hard, None
            observed = observed or how is not None
            entry[end] = {"code": code, "evidence": how}
            dists.append(abs(code - CENTRE))
        entry["lowest_seen"] = ex["lowest_seen"]
        entry["highest_seen"] = ex["highest_seen"]
        limits[which] = entry
    max_sat = min(dists) / (gain * CHROMA_FULL) * 100.0

    if clipped:
        verdict = "clipping"
        names = sorted({c["id"] for c in clipped})
        worst = max(clipped, key=lambda c: c["shortfall_pct"])
        alert = (
            f"chroma is clipped at code {worst['measured'] + CENTRE:.0f}: colour "
            f"above {max_sat:.0f}% saturation is lost (seen on {', '.join(names)})")
    else:
        verdict = "none"
        alert = None
    note = None
    if verdict == "none" and max_sat < 100.0:
        note = (f"no chart colour is clipped, but colour above {max_sat:.0f}% "
                f"saturation would be")
    return {
        "gain": gain,
        "gain_pct": (gain - 1.0) * 100.0,
        "gain_db": 20.0 * math.log10(gain) if gain > 0 else None,
        "hue_deg": hue,
        "fit_rms_codes": rms,
        "components_used": len(used),
        "limits": limits,
        "clipping": {
            "verdict": verdict,
            "limits_observed": bool(observed),
            "max_saturation_pct": float(max_sat),
            "clipped_components": [
                {"id": c["id"], "plane": c["plane"].upper(),
                 "measured": c["measured"] + CENTRE,
                 "predicted": c["predicted"] + CENTRE,
                 "shortfall_pct": c["shortfall_pct"]} for c in clipped],
            "alert": alert,
            "headroom_note": note,
        },
        "_complex": (a, b),
    }


# ---------------------------------------------------------------------
# normalisation
# ---------------------------------------------------------------------

def normalise_colors(colors, luma, chroma) -> List[Dict[str, Any]]:
    """Each colour with the capture's fitted luma gain / black level and
    chroma gain / hue removed. What is left is error the global level
    settings do not explain."""
    out = []
    a, b = chroma["_complex"] if chroma else (1.0, 0.0)
    den = a * a + b * b
    for c in colors or []:
        m = c.get("measured_yuv10")
        entry = {"id": c["id"], "name": c.get("name"), "status": c.get("status"),
                 "ideal_yuv10": c["ideal_yuv10"], "normalised_yuv10": None,
                 "delta_normalised_yuv10": None, "vector_error_pct": None,
                 "luma_error_pct": None}
        if m is not None and c.get("status") in ("ok", "partial") and luma and den > 0:
            yn = BLACK + (m[0] - luma["black_code"]) / luma["gain"]
            du, dv = m[1] - CENTRE, m[2] - CENTRE
            # divide by the complex gain
            un = (du * a + dv * b) / den
            vn = (dv * a - du * b) / den
            norm = [yn, un + CENTRE, vn + CENTRE]
            ideal = c["ideal_yuv10"]
            delta = [norm[i] - ideal[i] for i in range(3)]
            entry.update({
                "normalised_yuv10": norm,
                "delta_normalised_yuv10": delta,
                "vector_error_pct": math.hypot(delta[1], delta[2]) / CHROMA_FULL * 100.0,
                "luma_error_pct": delta[0] / RANGE * 100.0,
            })
        out.append(entry)
    return out


# ---------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------

def _probe_patches(frames, affine, raster, variant="standard") -> List[Dict[str, Any]]:
    """Measure the saturated row-9 patches used as chroma clip detectors."""
    import tp_measure
    regions = {r["id"]: r for r in tp_chart.chroma_staircase_regions(variant)}
    regions[tp_chart.RED_BLOCK["id"]] = tp_chart.RED_BLOCK
    out = []
    for pid in tp_chart.CHROMA_CLIP_PROBES:
        r = regions[pid]
        y, u, v = r["ideal_yuv10"]
        region = {"id": pid, "name": r.get("name", pid.lower()), "kind": "chroma_probe",
                  "ideal_box": r.get("ideal_box", r.get("box")),
                  "expected": {"y10": y, "u10": u, "v10": v}}
        p = tp_measure.sample_patch(frames, region, affine, raster)
        out.append({"id": pid, "ideal_yuv10": p["ideal_yuv10"],
                    "measured_yuv10": (p["measured_yuv10"]
                                       if p["status"] in ("ok", "partial") else None),
                    "status": p["status"], "reasons": p["reasons"]})
    return out


def analyse(frames, affine, raster, colors, gray_levels,
            variant: str = "standard") -> Dict[str, Any]:
    """The levels block of a measurement: see the module docstring."""
    points = _gray_points(gray_levels) + sample_level_points(frames, affine, raster)
    points.sort(key=lambda p: p["pct"])
    luma = analyse_luma(points)
    result: Dict[str, Any] = {
        "points": points, "luma": luma, "clipping": None, "chroma": None,
        "colors_normalised": [], "alerts": [], "headroom_notes": [],
        "risk_direction": [],
    }
    if luma is None:
        return result
    clipping = analyse_luma_clipping(points, luma, frames, raster)
    probes = _probe_patches(frames, affine, raster, variant)
    chroma = analyse_chroma(colors, probes, frames, raster)
    result["clipping"] = clipping
    result["chroma_probes"] = probes
    result["colors_normalised"] = normalise_colors(colors, luma, chroma)
    if chroma is not None:
        clipping["chroma"] = chroma.pop("clipping")
        chroma.pop("_complex")
        result["chroma"] = chroma
    for end in ("white", "black", "chroma"):
        entry = clipping.get(end)
        if not entry:
            continue
        if entry["alert"]:
            result["alerts"].append(entry["alert"])
        if entry["headroom_note"]:
            result["headroom_notes"].append(entry["headroom_note"])
    result["alerts"] = luma["notes"] + result["alerts"]
    # Which end of the range the level error pushes content toward.
    if luma["white_code"] > 940.0 + 0.02 * RANGE:
        result["risk_direction"].append("white")
    if luma["black_code"] < BLACK - 0.02 * RANGE:
        result["risk_direction"].append("black")
    return result


def _main():
    import argparse
    import json
    import tp_measure
    ap = argparse.ArgumentParser(description="Levels and clipping of an SW2 capture.")
    ap.add_argument("capture")
    ap.add_argument("--frame", type=int, default=60)
    args = ap.parse_args()
    data = tp_measure.measure(args.capture, args.frame)
    lv = data["levels"]
    lv = {k: v for k, v in lv.items() if k not in ("points", "colors_normalised")}
    print(json.dumps(lv, indent=2, default=float))


if __name__ == "__main__":
    _main()
