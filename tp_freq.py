"""Luma resolution and burst response of an SW2 capture.

The headline measurement is the frequency wedge: a fan of five cycles
whose frequency rises down the picture from 1.5 to 5.5 MHz. Every row of
the fan is one frequency, so the wedge is a continuous response curve.

Method (measure_resolution):
  1. On each row, fit dc + a sinusoid of the row's known frequency to the
     central 3.5 cycles of the fan by least squares. The fit is confined
     to the fan, needs no window function, and its phase is free, so a
     sub-pixel placement error costs nothing.
  2. Express the fitted peak-to-peak amplitude relative to the capture's
     own black-to-white span (fitted luma gain x 876), so a gain error
     does not move the curve. This is the multiburst method: response
     against the signal's own large-area reference.
  3. Bin rows into curve points; read the response at set frequencies and
     the -3 and -6 dB points, in MHz and TV lines.

A band-limited pipeline shows the same period with less amplitude; it
does not shorten the frequency axis, which comes from the chart.

The fixed bursts are fitted the same way over every row of their box and
serve as cross-checks on the wedge. measure() keeps the per-region
layout older consumers read, filled from the same fits.
"""
from __future__ import annotations
import math
from typing import Any, Dict, Optional
import numpy as np

import tp_chart


def _apply_affine_pt(M, x, y):
    return (float(M[0, 0] * x + M[0, 1] * y + M[0, 2]),
            float(M[1, 0] * x + M[1, 1] * y + M[1, 2]))


def _sample_box_capture(M, ideal_box):
    x, y, w, h = ideal_box
    cx, cy = _apply_affine_pt(M, x + w / 2.0, y + h / 2.0)
    return (int(round(cx - w / 2.0)),
            int(round(cy - h / 2.0)),
            int(w), int(h))


def _crop(Y, box):
    x, y, w, h = box
    h_lim, w_lim = Y.shape
    x0 = max(0, x); y0 = max(0, y)
    x1 = min(w_lim, x + w); y1 = min(h_lim, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    return Y[y0:y1, x0:x1].astype(np.float32)


def _line_modulation(line, freq_MHz, sample_rate_MHz):
    """Return (peak_amplitude_pp_codes, detected_freq_MHz, snr_db)."""
    line = line - line.mean()
    n = len(line)
    if n < 8:
        return 0.0, 0.0, 0.0
    spec = np.fft.rfft(line)
    mags = np.abs(spec) * (2.0 / n)  # single-sided amplitude spectrum
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_MHz)
    tol = max(0.5, 0.25 * freq_MHz)
    candidates = np.where(np.abs(freqs - freq_MHz) <= tol)[0]
    if len(candidates) == 0:
        idx = int(np.argmin(np.abs(freqs - freq_MHz)))
    else:
        idx = int(candidates[np.argmax(mags[candidates])])
    peak_amp_pp = float(mags[idx] * 2.0)  # sinusoid amplitude -> peak-to-peak
    detected = float(freqs[idx])
    non_peak = np.concatenate([mags[1:idx], mags[idx + 1:]])
    if len(non_peak) > 0:
        noise_rms = float(np.sqrt((non_peak ** 2).mean()))
        snr_db = 20.0 * math.log10(
            max(peak_amp_pp, 1e-9) / max(noise_rms, 1e-9)
        )
    else:
        snr_db = 0.0
    return peak_amp_pp, detected, snr_db


def _extract_line(win, kind, stripe_angle_deg=None):
    h, w = win.shape
    if kind in ("burst_vertical", "wedge_segment"):
        return win[h // 2, :]
    if kind == "burst_horizontal":
        return win[:, w // 2]
    if kind == "burst_diagonal":
        # frequency_MHz is the horizontal component of a diagonal burst,
        # and a horizontal cut through a diagonal sinusoid is a sinusoid
        # at exactly that frequency.
        return win[h // 2, :]
    raise ValueError(f"unknown burst kind: {kind}")


def _crop_chroma(U, V, box):
    """Crop U and V at half-x for a luma-coord box. Returns (U_win, V_win)
    each as float32, or (None, None) if the crop falls fully outside."""
    x, y, w, h = box
    h_lim, w_lim = U.shape
    x0 = max(0, x // 2)
    y0 = max(0, y)
    x1 = min(w_lim, (x + w + 1) // 2)
    y1 = min(h_lim, y + h)
    if x1 <= x0 or y1 <= y0:
        return None, None
    return U[y0:y1, x0:x1].astype(np.float32), V[y0:y1, x0:x1].astype(np.float32)


def _measure_chroma_burst(r, Y, U, V, box):
    """Return chroma modulation + luma cross-modulation at the burst's
    expected frequency. Chroma is the sqrt(U^2+V^2) magnitude (with each
    plane recentred at the chroma neutral 512); luma is plain Y."""
    chroma_sample_rate = tp_chart.NTSC_SAMPLE_RATE_MHZ / 2.0  # 6.75 MHz
    freq_MHz = r["frequency_MHz"]
    win_y = _crop(Y, box)
    win_u, win_v = _crop_chroma(U, V, box)
    if win_y is None or win_y.size == 0 or win_u is None:
        return None
    # FFT U and V separately and take the axis with the larger modulation.
    # Magnitude-sqrt(U^2+V^2) does NOT modulate between opposing colors
    # (red/cyan have the same chroma magnitude, just different
    # directions), so per-axis FFTs are required to detect the burst.
    u_line = win_u[win_u.shape[0] // 2, :].astype(np.float32) - tp_chart.CHROMA_CENTER
    v_line = win_v[win_v.shape[0] // 2, :].astype(np.float32) - tp_chart.CHROMA_CENTER
    u_peak, _, u_snr = _line_modulation(u_line, freq_MHz, chroma_sample_rate)
    v_peak, _, v_snr = _line_modulation(v_line, freq_MHz, chroma_sample_rate)
    if u_peak >= v_peak:
        chroma_peak_pp, chroma_snr = u_peak, u_snr
        chroma_detected = freq_MHz  # detected freq lookup is in _line_modulation; use expected
    else:
        chroma_peak_pp, chroma_snr = v_peak, v_snr
        chroma_detected = freq_MHz
    # Luma line at chart sample rate, same expected frequency. Non-zero
    # luma modulation here is cross-luma / dot-crawl injected by the
    # decoder at the chroma transitions.
    y_line = win_y[win_y.shape[0] // 2, :]
    luma_peak_pp, luma_detected, luma_snr = _line_modulation(
        y_line, freq_MHz, tp_chart.NTSC_SAMPLE_RATE_MHZ
    )
    # Normalize chroma_pct against full chroma swing (896 codes per axis,
    # so magnitude ~ 896 for fully-saturated alternation).
    chroma_full = 896.0
    chroma_pct = 100.0 * chroma_peak_pp / chroma_full
    chroma_db = (
        20.0 * math.log10(chroma_pct / 100.0) if chroma_pct > 0 else float("-inf")
    )
    luma_full = float(tp_chart.WHITE_Y10 - tp_chart.BLACK_Y10)
    luma_pct = 100.0 * luma_peak_pp / luma_full
    return {
        "frequency_MHz_expected":      freq_MHz,
        "chroma_modulation_pct":       float(chroma_pct),
        "chroma_modulation_db":        float(chroma_db),
        "chroma_frequency_MHz_detected": float(chroma_detected),
        "chroma_snr_db":               float(chroma_snr),
        "luma_dot_crawl_pct":          float(luma_pct),
        "luma_frequency_MHz_detected": float(luma_detected),
        "sample_box_capture":          list(box),
    }


# ---------------------------------------------------------------------
# luma resolution: the wedge, with the fixed bursts as cross-checks
# ---------------------------------------------------------------------

FS_MHZ = tp_chart.NTSC_SAMPLE_RATE_MHZ
NOMINAL_SPAN = float(tp_chart.WHITE_Y10 - tp_chart.BLACK_Y10)    # 876
WEDGE_FIT_CYCLES = 3.5      # central cycles of the five-cycle fan that are fitted
WEDGE_EDGE_ROWS = 2         # first and last rows of the fan are not full rows
WEDGE_BIN_ROWS = 5          # rows per curve point (0.09 MHz)
RESPONSE_FREQS_MHZ = (3.0, 3.58, 4.2, 5.0)
MIN_BURST_ROWS = 6


def _sine_design(x: np.ndarray, cycles_per_px: float) -> np.ndarray:
    w = 2.0 * np.pi * cycles_per_px * x
    return np.stack([np.ones_like(x), np.cos(w), np.sin(w)], axis=1)


def fit_sine_rows(win: np.ndarray, x: np.ndarray, cycles_per_px: float):
    """Least-squares fit of dc + sinusoid to every row of `win`.

    x: sample positions (px) of the columns, any origin. Returns per-row
    arrays (dc, peak_to_peak, residual_rms)."""
    A = _sine_design(np.asarray(x, dtype=np.float64), cycles_per_px)
    sol = win.astype(np.float64) @ np.linalg.pinv(A).T
    resid = win - sol @ A.T
    pp = 2.0 * np.hypot(sol[:, 1], sol[:, 2])
    return sol[:, 0], pp, np.sqrt((resid ** 2).mean(axis=1))


def _usable(raster):
    import tp_measure
    return tp_measure.usable_area(raster)


def _mean_luma(frames) -> np.ndarray:
    """Average luma of the frames read: the chart is static, so this
    removes noise and frame-alternating subcarrier residue alike."""
    if isinstance(frames, np.ndarray):
        return frames.astype(np.float64)
    return np.mean([f[0].astype(np.float64) for f in frames], axis=0)


def _db(pct: float) -> Optional[float]:
    return 20.0 * math.log10(pct / 100.0) if pct and pct > 0 else None


def measure_wedge(Yf: np.ndarray, affine, scale_x: float, span: float,
                  raster=None) -> Dict[str, Any]:
    """Response curve from the frequency wedge. Yf is float luma on the
    chart canvas. Frequencies are those delivered in the capture (the
    chart's, divided by the horizontal scale)."""
    ux0, ux1, uy0, uy1 = _usable(raster)
    xc = float(affine[0, 0] * tp_chart.WEDGE_CENTER_X + affine[0, 2])
    xs = np.arange(Yf.shape[1], dtype=np.float64)
    first = tp_chart.WEDGE_FIRST_ROW + WEDGE_EDGE_ROWS
    last = tp_chart.WEDGE_LAST_ROW - WEDGE_EDGE_ROWS
    rows = []
    lost = 0
    for y in range(first, last + 1):
        f = tp_chart.wedge_column_freq_at_y(y) / scale_x
        cpp = f / FS_MHZ
        half = 0.5 * WEDGE_FIT_CYCLES / cpp
        if y < uy0 or y > uy1 or xc - half < ux0 or xc + half > ux1:
            lost += 1
            continue
        m = np.abs(xs - xc) <= half
        _, pp, res = fit_sine_rows(Yf[y:y + 1, m], xs[m] - xc, cpp)
        rows.append((y, f, float(pp[0]), float(res[0])))

    # Bins are anchored at the bottom of the fan, so the curve reaches as
    # far up in frequency as the fan does.
    curve = []
    for i in range(len(rows) % WEDGE_BIN_ROWS, len(rows) - WEDGE_BIN_ROWS + 1,
                   WEDGE_BIN_ROWS):
        chunk = rows[i:i + WEDGE_BIN_ROWS]
        if chunk[-1][0] - chunk[0][0] != WEDGE_BIN_ROWS - 1:
            continue                      # rows not contiguous
        mhz = float(np.mean([c[1] for c in chunk]))
        amp = float(np.median([c[2] for c in chunk])) / span * 100.0
        curve.append({
            "mhz": mhz,
            "tvl": mhz * tp_chart.TVL_PER_MHZ,
            "amplitude_pct": amp,
            "response_db": _db(amp),
            "residual_pct": float(np.median([c[3] for c in chunk])) / span * 100.0,
            "rows": [int(chunk[0][0]), int(chunk[-1][0])],
        })
    n_total = last - first + 1
    if not rows:
        status = "out_of_frame"
    elif lost:
        status = "partial"
    else:
        status = "ok"
    return {"curve": curve, "status": status,
            "coverage": (n_total - lost) / n_total,
            "center_x_capture": xc}


def _interp_curve(curve, mhz: float, key: str = "amplitude_pct") -> Optional[float]:
    if not curve or mhz < curve[0]["mhz"] or mhz > curve[-1]["mhz"]:
        return None
    fs = [c["mhz"] for c in curve]
    return float(np.interp(mhz, fs, [c[key] for c in curve]))


def _crossing(curve, threshold_db: float) -> Dict[str, Any]:
    """Where the response first falls below threshold_db and stays there
    for a second point. Reads ">max" when it never does within the wedge
    and "<min" when it starts below."""
    def fmt(prefix, mhz):
        return f"{prefix}{mhz:.1f} MHz ({prefix}{mhz * tp_chart.TVL_PER_MHZ:.0f} TVL)"

    if not curve:
        return {"mhz": None, "tvl": None, "limit": None, "text": "not measured"}
    fs = np.array([c["mhz"] for c in curve])
    db = np.array([c["response_db"] if c["response_db"] is not None else -99.0
                   for c in curve])
    if len(db) >= 3:                      # 3-point median against one noisy bin
        sm = db.copy()
        sm[1:-1] = np.median(np.stack([db[:-2], db[1:-1], db[2:]]), axis=0)
        db = sm
    below = db < threshold_db
    if below[0]:
        return {"mhz": float(fs[0]), "tvl": float(fs[0] * tp_chart.TVL_PER_MHZ),
                "limit": "below_range", "text": fmt("<", fs[0])}
    for i in range(1, len(db)):
        if below[i] and (i == len(db) - 1 or below[i + 1]):
            t = (db[i - 1] - threshold_db) / (db[i - 1] - db[i])
            mhz = float(fs[i - 1] + t * (fs[i] - fs[i - 1]))
            return {"mhz": mhz, "tvl": mhz * tp_chart.TVL_PER_MHZ, "limit": None,
                    "text": f"{mhz:.2f} MHz ({mhz * tp_chart.TVL_PER_MHZ:.0f} TVL)"}
    return {"mhz": float(fs[-1]), "tvl": float(fs[-1] * tp_chart.TVL_PER_MHZ),
            "limit": "beyond_range", "text": fmt(">", fs[-1])}


def measure_burst(Yf: np.ndarray, region, affine, scale_x: float, span: float,
                  raster=None) -> Dict[str, Any]:
    """Amplitude of one fixed luma burst: a sine fit on every row of its
    window (phase free per row, so diagonal bursts fit too), median over
    rows, relative to span."""
    ux0, ux1, uy0, uy1 = _usable(raster)
    x, y, w, h = region["ideal_box"]
    xa = float(affine[0, 0] * x + affine[0, 2])
    xb = float(affine[0, 0] * (x + w - 1) + affine[0, 2])
    c0 = max(int(math.ceil(xa)), int(math.ceil(ux0)))
    c1 = min(int(math.floor(xb)), int(math.floor(ux1)))
    r0 = max(y, int(math.ceil(uy0)))
    r1 = min(y + h - 1, int(math.floor(uy1)))
    f = region["frequency_MHz"] / scale_x
    cpp = f / FS_MHZ
    out = {"id": region["id"], "label": region.get("label", region["id"]),
           "direction": "diagonal" if region["kind"] == "burst_diagonal" else "vertical",
           "mhz": f, "tvl": region.get("tvl", f * tp_chart.TVL_PER_MHZ),
           "amplitude_pct": None, "response_db": None, "residual_pct": None,
           "window_capture": [c0, r0, c1 + 1, r1 + 1], "status": "ok"}
    n_cols = c1 - c0 + 1
    n_rows = r1 - r0 + 1
    if n_rows < MIN_BURST_ROWS or n_cols * cpp < 2.0:      # under two cycles
        out["status"] = "out_of_frame"
        return out
    if n_rows < h or n_cols < int(math.floor(xb)) - int(math.ceil(xa)) + 1:
        out["status"] = "partial"
    xs = np.arange(c0, c1 + 1, dtype=np.float64)
    _, pp, res = fit_sine_rows(Yf[r0:r1 + 1, c0:c1 + 1], xs - xs.mean(), cpp)
    amp = float(np.median(pp)) / span * 100.0
    out.update({"amplitude_pct": amp, "response_db": _db(amp),
                "residual_pct": float(np.median(res)) / span * 100.0})
    return out


def measure_resolution(frames, affine, raster=None, scale_x: float = 1.0,
                       span: Optional[float] = None) -> Dict[str, Any]:
    """The luma resolution block: wedge response curve, headline figures
    and the fixed bursts as cross-checks.

    span: the capture's own black-to-white amplitude in codes (fitted
    luma gain x 876). None falls back on the nominal 876 and says so."""
    reference = "capture black-to-white span"
    if not span or span <= 0:
        span, reference = NOMINAL_SPAN, "nominal 876 codes (levels not available)"
    Yf = _mean_luma(frames)
    wedge = measure_wedge(Yf, affine, scale_x, span, raster)
    curve = wedge["curve"]

    response = {}
    for f in RESPONSE_FREQS_MHZ:
        amp = _interp_curve(curve, f)
        response[f"{f:g}"] = {"mhz": f, "amplitude_pct": amp,
                              "response_db": _db(amp) if amp else None}
    low = [c["amplitude_pct"] for c in curve if c["mhz"] <= 2.0]

    bursts = []
    for r in tp_chart.BURST_REGIONS:
        if r["kind"] not in ("burst_vertical", "burst_diagonal"):
            continue
        b = measure_burst(Yf, r, affine, scale_x, span, raster)
        # A vertical-stripe burst should read what the wedge reads at the
        # same frequency. Diagonal bursts test Y/C separation instead.
        w = _interp_curve(curve, b["mhz"]) if b["direction"] == "vertical" else None
        b["wedge_amplitude_pct"] = w
        b["difference_pct"] = (b["amplitude_pct"] - w
                               if w is not None and b["amplitude_pct"] is not None
                               else None)
        bursts.append(b)

    return {
        "method": "per-row sine fit on the frequency wedge",
        "reference": reference,
        "span_codes": float(span),
        "status": wedge["status"],
        "coverage": wedge["coverage"],
        "curve": curve,
        "min_measured_mhz": curve[0]["mhz"] if curve else None,
        "max_measured_mhz": curve[-1]["mhz"] if curve else None,
        "low_frequency_amplitude_pct": float(np.median(low)) if low else None,
        "response_at": response,
        "minus_3db": _crossing(curve, -3.0),
        "minus_6db": _crossing(curve, -6.0),
        "bursts": bursts,
    }


def measure(Y, U, V, affine, resolution=None):
    """Per-region results in the layout older consumers read. Luma
    entries come from the same fits as measure_resolution (pass its
    result to avoid measuring twice)."""
    if resolution is None:
        resolution = measure_resolution(Y, np.asarray(affine, dtype=np.float64))
    by_burst = {b["id"]: b for b in resolution["bursts"]}
    regions_out = {}
    for r in tp_chart.BURST_REGIONS:
        box = _sample_box_capture(affine, r["ideal_box"])
        if r["kind"] == "chroma_burst":
            entry = _measure_chroma_burst(r, Y, U, V, box)
            if entry is None:
                entry = {
                    "frequency_MHz_expected": r["frequency_MHz"],
                    "chroma_modulation_pct":  0.0,
                    "luma_dot_crawl_pct":     0.0,
                    "sample_box_capture":     list(box),
                    "error":                  "out_of_frame",
                }
            regions_out[r["id"]] = entry
            continue
        if r["kind"] == "wedge_segment":
            amp = _interp_curve(resolution["curve"], r["frequency_MHz"])
            resid = _interp_curve(resolution["curve"], r["frequency_MHz"],
                                  "residual_pct")
        else:
            b = by_burst[r["id"]]
            amp, resid = b["amplitude_pct"], b["residual_pct"]
        measured = amp is not None
        regions_out[r["id"]] = {
            "frequency_MHz_expected": r["frequency_MHz"],
            "frequency_MHz_detected": r["frequency_MHz"] if measured else None,
            "modulation_pct":         float(amp) if measured else 0.0,
            "modulation_db":          (_db(amp) if measured and amp > 0
                                       else float("-inf")),
            "snr_db":                 (20.0 * math.log10(max(amp, 1e-9)
                                                         / max(resid, 1e-9))
                                       if measured and resid is not None else 0.0),
            "sample_box_capture":     list(box),
        }
        if not measured:
            regions_out[r["id"]]["error"] = "out_of_frame"
    summary = _summarize(regions_out)
    # The roll-off points come from the continuous wedge curve.
    for key, name in (("minus_3db_freq_MHz", "minus_3db"),
                      ("minus_6db_freq_MHz", "minus_6db")):
        c = resolution[name]
        summary[key] = c["mhz"] if c["limit"] is None else None
    return {"regions": regions_out, "summary": summary}


def _summarize(regions_out):
    # The luma_response_curve only includes Y-plane bursts. Chroma bursts
    # (Y/C timing) are reported separately because their amplitude is in
    # different units (chroma codes vs luma codes).
    curve = sorted(
        ((d["frequency_MHz_expected"], d["modulation_db"])
         for d in regions_out.values()
         if "modulation_db" in d),
        key=lambda p: p[0],
    )

    def _crossing(threshold_db):
        last_above = None
        for f, db in curve:
            if db >= threshold_db:
                last_above = (f, db)
            elif last_above is not None:
                f0, db0 = last_above
                if db0 == db:
                    return float(f)
                ratio = (db0 - threshold_db) / (db0 - db)
                return float(f0 + ratio * (f - f0))
        return None

    return {
        "luma_response_curve": [[float(f), float(d)] for f, d in curve],
        "minus_3db_freq_MHz":  _crossing(-3.0),
        "minus_6db_freq_MHz":  _crossing(-6.0),
    }
