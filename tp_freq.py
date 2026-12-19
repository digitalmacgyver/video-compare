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
serve as cross-checks on the wedge.

The same fit measures the row-9 colour bursts (chroma response and Y/C
delay, measure_chroma_resolution) and the near-horizontal bursts
(vertical resolution, measure_vertical_resolution).
"""
from __future__ import annotations
import math
from typing import Any, Dict, Optional
import numpy as np

import tp_chart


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


# ---------------------------------------------------------------------
# chroma resolution and Y/C delay: the row-9 colour bursts
# ---------------------------------------------------------------------
#
# Each burst is a sinusoid between two 75% colours, luma and chroma in
# step. A sine fit at the burst frequency to Y, U and V gives:
#   - chroma response: the fitted chroma amplitude against what the two
#     colours should give at the capture's own chroma gain (flat patches
#     are the low-frequency reference);
#   - Y/C delay: the phase of the chroma sinusoid against the luma one.
# The 0.5 MHz burst is blue/yellow (mostly Cb), the 1.0 and 1.5 MHz
# bursts red/cyan (mostly Cr), so the two pairs can show different delays
# on a component path.

NS_PER_PX = 1000.0 / FS_MHZ
CHROMA_BURST_INSET_PX = 3
CHROMA_BURST_INSET_LINES = 3
MIN_CHROMA_BURST_CYCLES = 1.5
CHROMA_BURST_LABELS = {"YC_BURST_0p5MHZ": "0.5 MHz blue/yellow",
                       "YC_BURST_1p0MHZ": "1.0 MHz red/cyan",
                       "YC_BURST_1p5MHZ": "1.5 MHz red/cyan"}


def _fit_phasor(row: np.ndarray, x: np.ndarray, cycles_per_px: float) -> complex:
    """Complex amplitude c of the sinusoid in `row`, so that
    row ~ dc + Re(c * exp(i * 2 pi * cycles_per_px * x))."""
    sol = np.linalg.lstsq(_sine_design(x, cycles_per_px), row, rcond=None)[0]
    return complex(sol[1], -sol[2])


def _chroma_burst(frames, region, affine, scale_x, luma_gain, chroma_gain, raster):
    ux0, ux1, uy0, uy1 = _usable(raster)
    xl, yt, xr, yb = region["extent"]
    f = region["frequency_MHz"] / scale_x
    cpp = f / FS_MHZ
    xc = float(affine[0, 0] * (xl + xr) / 2.0 + affine[0, 2])
    xa = float(affine[0, 0] * (xl + CHROMA_BURST_INSET_PX) + affine[0, 2])
    xb = float(affine[0, 0] * (xr - CHROMA_BURST_INSET_PX) + affine[0, 2])
    full = (int(math.ceil(xa)), int(math.floor(xb)),
            int(math.ceil(yt + CHROMA_BURST_INSET_LINES)),
            int(math.floor(yb - CHROMA_BURST_INSET_LINES)))
    c0, c1 = max(full[0], int(math.ceil(ux0))), min(full[1], int(math.floor(ux1)))
    r0, r1 = max(full[2], int(math.ceil(uy0))), min(full[3], int(math.floor(uy1)))
    out = {"id": region["id"], "label": CHROMA_BURST_LABELS.get(region["id"], region["id"]),
           "mhz": f, "color_pair": region["color_pair"],
           "chroma_pct": None, "chroma_db": None, "luma_pct": None,
           "delay_ns": None, "window_capture": [c0, r0, c1 + 1, r1 + 1],
           "status": "ok"}
    if r1 - r0 + 1 < 4 or (c1 - c0 + 1) * cpp < MIN_CHROMA_BURST_CYCLES:
        out["status"] = "out_of_frame"
        return out
    if (c0, c1, r0, r1) != full:
        out["status"] = "partial"
    a, b = tp_chart.YC_COLOR_PAIRS[region["color_pair"]]
    ya, ua, va = tp_chart.rgb_norm_to_yuv10(*a)
    yb_, ub, vb = tp_chart.rgb_norm_to_yuv10(*b)
    dy, du, dv = ya - yb_, ua - ub, va - vb
    dc = math.hypot(du, dv)
    xs = np.arange(c0, c1 + 1, dtype=np.float64)
    j0, j1 = (c0 + 1) // 2, c1 // 2              # chroma samples sit on even luma px
    xcs = 2.0 * np.arange(j0, j1 + 1, dtype=np.float64)
    luma, chroma = [], []
    for Y, U, V in frames:
        luma.append(_fit_phasor(Y[r0:r1 + 1, c0:c1 + 1].astype(np.float64).mean(axis=0),
                                xs - xc, cpp) / (dy / 2.0))
        cu = _fit_phasor(U[r0:r1 + 1, j0:j1 + 1].astype(np.float64).mean(axis=0),
                         xcs - xc, cpp)
        cv = _fit_phasor(V[r0:r1 + 1, j0:j1 + 1].astype(np.float64).mean(axis=0),
                         xcs - xc, cpp)
        # the part of the chroma swing that lies along the two colours
        chroma.append((cu * du + cv * dv) / dc / (dc / 2.0))
    ly, lc = complex(np.mean(luma)), complex(np.mean(chroma))
    c_pct = abs(lc) / chroma_gain * 100.0
    out.update({"chroma_pct": c_pct, "chroma_db": _db(c_pct),
                "luma_pct": abs(ly) / luma_gain * 100.0})
    if abs(ly) > 0.2 and abs(lc) > 0.2:
        dphi = (np.angle(lc) - np.angle(ly) + np.pi) % (2.0 * np.pi) - np.pi
        out["delay_ns"] = float(-dphi / (2.0 * np.pi * cpp) * NS_PER_PX)
    return out


def measure_chroma_resolution(frames, affine, raster=None, scale_x: float = 1.0,
                              luma_gain: Optional[float] = None,
                              chroma_gain: Optional[float] = None) -> Dict[str, Any]:
    """Chroma response at 0.5, 1.0 and 1.5 MHz and the Y/C delay.

    Returns bursts (in order of frequency), the chroma -3 dB point, and
    the delay per colour pair: positive when chroma is late (displaced
    to the right of luma)."""
    affine = np.asarray(affine, dtype=np.float64)
    regions = sorted((r for r in tp_chart.BURST_REGIONS if r["kind"] == "chroma_burst"),
                     key=lambda r: r["frequency_MHz"])
    bursts = [_chroma_burst(frames, r, affine, scale_x, luma_gain or 1.0,
                            chroma_gain or 1.0, raster) for r in regions]
    curve = [{"mhz": b["mhz"], "response_db": b["chroma_db"]}
             for b in bursts if b["chroma_db"] is not None]
    minus_3db = {"mhz": None, "limit": None, "text": "not measured"}
    if len(curve) == len(bursts) and curve:
        lo, hi = curve[0]["mhz"], curve[-1]["mhz"]
        if curve[0]["response_db"] <= -3.0:
            minus_3db = {"mhz": lo, "limit": "below_range", "text": f"<{lo:.1f} MHz"}
        else:
            minus_3db = {"mhz": hi, "limit": "beyond_range", "text": f">{hi:.1f} MHz"}
            for p, q in zip(curve, curve[1:]):
                if q["response_db"] <= -3.0:
                    t = (p["response_db"] + 3.0) / (p["response_db"] - q["response_db"])
                    mhz = p["mhz"] + t * (q["mhz"] - p["mhz"])
                    minus_3db = {"mhz": mhz, "limit": None, "text": f"{mhz:.2f} MHz"}
                    break

    def pair_delay(pair):
        vals = [b["delay_ns"] for b in bursts
                if b["color_pair"] == pair and b["delay_ns"] is not None]
        return float(np.mean(vals)) if vals else None
    delays = {"red_cyan_ns": pair_delay("red_cyan"),
              "blue_yellow_ns": pair_delay("blue_yellow")}
    known = [v for v in delays.values() if v is not None]
    delays["worst_ns"] = max(known, key=abs) if known else None
    statuses = {b["status"] for b in bursts}
    return {
        "reference": "flat-patch chroma gain",
        "bursts": bursts,
        "minus_3db": minus_3db,
        "delay": delays,
        "status": ("ok" if statuses == {"ok"} else
                   "out_of_frame" if statuses == {"out_of_frame"} else "partial"),
    }


# ---------------------------------------------------------------------
# vertical resolution: the 100 / 200 / 300 TVL near-horizontal bursts
# ---------------------------------------------------------------------

VERTICAL_BURST_INSET_PX = 4
VERTICAL_BURST_INSET_LINES = 2
MIN_VERTICAL_BURST_COLS = 8


def measure_vertical_resolution(frames, affine, raster=None,
                                span: Optional[float] = None) -> Dict[str, Any]:
    """Amplitude of the near-horizontal stripe bursts, relative to span:
    a sine fit down every column of the burst (the stripes are tilted, so
    the phase differs by column and is left free), median over columns."""
    affine = np.asarray(affine, dtype=np.float64)
    span = float(span) if span else NOMINAL_SPAN
    Yf = _mean_luma(frames)
    ux0, ux1, uy0, uy1 = _usable(raster)
    bursts = []
    for r in tp_chart.VERTICAL_BURST_REGIONS:
        xl, yt, xr, yb = r["extent"]
        xa = float(affine[0, 0] * (xl + VERTICAL_BURST_INSET_PX) + affine[0, 2])
        xb = float(affine[0, 0] * (xr - VERTICAL_BURST_INSET_PX) + affine[0, 2])
        full = (int(math.ceil(xa)), int(math.floor(xb)),
                int(math.ceil(yt + VERTICAL_BURST_INSET_LINES)),
                int(math.floor(yb - VERTICAL_BURST_INSET_LINES)))
        c0, c1 = max(full[0], int(math.ceil(ux0))), min(full[1], int(math.floor(ux1)))
        r0, r1 = max(full[2], int(math.ceil(uy0))), min(full[3], int(math.floor(uy1)))
        cpl = (r["freq_cycles_per_row"]
               * math.cos(math.radians(r.get("stripe_angle_deg", 0.0))))
        out = {"id": r["id"], "tvl": r["target_tvl"], "cycles_per_line": cpl,
               "amplitude_pct": None, "response_db": None, "residual_pct": None,
               "window_capture": [c0, r0, c1 + 1, r1 + 1], "status": "ok"}
        if c1 - c0 + 1 < MIN_VERTICAL_BURST_COLS or (r1 - r0 + 1) * cpl < 2.0:
            out["status"] = "out_of_frame"
        else:
            if (c0, c1, r0, r1) != full:
                out["status"] = "partial"
            ys = np.arange(r0, r1 + 1, dtype=np.float64)
            _, pp, res = fit_sine_rows(Yf[r0:r1 + 1, c0:c1 + 1].T, ys - ys.mean(), cpl)
            amp = float(np.median(pp)) / span * 100.0
            out.update({"amplitude_pct": amp, "response_db": _db(amp),
                        "residual_pct": float(np.median(res)) / span * 100.0})
        bursts.append(out)
    statuses = {b["status"] for b in bursts}
    return {
        "reference": "capture black-to-white span",
        "span_codes": span,
        "bursts": bursts,
        "response_at": {str(b["tvl"]): b["amplitude_pct"] for b in bursts},
        "status": ("ok" if statuses == {"ok"} else
                   "out_of_frame" if statuses == {"out_of_frame"} else "partial"),
    }
