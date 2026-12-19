#!/usr/bin/env python3
"""Synthesize the ideal SW2 NTSC test pattern frame at 720x486.

Renders the chart in chart coordinates (see tp_chart): grid, both tartan
and gray-step sets, bursts, frequency wedge, PLUGE, pulse cells, radial
wedge, row-9 colour blocks and bursts, boundary triangles, registration
cross and the black circle.

Library entry point:
    Y, U, V = tp_synthesize.synthesize(720, 486)
        # uint16 yuv422p10le planes, BT.601 limited range

CLI (added in a later task):
    python tp_synthesize.py --raster 720x486 --output ideal.png
"""

from __future__ import annotations
from typing import Tuple
import numpy as np

import tp_chart

GREY = float(tp_chart.GREY_BACKGROUND_Y10)
BLACK = float(tp_chart.BLACK_Y10)
WHITE = float(tp_chart.WHITE_Y10)
MID = (WHITE + BLACK) / 2.0
AMP = (WHITE - BLACK) / 2.0


def _make_grey_planes(width: int, height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    Y = np.full((height, width), tp_chart.GREY_BACKGROUND_Y10, dtype=np.uint16)
    U = np.full((height, width // 2), tp_chart.CHROMA_CENTER, dtype=np.uint16)
    V = np.full((height, width // 2), tp_chart.CHROMA_CENTER, dtype=np.uint16)
    return Y, U, V


def _px(lo: float, hi: float, n: int) -> Tuple[int, int]:
    """Half-open pixel index range [a, b) of the pixel centres lying in
    the float interval [lo, hi), clipped to 0..n."""
    a = int(np.ceil(lo))
    b = int(np.ceil(hi))
    return max(a, 0), max(min(b, n), max(a, 0))


def _fill_rect(Y, U, V, rect, y10, u10=None, v10=None) -> None:
    """Fill the pixels whose centres lie inside a float rect
    (xl, yt, xr, yb). Chroma samples are co-sited with even luma pixels;
    pass u10=None to leave chroma untouched."""
    xl, yt, xr, yb = rect
    h, w = Y.shape
    x0, x1 = _px(xl, xr, w)
    y0, y1 = _px(yt, yb, h)
    Y[y0:y1, x0:x1] = int(round(y10))
    if u10 is not None:
        c0, c1 = (x0 + 1) // 2, (x1 + 1) // 2
        U[y0:y1, c0:c1] = int(round(u10))
        V[y0:y1, c0:c1] = int(round(v10))


def _fill_box_yuv422(
    Y: np.ndarray,
    U: np.ndarray,
    V: np.ndarray,
    box: Tuple[int, int, int, int],
    y10: float,
    u10: float,
    v10: float,
) -> None:
    """Fill an integer (x, y, w, h) box in all three planes."""
    x, y, w, h = box
    assert x % 2 == 0 and w % 2 == 0, (
        f"_fill_box_yuv422 requires even x and w for exact 4:2:2 alignment; "
        f"got x={x}, w={w}"
    )
    Y[y:y + h, x:x + w] = int(round(y10))
    cx0, cx1 = x // 2, (x + w) // 2
    U[y:y + h, cx0:cx1] = int(round(u10))
    V[y:y + h, cx0:cx1] = int(round(v10))


def _line_profile(n: int, center: float) -> np.ndarray:
    """Darkness (0..1) across a grid line centred at a sub-pixel position:
    a sin^2 dip with the chart's 250 ns (2T) half-amplitude width."""
    fwhm = tp_chart.GRID_LINE_FWHM_PX
    d = np.abs(np.arange(n, dtype=np.float64) - center)
    return np.where(d < fwhm, np.cos(np.pi / 2.0 * d / fwhm) ** 2, 0.0)


def _draw_grid(Y: np.ndarray) -> None:
    """Overlay the black grid and the picture's blanking edges. Vertical
    lines are sub-pixel sin^2 dips;
    horizontal lines are centred on 54j - 0.5 and vertically soft (two
    near-black rows flanked by a half-dark and a faint row each side).
    Segments inside merged cells are left out."""
    h, w = Y.shape
    dark = np.zeros((h, w), dtype=np.float64)
    for k in range(1, tp_chart.GRID_COLS):        # 0 and 12 are picture edges
        prof = _line_profile(w, tp_chart.grid_x(k))
        for r in range(1, tp_chart.GRID_ROWS + 1):
            if (r, k) in tp_chart.GRID_NO_VLINE:
                continue
            y0, y1 = _px(tp_chart.grid_y(r - 1) - 0.5, tp_chart.grid_y(r) + 1.0, h)
            dark[y0:y1] = np.maximum(dark[y0:y1], prof[None, :])
    prof_h = tp_chart.GRID_HLINE_PROFILE
    for j in range(tp_chart.GRID_ROWS + 1):
        yc = tp_chart.grid_y(j)
        for c in range(1, tp_chart.GRID_COLS + 1):
            if (j, c) in tp_chart.GRID_NO_HLINE:
                continue
            x0, x1 = _px(tp_chart.grid_x(c - 1), tp_chart.grid_x(c) + 0.5, w)
            for i, depth in enumerate(prof_h):
                for row in (int(yc - 0.5) - i, int(yc + 0.5) + i):
                    if 0 <= row < h:
                        dark[row, x0:x1] = np.maximum(dark[row, x0:x1], depth)
    # Left and right of the picture is blanking, reached through a
    # raised-cosine edge.
    xs = np.arange(w, dtype=np.float64)
    hw = tp_chart.ACTIVE_EDGE_HALF_WIDTH_PX
    inside = np.minimum(xs - tp_chart.ACTIVE_LEFT_X, tp_chart.ACTIVE_RIGHT_X - xs)
    edge = 0.5 * (1.0 - np.sin(np.pi * np.clip(inside, -hw, hw) / (2.0 * hw)))
    dark = np.maximum(dark, edge[None, :])
    Y[:] = np.rint(GREY - (GREY - BLACK) * dark).astype(np.uint16)


def _draw_tartan(Y: np.ndarray, U: np.ndarray, V: np.ndarray) -> None:
    """Render both tartan sets by filling each patch with its ideal codes."""
    for r in tp_chart.TARTAN_REGIONS + tp_chart.TARTAN_REGIONS_RIGHT:
        e = r["expected"]
        _fill_rect(Y, U, V, r["extent"], e["y10"], e["u10"], e["v10"])


def _draw_gray_strip(Y: np.ndarray, U: np.ndarray, V: np.ndarray) -> None:
    """Render both 4-step gray strips."""
    for r in tp_chart.GRAY_REGIONS + tp_chart.GRAY_REGIONS_RIGHT:
        e = r["expected"]
        _fill_rect(Y, U, V, r["extent"], e["y10"], e["u10"], e["v10"])


def _draw_interlace_box(Y: np.ndarray) -> None:
    """Black box with a thin oblique white line (cell 1,3)."""
    import cv2
    ib = tp_chart.INTERLACE_BOX
    _fill_rect(Y, None, None, ib["extent"], BLACK)
    (xa, ya), (xb, yb) = ib["line"]
    cv2.line(Y, (int(round(xa)), int(round(ya))), (int(round(xb)), int(round(yb))),
             int(WHITE), 1, lineType=cv2.LINE_AA)


def _fill_triangle_y(Y: np.ndarray, p1, p2, p3, y10: int = None) -> None:
    """Fill a triangle on the Y plane only (chroma not affected — boundary
    triangles are black on the chroma-center-grey background)."""
    import cv2
    if y10 is None:
        y10 = tp_chart.BLACK_Y10
    pts = np.array([[p1, p2, p3]], dtype=np.int32)
    cv2.fillPoly(Y, pts, int(y10))


def _draw_saturated_chroma_blocks(Y: np.ndarray, U: np.ndarray, V: np.ndarray,
                                  variant: str = "standard") -> None:
    """Render the row-9 blocks: the 100% red block and the staircase at
    33/66/100% saturation (magenta; blue on the DVD chart)."""
    y10, u10, v10 = tp_chart.RED_BLOCK["ideal_yuv10"]
    _fill_rect(Y, U, V, tp_chart.RED_BLOCK["extent"], y10, u10, v10)
    for r in tp_chart.chroma_staircase_regions(variant):
        y10, u10, v10 = r["ideal_yuv10"]
        _fill_rect(Y, U, V, r["extent"], y10, u10, v10)


def _draw_chroma_bursts(Y: np.ndarray, U: np.ndarray, V: np.ndarray) -> None:
    """Render the row-9 colour bursts: a sinusoid between two 75% colours
    at the labelled frequency, the first colour at the burst centre. Luma
    and chroma alternate together, so a decoder with a Y/C timing error
    shows the chroma displaced from the luma."""
    h, w = Y.shape
    for r in tp_chart.BURST_REGIONS:
        if r["kind"] != "chroma_burst":
            continue
        xl, yt, xr, yb = r["extent"]
        xc = (xl + xr) / 2.0
        cpp = r["frequency_MHz"] / tp_chart.NTSC_SAMPLE_RATE_MHZ
        a, b = tp_chart.YC_COLOR_PAIRS[r["color_pair"]]
        ya, ua, va = tp_chart.rgb_norm_to_yuv10(*a)
        yb_, ub, vb = tp_chart.rgb_norm_to_yuv10(*b)
        x0, x1 = _px(xl, xr, w)
        y0, y1 = _px(yt, yb, h)
        xs = np.arange(x0, x1, dtype=np.float64)
        m = 0.5 + 0.5 * np.cos(2.0 * np.pi * cpp * (xs - xc))   # 1 = colour a
        Y[y0:y1, x0:x1] = np.rint(yb_ + (ya - yb_) * m).astype(np.uint16)[None, :]
        c0, c1 = (x0 + 1) // 2, (x1 + 1) // 2
        xs_c = 2.0 * np.arange(c0, c1, dtype=np.float64)
        mc = 0.5 + 0.5 * np.cos(2.0 * np.pi * cpp * (xs_c - xc))
        U[y0:y1, c0:c1] = np.rint(ub + (ua - ub) * mc).astype(np.uint16)[None, :]
        V[y0:y1, c0:c1] = np.rint(vb + (va - vb) * mc).astype(np.uint16)[None, :]


def _sin_to_y10(phase: np.ndarray) -> np.ndarray:
    """Map a sinusoid in [-1, 1] to luma codes spanning black to white."""
    return (MID + AMP * np.sin(phase)).clip(0, 1023).astype(np.uint16)


def _draw_vertical_bursts(Y: np.ndarray) -> None:
    """Render the three near-horizontal stripe bursts in cells (4..6, 1):
    sinusoids at the labelled TVL, tilted slightly from horizontal."""
    h, w = Y.shape
    for r in tp_chart.VERTICAL_BURST_REGIONS:
        xl, yt, xr, yb = r["extent"]
        x0, x1 = _px(xl, xr, w)
        y0, y1 = _px(yt, yb, h)
        theta = np.deg2rad(r.get("stripe_angle_deg", 0.0))
        xx, yy = np.meshgrid(np.arange(x0, x1, dtype=np.float64) - x0,
                             np.arange(y0, y1, dtype=np.float64) - y0)
        proj = xx * np.sin(theta) + yy * np.cos(theta)
        phase = (2.0 * np.pi * r["freq_cycles_per_row"] * proj
                 + np.deg2rad(r.get("phase_deg", 0.0)))
        Y[y0:y1, x0:x1] = np.rint(MID + AMP * np.cos(phase)).astype(np.uint16)


def _draw_radial_wedge(Y: np.ndarray, variant: str = "standard") -> None:
    """Render the radial wedge (Siemens star) in cell (8,11): N spoke
    pairs between the inner and outer radius, drawn with the chart's
    10:11 pixel aspect ratio, supersampled 4x and box-filtered."""
    rw = tp_chart.radial_wedge(variant)
    cx, cy = rw["center_xy"]
    r_in = float(rw["inner_radius_px"])
    r_out = float(rw["outer_radius_px"])
    par = float(rw.get("par_x_over_y", 1.0))
    n_pairs = int(rw["n_wedge_pairs"])
    cell_x, cell_y, cell_w, cell_h = rw["cell_box"]
    ss = 4
    yi = (np.arange(cell_h * ss, dtype=np.float64) + 0.5) / ss - 0.5 + cell_y
    xi = (np.arange(cell_w * ss, dtype=np.float64) + 0.5) / ss - 0.5 + cell_x
    xx, yy = np.meshgrid(xi, yi)
    dx = (xx - cx) / par
    dy = yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    in_band = (r >= r_in) & (r <= r_out)
    edge = 1.0
    taper = np.minimum(np.clip((r - r_in) / edge, 0.0, 1.0),
                       np.clip((r_out - r) / edge, 0.0, 1.0))
    wedge_signal = MID + AMP * taper * np.cos(theta * n_pairs)
    sub = Y[cell_y:cell_y + cell_h, cell_x:cell_x + cell_w]
    sub_ss = np.repeat(np.repeat(sub.astype(np.float64), ss, axis=0), ss, axis=1)
    rendered_ss = np.where(in_band, wedge_signal, sub_ss)
    rendered = rendered_ss.reshape(cell_h, ss, cell_w, ss).mean(axis=(1, 3))
    Y[cell_y:cell_y + cell_h, cell_x:cell_x + cell_w] = (
        np.rint(rendered).clip(0, 1023).astype(np.uint16)
    )


def _draw_pulse_cells(Y: np.ndarray) -> None:
    """Render the 3 pulse-and-bar cells: each filled with its background
    level, with a sin^2-shaped 2T pulse at the (sub-pixel) pulse centre."""
    h, w = Y.shape
    for r in tp_chart.PULSE_REGIONS:
        xl, yt, xr, yb = r["extent"]
        bg = float(r["background_y10"])
        _fill_rect(Y, None, None, (xl, yt, xr, yb), bg)
        cx = float(r["pulse_center_xy"][0])
        fwhm = float(r["pulse_fwhm_px"])
        x0, x1 = _px(cx - fwhm, cx + fwhm + 1e-9, w)
        d = np.abs(np.arange(x0, x1, dtype=np.float64) - cx)
        env = np.where(d <= fwhm, np.cos(np.pi / 2.0 * d / fwhm) ** 2, 0.0)
        row = np.rint(bg + (float(r["pulse_peak_y10"]) - bg) * env).clip(0, 1023)
        y0, y1 = _px(yt + 2.5, yb - 2.5, h)
        Y[y0:y1, x0:x1] = row.astype(np.uint16)[None, :]


def _draw_pluge(Y: np.ndarray) -> None:
    """Render the PLUGE boxes: 93.75% / 100% white pair, 35% grey, and
    7.5% / 0% black pair, with the bars that flank each inner patch."""
    for r in tp_chart.PLUGE_REGIONS:
        if r["id"].endswith("_OUTER") or r["id"] == "PLUGE_GREY":
            _fill_rect(Y, None, None, r["extent"], r["expected_y10"])
    for r in tp_chart.PLUGE_REGIONS:
        if not r["id"].endswith("_INNER"):
            continue
        xl, yt, xr, yb = r["extent"]
        _fill_rect(Y, None, None, r["extent"], r["expected_y10"])
        outer = next(o for o in tp_chart.PLUGE_REGIONS
                     if o["id"] == r["id"].replace("_INNER", "_OUTER"))
        for bl, br in tp_chart.PLUGE_BAR_X:
            _fill_rect(Y, None, None, (bl, yt - 2.0, br, yb + 2.0),
                       outer["bar_level_y10"])


def _draw_wedge_column(Y: np.ndarray) -> None:
    """Render the frequency wedge in column 10: a fan of WEDGE_N_CYCLES
    cycles centred on WEDGE_CENTER_X, white at the centre, whose
    frequency rises linearly down the picture."""
    h, w = Y.shape
    xc = tp_chart.WEDGE_CENTER_X
    xs = np.arange(w, dtype=np.float64)
    for row_y in range(tp_chart.WEDGE_FIRST_ROW, tp_chart.WEDGE_LAST_ROW + 1):
        cpp = tp_chart.wedge_column_freq_at_y(row_y) / tp_chart.NTSC_SAMPLE_RATE_MHZ
        half = tp_chart.wedge_half_width_at_y(row_y)
        x0, x1 = _px(xc - half, xc + half, w)
        seg = MID + AMP * np.cos(2.0 * np.pi * cpp * (xs[x0:x1] - xc))
        Y[row_y, x0:x1] = np.rint(seg).astype(np.uint16)


def _draw_bursts(Y: np.ndarray) -> None:
    """Render the fixed luma bursts as full-amplitude sinusoids, white at
    the burst centre. frequency_MHz is the horizontal frequency; diagonal
    bursts also have a vertical component fy_cycles_per_line."""
    h, w = Y.shape
    for r in tp_chart.BURST_REGIONS:
        if r["kind"] not in ("burst_vertical", "burst_diagonal"):
            continue
        xl, yt, xr, yb = r["extent"]
        x0, x1 = _px(xl, xr, w)
        y0, y1 = _px(yt, yb, h)
        cpp = r["frequency_MHz"] / tp_chart.NTSC_SAMPLE_RATE_MHZ
        fy = float(r.get("fy_cycles_per_line", 0.0))
        xx, yy = np.meshgrid(np.arange(x0, x1, dtype=np.float64) - (xl + xr) / 2.0,
                             np.arange(y0, y1, dtype=np.float64) - (yt + yb) / 2.0)
        sig = MID + AMP * np.cos(2.0 * np.pi * (cpp * xx + fy * yy)
                                 + np.deg2rad(r.get("phase_deg", 0.0)))
        Y[y0:y1, x0:x1] = np.rint(sig).astype(np.uint16)


def _draw_boundary_triangles(Y: np.ndarray, variant: str = "standard") -> None:
    """Render the 4 boundary arrows of a chart variant: black on the
    grey background (standard), or white inside a black box (dvd)."""
    h, w = Y.shape
    for tri in tp_chart.boundary_triangles(variant):
        bc1 = tuple(int(v) for v in tri["ideal_back_corner_1"])
        bc2 = tuple(int(v) for v in tri["ideal_back_corner_2"])
        apex = tuple(int(v) for v in tri["ideal_apex"])
        if tri["polarity"] == "light":
            cx = tri["ideal_back_midpoint"][0]
            half = tp_chart.DVD_ARROW_BOX_HALF_WIDTH
            x0, x1 = _px(cx - half, cx + half, w)
            y0, y1 = sorted((bc1[1], apex[1]))
            Y[max(0, y0):min(h, y1 + 1), x0:x1] = tp_chart.BLACK_Y10
            _fill_triangle_y(Y, bc1, bc2, apex, tp_chart.WHITE_Y10)
        else:
            _fill_triangle_y(Y, bc1, bc2, apex)


def _draw_black_circle(Y: np.ndarray) -> None:
    """Render the black ring as a PAR-elliptical shape: horizontal
    semi-axis = vertical semi-axis x 11/10. The ring is not drawn over
    the merged composites at the top corners or the row-9 blocks, which
    are rendered after it."""
    import cv2
    bc = tp_chart.BLACK_CIRCLE
    ry = float(bc["expected_radius_px"])
    rx = ry * tp_chart.NTSC_PAR_X_OVER_Y
    # Fixed-point coordinates (1/16 px) so the ring sits at its measured
    # sub-pixel centre and radius.
    shift = 4
    k = 1 << shift
    cv2.ellipse(
        Y,
        center=(int(round(bc["ideal_cx"] * k)), int(round(bc["ideal_cy"] * k))),
        axes=(int(round(rx * k)), int(round(ry * k))),
        angle=0.0,
        startAngle=0.0,
        endAngle=360.0,
        color=int(tp_chart.BLACK_Y10),
        thickness=bc["ring_thickness_px"],
        lineType=cv2.LINE_AA,
        shift=shift,
    )


def _draw_registration_cross(Y: np.ndarray) -> None:
    """Render the registration cross: a black box with a white plus."""
    rc = tp_chart.REGISTRATION_CROSS
    cx, cy = rc["ideal_x"], rc["ideal_y"]
    half_v = rc["ideal_arm_len_px"] // 2
    half_h = rc["ideal_arm_len_h_px"] // 2
    half_th = rc["ideal_arm_thickness_px"] // 2
    _fill_rect(Y, None, None, rc["box_extent"], BLACK)
    Y[cy - half_th:cy + half_th + 1, cx - half_h:cx + half_h + 1] = tp_chart.WHITE_Y10
    Y[cy - half_v:cy + half_v + 1, cx - half_th:cx + half_th + 1] = tp_chart.WHITE_Y10


def synthesize(width: int = 720, height: int = 486,
               variant: str = "standard") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the ideal SW2 frame as (Y, U, V) uint16 planes (yuv422p10le).
    `variant` selects the chart variant (tp_chart.CHART_VARIANTS).

    The frame is the chart as a nominal capture shows it (see the
    coordinate-system note in tp_chart): features sit at their measured
    sub-pixel positions. The moving zone plate, the text labels and the
    small gradient disc at the top centre are not rendered."""
    if width % 2 != 0:
        raise ValueError(f"width must be even for yuv422p; got {width}")
    Y, U, V = _make_grey_planes(width, height)
    _draw_grid(Y)
    _draw_black_circle(Y)
    _draw_boundary_triangles(Y, variant)
    _draw_tartan(Y, U, V)
    _draw_gray_strip(Y, U, V)
    _draw_interlace_box(Y)
    _draw_registration_cross(Y)
    _draw_wedge_column(Y)
    _draw_pulse_cells(Y)
    _draw_pluge(Y)
    _draw_radial_wedge(Y, variant)
    _draw_vertical_bursts(Y)
    _draw_bursts(Y)
    _draw_saturated_chroma_blocks(Y, U, V, variant)
    _draw_chroma_bursts(Y, U, V)
    return Y, U, V


# =====================================================================
# CLI
# =====================================================================

def _yuv422p10_to_bgr8(Y: np.ndarray, U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Convert yuv422p10le planes to 8-bit BGR for image writing."""
    h, w = Y.shape
    U_full = np.repeat(U, 2, axis=1)[:, :w]
    V_full = np.repeat(V, 2, axis=1)[:, :w]
    y = (Y.astype(np.float32) - tp_chart.BLACK_Y10) / tp_chart.Y_RANGE
    cb = (U_full.astype(np.float32) - tp_chart.CHROMA_CENTER) / 896.0
    cr = (V_full.astype(np.float32) - tp_chart.CHROMA_CENTER) / 896.0
    r = np.clip(y + 1.402 * cr, 0.0, 1.0)
    g = np.clip(y - 0.344136 * cb - 0.714136 * cr, 0.0, 1.0)
    b = np.clip(y + 1.772 * cb, 0.0, 1.0)
    bgr = np.stack([b, g, r], axis=-1) * 255.0
    return bgr.astype(np.uint8)


def _write_yuv422p10le(path: str, Y: np.ndarray, U: np.ndarray, V: np.ndarray) -> None:
    with open(path, "wb") as f:
        f.write(Y.astype("<u2").tobytes())
        f.write(U.astype("<u2").tobytes())
        f.write(V.astype("<u2").tobytes())


def _parse_raster(s: str) -> Tuple[int, int]:
    w, h = s.lower().split("x")
    return int(w), int(h)


def _main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--raster", default="720x486", help="WIDTHxHEIGHT")
    p.add_argument("--output", required=True, help="output file (.png or .yuv)")
    args = p.parse_args()
    w, h = _parse_raster(args.raster)
    Y, U, V = synthesize(w, h)
    if args.output.endswith(".png"):
        import cv2
        bgr = _yuv422p10_to_bgr8(Y, U, V)
        cv2.imwrite(args.output, bgr)
    elif args.output.endswith(".yuv"):
        _write_yuv422p10le(args.output, Y, U, V)
    else:
        raise SystemExit("output must end in .png or .yuv")
    print(f"wrote {args.output} ({w}x{h})")


if __name__ == "__main__":
    _main()
