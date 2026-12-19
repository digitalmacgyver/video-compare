"""Snell & Wilcox Test Chart #2 (NTSC) — constants, math, region table.

Used by tp_synthesize, tp_measure, tp_compare. Treats the ideal frame as
yuv422p10le, BT.601 limited range, at the SDI active raster (720x486).

Coordinate system
-----------------
All positions are CHART COORDINATES: the pixel-centre coordinates at which
a feature appears in a nominal 720x486 capture of the TPG's composite
output (pixel centres at integer x, y; an edge "at 32.1" lies between
pixel 32 and pixel 33). They were measured on the SDI reference captures
(snellhd, snellld, iq agree to 0.1 px) and audited feature by feature; see
docs/sw2_chart_layout.md. A nominal capture therefore maps to the chart
with the identity transform, and a real capture differs only by the small
shift / horizontal scale that the picture locator reports.

Frequencies are in MHz as present in such a capture (13.5 MHz sampling).
The chart as stored digitally ("525 D1", e.g. the DVD version) is 0.38%
narrower than its analogue rendering, so its frequencies read 0.38%
higher: that factor is the locator's horizontal scale, not a chart error.

References:
- TPG20/21 manual (PAL, page 4.25); NTSC differences per page 4.30 + the
  "What is it?" PDF.
- Existing codex starter: /home/viblio/coding_projects/sw2_analysis/codex
"""

from __future__ import annotations
from typing import Tuple

TP_CHART_VERSION = 2

# BT.601 limited-range 10-bit
BLACK_Y10 = 64
WHITE_Y10 = 940
CHROMA_CENTER = 512
Y_RANGE = WHITE_Y10 - BLACK_Y10  # 876

# Grey background level on the SW2 chart: 50% IRE per spec.
GREY_BACKGROUND_Y10 = 502  # 64 + 0.5 * 876 = 502.0, rounded to 10-bit code

# 4-step grayscale below the tartan: 20%, 40%, 60%, 80% IRE.
# Values pre-computed (64 + N*876) to avoid floating-point accumulation errors.
GRAY_IDEAL_Y10: Tuple[float, float, float, float] = (239.2, 414.4, 589.6, 764.8)


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def rgb_norm_to_yuv10(r: float, g: float, b: float) -> Tuple[float, float, float]:
    """Rec.601 limited-range R'G'B' (each in [0,1]) -> 10-bit YUV422 codes."""
    kr = 0.299
    kb = 0.114
    kg = 1.0 - kr - kb  # 0.587
    y = kr * r + kg * g + kb * b
    cb = 0.5 * (b - y) / (1.0 - kb)
    cr = 0.5 * (r - y) / (1.0 - kr)
    return (
        BLACK_Y10 + Y_RANGE * y,
        CHROMA_CENTER + 896.0 * cb,
        CHROMA_CENTER + 896.0 * cr,
    )


def yuv10_to_rgb8(y10: float, u10: float, v10: float) -> Tuple[int, int, int]:
    """10-bit BT.601 limited-range YUV -> 8-bit sRGB-ish (for swatch display)."""
    y = (y10 - BLACK_Y10) / Y_RANGE
    cb = (u10 - CHROMA_CENTER) / 896.0
    cr = (v10 - CHROMA_CENTER) / 896.0
    r = _clamp01(y + 1.402 * cr)
    g = _clamp01(y - 0.344136 * cb - 0.714136 * cr)
    b = _clamp01(y + 1.772 * cb)
    return (round(r * 255.0), round(g * 255.0), round(b * 255.0))


# =====================================================================
# GRID MODEL
# =====================================================================
#
# The chart is a 12 x 9 grid of cells. Vertical grid lines sit at
# GRID_X0 + k * GRID_PITCH_X (k = 0..12) and horizontal lines at
# GRID_Y0 + j * GRID_PITCH_Y (j = 0..9); each horizontal line occupies
# the two rows 54j-1 and 54j. Cells are addressed (row, col), 1-based,
# as in docs/sw2_chart_layout.md.

NTSC_SAMPLE_RATE_MHZ = 13.5  # horizontal sample rate for NTSC SDI 720-wide

GRID_COLS = 12
GRID_ROWS = 9
GRID_X0 = 2.37
GRID_PITCH_X = 59.47
GRID_Y0 = -0.5
GRID_PITCH_Y = 54.0
GRID_LINE_FWHM_PX = 3.375    # a 2T line: 250 ns at 13.5 MHz, as every source measures
# Horizontal grid lines are vertically soft: darkness (0 = grey, 1 =
# black) of the rows at 0.5, 1.5 and 2.5 lines from the line centre.
GRID_HLINE_PROFILE = (0.93, 0.51, 0.08)

CHART_WIDTH_PX = GRID_COLS * GRID_PITCH_X          # 713.64 px = 52.86 us
CHART_HEIGHT_LINES = GRID_ROWS * GRID_PITCH_Y      # 486
# TV lines per picture height for a horizontal frequency: 2 * f * (active
# line time) * 3/4. With the chart's own width this is 79.3 TVL per MHz
# (the chart's 300 and 400 TVL bursts measure 3.783 and 5.042 MHz).
TVL_PER_MHZ = 1.5 * CHART_WIDTH_PX / NTSC_SAMPLE_RATE_MHZ
# Horizontal size of an analogue capture relative to the stored digital
# chart (grid pitch 59.47 px against 59.24 px).
ANALOG_OVER_DIGITAL_H_SCALE = 59.47 / 59.245


def grid_x(k: float) -> float:
    """x of vertical grid line k (0 = left chart edge, 12 = right edge)."""
    return GRID_X0 + k * GRID_PITCH_X


def grid_y(j: float) -> float:
    """y of horizontal grid line j (0 = top chart edge, 9 = bottom edge)."""
    return GRID_Y0 + j * GRID_PITCH_Y


def cell_rect(row: int, col: int) -> Tuple[float, float, float, float]:
    """(x_left, y_top, x_right, y_bottom) of cell (row, col), 1-based,
    measured between the centres of its bounding grid lines."""
    return (grid_x(col - 1), grid_y(row - 1), grid_x(col), grid_y(row))


def cell_center(row: int, col: int) -> Tuple[float, float]:
    xl, yt, xr, yb = cell_rect(row, col)
    return ((xl + xr) / 2.0, (yt + yb) / 2.0)


def int_box(rect, inset_x: float = 0.0, inset_y: float = 0.0,
            even: bool = True) -> Tuple[int, int, int, int]:
    """Integer (x, y, w, h) of the pixels whose centres lie inside a float
    rect (xl, yt, xr, yb) after insetting it. With even=True the box
    starts on an even x and has even width, so its 4:2:2 chroma crop is
    exact."""
    xl, yt, xr, yb = rect
    x0 = int(-(-(xl + inset_x) // 1))          # ceil
    x1 = int((xr - inset_x) // 1)              # floor, inclusive
    y0 = int(-(-(yt + inset_y) // 1))
    y1 = int((yb - inset_y) // 1)
    if even:
        if x0 % 2:
            x0 += 1
        if (x1 - x0 + 1) % 2:
            x1 -= 1
    return (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


# Grid segments that are absent because cells are merged.
# Vertical: (cell_row, line_k). Horizontal: (line_j, cell_col).
GRID_NO_VLINE = set(
    [(1, k) for k in (1, 2, 10, 11)]            # tartan / cross composites
    + [(2, 6)]                                  # "SW2 NTSC" box
    + [(r, k) for r in (3, 4, 5, 6, 7, 8) for k in (4, 5, 6, 7, 8)]
    + [(9, k) for k in (1, 2, 6, 10, 11)]       # magenta, 0.5 MHz, red
)
GRID_NO_HLINE = set(
    [(j, c) for j in (3, 4, 5, 6) for c in (4, 5, 6, 7, 8, 9)]   # zone plate
    + [(j, 12) for j in (4, 5)]                                  # pulse cells
)


# =====================================================================
# TARTAN BARS AND GRAY STEPS (two sets: top-left and top-right)
# =====================================================================
#
# Each set fills two cells: four patches per row, each half a cell wide.
#   rows  1..18   top tartan row      (75% colours)
#   rows 19..38   bottom tartan row   (75% colours)
#   rows 39..48   gray steps
# Left set  (cells 1-2):  YEL CYN BLU RED / MAG GRN RED CYN / 20 40 60 80 %
# Right set (cells 11-12): RED GRN BLU CYN / GRN MAG YEL MAG / 80 60 40 20 %
#
# "extent" is the patch itself (float rect). "ideal_box" is the measured
# window: the patch inset by 6 px each side (chroma transitions between
# patches take several pixels) and by 3 lines (2 for the gray steps).

TARTAN_ROW_EDGES = (0.5, 18.5, 38.5)     # top row, bottom row
GRAY_ROW_EDGES = (38.5, 48.5)
TARTAN_INSET_X = 6.0
TARTAN_INSET_Y = 3.0
GRAY_INSET_X = 5.0
GRAY_INSET_Y = 2.0

_COLORS_75 = {
    "yellow":  (0.75, 0.75, 0.00),
    "cyan":    (0.00, 0.75, 0.75),
    "green":   (0.00, 0.75, 0.00),
    "magenta": (0.75, 0.00, 0.75),
    "red":     (0.75, 0.00, 0.00),
    "blue":    (0.00, 0.00, 0.75),
}

# (id, colour) left to right.
_TARTAN_LEFT = (
    (("YEL", "yellow"), ("CYN", "cyan"), ("BLU", "blue"), ("RED", "red")),
    (("MAG", "magenta"), ("GRN", "green"), ("RED2", "red"), ("CYN2", "cyan")),
)
_TARTAN_RIGHT = (
    (("R_RED", "red"), ("R_GRN", "green"), ("R_BLU", "blue"), ("R_CYN", "cyan")),
    (("R_GRN2", "green"), ("R_MAG", "magenta"), ("R_YEL", "yellow"), ("R_MAG2", "magenta")),
)
_SAMPLE = {"kind": "center_window", "size_frac": 1.0}


def _patch_x(first_col: int, i: int) -> Tuple[float, float]:
    """x extent of patch i (0..3) of the set starting at cell first_col."""
    x0 = grid_x(first_col - 1)
    return (x0 + i * GRID_PITCH_X / 2.0, x0 + (i + 1) * GRID_PITCH_X / 2.0)


def _build_tartan_regions(layout, first_col):
    regions = []
    for row_i, row in enumerate(layout):
        yt, yb = TARTAN_ROW_EDGES[row_i], TARTAN_ROW_EDGES[row_i + 1]
        for i, (rid, colour) in enumerate(row):
            xl, xr = _patch_x(first_col, i)
            extent = (xl, yt, xr, yb)
            y10, u10, v10 = rgb_norm_to_yuv10(*_COLORS_75[colour])
            regions.append({
                "id": rid,
                "name": f"{colour}_75",
                "kind": "tartan_rect",
                "extent": extent,
                "ideal_box": int_box(extent, TARTAN_INSET_X, TARTAN_INSET_Y),
                "expected": {"y10": y10, "u10": u10, "v10": v10},
                "sample": _SAMPLE.copy(),
            })
    return regions


def _build_gray_regions(first_col, levels, prefix):
    regions = []
    for i, step in enumerate(levels):          # step = 1..4 for 20..80 %
        xl, xr = _patch_x(first_col, i)
        extent = (xl, GRAY_ROW_EDGES[0], xr, GRAY_ROW_EDGES[1])
        regions.append({
            "id": f"{prefix}G{step}",
            "name": f"gray_step_{step * 20}",
            "kind": "gray_step",
            "extent": extent,
            "ideal_box": int_box(extent, GRAY_INSET_X, GRAY_INSET_Y),
            "expected": {"y10": GRAY_IDEAL_Y10[step - 1], "u10": 512, "v10": 512},
            "sample": _SAMPLE.copy(),
        })
    return regions


TARTAN_REGIONS = _build_tartan_regions(_TARTAN_LEFT, 1)
GRAY_REGIONS = _build_gray_regions(1, (1, 2, 3, 4), "")
# Second, independent set at the top right. Same levels, different order.
TARTAN_REGIONS_RIGHT = _build_tartan_regions(_TARTAN_RIGHT, 11)
GRAY_REGIONS_RIGHT = _build_gray_regions(11, (4, 3, 2, 1), "R_")
# id of the left-set patch that carries the same colour / level.
RIGHT_SET_TWIN = {
    "R_RED": "RED", "R_GRN": "GRN", "R_BLU": "BLU", "R_CYN": "CYN",
    "R_GRN2": "GRN", "R_MAG": "MAG", "R_YEL": "YEL", "R_MAG2": "MAG",
    "R_G1": "G1", "R_G2": "G2", "R_G3": "G3", "R_G4": "G4",
}

# Black "interlace check" box with a thin oblique white line (cell 1,3).
INTERLACE_BOX = {
    "extent": (130.8, 23.3, 170.2, 48.6),
    "line": ((136.0, 27.6), (166.0, 44.6)),
}


# =====================================================================
# IDEAL PICTURE BOX
# =====================================================================
#
# Active picture extent in chart coords (full SDI raster). The chart
# itself spans x = GRID_X0 .. grid_x(12) (2.4 .. 716.0); the columns
# outside it are blanking in a real capture.

IDEAL_PICTURE_BOX = {"left": 0, "top": 0, "right": 719, "bottom": 485}
IDEAL_PICTURE_BOX_CORNERS = [
    (IDEAL_PICTURE_BOX["left"],  IDEAL_PICTURE_BOX["top"]),     # TL
    (IDEAL_PICTURE_BOX["right"], IDEAL_PICTURE_BOX["top"]),     # TR
    (IDEAL_PICTURE_BOX["left"],  IDEAL_PICTURE_BOX["bottom"]),  # BL
    (IDEAL_PICTURE_BOX["right"], IDEAL_PICTURE_BOX["bottom"]),  # BR
]
# The picture's left and right limits are blanking edges, not grid
# lines: the signal rises from blanking to the grey background over about
# 3 px, with its 50% points here. They are 714.0 px apart: the 52.9 us
# NTSC active line. (Grid lines 0 and 12 of the grid model coincide with
# these edges to within 0.2 px but are not drawn as lines.)
ACTIVE_LEFT_X = 2.2
ACTIVE_RIGHT_X = 716.2
ACTIVE_EDGE_HALF_WIDTH_PX = 1.5      # raised-cosine transition, +/- this
CHART_BOX = {"left": ACTIVE_LEFT_X, "top": GRID_Y0,
             "right": ACTIVE_RIGHT_X, "bottom": grid_y(GRID_ROWS)}


# =====================================================================
# REGISTRATION LANDMARK CATALOG
# =====================================================================
#
# Black grid intersections on the grey background, away from the tartan,
# the moving zone plate, the merged text boxes and the row-2 bursts (the
# former L1 and L3 at lines 4 and 8 had a burst inside their search
# window, and L15 and L16 on line 1 had the big circle's arc in theirs).
# Positions are intersections of the grid model: (line k, line j).

_LANDMARK_GRID = [
    ("L4",  3, 3),
    ("L7",  3, 4),
    ("L9",  9, 4),
    ("L10", 3, 5),
    ("L12", 9, 5),
    ("L13", 3, 7),
    ("L14", 9, 7),
]

GRID_LANDMARKS = [
    {
        "id": rid,
        "kind": "grid_intersection",
        "ideal_x": round(grid_x(k), 2),
        "ideal_y": grid_y(j),
        "search_window_px": 24,
    }
    for rid, k, j in _LANDMARK_GRID
]


# =====================================================================
# BOUNDARY TRIANGLES (Stage 2)
# =====================================================================
#
# Four black arrows on grid lines 3 and 9, pointing at the top and bottom
# picture edges. Each is 18 px wide at its base (16 lines in from the
# edge) and narrows by 1 px per line; its tip lies at the picture edge, so
# a capture that drops lines cuts the tip off.

_BASE_HALF = 9     # half the back-edge width (18 px total)
_HEIGHT    = 16    # apex distance from back_midpoint
_BACK_INSET = 16   # back edge sits 16 lines inside the chart from the edge


def _make_triangle(rid, orientation, x_center, edge, polarity="dark",
                   back_inset=None, base_half=None):
    """Build a triangle entry. `edge` is the chart edge it marks
    ('top' or 'bottom'); the back edge sits `back_inset` lines inside
    that edge; the apex sits at the edge. `polarity` is 'dark' (black
    arrow on the grey background) or 'light' (white arrow in a black
    box, as on the DVD variant)."""
    back_inset = _BACK_INSET if back_inset is None else back_inset
    base_half = _BASE_HALF if base_half is None else base_half
    if edge == "top":
        back_y = back_inset
        apex_y = 0
    elif edge == "bottom":
        back_y = 485 - back_inset
        apex_y = 485
    else:
        raise ValueError(edge)
    bc1 = (x_center - base_half, back_y)
    bc2 = (x_center + base_half, back_y)
    bm  = (x_center, back_y)
    apex = (x_center, apex_y)
    return {
        "id": rid,
        "kind": "boundary_triangle",
        "orientation": orientation,
        "polarity": polarity,
        "ideal_back_corner_1": bc1,
        "ideal_back_corner_2": bc2,
        "ideal_back_midpoint": bm,
        "ideal_apex": apex,
        "search_window_px": 40,
    }


_TRI_X_LEFT = int(round(grid_x(3)))     # 181
_TRI_X_RIGHT = int(round(grid_x(9)))    # 538
BOUNDARY_TRIANGLES = [
    _make_triangle("TL", "apex_up",   _TRI_X_LEFT,  "top"),
    _make_triangle("TR", "apex_up",   _TRI_X_RIGHT, "top"),
    _make_triangle("BL", "apex_down", _TRI_X_LEFT,  "bottom"),
    _make_triangle("BR", "apex_down", _TRI_X_RIGHT, "bottom"),
]


# =====================================================================
# CHART VARIANTS
# =====================================================================
#
# "standard": the chart as the TPG generates it (all analogue captures).
# "dvd":      the digitally stored "525 D1" chart. Its content is the
#             same except that the boundary arrows are white, each inside
#             a black box about 21.6 px wide; they still point at chart
#             rows 0 and 485, so a 480-line raster cuts their tips off.
#             (It is also 0.38% narrower; that is the locator's
#             horizontal scale, not a catalog difference.)

CHART_VARIANTS = ("standard", "dvd")

DVD_ARROW_BOX_HALF_WIDTH = 10.8     # px either side of the arrow centre
DVD_ARROW_BACK_INSET_TOP = 14       # arrow base on row 14 (box to row 15)
DVD_ARROW_BACK_INSET_BOTTOM = 14    # arrow base on row 471
DVD_ARROW_BASE_HALF = 8

BOUNDARY_TRIANGLES_DVD = [
    _make_triangle("TL", "apex_up",   _TRI_X_LEFT,  "top", "light",
                   DVD_ARROW_BACK_INSET_TOP, DVD_ARROW_BASE_HALF),
    _make_triangle("TR", "apex_up",   _TRI_X_RIGHT, "top", "light",
                   DVD_ARROW_BACK_INSET_TOP, DVD_ARROW_BASE_HALF),
    _make_triangle("BL", "apex_down", _TRI_X_LEFT,  "bottom", "light",
                   DVD_ARROW_BACK_INSET_BOTTOM, DVD_ARROW_BASE_HALF),
    _make_triangle("BR", "apex_down", _TRI_X_RIGHT, "bottom", "light",
                   DVD_ARROW_BACK_INSET_BOTTOM, DVD_ARROW_BASE_HALF),
]


def boundary_triangles(variant: str = "standard"):
    """The boundary-arrow catalog for a chart variant."""
    if variant == "dvd":
        return BOUNDARY_TRIANGLES_DVD
    if variant == "standard":
        return BOUNDARY_TRIANGLES
    raise ValueError(f"unknown chart variant: {variant}")


# =====================================================================
# REGISTRATION CROSS (Stage 2)
# =====================================================================
#
# A black box (cell 1,10) containing a white "+". The vertical arm is
# 17 lines long, the horizontal arm 21 px; both are about 3 px thick.

REGISTRATION_CROSS = {
    "id": "RC",
    "kind": "registration_cross",
    "ideal_x": 568,
    "ideal_y": 36,
    "ideal_arm_len_px": 17,           # vertical arm, tip to tip
    "ideal_arm_len_h_px": 21,         # horizontal arm, tip to tip
    "ideal_arm_thickness_px": 3,
    "box_size_px": 24,
    "box_extent": (547.2, 23.5, 587.6, 48.5),
    "search_window_px": 40,
}


# =====================================================================
# BLACK CIRCLE (Stage 2)
# =====================================================================
#
# Black ring centred on the picture, drawn with the NTSC 10:11 pixel
# aspect ratio: in raster coords it is an ellipse with vertical semi-axis
# 241.6 lines and horizontal semi-axis 266.1 px. At the top and bottom it
# runs into the chart's border lines.

# NTSC pixel aspect ratio: the 720x486 raster is displayed at 4:3, so a
# logically round shape appears with horizontal semi-axis = vertical
# semi-axis * 11/10.
NTSC_PAR_X_OVER_Y = 11.0 / 10.0

BLACK_CIRCLE = {
    "id": "BC",
    "kind": "black_circle",
    "ideal_cx": 359.19,              # grid_x(6): the chart's centre line
    "ideal_cy": 242.5,               # midway between rows 242 and 243
    "expected_radius_px": 241.6,     # vertical semi-axis, lines
    "ring_thickness_px": 3,
    "search_band_px": 15,
}


# =====================================================================
# LUMA BURSTS AND THE FREQUENCY WEDGE
# =====================================================================
#
# Row 2 carries six fixed bursts, cell (8,2) a seventh. Each is a
# full-amplitude (black to white) sinusoid. "extent" is the burst itself;
# "ideal_box" is the measured window, inset 5 px / 4 lines.
#
# frequency_MHz is the HORIZONTAL frequency in a nominal capture. The
# chart labels "4.43" and "4.28" are the PAL chart's values: the NTSC
# chart is the PAL one stretched to the longer NTSC line, so they come
# out at 4.36 and 4.22 MHz. The diagonal bursts are 300 and 400 TVL along
# their normal; their horizontal components are 2.66 and 3.56 MHz, the
# latter at the colour subcarrier by design.

_BURST_INSET_X = 5.0
_BURST_INSET_Y = 4.0


def _burst_extent(row, col, xl, xr):
    yt = grid_y(row - 1) + 4.5
    yb = grid_y(row) - 4.5
    return (float(xl), yt, float(xr), yb)


_SQRT2 = 2.0 ** 0.5


def _tvl_to_mhz(tvl):
    return tvl / TVL_PER_MHZ


def _diag(tvl, sign):
    """Horizontal MHz and vertical cycles/line of an N-TVL burst whose
    stripes run at 45 degrees on the displayed picture."""
    return (_tvl_to_mhz(tvl / _SQRT2),
            sign * (tvl / _SQRT2) / (2.0 * CHART_HEIGHT_LINES))


_D300 = _diag(300, -1)
_D400 = _diag(400, +1)

# phase_deg: phase of the sinusoid at the centre of the extent (0 = white),
# measured on the reference captures so the synthesized chart lines up
# with a real one stripe for stripe.
_BURST_RAW = [
    # (id, kind, horizontal MHz, extent, extras)
    ("BURST_3p58",        "burst_vertical", 3.564, _burst_extent(2, 2,  68.5, 115.5),
        {"label": "3.58 MHz", "phase_deg": -172.0}),
    ("BURST_300TVL_V",    "burst_vertical", round(_tvl_to_mhz(300), 3),
        _burst_extent(2, 4,  188.5, 232.5),
        {"label": "300 TVL", "tvl": 300, "phase_deg": 158.0}),
    ("BURST_300TVL_DIAG", "burst_diagonal", round(_D300[0], 3),
        _burst_extent(2, 5,  244.5, 296.5),
        {"label": "300 TVL diagonal", "tvl": 300, "fy_cycles_per_line": _D300[1],
         "stripe_angle_deg": 45, "phase_deg": -129.0}),
    ("BURST_400TVL_DIAG", "burst_diagonal", round(_D400[0], 3),
        _burst_extent(2, 8,  422.5, 474.5),
        {"label": "400 TVL diagonal", "tvl": 400, "fy_cycles_per_line": _D400[1],
         "stripe_angle_deg": 45, "phase_deg": 47.0}),
    ("BURST_400TVL_V",    "burst_vertical", round(_tvl_to_mhz(400), 3),
        _burst_extent(2, 9,  482.5, 532.5),
        {"label": "400 TVL", "tvl": 400, "phase_deg": 150.0}),
    ("BURST_4p43",        "burst_vertical", 4.358, _burst_extent(2, 11, 601.5, 653.5),
        {"label": "4.43 MHz (PAL SC)", "phase_deg": -67.0}),
    ("BURST_4p286_SECAM", "burst_vertical", 4.213, _burst_extent(8, 2,  68.5, 115.5),
        {"label": "4.28 MHz (SECAM)", "phase_deg": -172.0}),
]

# Continuous frequency wedge in column 10: a fan of 5 cycles, white
# stripe at its centre, whose frequency rises linearly down the picture
# from 1.5 MHz to 5.5 MHz (S&W description; 0.38% lower as captured).
# It occupies rows 135..351 and crosses the grid lines at rows 161.5,
# 215.5, 269.5 and 323.5, which the chart uses as tick marks for the
# numerals 3, 4 and 5 printed just above them.
WEDGE_CENTER_X = 567.1
WEDGE_REF_Y = 135.3
WEDGE_REF_MHZ = 1.4935
WEDGE_MHZ_PER_ROW = 0.018302
WEDGE_N_CYCLES = 5.0
WEDGE_FIRST_ROW = 135
WEDGE_LAST_ROW = 351


def wedge_column_freq_at_y(y: float) -> float:
    """Local frequency (MHz, nominal capture) of the wedge at row y."""
    return WEDGE_REF_MHZ + (y - WEDGE_REF_Y) * WEDGE_MHZ_PER_ROW


def wedge_row_for_freq(freq_mhz: float) -> float:
    """Row at which the wedge has the given frequency."""
    return WEDGE_REF_Y + (freq_mhz - WEDGE_REF_MHZ) / WEDGE_MHZ_PER_ROW


def wedge_half_width_at_y(y: float) -> float:
    """Half the width (px) of the fan at row y."""
    period = NTSC_SAMPLE_RATE_MHZ / wedge_column_freq_at_y(y)
    return 0.5 * WEDGE_N_CYCLES * period


# Box that contains the whole wedge (used for crops).
WEDGE_COLUMN = {
    "x":           542,
    "y_top":       WEDGE_FIRST_ROW,
    "y_bottom":    WEDGE_LAST_ROW + 1,
    "width":       52,
    "freq_top":    wedge_column_freq_at_y(WEDGE_FIRST_ROW),
    "freq_bottom": wedge_column_freq_at_y(WEDGE_LAST_ROW + 1),
    "center_x":    WEDGE_CENTER_X,
    "n_cycles":    WEDGE_N_CYCLES,
}


def _wedge_segment(freq):
    """Fixed-size probe box on the wedge at the row where it has `freq`."""
    yc = int(round(wedge_row_for_freq(freq)))
    return (554, yc - 14, 28, 28)


_WEDGE_SEGMENTS = [
    ("WEDGE_2p0MHz", 2.0), ("WEDGE_2p5MHz", 2.5), ("WEDGE_3MHz", 3.0),
    ("WEDGE_3p5MHz", 3.5), ("WEDGE_4MHz", 4.0), ("WEDGE_4p5MHz", 4.5),
    ("WEDGE_5MHz", 5.0),
]

# Row-9 colour bursts: 75% red/cyan at 1.0 and 1.5 MHz, 75% blue/yellow
# at 0.5 MHz (0.996, 1.494 and 0.498 MHz as captured). The first-named
# colour is at the centre of each burst.
_CHROMA_BURST_RAW = [
    ("YC_BURST_1p0MHZ", 0.9956, (254.6, 436.5, 288.4, 459.5), "red_cyan"),
    ("YC_BURST_0p5MHZ", 0.4978, (328.3, 436.5, 394.5, 459.5), "blue_yellow"),
    ("YC_BURST_1p5MHZ", 1.4935, (427.8, 436.5, 469.4, 459.5), "red_cyan"),
]

YC_COLOR_PAIRS = {
    "red_cyan":    (_COLORS_75["red"], _COLORS_75["cyan"]),
    "blue_yellow": (_COLORS_75["blue"], _COLORS_75["yellow"]),
}

BURST_REGIONS = (
    [
        {
            "id":            rid,
            "kind":          kind,
            "frequency_MHz": freq,
            "extent":        extent,
            "ideal_box":     int_box(extent, _BURST_INSET_X, _BURST_INSET_Y),
            "sample":        {"kind": "center_window", "size_frac": 1.0},
            **extras,
        }
        for rid, kind, freq, extent, extras in _BURST_RAW
    ]
    + [
        {
            "id":            rid,
            "kind":          "wedge_segment",
            "frequency_MHz": freq,
            "ideal_box":     _wedge_segment(freq),
            "sample":        {"kind": "center_window", "size_frac": 1.0},
        }
        for rid, freq in _WEDGE_SEGMENTS
    ]
    + [
        {
            "id":            rid,
            "kind":          "chroma_burst",
            "frequency_MHz": freq,
            "extent":        extent,
            "ideal_box":     int_box(extent, 1.0, 2.5),
            "sample":        {"kind": "center_window", "size_frac": 1.0},
            "color_pair":    pair,
        }
        for rid, freq, extent, pair in _CHROMA_BURST_RAW
    ]
)


# =====================================================================
# CHROMA NON-LINEARITY STAIRCASE AND RED BLOCK (row 9)
# =====================================================================
#
# Three steps at 33%, 66% and 100% in one bar spanning x = 11.4..161.1,
# rows 440..477; and a 100% red block at x = 562.6..707.2 over the same
# rows. The steps are magenta (R = B = level, G = 0) on the analogue
# chart and blue (B = level) on the DVD chart. The region ids name the
# positions and are the same for both.

ROW9_BLOCK_ROWS = (439.5, 477.5)
_CHROMA_STAIRCASE_RAW = [
    # (id,      level,      x extent)
    ("MAG_33",  1.0 / 3.0,  (11.35, 59.45)),
    ("MAG_66",  2.0 / 3.0,  (59.45, 107.65)),
    ("MAG_100", 1.0,        (107.65, 161.10)),
]
RED_BLOCK = {
    "id": "RED_100",
    "extent": (562.6, ROW9_BLOCK_ROWS[0], 707.2, ROW9_BLOCK_ROWS[1]),
    "ideal_yuv10": rgb_norm_to_yuv10(1.0, 0.0, 0.0),
    "ideal_box": int_box((562.6, ROW9_BLOCK_ROWS[0], 707.2, ROW9_BLOCK_ROWS[1]),
                         10.0, 5.0),
}


def _build_chroma_staircase_regions(variant="standard"):
    out = []
    for rid, level, (xl, xr) in _CHROMA_STAIRCASE_RAW:
        extent = (xl, ROW9_BLOCK_ROWS[0], xr, ROW9_BLOCK_ROWS[1])
        box = int_box(extent, 9.0, 9.0)
        rgb = (0.0, 0.0, level) if variant == "dvd" else (level, 0.0, level)
        colour = "blue" if variant == "dvd" else "magenta"
        y10, u10, v10 = rgb_norm_to_yuv10(*rgb)
        out.append({
            "id":          rid,
            "name":        f"{colour}_{int(round(level * 100))}",
            "colour":      colour,
            "level":       float(level),
            "ideal_rgb":   rgb,
            "ideal_yuv10": (y10, u10, v10),
            "extent":      extent,
            "center_xy":   (box[0] + box[2] // 2, box[1] + box[3] // 2),
            "sample":      {"kind": "center_window",
                            "size": (box[2], box[3])},
            "box":         box,
        })
    return out


CHROMA_STAIRCASE_REGIONS = _build_chroma_staircase_regions()
CHROMA_STAIRCASE_REGIONS_DVD = _build_chroma_staircase_regions("dvd")


def chroma_staircase_regions(variant: str = "standard"):
    """The row-9 staircase catalog for a chart variant."""
    if variant == "dvd":
        return CHROMA_STAIRCASE_REGIONS_DVD
    if variant == "standard":
        return CHROMA_STAIRCASE_REGIONS
    raise ValueError(f"unknown chart variant: {variant}")


# =====================================================================
# VERTICAL FREQUENCY-RESPONSE BURSTS (cells 4..6, col 1)
# =====================================================================
#
# Near-horizontal stripe bursts labelled "TVL 100" (and 200, 300). Each
# is an N-TVL sinusoid tilted 5.15 degrees, so its vertical component is
# cos(5.15 deg) of N / (2 * 486) cycles per line. They probe vertical
# resolution: scan converters, vertical enhancers and deinterlacers.

VERTICAL_BURST_TILT_DEG = -5.15
_VERTICAL_BURST_RAW = [
    # (id, TVL, cell row, phase at the first pixel of the extent)
    ("VBURST_100TVL", 100, 4, -130.0),
    ("VBURST_200TVL", 200, 5, -76.0),
    ("VBURST_300TVL", 300, 6, 31.0),
]

VERTICAL_BURST_REGIONS = [
    {
        "id":             rid,
        "target_tvl":     int(tvl),
        "freq_cycles_per_row": float(tvl) / (2.0 * CHART_HEIGHT_LINES),
        "extent":         (6.5, grid_y(row - 1) + 3.5, 58.5, grid_y(row) - 3.5),
        "ideal_box":      (16, int(grid_y(row - 1) + 0.5) + 13, 28, 28),
        "stripe_angle_deg": VERTICAL_BURST_TILT_DEG,
        "phase_deg":      phase,
    }
    for rid, tvl, row, phase in _VERTICAL_BURST_RAW
]


# =====================================================================
# PLUGE (cells 4..6, col 3)
# =====================================================================
#
# Three boxes, each x = 132.0..170.1 and 36 lines tall:
#   white box: 93.75% field, two black bars, 100% patch between them;
#   grey box:  35% field;
#   black box: 7.5% field (NTSC setup level), two white bars, 0% patch.
# The near-white pair (93.75 / 100) and the near-black pair (7.5 / 0)
# are the chart's clipping detectors: a pipeline that clips white or
# black collapses the difference inside the pair.

PLUGE_X = (132.0, 170.1)
PLUGE_BAR_X = ((137.4, 141.0), (160.7, 164.4))
PLUGE_INNER_X = (144.5, 157.5)       # 13 px; the field shows between it and the bars
PLUGE_LEVELS = {
    "white_outer": BLACK_Y10 + 0.9375 * Y_RANGE,   # 885.25
    "white_inner": float(WHITE_Y10),               # 940
    "grey":        BLACK_Y10 + 0.35 * Y_RANGE,     # 370.6
    "black_outer": BLACK_Y10 + 0.075 * Y_RANGE,    # 129.7
    "black_inner": float(BLACK_Y10),               # 64
}


def _pluge_box(row):
    top = grid_y(row - 1)
    return (PLUGE_X[0], top + 9.1, PLUGE_X[1], top + 44.9)


def _pluge_inner(row):
    top = grid_y(row - 1)
    return (PLUGE_INNER_X[0], top + 20.0, PLUGE_INNER_X[1], top + 34.0)


def _pluge_regions():
    out = []
    for name, row, bar_level in (("white", 4, BLACK_Y10), ("black", 6, WHITE_Y10)):
        box = _pluge_box(row)
        inner = _pluge_inner(row)
        top = grid_y(row - 1)
        out.append({
            "id": f"PLUGE_{name.upper()}_OUTER",
            "extent": box,
            "expected_y10": PLUGE_LEVELS[f"{name}_outer"],
            # Two windows, above and below the inner patch, clear of the bars.
            "sample_boxes": [
                (144, int(top + 0.5) + 11, 14, 7),
                (144, int(top + 0.5) + 36, 14, 7),
            ],
            "bar_level_y10": float(bar_level),
        })
        out.append({
            "id": f"PLUGE_{name.upper()}_INNER",
            "extent": inner,
            "expected_y10": PLUGE_LEVELS[f"{name}_inner"],
            "sample_boxes": [(147, int(top + 0.5) + 22, 9, 10)],
        })
    box = _pluge_box(5)
    out.append({
        "id": "PLUGE_GREY",
        "extent": box,
        "expected_y10": PLUGE_LEVELS["grey"],
        "sample_boxes": [(138, int(grid_y(4) + 0.5) + 13, 26, 28)],
    })
    return out


PLUGE_REGIONS = _pluge_regions()


# =====================================================================
# 2T PULSE-AND-BAR REGIONS (cells 4..6, col 12)
# =====================================================================
#
#   (4,12): narrow white pulse on a black background.
#   (5,12): narrow black pulse on a white background.
#   (6,12): narrow white pulse on a 20% grey background.
#
# Each pulse is sin^2-shaped, centred at x = 685.9. On white and on
# grey it is 250 ns wide at half height (3.4 px), like the grid lines; on
# black every source, the DVD version included, measures 205 ns (2.8 px).
# The three backgrounds abut with no grid line between them and run
# from x = 657.5 to 715.9.
#
# They test transient response (pulse width), ringing and overshoot,
# echoes, and, on the black background, whether the equipment clamps
# undershoots at black ("black clipper").

NTSC_PULSE_2T_FWHM_PX = 3.375          # 250 ns
NTSC_PULSE_ON_BLACK_FWHM_PX = 2.77     # 205 ns
PULSE_CENTER_X = 685.93
PULSE_CELL_X = (657.5, 715.9)

_PULSE_RAW = [
    # (id,        kind,                   row, bg_y10,            peak_y10,  polarity, fwhm)
    ("PULSE_WOB", "pulse_white_on_black", 4,   BLACK_Y10,         WHITE_Y10, +1,
     NTSC_PULSE_ON_BLACK_FWHM_PX),
    ("PULSE_BOW", "pulse_black_on_white", 5,   WHITE_Y10,         BLACK_Y10, -1,
     NTSC_PULSE_2T_FWHM_PX),
    ("PULSE_WOG", "pulse_white_on_grey",  6,   GRAY_IDEAL_Y10[0], WHITE_Y10, +1,
     NTSC_PULSE_2T_FWHM_PX),
]

PULSE_REGIONS = [
    {
        "id":              rid,
        "kind":            kind,
        "extent":          (PULSE_CELL_X[0], grid_y(row - 1), PULSE_CELL_X[1], grid_y(row)),
        "cell_box":        (658, int(grid_y(row - 1) + 0.5), 58, 54),
        "background_y10":  float(bg),
        "pulse_peak_y10":  float(peak),
        "pulse_polarity":  int(pol),
        "pulse_center_xy": (PULSE_CENTER_X, int(grid_y(row - 1) + 0.5) + 27),
        "pulse_fwhm_px":   fwhm,
        # Sample window: a horizontal strip centred on the pulse, 52 px
        # wide and 20 lines tall (averaged vertically for noise).
        "sample_strip":    {
            "x":      660,
            "y":      int(grid_y(row - 1) + 0.5) + 17,
            "width":  52,
            "height": 20,
        },
    }
    for rid, kind, row, bg, peak, pol, fwhm in _PULSE_RAW
]


# Vertical grid-line segments with plain grey for 25 px either side, as
# (grid line k, first row, last row). Every grid line is a black 2T
# pulse on grey, so each segment is one more copy of the ringing test,
# and unlike the pulses on black and on white neither side of it can be
# clipped. Chosen on real captures and on the DVD version: most of the
# grid has a label, a numeral or another pattern within that distance.
# Line 9 beside the frequency wedge is left out: the wedge is 22 px
# away there and its own ringing reaches the line.
RINGING_GRID_SEGMENTS = [
    (3, 117, 134), (3, 136, 153), (11, 136, 153),
    (3, 333, 350), (3, 352, 369), (9, 352, 369),
    (11, 333, 350), (11, 352, 369),
]


# =====================================================================
# LUMA LEVEL REFERENCES
# =====================================================================
#
# Flat areas of known luma, from black to white, used to measure the
# capture's transfer curve. The gray steps (20 / 40 / 60 / 80 %) are the
# GRAY_REGIONS above and are not repeated here.
#
#   role "mid"         well inside the range: fits gain and black level
#        "near_black"  7.5 %  } one of each pair: if the pair's separation
#        "black"       0 %    } collapses, that end is being clipped
#        "near_white"  93.75 %
#        "white"       100 %

# Plain grey background, clear of text, the ring and the zone plate.
BACKGROUND_BOXES = [(200, 384, 130, 12), (380, 332, 140, 36)]


def _pulse_background_boxes(region):
    """Flat background either side of a 2T pulse, 14 px clear of it."""
    x, y, w, h = region["cell_box"]
    cx = int(round(region["pulse_center_xy"][0]))
    left = (x + 6, y + 8, cx - 14 - (x + 6), h - 16)
    right = (cx + 14, y + 8, x + w - 6 - (cx + 14), h - 16)
    return [left, right]


def _pluge(rid):
    return next(r for r in PLUGE_REGIONS if r["id"] == rid)


def _pulse(rid):
    return next(r for r in PULSE_REGIONS if r["id"] == rid)


LUMA_LEVEL_POINTS = [
    {"id": "PLUGE_BLACK_INNER", "pct": 0.0, "role": "black",
     "expected_y10": float(BLACK_Y10),
     "boxes": _pluge("PLUGE_BLACK_INNER")["sample_boxes"]},
    {"id": "PULSE_WOB_BG", "pct": 0.0, "role": "black",
     "expected_y10": float(BLACK_Y10),
     "boxes": _pulse_background_boxes(_pulse("PULSE_WOB"))},
    {"id": "PLUGE_BLACK_OUTER", "pct": 7.5, "role": "near_black",
     "expected_y10": _pluge("PLUGE_BLACK_OUTER")["expected_y10"],
     "boxes": _pluge("PLUGE_BLACK_OUTER")["sample_boxes"]},
    {"id": "PULSE_WOG_BG", "pct": 20.0, "role": "mid",
     "expected_y10": float(GRAY_IDEAL_Y10[0]),
     "boxes": _pulse_background_boxes(_pulse("PULSE_WOG"))},
    {"id": "PLUGE_GREY", "pct": 35.0, "role": "mid",
     "expected_y10": _pluge("PLUGE_GREY")["expected_y10"],
     "boxes": _pluge("PLUGE_GREY")["sample_boxes"]},
    {"id": "BACKGROUND", "pct": 50.0, "role": "mid",
     "expected_y10": float(GREY_BACKGROUND_Y10),
     "boxes": BACKGROUND_BOXES},
    {"id": "PLUGE_WHITE_OUTER", "pct": 93.75, "role": "near_white",
     "expected_y10": _pluge("PLUGE_WHITE_OUTER")["expected_y10"],
     "boxes": _pluge("PLUGE_WHITE_OUTER")["sample_boxes"]},
    {"id": "PLUGE_WHITE_INNER", "pct": 100.0, "role": "white",
     "expected_y10": float(WHITE_Y10),
     "boxes": _pluge("PLUGE_WHITE_INNER")["sample_boxes"]},
    {"id": "PULSE_BOW_BG", "pct": 100.0, "role": "white",
     "expected_y10": float(WHITE_Y10),
     "boxes": _pulse_background_boxes(_pulse("PULSE_BOW"))},
]

# Saturated patches used as chroma clip detectors (row 9).
CHROMA_CLIP_PROBES = ("RED_100", "MAG_100", "MAG_66")


# =====================================================================
# RADIAL WEDGE (cell 8,11) — Siemens-star-style resolution probe
# =====================================================================
#
# 20 black/white spoke pairs (19 on the DVD chart) around (626.5, 404.5).
# Like the big circle
# it is drawn with the 10:11 pixel aspect ratio: 21 lines in vertical
# radius, 23 px in horizontal radius, with a plain grey hub of about
# 5 lines radius. Radii below are in LINES; multiply the horizontal
# offset by NTSC_PAR_X_OVER_Y.
#
# The local spatial frequency at radius r is N / (2 pi r) cycles per
# line-height, i.e. TVL = N * picture_height / (pi * r): about 150 TVL at
# the rim, 310 TVL at r = 10 and the advertised 450 TVL near r = 7.

RADIAL_WEDGE = {
    "id":              "RADIAL_WEDGE",
    "cell_box":        (598, 378, 58, 54),     # cell (8,11)
    "center_xy":       (626.5, 404.5),
    "inner_radius_px": 5.0,
    "outer_radius_px": 21.0,
    "par_x_over_y":    NTSC_PAR_X_OVER_Y,
    "n_wedge_pairs":   20,
    "sample_box":      (602, 383, 48, 44),
}

# The DVD chart's star has 19 spoke pairs where the analogue chart has 20.
RADIAL_WEDGE_DVD = {**RADIAL_WEDGE, "n_wedge_pairs": 19}


def radial_wedge(variant: str = "standard"):
    """The radial-wedge catalog entry for a chart variant."""
    if variant == "dvd":
        return RADIAL_WEDGE_DVD
    if variant == "standard":
        return RADIAL_WEDGE
    raise ValueError(f"unknown chart variant: {variant}")


# =====================================================================
# MOVING ZONE PLATE (cells 3..7, cols 4..9)
# =====================================================================
#
# A circular Fresnel zone plate (radius 0.15 picture heights, up to
# 5.5 MHz / 429 TVL) centred at x = 269.4 that travels up and down
# between about y = 210 and y = 280. The right half of the central area
# is plain grey.

ZONE_PLATE = {
    "center_x": 269.4,
    "radius_x_px": 83.0,
    "radius_y_lines": 73.0,
    "travel_box": (186, 110, 168, 212),     # x 186..353, y 110..321
}


# =====================================================================
# ARTIFACT REGIONS (Stage 3 — decoder-artifact detection)
# =====================================================================
#
# Boxes sampled for hanging-dots / dot-crawl / cross-color / cross-luma /
# zone-plate-chroma-leak metrics. All boxes use even x and even w to
# satisfy 4:2:2 alignment.


def _burst_box(rid):
    for r in BURST_REGIONS:
        if r["id"] == rid:
            return r["ideal_box"]
    raise KeyError(rid)


_ARTIFACT_RAW = [
    # Hanging dots appear on the lines either side of a horizontal edge
    # between two colours: here the top edge (y = 439.5) of the 100% red
    # block and of the 100% magenta step.
    ("HD_RED_TOP",           "hanging_dots",            (572, 436, 126, 8)),
    ("HD_MAGENTA_TOP",       "hanging_dots",            (114, 436, 40, 8)),
    # Plain grey cell (2,1) directly below the tartan.
    ("DC_TARTAN_BELOW",      "dot_crawl",               (10,  64,  44,  40)),
    # Cross-colour: luma-only patterns, so any chroma is decoder-made.
    ("XC_BURST_3p58",        "cross_color",             _burst_box("BURST_3p58")),
    ("XC_BURST_4p43",        "cross_color",             _burst_box("BURST_4p43")),
    ("XC_BURST_300TVL",      "cross_color",             _burst_box("BURST_300TVL_DIAG")),
    ("XC_BURST_400TVL",      "cross_color",             _burst_box("BURST_400TVL_DIAG")),
    ("XC_BURST_300TVL_V",    "cross_color",             _burst_box("BURST_300TVL_V")),
    ("XC_BURST_400TVL_V",    "cross_color",             _burst_box("BURST_400TVL_V")),
    ("XC_WEDGE_2p0MHz",      "cross_color",             _burst_box("WEDGE_2p0MHz")),
    ("XC_WEDGE_2p5MHz",      "cross_color",             _burst_box("WEDGE_2p5MHz")),
    ("XC_WEDGE_3MHz",        "cross_color",             _burst_box("WEDGE_3MHz")),
    ("XC_WEDGE_3p5MHz",      "cross_color",             _burst_box("WEDGE_3p5MHz")),
    ("XC_WEDGE_4MHz",        "cross_color",             _burst_box("WEDGE_4MHz")),
    ("XC_WEDGE_4p5MHz",      "cross_color",             _burst_box("WEDGE_4p5MHz")),
    ("XC_WEDGE_5MHz",        "cross_color",             _burst_box("WEDGE_5MHz")),
    # Cross-luma inside flat saturated colour.
    ("XL_RED_INTERIOR",      "cross_luma",              (600, 445, 60,  28)),
    ("XL_MAGENTA_INTERIOR",  "cross_luma",              (116, 445, 38,  28)),
    ("ZP_CHROMA_LEAK",       "zone_plate_chroma_leak",  ZONE_PLATE["travel_box"]),
    # Radial wedge: black/white only, so any chroma is decoder-induced;
    # and H against V modulation shows asymmetric enhancement.
    ("XC_RADIAL_WEDGE",      "cross_color",             RADIAL_WEDGE["sample_box"]),
    ("WEDGE_HV_SYMMETRY",    "wedge_hv_symmetry",       RADIAL_WEDGE["sample_box"]),
]

ARTIFACT_REGIONS = [
    {
        "id":            rid,
        "artifact_kind": kind,
        "ideal_box":     box,
        "sample":        {"kind": "center_window", "size_frac": 1.0},
    }
    for rid, kind, box in _ARTIFACT_RAW
]
