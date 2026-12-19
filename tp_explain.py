"""tp_explain: what the units in the chart report mean, with one picture each.

The report gives its figures in decibels, megahertz, TV lines, IRE,
nanoseconds, degrees and RMS percentages. This module holds a short
explanation of each and draws one example per unit from the synthesized
chart: the same chart feature with a known amount of the thing being
measured applied to it (a burst at 0, -3 and -6 dB, a pulse with 2% and
5% ringing, ...). tp_compare puts them in the report's last appendix.

    python tp_explain.py --outdir DIR      # write the example images as PNG
"""
from __future__ import annotations
import base64
import functools
import math
import os
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

import tp_chart

_GREY = float(tp_chart.GREY_BACKGROUND_Y10)
_BLACK = float(tp_chart.BLACK_Y10)
_WHITE = float(tp_chart.WHITE_Y10)
_RANGE = float(tp_chart.Y_RANGE)
_CENTRE = float(tp_chart.CHROMA_CENTER)
CHROMA_FULL = 448.0                       # a 100% colour, in codes from the centre
NS_PER_PX = 1000.0 / tp_chart.NTSC_SAMPLE_RATE_MHZ

Planes = Tuple[np.ndarray, np.ndarray, np.ndarray]
Example = Tuple[str, np.ndarray]          # caption, BGR image


@functools.lru_cache(maxsize=1)
def _chart() -> Planes:
    import tp_synthesize
    Y, U, V = tp_synthesize.synthesize(720, 486)[:3]
    return Y.astype(np.float64), U.astype(np.float64), V.astype(np.float64)


def _picture(planes: Planes, boxes, scale: int = 4) -> np.ndarray:
    """The chart boxes (x, y, w, h) cut from `planes` and set side by
    side with a gap, enlarged by a whole number."""
    import cv2
    import tp_overview_crops
    import tp_synthesize
    Y, U, V = (np.clip(np.rint(p), 0, 1023).astype(np.uint16) for p in planes)
    bgr = tp_synthesize._yuv422p10_to_bgr8(Y, U, V)
    parts = []
    for k, (x, y, w, h) in enumerate(boxes):
        if k:
            gap = np.empty((int(h), tp_overview_crops._GAP_PX, 3), dtype=np.uint8)
            gap[:] = tp_overview_crops._GAP_BGR
            parts.append(gap)
        parts.append(bgr[int(y):int(y + h), int(x):int(x + w)])
    strip = np.hstack(parts)
    return cv2.resize(strip, (strip.shape[1] * scale, strip.shape[0] * scale),
                      interpolation=cv2.INTER_NEAREST)


def _burst(rid: str) -> Dict[str, Any]:
    return next(r for r in tp_chart.BURST_REGIONS if r["id"] == rid)


def _convolve_rows(a: np.ndarray, taps: Dict[int, float]) -> np.ndarray:
    out = np.zeros_like(a)
    for delay, weight in taps.items():
        out += weight * np.roll(a, delay, axis=1)
    return out


# ---- the examples ---------------------------------------------------

DB_STEPS = (0.0, -1.0, -3.0, -6.0, -12.0, -20.0)


def decibel_examples() -> List[Example]:
    """The 300 TVL burst at full contrast and reduced by a stated number
    of decibels."""
    Y, U, V = _chart()
    box = _burst("BURST_300TVL_V")["ideal_box"]
    out = []
    for db in DB_STEPS:
        ratio = 10.0 ** (db / 20.0)
        label = ("0 dB: the chart" if db == 0
                 else f"\u2212{abs(db):g} dB: {ratio * 100:.0f}% of the contrast")
        out.append((label, _picture((_GREY + (Y - _GREY) * ratio, U, V), [box])))
    return out


# Clear of the wedge's tick marks, which sit at 2, 3, 4 and 5 MHz.
FREQUENCIES_MHZ = (2.5, 3.2, 3.58, 4.2, 5.2)


def frequency_examples() -> List[Example]:
    """Slices of the frequency wedge at round frequencies."""
    planes = _chart()
    w = tp_chart.WEDGE_COLUMN
    out = []
    for mhz in FREQUENCIES_MHZ:
        row = int(round(tp_chart.wedge_row_for_freq(mhz)))
        box = (w["x"], row - 5, w["width"], 10)
        out.append((f"{mhz:g} MHz = {mhz * tp_chart.TVL_PER_MHZ:.0f} TV lines",
                    _picture(planes, [box])))
    return out


def level_examples() -> List[Example]:
    """The three PLUGE cells (white, grey, black) with a gain error, a
    gain error that reaches the clip level, and a raised black."""
    import tp_overview_crops
    Y, U, V = _chart()
    boxes = tp_overview_crops._crops()["LEVELS"][1]

    def gain(g):
        return _BLACK + (Y - _BLACK) * g

    cases = [
        ("the chart: gain 0%, black at 0 IRE", Y),
        ("gain \u22125%: white reaches 95 IRE", gain(0.95)),
        ("gain +7%, clipped at white: the inner white square is gone",
         np.minimum(gain(1.07), _WHITE)),
        ("black at +7.5 IRE (setup left in)", Y + 7.5 * _RANGE / 100.0),
    ]
    return [(label, _picture((y, U, V), boxes, scale=2)) for label, y in cases]


RMS_STEPS_PCT = (0.0, 2.0, 10.0, 50.0)


def rms_examples() -> List[Example]:
    """The 400 TVL diagonal burst with false colour of a stated RMS size
    added: a slow rainbow, the look of cross-colour."""
    Y, U, V = _chart()
    box = _burst("BURST_400TVL_DIAG")["ideal_box"]
    h, wc = U.shape
    yy, xx = np.mgrid[0:h, 0:wc]
    phase = 2.0 * np.pi * (2.0 * xx / 14.0 + yy / 10.0)
    out = []
    for pct in RMS_STEPS_PCT:
        a = pct / 100.0 * CHROMA_FULL      # constant length, turning hue: RMS = a
        label = "the chart: no colour" if pct == 0 else f"false colour {pct:g}% RMS"
        out.append((label, _picture((Y, U + a * np.cos(phase), V + a * np.sin(phase)),
                                    [box])))
    return out


DELAY_STEPS_NS = (0.0, 75.0, 150.0, 300.0)


def delay_examples() -> List[Example]:
    """The 1 MHz red/cyan burst with its colour moved to the right of
    its brightness."""
    import tp_overview_crops
    Y, U, V = _chart()
    box = tp_overview_crops._extent_box(_burst("YC_BURST_1p0MHZ"), pad_y=0)
    x = np.arange(U.shape[1], dtype=np.float64)

    def shifted(plane, ns):
        d = ns / NS_PER_PX / 2.0           # chroma samples (two pixels each)
        return np.stack([np.interp(x - d, x, row) for row in plane])

    out = []
    for ns in DELAY_STEPS_NS:
        label = ("the chart: colour on its brightness" if ns == 0
                 else f"colour {ns:g} ns late ({ns / NS_PER_PX:.0f} px right)")
        out.append((label, _picture((Y, shifted(U, ns), shifted(V, ns)), [box])))
    return out


def colour_examples() -> List[Example]:
    """The colour bars with a hue error and with a chroma gain error."""
    Y, U, V = _chart()
    x0, y0, x1, y1 = (min(r["extent"][0] for r in tp_chart.TARTAN_REGIONS[:8]),
                      min(r["extent"][1] for r in tp_chart.TARTAN_REGIONS[:8]),
                      max(r["extent"][2] for r in tp_chart.TARTAN_REGIONS[:8]),
                      max(r["extent"][3] for r in tp_chart.TARTAN_REGIONS[:8]))
    left = int(math.ceil(x0)) + int(math.ceil(x0)) % 2
    box = (left, int(math.ceil(y0)), (int(x1) - left) // 2 * 2, int(y1) - int(math.ceil(y0)))
    u, v = U - _CENTRE, V - _CENTRE

    def turned(deg, gain=1.0):
        t = math.radians(deg)
        return (Y, _CENTRE + gain * (u * math.cos(t) - v * math.sin(t)),
                _CENTRE + gain * (u * math.sin(t) + v * math.cos(t)))

    cases = [("the chart", turned(0.0)),
             ("hue +5\u00b0", turned(5.0)),
             ("hue +15\u00b0", turned(15.0)),
             ("chroma gain \u221210%", turned(0.0, 0.9)),
             ("chroma gain \u221230%", turned(0.0, 0.7))]
    return [(label, _picture(planes, [box], scale=2)) for label, planes in cases]


RINGING_STEPS_PCT = (0.0, 2.0, 5.0, 10.0)


def ringing_examples() -> List[Example]:
    """The 2T pulse on grey with ringing of a stated size either side."""
    import tp_overview_crops
    Y, U, V = _chart()
    wog = next(r for r in tp_chart.PULSE_REGIONS if r["id"] == "PULSE_WOG")
    box = tp_overview_crops._pulse_box(wog)
    out = []
    for pct in RINGING_STEPS_PCT:
        r = pct / (100.0 - pct)            # so that the lobe is pct of the new height
        taps = {0: 1.0 + r, 4: -r, -4: -r, 7: r / 2.0, -7: r / 2.0}
        label = "the chart: no ringing" if pct == 0 else f"ringing {pct:g}%"
        out.append((label, _picture((_convolve_rows(Y, taps), U, V), [box])))
    return out


# ---- the text -------------------------------------------------------
#
# Each entry: id, title, paragraphs (HTML), the caption of its picture
# row, and the function that draws the row.

EXPLAINERS: List[Dict[str, Any]] = [
    {
        "id": "db",
        "title": "Decibels (dB)",
        "text": [
            "A decibel figure compares one amplitude with a reference amplitude on a "
            "logarithmic scale: <code>dB = 20 &times; log10(amplitude &divide; reference)"
            "</code>. 0 dB means equal to the reference, a negative figure means smaller and "
            "a positive one larger.",
            "In this report the reference is the capture's own full contrast: its "
            "black-to-white span, measured on large flat areas. A capture that is simply "
            "dim or bright therefore still reads 0 dB where it keeps all of its detail.",
            "Landmarks: &minus;1 dB is 89% of the reference, &minus;3 dB is 71% (1 &divide; "
            "&radic;2, half the power), &minus;6 dB is 50% and &minus;20 dB is 10%; +3 dB is "
            "141%. The &minus;3 dB and &minus;6 dB points of a response curve are the "
            "frequencies at which fine detail has fallen to 71% and to 50% of full contrast. "
            "A response above 0 dB means the detail has been boosted (sharpening).",
        ],
        "caption": "The chart's 300 TV line burst, at full contrast and reduced",
        "examples": decibel_examples,
    },
    {
        "id": "mhz",
        "title": "Megahertz (MHz) and TV lines",
        "text": [
            "Fine horizontal detail is described by how fast the signal alternates along a "
            "scan line, in megahertz. One cycle is one light stripe plus one dark stripe.",
            "TV lines count the same detail as the number of stripes, light and dark counted "
            "separately, that fit across a width equal to the picture's height. For this "
            "525-line system <code>TV lines = 79 &times; MHz</code>. Vertical detail is "
            "given directly in TV lines.",
            "Landmarks: 3.58 MHz (284 TV lines) is the colour subcarrier, where luma and "
            "colour are hardest to tell apart; 4.2 MHz (333) is the limit of NTSC broadcast; "
            "6.75 MHz (535) is the most a 720-pixel line can hold.",
        ],
        "caption": "Slices of the chart's frequency wedge",
        "examples": frequency_examples,
    },
    {
        "id": "levels",
        "title": "Percent of range, IRE and code values",
        "text": [
            "Brightness is stored as a 10-bit code value. Black is code 64 and white is code "
            "940, a span of 876 codes. One IRE is 1% of that span (8.76 codes), so black is "
            "0 IRE and white is 100 IRE.",
            "Luma gain is the error in the span: +5% means black to white covers 920 codes "
            "instead of 876. Black level is where black sits, in IRE away from code 64; "
            "+7.5 IRE is the signature of NTSC setup that was not removed.",
            "Codes down to 4 and up to 1019 exist, but a path may clip at 64 and 940, and "
            "whatever is pushed past a clip is gone. That is why a level error is reported "
            "twice: as a correction to make, and as a risk at the end it pushes toward. "
            "Other percentages in the report say what they are a percentage of: the "
            "capture's black-to-white span, a fully saturated colour, or the height of a "
            "pulse.",
        ],
        "caption": "The chart's white, grey and black reference cells",
        "examples": level_examples,
    },
    {
        "id": "rms",
        "title": "RMS (root mean square)",
        "text": [
            "RMS is the typical size of something that swings either side of zero and so "
            "has no single height: square every sample, average the squares, take the "
            "square root. For a steady sine wave it is 0.71 of the peak; for noise it is "
            "the standard deviation.",
            "The report uses it for signals that should not be there at all. Cross-colour "
            "is the RMS of the colour found on a black-and-white pattern, as a percentage "
            "of a fully saturated colour (448 codes). The trail beside a grid line is the "
            "RMS of what is left beside it, as a percentage of the line's depth.",
        ],
        "caption": "The chart's 400 TV line diagonal burst, with false colour added",
        "examples": rms_examples,
    },
    {
        "id": "ns",
        "title": "Nanoseconds (ns)",
        "text": [
            "A position along a scan line is a time. One pixel of this 720-pixel raster "
            "lasts 74 ns (the samples are taken at 13.5 MHz) and the chart is 52.9 "
            "microseconds wide.",
            "A 2T pulse or grid line is 250 ns wide at half its height, 3.4 pixels; a path "
            "that softens edges makes it wider. Y/C delay is how far colour sits from the "
            "brightness it belongs to: +74 ns means the colour is one pixel to the right.",
        ],
        "caption": "The chart's 1 MHz red and cyan burst, with its colour delayed",
        "examples": delay_examples,
    },
    {
        "id": "colour",
        "title": "Chroma gain, hue in degrees and colour error",
        "text": [
            "Colour is carried as two numbers that together make an arrow pointing away "
            "from grey: the length of the arrow is the saturation and its direction is the "
            "hue.",
            "Chroma gain is the error in length: &minus;10% means every colour is a tenth "
            "paler. Hue is the error in direction, in degrees: every colour turned the same "
            "way round the colour circle. Both can be corrected afterwards, as long as "
            "nothing was clipped.",
            "Colour error is what is left once those two are removed: the distance between "
            "where a colour landed and where it belongs, as a percentage of a fully "
            "saturated colour.",
        ],
        "caption": "The chart's colour bars",
        "examples": colour_examples,
    },
    {
        "id": "ringing",
        "title": "Ringing, as a percentage",
        "text": [
            "Ringing is the ripple a steep filter or a sharpening circuit leaves beside an "
            "abrupt change. Beside a narrow line the level swings past the background, to "
            "the opposite side from the line, then settles.",
            "It is given as a percentage of the height of the line or pulse that caused "
            "it. A line that is merely wider than it should be is not ringing: its skirt "
            "stays on the line's own side of the background.",
        ],
        "caption": "The chart's 2T pulse on grey, with ringing added either side",
        "examples": ringing_examples,
    },
]


@functools.lru_cache(maxsize=1)
def figures() -> Dict[str, List[Tuple[str, str]]]:
    """Explainer id -> [(caption, PNG data URL)], drawn once."""
    import cv2
    out: Dict[str, List[Tuple[str, str]]] = {}
    for entry in EXPLAINERS:
        row = []
        for label, image in entry["examples"]():
            ok, png = cv2.imencode(".png", image)
            if ok:
                row.append((label, "data:image/png;base64,"
                            + base64.b64encode(png.tobytes()).decode("ascii")))
        out[entry["id"]] = row
    return out


def _main():
    import argparse
    import cv2
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outdir", required=True, help="directory for the example PNGs")
    args = p.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    for entry in EXPLAINERS:
        for i, (label, image) in enumerate(entry["examples"]()):
            path = os.path.join(args.outdir, f"explain_{entry['id']}_{i}.png")
            cv2.imwrite(path, image)
            print(f"{path}  {label}")


if __name__ == "__main__":
    _main()
