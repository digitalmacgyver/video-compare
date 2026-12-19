#!/usr/bin/env python3
"""tp_tolerances: the one table of tolerance bands for SW2 chart reports.

These bands colour cells in a report; they are not scores. A quantity is
"good" inside the first limit, "warn" inside the second, "bad" beyond.
Bands with a source come from references; the rest are proposals and are
meant to be tuned here, in one place.

    from tp_tolerances import grade
    grade("luma_gain_pct", -9.1)   -> "bad"
"""

from typing import Any, Dict, Optional

# kind: "abs"   limits apply to |value| (an error either side of zero)
#       "upper" value should be small (0 is ideal)
#       "lower" value should be large (limits are minimums)
BANDS: Dict[str, Dict[str, Any]] = {
    # --- levels (broadcast-style) ---
    "luma_gain_pct": {
        "kind": "abs", "good": 2.0, "warn": 5.0, "unit": "%",
        "label": "Luma gain error",
        "source": "proposal",
    },
    "black_level_ire": {
        "kind": "abs", "good": 1.0, "warn": 2.5, "unit": "IRE",
        "label": "Black level error",
        "source": "SMPTE 170M setup tolerance; FCC 7.5 +/- 2.5 IRE",
    },
    "luma_linearity_pct": {
        "kind": "upper", "good": 1.0, "warn": 2.5, "unit": "%",
        "label": "Luma linearity error",
        "source": "proposal",
    },
    "chroma_gain_pct": {
        "kind": "abs", "good": 5.0, "warn": 10.0, "unit": "%",
        "label": "Chroma gain error",
        "source": "proposal (NTSC 1953 allows 20%)",
    },
    "hue_deg": {
        "kind": "abs", "good": 2.0, "warn": 5.0, "unit": "deg",
        "label": "Hue error",
        "source": "proposal (FCC limit 10 degrees)",
    },
    "color_vector_error_pct": {
        "kind": "upper", "good": 2.5, "warn": 5.0, "unit": "%",
        "label": "Colour vector error after normalisation",
        "source": "proposal",
    },
    # --- resolution ---
    "luma_response_4p2_db": {
        "kind": "abs", "good": 1.0, "warn": 3.0, "unit": "dB",
        "label": "Luma response at 4.2 MHz",
        "source": "proposal",
    },
    "luma_minus6db_mhz": {
        "kind": "lower", "good": 4.2, "warn": 3.0, "unit": "MHz",
        "label": "Luma -6 dB point",
        "source": "proposal (4.2 MHz is the NTSC broadcast luma bandwidth)",
    },
    # --- Y/C separation ---
    "cross_color_pct": {
        "kind": "upper", "good": 2.0, "warn": 10.0, "unit": "%",
        "label": "Cross-colour (chroma made from luma detail)",
        "source": "proposal",
    },
    "luma_loss_db": {
        "kind": "lower", "good": -1.0, "warn": -3.0, "unit": "dB",
        "label": "Luma detail kept near the subcarrier",
        "source": "proposal",
    },
    "cross_luma_pct": {
        "kind": "upper", "good": 1.0, "warn": 3.0, "unit": "%",
        "label": "Subcarrier left in luma (dot crawl, hanging dots)",
        "source": "proposal",
    },
    # --- chroma resolution, vertical resolution ---
    "chroma_minus3db_mhz": {
        "kind": "lower", "good": 1.0, "warn": 0.5, "unit": "MHz",
        "label": "Chroma -3 dB point",
        "source": "proposal; NTSC chroma is nominally 1.3 MHz (I) / 0.5 MHz (Q)",
    },
    "vertical_response_300_pct": {
        "kind": "lower", "good": 90.0, "warn": 70.0, "unit": "%",
        "label": "Vertical response at 300 TVL",
        "source": "proposal",
    },
    # --- transient response ---
    "ringing_2t_pct": {
        "kind": "upper", "good": 2.0, "warn": 5.0, "unit": "%",
        "label": "2T pulse ringing",
        "source": "Tektronix graticule marks",
    },
    # --- chroma / luma timing ---
    "yc_delay_ns": {
        "kind": "abs", "good": 40.0, "warn": 75.0, "unit": "ns",
        "label": "Chroma to luma delay",
        "source": "unverified; needs a primary source",
    },
}

# Verdicts that are not numeric bands (clipping) map straight to a grade.
CLIP_GRADE = {"none": "good", "at_risk": "warn", "compressed": "warn",
              "clipping": "bad"}


def grade(name: str, value: Optional[float]) -> Optional[str]:
    """Grade a value against its band: "good", "warn", "bad", or None
    when there is no value or no such band."""
    if value is None or value != value or name not in BANDS:
        return None
    band = BANDS[name]
    kind = band["kind"]
    if kind == "abs":
        v = abs(value)
        return "good" if v <= band["good"] else "warn" if v <= band["warn"] else "bad"
    if kind == "upper":
        return ("good" if value <= band["good"]
                else "warn" if value <= band["warn"] else "bad")
    if kind == "lower":
        return ("good" if value >= band["good"]
                else "warn" if value >= band["warn"] else "bad")
    raise ValueError(f"unknown band kind: {kind}")


def describe(name: str) -> str:
    """One line describing a band, for report tooltips."""
    b = BANDS[name]
    u = b["unit"]
    if b["kind"] == "abs":
        text = f"good within {b['good']:g} {u}, warn within {b['warn']:g} {u}"
    elif b["kind"] == "upper":
        text = f"good under {b['good']:g} {u}, warn under {b['warn']:g} {u}"
    else:
        text = f"good at or above {b['good']:g} {u}, warn at or above {b['warn']:g} {u}"
    return f"{b['label']}: {text} ({b['source']})"


if __name__ == "__main__":
    for key in BANDS:
        print(f"{key:26s} {describe(key)}")
