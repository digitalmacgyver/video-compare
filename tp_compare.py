#!/usr/bin/env python3
"""tp_compare: HTML report comparing captures of the Snell & Wilcox chart.

Reads the JSON files tp_measure writes, one per capture, and renders one
page. There is no overall score: the page leads with an at-a-glance table
of measured quantities, each marked against a tolerance band
(tp_tolerances), then one section per topic in order of importance:

  1 luma resolution        4 color accuracy          7 vertical resolution
  2 luma levels, clipping  5 chroma resolution, Y/C   8 picture position
  3 Y/C separation           timing                   9 decoder guess
                           6 transient response

Picture position is reported as fact, not graded: a capture that loses
three lines at the top is described as such, and everything else is
measured on the picture that is there.

Usage:
    python tp_compare.py a_stage2.json b_stage2.json --output report.html
"""
from __future__ import annotations
import base64
import html as _h
import itertools
import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import capture_names
import tp_tolerances
from tp_tolerances import grade

SCHEMA_VERSION = 4          # must match tp_measure.SCHEMA_VERSION
NS_PER_PX = 1000.0 / 13.5

# Categorical series colors, in fixed order (validated for the dark
# surface; a ninth capture reuses the order with a dashed line).
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05",
          "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
MARK = {"good": "\u2713", "warn": "\u25b2", "bad": "\u2715"}
MARK_WORD = {"good": "within the good band", "warn": "within the warning band",
             "bad": "outside both bands"}
DASH = "\u2013"
RESPONSE_CHART_FLOOR_DB = -12.0     # the response chart is cut off here


class SchemaError(ValueError):
    """A measurement file from a tp_measure this report cannot read."""


# =====================================================================
# loading
# =====================================================================

def check_schema(cap: Dict[str, Any], path: Optional[str] = None) -> None:
    version = (cap.get("_meta") or {}).get("schema_version")
    if version != SCHEMA_VERSION:
        name = path or (cap.get("_meta") or {}).get("capture") or "measurement file"
        raise SchemaError(
            f"{name}: written by a different tp_measure (layout "
            f"{version if version is not None else 1}; this report reads layout "
            f"{SCHEMA_VERSION}). Re-measure the capture: "
            f"python tp_measure.py <capture> --output <json>")


def load_capture(path: str) -> Dict[str, Any]:
    with open(path) as f:
        cap = json.load(f)
    check_schema(cap, path)
    cap["_source_json_path"] = path
    return cap


def capture_labels(captures: List[Dict[str, Any]]) -> List[str]:
    """Short row labels: the capture file names without the leading
    tokens most of them share. A token that splits the set into groups
    (composite / svideo) stays in the label; a lone odd name does not
    stop the others from being shortened. A name that follows the naming
    standard (capture_names) is not shortened: its label is the
    recording, the key the capture has everywhere else."""
    stems = [os.path.splitext(os.path.basename(c["_meta"]["capture"]))[0]
             for c in captures]
    if any(capture_names.parse(stem) for stem in stems):
        labels = [capture_names.recording(stem) for stem in stems]
        return labels if len(set(labels)) == len(labels) else stems
    tokens = [s.split("_") for s in stems]
    prefix: List[str] = []
    if len(stems) > 1:
        for n in range(1, max(len(t) for t in tokens)):
            count = Counter(tuple(t[:n]) for t in tokens if len(t) > n)
            if not count:
                break
            lead, k = count.most_common(1)[0]
            rivals = [other for other, m in count.items()
                      if other != lead and m >= 2 and other[:-1] == lead[:-1]]
            if k >= 2 and 2 * k > len(stems) and not rivals:
                prefix = list(lead)
            else:
                break
    labels = ["_".join(t[len(prefix):] if prefix and t[:len(prefix)] == prefix
                       and len(t) > len(prefix) else t) for t in tokens]
    return labels if len(set(labels)) == len(labels) else stems


# Captures are named by the standard capture_names reads, such as
# sw2_tpg21_cvbs_dps470-syncmodeTbc-tbcNormal_orig. Before 2026-12-25 the
# capture files of a processor comparison were named like this, and are
# still read:
#   <source>_<link>_<processor>[_<setting>...]_<output>
# e.g. tpgSw2_composite_dps_syncmodeTbc_tbcNormal_sdi, or, for the
# settings of one processor, with no source or output given:
#   <processor>_<link>[_<setting>...]
# e.g. snellmhd_composite_pedOn_combOff_nrOff. The output is how the
# signal reached the capture card: sdi or component from a processor.
# A capture made straight into the card names the card as the processor
# and repeats the link as the output:
#   tpgSw2_composite_BlackMagicDecklinkStudio4k_pedestalOn_composite
# A name that starts with a known source may also leave the output out.
# Spaces separate the fields as underscores do.
LINKS = {"composite": "composite", "svideo": "S-Video"}
SOURCES = {"tpgSw2": "test pattern generator",
           "rp_replay_of_sw2": "replay of a captured waveform"}
_OUTPUT = re.compile(r"(sdi|component|composite|svideo)\d*$")


def _name_tokens(stem: str) -> List[str]:
    """The fields of a capture file name: split at each underscore or space."""
    return re.split(r"[_ ]", stem)


def parse_capture_name(stem: str) -> Optional[Dict[str, Any]]:
    """The fields of a capture file name that follows the naming standard
    (see capture_names.fields) or either older convention above, or None
    for any other name. `source` and `link` are spelled
    out where the token is known; a field the name does not give is
    None. A name is read the first way when it ends in a way of
    capturing the output (sdi, component, or composite or svideo for a
    capture made straight into the card) or starts with a known source,
    and the second way when one token alone comes before the link. After
    a known source, a last token that does not end in a way of capturing
    the output is one more setting, and the name gives no output."""
    standard = capture_names.fields(stem)
    if standard:
        return standard
    tokens = _name_tokens(stem)
    at = next((i for i, t in enumerate(tokens) if t in LINKS), None)
    if at is None or at == 0:
        return None
    source = "_".join(tokens[:at])
    if source in SOURCES or (len(tokens) - 1 > at and _OUTPUT.match(tokens[-1])):
        ends = len(tokens) - 1 if (source not in SOURCES
                                   or _OUTPUT.search(tokens[-1])) else len(tokens)
        if ends < at + 2:
            return None
        return {"source": SOURCES.get(source, source), "link": LINKS[tokens[at]],
                "processor": tokens[at + 1], "settings": tokens[at + 2:ends],
                "output": tokens[ends] if ends < len(tokens) else None}
    if at != 1:
        return None
    return {"source": None, "link": LINKS[tokens[at]], "processor": tokens[0],
            "settings": tokens[at + 1:], "output": None}


STANDARD_SOURCE = "tpgSw2"
STANDARD_OUTPUTS = ("sdi", "component", "composite", "svideo")
_STRAIGHT_IN = "(as it arrived)"  # the output of a capture made straight into the card
_NEAR_NAME = 0.75                 # how alike two unpartnered names are to be called a pair


def _stem(c: Dict[str, Any]) -> str:
    return os.path.splitext(os.path.basename(_g(c, "_meta", "capture") or ""))[0]


def check_capture_names(stems: List[str]) -> List[str]:
    """What is wrong with a set of capture file names that should follow
    tpgSw2_<link>_<device>[_<setting>...]_<output> and come in pairs, one
    composite and one S-Video for each device, settings and output. The
    two captures made straight into the card, whose output repeats the
    link (..._composite and ..._svideo), are a pair. One
    sentence per problem; an empty list when there is none. Two names
    left without a partner that are nearly alike are reported together,
    with where they differ: one of them is probably misspelled.

    When any of the names follows the naming standard (capture_names),
    all of them are held to that instead. It asks for no partners."""
    if any(capture_names.parse(stem) for stem in stems):
        names = Counter(capture_names.recording(stem) for stem in stems)
        return ([capture_names.problem(stem) + "." for stem in stems
                 if capture_names.problem(stem)]
                + [f"{name}: {n} of the files are of this recording."
                   for name, n in names.items() if n > 1])
    problems: List[str] = []
    kinds: Dict[Tuple[str, ...], Dict[str, List[str]]] = {}
    for stem in stems:
        t = _name_tokens(stem)
        wrong = []
        if " " in stem:
            wrong.append("has spaces where the convention has underscores")
        if t[0] != STANDARD_SOURCE:
            wrong.append(f"starts with '{t[0]}', not '{STANDARD_SOURCE}'")
        if len(t) < 2 or t[1] not in LINKS:
            wrong.append("its second field is not 'composite' or 'svideo'")
        if t[-1] not in STANDARD_OUTPUTS:
            wrong.append(f"ends with '{t[-1]}', not "
                         + ", ".join(f"'{o}'" for o in STANDARD_OUTPUTS[:-1])
                         + f" or '{STANDARD_OUTPUTS[-1]}'")
        if len(t) < 4:
            wrong.append("has fewer than four fields")
        if any(not field for field in t):
            wrong.append("has an empty field (a doubled or stray underscore or space)")
        if wrong:
            problems.append(f"{stem}: " + "; ".join(wrong) + ".")
            continue
        output = _STRAIGHT_IN if t[-1] == t[1] else t[-1]
        kinds.setdefault(tuple(t[2:-1]) + (output,), {}).setdefault(t[1], []).append(stem)
    alone: Dict[str, List[Tuple[str, ...]]] = {link: [] for link in LINKS}
    for kind, by_link in kinds.items():
        for link, names in by_link.items():
            if len(names) > 1:
                problems.append(f"{names[0]}: {len(names)} files have this name.")
        if len(by_link) == 1:
            alone[next(iter(by_link))].append(kind)
    from difflib import SequenceMatcher
    alike = sorted(((SequenceMatcher(None, "_".join(a), "_".join(b)).ratio(), a, b)
                    for a in alone["composite"] for b in alone["svideo"]), reverse=True)
    paired = set()
    name_of = lambda kind, link: kinds[kind][link][0]
    for score, a, b in alike:
        if score < _NEAR_NAME or a in paired or b in paired:
            continue
        paired.update((a, b))
        if len(a) == len(b):
            differ = "; ".join(f"'{x}' against '{y}'" for x, y in zip(a, b) if x != y)
            why = f"they differ only in {differ}, so one is probably misspelled"
        else:
            extra = [f"'{x}' only in the composite name" for x in a if x not in b] + [
                f"'{y}' only in the S-Video name" for y in b if y not in a]
            why = "their settings differ: " + ", ".join(extra)
        problems.append(f"{name_of(a, 'composite')} and {name_of(b, 'svideo')} are not a "
                        f"pair although they are nearly alike: {why}.")
    for link, other in (("composite", "S-Video"), ("svideo", "composite")):
        for kind in alone[link]:
            if kind not in paired:
                problems.append(f"{name_of(kind, link)}: no {other} capture of the same "
                                "device, settings and output.")
    return problems


def device_names(captures: List[Dict[str, Any]]) -> List[Optional[str]]:
    """The device of each capture, from its file name (None where the
    name does not say). A device captured with more than one group of
    settings is numbered, "DPS-470 (1)", "DPS-470 (2)", one number for
    each different settings string, in their sorted order. A device whose
    name follows the naming standard is not: its settings are shown."""
    fields = [_capture_fields(c) for c in captures]
    groups: Dict[str, List[str]] = {}
    for f in fields:
        if f:
            groups.setdefault(f["processor"], [])
            key = "_".join(f["settings"])
            if key not in groups[f["processor"]]:
                groups[f["processor"]].append(key)
    out: List[Optional[str]] = []
    for f in fields:
        if not f:
            out.append(None)
            continue
        keys = sorted(groups[f["processor"]])
        out.append(f["processor"] if len(keys) < 2 or f.get("recording")
                   else f'{f["processor"]} ({keys.index("_".join(f["settings"])) + 1})')
    return out


def _device(c: Dict[str, Any]) -> Optional[str]:
    """The capture's device as the report names it (see device_names)."""
    return c.get("_device") or (_capture_fields(c) or {}).get("processor")


def _capture_fields(c: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The fields of the capture's file name, or None when it does not
    follow the convention."""
    stem = os.path.splitext(os.path.basename(_g(c, "_meta", "capture") or ""))[0]
    return parse_capture_name(stem)


def _is_svideo(c: Dict[str, Any]) -> bool:
    """True when the capture's file name says the signal reached the
    processor as S-Video: there was nothing to separate."""
    return (_capture_fields(c) or {}).get("link") == LINKS["svideo"]


def _label(c: Dict[str, Any]) -> str:
    return c.get("_label") or os.path.splitext(
        os.path.basename(c["_meta"]["capture"]))[0]


# =====================================================================
# small helpers
# =====================================================================

def _e(text: Any) -> str:
    return _h.escape(str(text))


def _g(d: Any, *path, default=None):
    """Walk nested dicts; None anywhere gives `default`."""
    for key in path:
        if not isinstance(d, dict):
            return default
        d = d.get(key)
        if d is None:
            return default
    return d


def _num(v: Optional[float], fmt: str = "{:.1f}", unit: str = "") -> str:
    if v is None or v != v:
        return DASH
    text = fmt.format(v)
    if not any(ch in "123456789" for ch in text):      # "-0.0" and "+0.0" are 0.0
        text = text.lstrip("+-")
    return text.replace("-", "\u2212") + unit


def _pct(v: Optional[float]) -> str:
    """Percent with a sensible number of digits."""
    if v is None or v != v:
        return DASH
    return _num(v, "{:.0f}" if abs(v) >= 10 else "{:.1f}", "%")


def _td(text: str, band: Optional[str] = None, value: Optional[float] = None,
        level: Optional[str] = None, cls: str = "num", tip: str = "") -> str:
    """A table cell. `band` + `value` grade it against tp_tolerances;
    `level` sets the grade directly."""
    if level is None and band is not None:
        level = grade(band, value)
    mark = ""
    if level in MARK:
        mark = (f'<span class="mk mk-{level}" title="{MARK_WORD[level]}" '
                f'aria-label="{MARK_WORD[level]}">{MARK[level]}</span> ')
        cls += f" g-{level}"
    title = f' title="{_e(tip)}"' if tip else ""
    return f'<td class="{cls}"{title}>{mark}{text}</td>'


def _th(label: str, tip: str = "", **attrs) -> str:
    extra = "".join(f' {k}="{v}"' for k, v in attrs.items())
    if tip:
        return f'<th title="{_e(tip)}"{extra}>{label}</th>'
    return f"<th{extra}>{label}</th>"


def _color(c: Dict[str, Any], i: int) -> str:
    return c.get("_color") or SERIES[i % len(SERIES)]


def assign_series(captures: List[Dict[str, Any]]) -> None:
    """Give each capture the color it wears in every table and chart.

    Up to len(SERIES) captures get a color each. Beyond that a color
    can no longer name a capture, so it names the capture's group
    instead (how the signal reached the processor, read from the file
    name) and the charts name a line when it is pointed at."""
    if len(captures) <= len(SERIES):
        for i, c in enumerate(captures):
            c["_color"], c["_group"] = SERIES[i], None
        return
    groups: List[str] = []
    for c in captures:
        stem = os.path.splitext(os.path.basename(_g(c, "_meta", "capture") or ""))[0]
        c["_group"] = (parse_capture_name(stem) or {}).get("link") or "other"
        if c["_group"] not in groups:
            groups.append(c["_group"])
    if len(groups) > len(SERIES):
        groups = ["all captures"]
        for c in captures:
            c["_group"] = groups[0]
    for c in captures:
        c["_color"] = SERIES[groups.index(c["_group"])]


def _name_td(c: Dict[str, Any], i: int) -> str:
    # a long name may wrap after any underscore or hyphen
    name = re.sub(r"([_-])", r"\1<wbr>", _e(_label(c)))
    return (f'<th class="cap" scope="row"><span class="key" '
            f'style="background:{_color(c, i)}"></span>{name}</th>')


def _table(head: str, rows: List[str], cls: str = "data") -> str:
    return (f'<div class="scroll"><table class="{cls}"><thead>{head}</thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def sidecar_path(json_path: str, suffix: str) -> str:
    """Where a sidecar PNG of a measurement file belongs: a_stage2.json has
    a_wedge.png beside it."""
    return re.sub(r"(_stage2)?\.json$", "", json_path) + suffix


def find_sidecar(json_path: str, suffix: str) -> Optional[str]:
    """The sidecar PNG by its present name, or by the one older reports
    gave it (a_stage2_wedge.png); None when there is neither."""
    for path in (sidecar_path(json_path, suffix), os.path.splitext(json_path)[0] + suffix):
        if os.path.exists(path):
            return path
    return None


def _sidecar(c: Dict[str, Any], suffix: str) -> str:
    """Data URL of a sidecar PNG written next to the capture's JSON."""
    src = c.get("_source_json_path")
    path = find_sidecar(src, suffix) if src else None
    if not path:
        return ""
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


_IDEAL_CROPS: Optional[Dict[str, str]] = None
IDEAL_LABEL = "chart (ideal)"


def _ideal_crop(suffix: str) -> str:
    """Data URL of the same crop cut from the synthesized chart, for the
    crops tp_overview_crops writes; empty for any other sidecar."""
    global _IDEAL_CROPS
    if _IDEAL_CROPS is None:
        _IDEAL_CROPS = {}
        try:
            import cv2
            import tp_overview_crops
            import tp_wedge_crops
            suffixes = tp_overview_crops.output_suffixes()
            images = {suffixes[key]: image
                      for key, image in tp_overview_crops.ideal().items()}
            images[tp_wedge_crops.WEDGE_SUFFIX] = tp_wedge_crops.ideal()
            for suffix, image in images.items():
                ok, png = cv2.imencode(".png", image)
                if ok:
                    _IDEAL_CROPS[suffix] = (
                        "data:image/png;base64,"
                        + base64.b64encode(png.tobytes()).decode("ascii"))
        except Exception:               # the report is still complete without it
            _IDEAL_CROPS = {}
    return _IDEAL_CROPS.get(suffix, "")


# Crops compared with the ideal as delivered; the others have the
# capture's levels matched to the chart first (tp_overview_crops).
_DIFFERENCE_AS_DELIVERED = ("_overview_levels.png",)


def _figures(captures, suffix: str, caption: str, cls: str = "") -> str:
    """One image per capture, side by side, after the same crop from the
    ideal chart where there is one. Where a capture has a difference
    image for the crop, clicking its picture swaps the two."""
    figs = []
    swaps = 0
    for c in captures:
        url = _sidecar(c, suffix)
        if not url:
            continue
        diff = _sidecar(c, suffix[:-len(".png")] + "_diff.png")
        swap = ""
        if diff:
            swaps += 1
            swap = (f' class="swap" data-other="{diff}" role="button" tabindex="0" '
                    f'aria-pressed="false" title="Click for the difference from the ideal '
                    f'chart; click again for the capture"')
        figs.append(f'<figure class="{cls}"><img src="{url}"{swap} alt="{_e(caption)}: '
                    f'{_e(_label(c))}"><figcaption>{_e(_label(c))}</figcaption></figure>')
    if not figs:
        return ""
    ref = _ideal_crop(suffix)
    if ref:
        all_of_them = (' swap-all" role="button" tabindex="0" title="Click to switch every '
                       'capture in this row') if swaps else ""
        figs.insert(0, f'<figure class="{cls} ideal{all_of_them}"><img src="{ref}" '
                       f'alt="{_e(caption)}: {IDEAL_LABEL}"><figcaption>{IDEAL_LABEL}'
                       f'</figcaption></figure>')
    hint = ""
    if swaps:
        matched = ("its position" if suffix in _DIFFERENCE_AS_DELIVERED
                   else "its position, black and white levels and color gain")
        hint = ('<div class="figs-hint">Click a capture to see its difference from the ideal '
                "chart, black where the two agree; click again to return"
                + ("; click the ideal to switch the whole row" if ref else "")
                + f". The capture is matched to the chart in {matched} first.</div>")
    return (f'<div class="figs"><div class="figs-title">{_e(caption)}</div>{hint}'
            f'<div class="figs-row">{"".join(figs)}</div></div>')


def _section(sid: str, number: Optional[int], title: str, intro: str, body: str) -> str:
    head = f"{number}. {title}" if number else title
    return (f'<section id="{sid}"><h2>{_e(head)}</h2>'
            f'<p class="intro">{intro}</p>{body}</section>')


def _details(summary: str, body: str) -> str:
    return f"<details><summary>{_e(summary)}</summary>{body}</details>" if body else ""


# ---- charts ---------------------------------------------------------

_CHARTS: List[Dict[str, Any]] = []


def _chart(cid: str, title: str, x_title: str, y_title: str, datasets: List[Dict[str, Any]],
           x_unit: str = "", y_unit: str = "", y_digits: int = 1,
           ref_lines: Optional[List[Tuple[float, str]]] = None,
           y_min: Optional[float] = None, y_max: Optional[float] = None,
           cls: str = "", markers: bool = False) -> str:
    """Register a line chart; all datasets share the same x positions by
    index (null where a capture has no value)."""
    if not any(any(p.get("y") is not None for p in d["data"]) for d in datasets):
        return ""
    # With more captures than colors there is one chart for each group
    # (composite, S-Video), all on the same vertical scale.
    groups: List[Optional[str]] = []
    for d in datasets:
        if d.get("group") not in groups:
            groups.append(d.get("group"))
    panels = [(cid, title, datasets)]
    low = high = None
    if len(groups) > 1:
        panels = [(f"{cid}-{k + 1}", f"{title}: {group} input",
                   [d for d in datasets if d.get("group") == group])
                  for k, group in enumerate(groups)]
        panels = [p for p in panels
                  if any(pt.get("y") is not None for d in p[2] for pt in d["data"])]
        ys = [pt["y"] for d in datasets for pt in d["data"] if pt.get("y") is not None]
        low, high = min(ys), max(ys)
    out = []
    for pid, ptitle, pdata in panels:
        _CHARTS.append({"id": pid, "xTitle": x_title, "yTitle": y_title, "xUnit": x_unit,
                        "yUnit": y_unit, "yDigits": y_digits, "datasets": pdata,
                        "refLines": [{"y": y, "label": text} for y, text in ref_lines or []],
                        "yMin": y_min, "yMax": y_max, "yLow": low, "yHigh": high,
                        "markers": markers})
        out.append(f'<figure class="chart {cls}"><figcaption>{_e(ptitle)}</figcaption>'
                   f'<div class="canvas-wrap"><canvas id="{pid}" role="img" '
                   f'aria-label="{_e(ptitle)}"></canvas></div></figure>')
    return "".join(out)


def _series_key(captures) -> str:
    def item(color, text):
        return (f'<span class="series"><span class="stroke" style="background:'
                f'{color}"></span>{_e(text)}</span>')
    if any(c.get("_group") for c in captures):
        seen: Dict[str, Tuple[str, int]] = {}
        for i, c in enumerate(captures):
            color, n = seen.get(c["_group"], (_color(c, i), 0))
            seen[c["_group"]] = (color, n + 1)
        items = "".join(item(color, f"{group} ({n})") for group, (color, n) in seen.items())
        items += ('<span class="series hint">one line per capture: point at the lines to '
                  'see which pass there</span>')
    else:
        items = "".join(item(_color(c, i), _label(c)) for i, c in enumerate(captures))
    return f'<div class="series-key" aria-label="Series">{items}</div>'


def _dataset(c: Dict[str, Any], i: int, points: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"label": _label(c), "color": _color(c, i), "many": bool(c.get("_group")),
            "group": c.get("_group"), "data": points}


# =====================================================================
# at a glance
# =====================================================================

def _clip_summary(c) -> Tuple[str, Optional[str], Optional[int]]:
    """What is clipped, its grade, and a severity to sort and place by:
    2 for each end that is clipped, 1 for each that is at risk."""
    clip = _g(c, "levels", "clipping")
    if not clip:
        return DASH, None, None
    words, levels = [], []
    for end in ("white", "black", "chroma"):
        verdict = _g(clip, end, "verdict")
        if verdict in (None, "none"):
            continue
        words.append(f"{end} {'clipped' if verdict == 'clipping' else verdict}")
        levels.append(tp_tolerances.CLIP_GRADE.get(verdict))
    if not words:
        return "none", "good", 0
    return (", ".join(words), "bad" if "bad" in levels else "warn",
            sum(2 if level == "bad" else 1 for level in levels))


def _max_vector_error(c) -> Optional[float]:
    vals = [x["vector_error_pct"] for x in _g(c, "levels", "colors_normalized", default=[])
            if x.get("vector_error_pct") is not None and x.get("status") in ("ok", "partial")]
    return max(vals) if vals else None


def _static_cross_color(c) -> Optional[float]:
    xc = _g(c, "yc_separation", "cross_color", default={})
    vals = [v for v in (xc.get("static_diagonal_pct"), xc.get("static_vertical_pct"))
            if v is not None]
    return max(vals) if vals else None


def _crossing_cell(block: Optional[Dict[str, Any]], band: str) -> str:
    if not block or block.get("mhz") is None:
        return _td(DASH)
    level = "good" if block.get("limit") == "beyond_range" else grade(band, block["mhz"])
    return _td(_e(block["text"]).replace(" (", '<br><span class="small">(')
               .replace(")", ")</span>"), level=level)


def capture_notes(c: Dict[str, Any]) -> List[str]:
    """Plain facts a reader should know before the numbers: picture
    position, clipping, what could not be measured."""
    notes: List[str] = []
    reg = _g(c, "_meta", "registration", default={})
    if reg.get("quality_flag") not in (None, "ok"):
        notes.append(f"chart position {reg['quality_flag']}: "
                     f"{reg.get('quality_reason') or 'see picture position'}")
    raster = _g(c, "_meta", "raster")
    if raster:
        import tp_locate
        notes.extend(tp_locate.describe(raster))
    notes.extend(_g(c, "levels", "alerts", default=[]))
    notes.extend(_g(c, "levels", "headroom_notes", default=[]))
    yc = c.get("yc_separation") or {}
    if yc and not yc.get("applicable", True):
        notes.append(f"Y/C separation not applicable: {yc.get('reason') or 'not a composite source'}")
    colors = c.get("colors") or []
    if isinstance(colors, list) and colors and not any(
            p.get("status") == "ok" for p in colors):
        why = "none of the color patches is uniform"
        dots = _g(yc, "cross_luma", "flat_color_pct")
        if dots is not None and dots >= 5:
            why += (f"; subcarrier left in luma on flat color is {dots:.0f}% of range, "
                    "a dot pattern over every colored area")
        notes.append(f"color gain, hue and error not measured: {why}")
    lost = [k for k, v in (c.get("region_validity") or {}).items()
            if v.get("status") in ("out_of_frame", "contaminated")]
    if lost:
        notes.append(f"{len(lost)} chart region{'s' if len(lost) != 1 else ''} "
                     f"outside the picture and not measured")
    return notes


def glance_notes(c: Dict[str, Any]) -> List[str]:
    """The notes under a capture's at-a-glance row: capture_notes, and what
    its Y/C figures say of the decoder."""
    notes = capture_notes(c)
    guess = _g(c, "decoder_class", "label")
    kind = _g(c, "decoder_class", "decoder_class")
    if _is_svideo(c):
        notes.append("S-Video input: luma and color arrived apart"
                     + (f", yet the Y/C figures resemble a {guess}"
                        if guess and kind not in ("component", "not_applicable") else ""))
    elif guess and kind != "not_applicable":
        notes.append(f"decoder guess: {guess}")
    return notes


def ordinal_places(badness: List[Optional[float]]) -> List[Optional[int]]:
    """Each capture's place in one column, best first. Captures that tie
    share a place and the next one counts everyone ahead of it: after
    eight tied for first comes ninth. None stays None (not placed)."""
    placed = [b for b in badness if b is not None]
    return [None if b is None else 1 + sum(1 for other in placed if other < b)
            for b in badness]


def _as_shown(v: Optional[float], digits: Optional[int] = None) -> Optional[float]:
    """The value at the precision the table prints it, so that figures
    which read the same tie. Without `digits`: as _pct prints it."""
    if v is None or v != v:
        return None
    if digits is None:
        digits = 0 if abs(v) >= 10 else 1
    return round(v, digits) + 0.0           # + 0.0: no negative zero


def glance_raw(c: Dict[str, Any]) -> List[Optional[float]]:
    """One capture's at-a-glance figures as measured, not rounded, in the
    order of MEASURES. Clipping is the severity _clip_summary gives. A
    resolution point beyond the pattern's range is the end of the range
    (see beyond_range); None where there is no figure."""
    yc = c.get("yc_separation") or {}
    apart = yc.get("applicable", True)
    raw = [_g(c, "resolution", "minus_6db", "mhz"),
           _g(c, "resolution", "response_at", "4.2", "response_db"),
           _g(c, "levels", "luma", "gain_pct"), _g(c, "levels", "luma", "black_ire"),
           _clip_summary(c)[2],
           _static_cross_color(c) if apart else None,
           _g(yc, "cross_color", "moving_pct") if apart else None,
           _g(yc, "luma_loss", "worst_diagonal_db") if apart else None,
           _g(c, "levels", "chroma", "gain_pct"), _g(c, "levels", "chroma", "hue_deg"),
           _max_vector_error(c), _g(c, "chroma_resolution", "minus_3db", "mhz"),
           _g(c, "chroma_resolution", "delay", "worst_ns"),
           _g(c, "pulse_response", "summary", "ringing_pct"),
           _g(c, "vertical_resolution", "response_at", "300")]
    return [None if v is None or v != v else v for v in raw]


def beyond_range(c: Dict[str, Any]) -> Dict[str, bool]:
    """Whether each resolution point lies beyond what the chart can show."""
    at = {"luma_m6db": ("resolution", "minus_6db"), "c_m3db": ("chroma_resolution", "minus_3db")}
    return {mid: _g(c, *path, "limit") == "beyond_range" for mid, path in at.items()}


def _glance_cells(c: Dict[str, Any]) -> List[Tuple[str, Optional[float], Optional[float]]]:
    """One capture's at-a-glance figures, a (cell, sort value, badness)
    for each column. The sort value is the figure as printed, signed;
    badness is how far it is from the best possible, smaller is better,
    and None where the capture has nothing to place."""
    raw = dict(zip((m.id for m in MEASURES), glance_raw(c)))
    yc = c.get("yc_separation") or {}

    def crossing(block, band):
        if not block or block.get("mhz") is None:
            return _td(DASH), None, None
        beyond = block.get("limit") == "beyond_range"
        mhz = _as_shown(block["mhz"], 2)
        # beyond the pattern's range sorts above, and is better than, any measured point
        return (_crossing_cell(block, band), mhz + (1e-3 if beyond else 0.0),
                float("-inf") if beyond else -mhz)

    def near(v, fmt, unit, band, digits, target=0.0):
        """A figure that is best at `target`."""
        shown = _as_shown(v, digits)
        return (_td(_num(v, fmt, unit), band, v), shown,
                None if shown is None else abs(shown - target))

    def low(v, band):
        """A percentage that is best at zero."""
        shown = _as_shown(v)
        return _td(_pct(v), band, v), shown, shown

    clip_text, clip_level, clip_severity = _clip_summary(c)
    diag, v300 = raw["diag_luma"], raw["v300"]
    if yc.get("applicable", True):
        diag_shown = _as_shown(diag)
        yc_cells = [
            low(raw["cc_still"], "cross_color_pct"), low(raw["cc_moving"], "cross_color_pct"),
            (_td(_num(diag, "{:+.0f}" if diag is not None and abs(diag) >= 10
                      else "{:+.1f}", " dB"), "luma_loss_db", diag),
             diag_shown, None if diag_shown is None else abs(diag_shown))]
    else:
        yc_cells = [(_td('<span class="muted">n/a</span>', tip=yc.get("reason") or ""),
                     None, None)] * 3
    v300_shown = _as_shown(v300)
    return [
        crossing(_g(c, "resolution", "minus_6db"), "luma_minus6db_mhz"),
        near(raw["luma_4p2"], "{:+.1f}", " dB", "luma_response_4p2_db", 1),
        near(raw["luma_gain"], "{:+.1f}", "%", "luma_gain_pct", 1),
        near(raw["black"], "{:+.1f}", " IRE", "black_level_ire", 1),
        (_td(_e(clip_text), level=clip_level, cls="txt"), clip_severity, clip_severity),
        *yc_cells,
        near(raw["c_gain"], "{:+.1f}", "%", "chroma_gain_pct", 1),
        near(raw["hue"], "{:+.1f}", "\u00b0", "hue_deg", 1),
        low(raw["c_err"], "color_vector_error_pct"),
        crossing(_g(c, "chroma_resolution", "minus_3db"), "chroma_minus3db_mhz"),
        near(raw["yc_delay"], "{:+.0f}", " ns", "yc_delay_ns", 0),
        low(raw["ring"], "ringing_2t_pct"),
        (_td(_pct(v300), "vertical_response_300_pct", v300), v300_shown,
         None if v300_shown is None else abs(100.0 - v300_shown)),
    ]


class Measure(NamedTuple):
    """One at-a-glance column."""
    id: str                 # its key in the data files
    group: str              # the heading it stands under
    column: str             # its own heading
    name: str               # a name that stands on its own
    meaning: str            # what it is
    band: Optional[str]     # its band in tp_tolerances
    says_band: bool = True  # whether the heading's tip repeats the band


# In the order _glance_cells gives them
MEASURES = (
    Measure("luma_m6db", "Luma resolution", "\u22126 dB point", "luma \u22126 dB point",
            "Frequency at which luma detail has fallen to half amplitude, from the "
            "frequency wedge.", "luma_minus6db_mhz"),
    Measure("luma_4p2", "Luma resolution", "at 4.2 MHz", "luma at 4.2 MHz",
            "Luma response at 4.2 MHz (the NTSC broadcast limit, about 333 TVL).",
            "luma_response_4p2_db"),
    Measure("luma_gain", "Luma levels", "gain", "luma gain",
            "Luma gain error: negative is darker than nominal.", "luma_gain_pct"),
    Measure("black", "Luma levels", "black", "black level",
            "Black level error in IRE.", "black_level_ire"),
    Measure("clipping", "Luma levels", "clipping", "clipping",
            "Whether white, black or color is clipped or compressed in this capture.", None),
    Measure("cc_still", "Y/C separation", "cross-color, still", "cross-color, still",
            "Color created from luma detail on the still bursts, as a percentage of a 100% "
            "color.", "cross_color_pct"),
    Measure("cc_moving", "Y/C separation", "cross-color, moving", "cross-color, moving",
            "The same on the moving zone plate.", "cross_color_pct", False),
    Measure("diag_luma", "Y/C separation", "diagonal luma", "diagonal luma",
            "Luma detail kept on the diagonal bursts (lost when a comb filter takes it for "
            "color).", "luma_loss_db"),
    Measure("c_gain", "Color", "gain", "color gain",
            "Chroma gain (saturation) error.", "chroma_gain_pct"),
    Measure("hue", "Color", "hue", "hue", "Hue error in degrees.", "hue_deg"),
    Measure("c_err", "Color", "error", "color error",
            "Largest color error left after removing the gain and hue errors, as a "
            "percentage of a 100% color.", "color_vector_error_pct"),
    Measure("c_m3db", "Chroma", "\u22123 dB point", "chroma \u22123 dB point",
            "Chroma bandwidth, from the 0.5 / 1.0 / 1.5 MHz color bursts.",
            "chroma_minus3db_mhz"),
    Measure("yc_delay", "Chroma", "Y/C delay", "Y/C delay",
            "Chroma position against luma: positive is chroma late (to the right).",
            "yc_delay_ns"),
    Measure("ring", "Transient", "2T ringing", "2T ringing",
            "Ringing beside the chart's 2T grid lines, pooled (the pulse on gray when too "
            "few of them are in the picture).", "ringing_2t_pct"),
    Measure("v300", "Vertical", "300 TVL", "vertical 300 TVL",
            "Amplitude of the 300 TVL vertical burst.", "vertical_response_300_pct"),
)
GLANCE_NAMES = tuple(m.name for m in MEASURES)


def glance_places(captures: List[Dict[str, Any]]):
    """Every capture's at-a-glance figures (see _glance_cells) and, for
    each column, every capture's place in it (see ordinal_places)."""
    table = [_glance_cells(c) for c in captures]
    places = [ordinal_places([row[k][2] for row in table])
              for k in range(len(table[0]) if table else 0)]
    return table, places


def glance_rank(places: List[List[Optional[int]]], i: int) -> Optional[float]:
    """Capture i's Rank: the average of its places, over the columns it
    is placed in."""
    mine = [column[i] for column in places if column[i] is not None]
    return sum(mine) / len(mine) if mine else None


def cell_level(cell: str) -> Optional[str]:
    """The grade a table cell carries: "good", "warn", "bad" or None."""
    m = re.match(r'<td class="[^"]*\bg-(good|warn|bad)\b', cell)
    return m.group(1) if m else None


def cell_text(cell: str) -> str:
    """What a table cell reads, without its grade mark."""
    text = re.sub(r'<span class="mk[^>]*>.*?</span>', "", cell).replace("<br>", " ")
    return re.sub(r"\s+", " ", _h.unescape(re.sub(r"<[^>]+>", "", text))).strip()


BAND_WORDS = {"good": "good", "warn": "warn", "bad": "out"}      # in the data files


def glance_data(captures: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The at-a-glance table as data, best Rank first: what each measure
    is, and every capture's figures as the page prints them (`text`), as
    the page sorts them (`value`) and by band. No local path is in it."""
    import tp_locate
    clip_band = ("Clipping: good when nothing is clipped, warn when an end is compressed "
                 "or at risk, out when one is clipped")
    table, places = glance_places(captures)
    rows = []
    for i, c in enumerate(captures):
        rank = glance_rank(places, i)
        figures = {}
        for m, (cell, value, _) in zip(MEASURES, table[i]):
            text, tvl = cell_text(cell), None
            found = re.match(r"(.*) \((.*TVL)\)$", text)
            if found:
                text, tvl = found.groups()
            figures[m.id] = {"text": text,
                             "value": None if value is None else float(f"{value:.6g}"),
                             "band": BAND_WORDS.get(cell_level(cell))}
            if tvl:
                figures[m.id]["tvl"] = tvl
        stem = _stem(c)
        rows.append({"recording": capture_names.recording(stem),
                     "rank": None if rank is None else round(rank, 4),
                     "notes": " \u00b7 ".join(glance_notes(c)),
                     "position": "; ".join(tp_locate.position_notes(c.get("_meta") or {}))
                                 or "in place, whole",
                     "figures": figures})
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0.0, r["recording"]))
    return {"measures": [{"id": m.id, "group": m.group, "column": m.column,
                          "meaning": m.meaning,
                          "band": tp_tolerances.describe(m.band) if m.band else clip_band}
                         for m in MEASURES],
            "captures": rows}


def _sort_attr(cell: str, value) -> str:
    """The cell with the value its column is sorted by."""
    if value is None:
        return cell
    text = f"{value:.6g}" if isinstance(value, float) else str(value)
    return cell.replace(">", f' data-v="{_e(text)}">', 1)


RANK_TIP = ("The average of this capture's place in each column to the right: 1 for the "
            "best figure in a column, captures that tie share a place, and the next one "
            "counts everyone ahead of it (after eight tied for first comes ninth). "
            "Lower is better.")


def _breakable(name: str) -> str:
    """A name for a narrow table cell: it may wrap after an underscore
    or a hyphen, and between two long words run together
    (StandardsConverter), but not inside a setting such as pedOn."""
    return re.sub(r"([_-])(?=.)|(?<=[a-z]{4})(?=[A-Z][a-z]{3})", r"\1<wbr>", _e(name))


def _numbered_devices(captures: List[Dict[str, Any]]) -> str:
    """What the number after a device stands for, as a legend line."""
    numbered: Dict[str, str] = {}
    words = {f["processor"] for f in map(_capture_fields, captures) if f and f.get("recording")}
    if words:
        return ('<p class="legend"><b>Devices.</b> '
                + "; ".join(f"<code>{_e(w)}</code> is the "
                            f"{_e(capture_names.device_in_words(w))}" for w in sorted(words))
                + ". The settings under a device are the ones its file name gives; one that "
                  "is not named was not noted.</p>")
    for c in captures:
        f, device = _capture_fields(c), _device(c)
        if f and device and device != f["processor"]:
            numbered[device] = "_".join(f["settings"]) or "no settings named"
    if not numbered:
        return ""
    return ('<p class="legend"><b>Devices.</b> A device captured with more than one group '
            "of settings is numbered: "
            + "; ".join(f"{_e(d)} is <code>{_e(numbered[d])}</code>" for d in sorted(numbered))
            + ".</p>")


def _has_repeats(captures: List[Dict[str, Any]]) -> bool:
    import tp_pairs
    return bool(tp_pairs.repeat_pairs(captures))


def render_glance(captures: List[Dict[str, Any]]) -> str:
    groups = [(name, len(list(members)))
              for name, members in itertools.groupby(m.group for m in MEASURES)]
    cols = [(m.column, m.meaning + (" " + tp_tolerances.describe(m.band)
                                    if m.band and m.says_band else "")) for m in MEASURES]
    first = 3                                   # columns before the measurements
    last = first + len(cols)                    # the capture name
    sort = lambda kind, col: {"data-sort": kind, "data-col": col}
    head = (
        "<tr>" + _th("Device", "The processor, from the capture's file name.",
                     rowspan=2, **sort("text", 0))
        + _th("Input", "How the signal reached the processor, from the file name.",
              rowspan=2, **sort("text", 1))
        + _th("Rank", RANK_TIP, rowspan=2, **sort("num", 2))
        + "".join(f'<th colspan="{n}" class="grp">{_e(g)}</th>' for g, n in groups)
        + _th("Capture", "The name this capture goes by in every section below.",
              rowspan=2, **sort("text", last))
        + "</tr><tr>"
        + "".join(_th(_e(label), tip, **sort("num", first + k))
                  for k, (label, tip) in enumerate(cols)) + "</tr>")

    table, places = glance_places(captures)
    assert all(len(row) == len(cols) for row in table)
    bodies = []
    for i, c in enumerate(captures):
        rank = glance_rank(places, i)
        mine = rank is not None
        rank_tip = "Places: " + "; ".join(
            f"{MEASURES[k].group.lower()}, {cols[k][0]}: {places[k][i]}"
            for k in range(len(cols)) if places[k][i] is not None) if mine else ""
        name = _capture_fields(c)
        device = _device(c) or _label(c)
        link = name["link"] if name else None
        settings = (", ".join(name["settings"]) or "no settings named") if name else ""
        cells = [
            f'<th class="dev" scope="row" data-v="{_e(device.lower())}"'
            + (f' title="{_e(settings)}"' if settings else "")
            + f'><span class="key" style="background:{_color(c, i)}"></span>'
            f'{_breakable(device)}'
            + (f'<span class="small">{_e(settings)}</span>'
               if name and name.get("recording") else "") + '</th>',
            _sort_attr(_td(_e(link or DASH), cls="txt"), link.lower() if link else None),
            _sort_attr(_td(_num(rank, "{:.1f}"), cls="num rank", tip=rank_tip),
                       None if rank is None else round(rank, 4)),
            *[_sort_attr(cell, value) for cell, value, _ in table[i]],
            f'<th class="cap" scope="row" data-v="{_e(_label(c).lower())}">'
            f'{_breakable(_label(c))}</th>',
        ]
        notes = glance_notes(c)
        notes_row = (f'<tr class="notes"><td colspan="{last + 1}"><span class="notes-label">'
                     'Notes</span> ' + " \u00b7 ".join(_e(n) for n in notes)
                     + "</td></tr>") if notes else ""
        bodies.append(f"<tbody><tr>{''.join(cells)}</tr>{notes_row}</tbody>")
    legend = (
        '<p class="legend">'
        + " ".join(f'<span class="mk mk-{k}">{MARK[k]}</span> {MARK_WORD[k]}'
                   + ("," if k != "bad" else ".") for k in ("good", "warn", "bad"))
        + " The bands are listed in the appendix; hover a column heading for its"
          " meaning. Cells without a mark are facts, not grades. Everything from"
          " Y/C separation onward is measured relative to the capture's own levels,"
          " so a level error is counted once.</p>"
        + _numbered_devices(captures) +
        '<p class="legend"><b>Sorting.</b> Click a column heading to sort the table by it, '
        "highest figure first; click it again for lowest first. A capture's notes move "
        "with it.</p>"
        f'<p class="legend"><b>Rank.</b> {_e(RANK_TIP)} A figure is placed by how close '
        "it is to the best possible as printed: nearest zero for an error, highest for a "
        "resolution point, fewest ends clipped. A capture is not placed in a column it "
        "has no figure for. Every column weighs the same, so Rank does not say which "
        "differences matter for your material or which can be corrected afterward; hover "
        "a Rank to see the places it averages.</p>"
        + ('<p class="legend"><b>Small differences.</b> How far a figure moves when nothing '
           'was changed is in <a href="#repeats">section 10</a>.</p>'
           if _has_repeats(captures) else ""))
    return _section(
        "glance", None, "At a glance",
        "One row per capture, most important measurements first. Rank is a plain average "
        "of how each capture places in every column; which differences matter depends on "
        "the material and on what can be corrected afterward.",
        '<div class="scroll"><table class="data glance sortable"><thead>' + head
        + "</thead>" + "".join(bodies) + "</table></div>" + legend)


# =====================================================================
# 1. luma resolution
# =====================================================================

def _status_text(block: Optional[Dict[str, Any]]) -> str:
    status = _g(block, "status") or _g(block, "validity", "status")
    if status in (None, "ok"):
        return ""
    return {"partial": "measured on the part of the pattern that is in the picture",
            "out_of_frame": "pattern outside the picture: not measured",
            "contaminated": "pattern overlaps other content: not trusted"}.get(status, status)


RADIAL_TIP = ("On a composite decoder this is set by Y/C separation, not bandwidth: "
              "a low figure means the comb filter took tilted fine detail for color.")

RADIAL_NOTE = (
    '<p class="legend"><strong>Reading the radial wedge limit.</strong> The spokes of the '
    "star get finer toward its center. Walking in from the rim, the limit is the first ring "
    "where spoke contrast falls below half, in TV lines. It is not a second bandwidth "
    "figure and need not agree with the \u22123 and \u22126 dB points. The frequency wedge "
    "is vertical stripes, identical on every line, which a comb filter passes untouched. "
    "The spokes are tilted, and a 2D comb filter takes tilted fine detail near the color "
    "subcarrier (3.58 MHz, about 284 TV lines) for color and removes it from luma. So on a "
    "composite decoder a limit near 260 to 350 TV lines is a Y/C separation loss (section "
    "3, where the same detail appears as false color), and contrast can recover further "
    "in: a notch, not a cut-off. A decoder that keeps tilted detail on a still picture, or "
    "a source that was never composite, reads about 450, as the ideal chart itself does "
    "on this 720-pixel raster.</p>")


def render_resolution(captures: List[Dict[str, Any]]) -> str:
    freqs = ("3", "3.58", "4.2", "5")
    head = ("<tr><th rowspan='2'>Capture</th><th colspan='4' class='grp'>Response at</th>"
            "<th rowspan='2'>\u22123 dB point</th><th rowspan='2'>\u22126 dB point</th>"
            + _th("Radial wedge limit (TV lines)", RADIAL_TIP, colspan="3", **{"class": "grp"})
            + "</tr><tr>"
            + "".join(f"<th>{f} MHz</th>" for f in ("3.0", "3.58", "4.2", "5.0"))
            + _th("all round", "Finest spoke spacing still at half contrast, averaged over "
                  "the whole ring. " + RADIAL_TIP)
            + _th("horizontal", "From the top and bottom of the star, where the spokes run "
                  "near vertical: horizontal detail. " + RADIAL_TIP)
            + _th("vertical", "From the left and right of the star, where the spokes run "
                  "near horizontal: vertical detail. A comb filter leaves this largely alone.")
            + "</tr>")
    rows, footnotes = [], []
    for i, c in enumerate(captures):
        res = c.get("resolution") or {}
        cells = []
        for f in freqs:
            db = _g(res, "response_at", f, "response_db")
            band = "luma_response_4p2_db" if f == "4.2" else None
            cells.append(_td(_num(db, "{:+.1f}", " dB"), band, db))
        cells.append(_td(_e(_g(res, "minus_3db", "text") or DASH)))
        cells.append(_crossing_cell(res.get("minus_6db"), "luma_minus6db_mhz"))
        rw = c.get("radial_wedge") or {}
        for key in ("resolution_limit", "resolution_limit_horizontal",
                    "resolution_limit_vertical"):
            cells.append(_td(_num(_g(rw, key, "tvl"), "{:.0f}")))
        rows.append(f"<tr>{_name_td(c, i)}{''.join(cells)}</tr>")
        for block, what in ((res, "frequency wedge"), (rw, "radial wedge")):
            text = _status_text(block)
            if text:
                footnotes.append(f"{_e(_label(c))}: {what} {text}.")

    # the response curves, aligned by wedge row
    row_keys = sorted({tuple(p["rows"]) for c in captures
                       for p in _g(c, "resolution", "curve", default=[]) if p.get("rows")})
    datasets = []
    for i, c in enumerate(captures):
        by_rows = {tuple(p["rows"]): p for p in _g(c, "resolution", "curve", default=[])
                   if p.get("rows")}
        pts = []
        for key in row_keys:
            p = by_rows.get(key)
            pts.append({"x": round(p["mhz"], 3), "y": round(p["response_db"], 2),
                        "note": f"{p['tvl']:.0f} TVL"} if p and p.get("response_db") is not None
                       else {"x": None, "y": None})
        datasets.append(_dataset(c, i, pts))
    # a notch 50 dB deep would flatten every other curve against the top
    deep = [d["label"] for d in datasets
            if any(p["y"] is not None and p["y"] < RESPONSE_CHART_FLOOR_DB for p in d["data"])]
    chart = _chart("chart-resolution", "Luma response from the frequency wedge",
                   "Frequency (MHz)", "Response (dB)", datasets, x_unit=" MHz",
                   y_unit=" dB", ref_lines=[(-3.0, "\u22123 dB"), (-6.0, "\u22126 dB")],
                   y_min=RESPONSE_CHART_FLOOR_DB if deep else None, y_max=2.0)
    if chart and deep:
        chart += (f'<p class="legend">The chart stops at {_num(RESPONSE_CHART_FLOOR_DB, "{:.0f}")}'
                  f" dB so the \u22123 and \u22126 dB lines stay readable. "
                  f"{_e(', '.join(deep))} "
                  f"{'falls' if len(deep) == 1 else 'fall'} below it; the full curve is in "
                  "the table under the chart.</p>")

    # fixed bursts as cross-checks
    burst_rows = []
    ids = []
    for c in captures:
        for b in _g(c, "resolution", "bursts", default=[]):
            if b["id"] not in [x[0] for x in ids]:
                ids.append((b["id"], b.get("label", b["id"]), b.get("mhz"), b.get("direction")))
    for bid, label, mhz, direction in sorted(ids, key=lambda x: (x[3] != "vertical", x[2] or 0)):
        cells = []
        for c in captures:
            b = next((x for x in _g(c, "resolution", "bursts", default=[])
                      if x["id"] == bid), None)
            if not b or b.get("amplitude_pct") is None:
                cells.append(_td(DASH))
                continue
            diff = b.get("difference_pct")
            extra = (f' <span class="small">({_num(diff, "{:+.1f}")} vs wedge)</span>'
                     if diff is not None else "")
            cells.append(_td(_pct(b["amplitude_pct"]) + extra))
        burst_rows.append(f"<tr><th class='cap'>{_e(label)} "
                          f"<span class='small'>{_e(direction or '')}</span></th>"
                          + "".join(cells) + "</tr>")
    burst_head = "<tr><th>Burst</th>" + "".join(
        f"<th>{_e(_label(c))}</th>" for c in captures) + "</tr>"
    bursts = _details(
        "Fixed bursts (cross-check on the wedge)",
        '<p class="legend">Amplitude of each fixed burst as a percentage of the capture\'s '
        "black-to-white span, and the difference from the wedge at the same frequency. "
        "The diagonal bursts belong to Y/C separation: a comb filter removes them.</p>"
        + _table(burst_head, burst_rows)) if burst_rows else ""

    curve_rows = []
    for k, key in enumerate(row_keys):
        cells = "".join(_td(_num(d["data"][k]["y"], "{:+.2f}")) for d in datasets)
        mhz = next((d["data"][k]["x"] for d in datasets if d["data"][k]["x"] is not None), None)
        curve_rows.append(f"<tr><th class='cap'>{_num(mhz, '{:.2f}')}</th>{cells}</tr>")
    curve_table = _details(
        "Response curve as a table (dB)",
        _table("<tr><th>MHz</th>" + "".join(f"<th>{_e(_label(c))}</th>" for c in captures)
               + "</tr>", curve_rows)) if curve_rows else ""

    notes = "".join(f'<p class="legend">{n}</p>' for n in footnotes)
    body = (_table(head, rows) + notes + RADIAL_NOTE
            + (_series_key(captures) + chart if chart else "")
            + curve_table + bursts
            + _figures(captures, "_wedge.png", "Frequency wedge as captured (4x)", "tall")
            + _figures(captures, "_overview_radial.png", "Radial wedge as captured (4x)"))
    return _section(
        "resolution", 1, "Luma resolution",
        "How much fine luma detail survives. The frequency wedge sweeps from 1.5 to 5.5 MHz "
        "down the picture; each row is fitted with a sinusoid of its known frequency and the "
        "amplitude is given relative to the capture's own black-to-white span, so a gain "
        "error does not move the curve. 1 MHz is about 79 TV lines; 4.2 MHz (333 TVL) is "
        "the NTSC broadcast limit. A point marked &gt; lies beyond the wedge.", body)


# =====================================================================
# 2. luma levels and clipping
# =====================================================================

_VERDICT_WORD = {"none": "not clipped", "compressed": "compressed", "clipping": "clipped",
                 "at_risk": "at risk"}


def _clip_cell(block: Optional[Dict[str, Any]]) -> str:
    if not block:
        return _td(DASH, cls="txt")
    verdict = block.get("verdict") or "none"
    text = _VERDICT_WORD.get(verdict, verdict)
    detail = block.get("alert") or block.get("headroom_note")
    if detail:
        text += f'<br><span class="small">{_e(detail)}</span>'
    return _td(text, level=tp_tolerances.CLIP_GRADE.get(verdict), cls="txt")


def render_levels(captures: List[Dict[str, Any]]) -> str:
    head = ("<tr><th>Capture</th>"
            + _th("Luma gain", "Slope of the line through the seven mid-range references. "
                  "Negative: darker than nominal.")
            + _th("Black level", "Where 0% lands, in IRE from nominal black (code 64).")
            + _th("100% white lands at", "Where the fitted line puts 100% white. Above 940 "
                  "is super-white; the format can record up to 1019.")
            + _th("Linearity", "Largest departure of a mid-range reference from the fitted "
                  "line, as a percentage of the range.")
            + "<th>White</th><th>Black</th></tr>")
    rows = []
    for i, c in enumerate(captures):
        luma = _g(c, "levels", "luma", default={})
        clip = _g(c, "levels", "clipping", default={})
        gain = luma.get("gain_pct")
        black = luma.get("black_ire")
        black_text = _num(black, "{:+.1f}", " IRE")
        if luma.get("black_code") is not None:
            black_text += f' <span class="small">(code {luma["black_code"]:.0f})</span>'
        if luma.get("setup_retained"):
            black_text += '<br><span class="small">7.5 IRE setup not removed</span>'
        white = (f'code {luma["white_code"]:.0f} <span class="small">'
                 f'({luma["white_pct"]:.1f}%)</span>'
                 if luma.get("white_code") is not None else DASH)
        gain_text = _num(gain, "{:+.1f}", "%")
        if luma.get("gain_db") is not None:
            gain_text += f' <span class="small">({_num(luma["gain_db"], "{:+.2f}", " dB")})</span>'
        rows.append(
            f"<tr>{_name_td(c, i)}"
            + _td(gain_text, "luma_gain_pct", gain)
            + _td(black_text, "black_level_ire", black)
            + _td(white)
            + _td(_num(luma.get("linearity_max_pct"), "{:.1f}", "%"), "luma_linearity_pct",
                  luma.get("linearity_max_pct"))
            + _clip_cell(clip.get("white")) + _clip_cell(clip.get("black")) + "</tr>")

    # level error against source level
    ids: List[Tuple[float, str]] = []
    for c in captures:
        for p in _g(c, "levels", "points", default=[]):
            if (p["pct"], p["id"]) not in ids:
                ids.append((p["pct"], p["id"]))
    ids.sort()
    datasets = []
    for i, c in enumerate(captures):
        by_id = {p["id"]: p for p in _g(c, "levels", "points", default=[])}
        pts = []
        for pct, pid in ids:
            p = by_id.get(pid)
            ok = (p and p.get("measured_y10") is not None
                  and p.get("status") in ("ok", "partial"))
            pts.append({"x": pct, "y": round((p["measured_y10"] - p["ideal_y10"]) / 8.76, 2),
                        "note": pid.replace("_", " ").lower()} if ok else {"x": pct, "y": None})
        datasets.append(_dataset(c, i, pts))
    chart = _chart("chart-levels", "Level error by source level",
                   "Source level (% of black to white)",
                   "Error (% of range)", datasets, x_unit="%", y_unit="%",
                   ref_lines=[(0.0, "nominal")], markers=True)
    point_rows = []
    for k, (pct, pid) in enumerate(ids):
        cells = "".join(_td(_num(d["data"][k]["y"], "{:+.1f}", "%")) for d in datasets)
        point_rows.append(f"<tr><th class='cap'>{_e(pid.replace('_', ' ').lower())} "
                          f"<span class='small'>{pct:g}%</span></th>{cells}</tr>")
    points = _details(
        "Reference points as a table (error, % of range)",
        _table("<tr><th>Reference</th>" + "".join(f"<th>{_e(_label(c))}</th>"
                                                  for c in captures) + "</tr>",
               point_rows)) if point_rows else ""
    # swatches: each source level on the chart against as delivered
    levels = sorted({pct for pct, _ in ids})
    sw_rows = []
    for i, c in enumerate(captures):
        cells = []
        for pct in levels:
            ps = [p for p in _g(c, "levels", "points", default=[])
                  if p["pct"] == pct and p.get("measured_y10") is not None
                  and p.get("status") in ("ok", "partial")]
            if not ps:
                cells.append(_td('<span class="muted">not measured</span>', cls="txt"))
                continue
            ideal = sum(p["ideal_y10"] for p in ps) / len(ps)
            got = sum(p["measured_y10"] for p in ps) / len(ps)
            cells.append(
                '<td class="sw"><span class="swatch" title="chart" style="background:'
                f'{_css_rgb([ideal, 512, 512])}"></span><span class="swatch" '
                f'title="as delivered" style="background:{_css_rgb([got, 512, 512])}"></span>'
                f'<div class="small">{_num((got - ideal) / 8.76, "{:+.1f}", "%")}</div></td>')
        sw_rows.append(f"<tr>{_name_td(c, i)}{''.join(cells)}</tr>")
    swatches = ""
    if levels:
        names = {0.0: "black", 100.0: "white"}
        swatches = (
            "<h3>The level references</h3>"
            '<p class="legend">Left swatch: the chart. Right swatch: as delivered. The '
            "figure is the error as a percentage of the black-to-white range. A screen "
            "shows nothing below black or above white, so an error beyond either end "
            "shows in the figure only.</p>"
            + _table("<tr><th>Capture</th>"
                     + "".join(f"<th>{pct:g}%{' ' + names[pct] if pct in names else ''}</th>"
                               for pct in levels) + "</tr>", sw_rows, "data swatches"))
    pluge = _figures(captures, "_overview_levels.png",
                     "PLUGE as captured (3x): white, gray and black cells", "strip")
    if pluge:
        pluge += ('<p class="legend">The white cell is a 100% square on a 94% surround, the '
                  "black cell a 0% square on a 7.5% surround. A square that cannot be told "
                  "from its surround is an end that has been clipped.</p>")
    body = (_table(head, rows)
            + '<p class="legend">A level error is only partly correctable: gain and offset can '
              "be undone afterward, but whatever was pushed past the end of the range in "
              "the direction of the error is gone. <b>Clipped</b> is what this capture shows; "
              "a headroom note says what an ideal full-range source would lose at this gain "
              "even though this chart did not reach it.</p>"
            + swatches + pluge
            + (_series_key(captures) + chart if chart else "") + points)
    return _section(
        "levels", 2, "Luma levels and clipping",
        "Brightness as delivered. A straight line is fitted through seven mid-range "
        "references (gray steps, PLUGE gray, background); black and white references are "
        "left out of the fit so that they can show clipping. The chart plots each "
        "reference's error: a sloping line is a gain error, a raised or lowered line an "
        "offset, and an end that bends back toward the nominal line is being clipped.",
        body)


# =====================================================================
# 3. Y/C separation
# =====================================================================

def render_yc(captures: List[Dict[str, Any]]) -> str:
    if not any(c.get("yc_separation") for c in captures):
        return ""
    head = ("<tr><th rowspan='2'>Capture</th>"
            "<th colspan='5' class='grp'>Cross-color (% of a 100% color)</th>"
            "<th colspan='4' class='grp'>Luma kept near the subcarrier</th>"
            "<th colspan='2' class='grp'>Subcarrier left in luma (% of range)</th></tr><tr>"
            + _th("diagonal bursts", "Still pattern, diagonal detail near the subcarrier: "
                  "what a line comb mistakes for color.")
            + _th("vertical bursts", "Still pattern, vertical stripes near 3.58 MHz: a comb "
                  "separates these; a notch filter does not.")
            + _th("radial wedge", "Still pattern, all orientations.")
            + _th("moving zone plate", "Moving pattern: a frame comb cannot use the "
                  "previous frame here.")
            + _th("noise floor", "Chroma on plain gray in the same capture.")
            + "<th>300 TVL diagonal</th><th>400 TVL diagonal</th><th>3.58 MHz burst</th>"
            + _th("wedge notch", "Depth of any dip in the wedge response between 3.2 and "
                  "4.0 MHz.")
            + _th("flat color", "Dot crawl inside flat saturated color.")
            + _th("color edges", "Hanging dots on the lines beside a horizontal color edge.")
            + "</tr>")
    rows, notes = [], []
    for i, c in enumerate(captures):
        yc = c.get("yc_separation") or {}
        graded = bool(yc.get("applicable", True))
        xc, loss, xl = (yc.get(k) or {} for k in ("cross_color", "luma_loss", "cross_luma"))

        def cell(v, band, fmt=None):
            text = _pct(v) if fmt is None else _num(v, fmt, " dB")
            return _td(text, band if graded else None, v)
        zone = xc.get("zone_plate") or {}
        moving = xc.get("moving_pct")
        moving_cell = cell(moving, "cross_color_pct")
        if moving is None and zone:
            why = ("zone plate not found" if zone.get("status") == "not_found"
                   else "zone plate not moving" if zone.get("moving") is False
                   else "not measured")
            moving_cell = _td(f'<span class="muted">{why}</span>', cls="txt")
        rows.append(
            f"<tr>{_name_td(c, i)}"
            + cell(xc.get("static_diagonal_pct"), "cross_color_pct")
            + cell(xc.get("static_vertical_pct"), "cross_color_pct")
            + cell(xc.get("radial_wedge_pct"), "cross_color_pct")
            + moving_cell
            + _td(_pct(xc.get("floor_pct")))
            + cell(loss.get("diagonal_300tvl_db"), "luma_loss_db", "{:+.1f}")
            + cell(loss.get("diagonal_400tvl_db"), "luma_loss_db", "{:+.1f}")
            + cell(loss.get("burst_3p58_db"), "luma_loss_db", "{:+.1f}")
            + _td(_num(loss.get("notch_depth_db"), "{:.1f}", " dB"))
            + cell(xl.get("flat_color_pct"), "cross_luma_pct")
            + cell(xl.get("hanging_dots_pct"), "cross_luma_pct")
            + "</tr>")
        if not graded:
            notes.append(f"{_e(_label(c))}: not graded ({_e(yc.get('reason') or 'not a composite source')}).")
    crops = "".join(_figures(captures, suffix, caption, "burst") for suffix, caption in (
        ("_overview_burst_300TVL.png", "300 TVL diagonal burst as captured (4x): gray stripes "
                                       "on the chart"),
        ("_overview_burst_400TVL.png", "400 TVL diagonal burst as captured (4x)"),
        ("_overview_burst_3p58.png", "3.58 MHz vertical-stripe burst as captured (4x)")))
    body = (_table(head, rows) + "".join(f'<p class="legend">{n}</p>' for n in notes) + crops)
    return _section(
        "yc", 3, "Y/C separation",
        "A composite decoder has to split one signal back into luma and color, and every "
        "method leaves a signature. <b>Cross-color</b> is color appearing where the chart "
        "has only black-and-white detail (rainbows). <b>Luma kept</b> shows the same detail "
        "missing from luma. <b>Subcarrier left in luma</b> is dot crawl and hanging dots. "
        "Still and moving patterns are separate because a frame comb is clean on a still "
        "picture and falls back to something simpler where the picture moves.", body)


# =====================================================================
# 4. color accuracy
# =====================================================================

def _css_rgb(yuv) -> str:
    y = (yuv[0] - 64.0) / 876.0
    cb = (yuv[1] - 512.0) / 896.0
    cr = (yuv[2] - 512.0) / 896.0
    rgb = (y + 1.402 * cr, y - 0.344136 * cb - 0.714136 * cr, y + 1.772 * cb)
    return "rgb(" + ",".join(str(int(round(255 * min(1.0, max(0.0, v))))) for v in rgb) + ")"


_MATRIX_WORD = {"rec601": "Rec. 601 (as expected)",
                "conv_601_to_709": "fits a 601-to-709 conversion better",
                "conv_709_to_601": "fits a 709-to-601 conversion better"}


def render_color(captures: List[Dict[str, Any]]) -> str:
    head = ("<tr><th>Capture</th>"
            + _th("Chroma gain", "Saturation error fitted over the six 75% colors. "
                  "Clipped color components are left out of the fit.")
            + _th("Hue", "Rotation of the colors as a whole.")
            + _th("Error after correction", "Largest and mean color error once the luma "
                  "and chroma gain, offset and hue errors are removed, as a percentage of "
                  "a 100% color: what a proc amp could not fix.")
            + "<th>Chroma clipping</th>"
            + _th("Saturation linearity", "Largest departure of the 33 / 67 / 100% "
                  "saturation steps from a straight line.")
            + _th("Hue shift with saturation", "Change of hue across the saturation steps "
                  "(differential phase).")
            + _th("Matrix", "Which color matrix the measured colors fit best.")
            + "</tr>")
    rows = []
    for i, c in enumerate(captures):
        chroma = _g(c, "levels", "chroma", default={})
        errs = [x["vector_error_pct"] for x in _g(c, "levels", "colors_normalized", default=[])
                if x.get("vector_error_pct") is not None]
        verr = max(errs) if errs else None
        err_text = _pct(verr)
        if errs:
            err_text += f' <span class="small">(mean {sum(errs) / len(errs):.1f}%)</span>'
        gain = chroma.get("gain_pct")
        gain_text = _num(gain, "{:+.1f}", "%")
        if chroma.get("gain_db") is not None:
            gain_text += f' <span class="small">({_num(chroma["gain_db"], "{:+.2f}", " dB")})</span>'
        stair = _g(c, "chroma_staircase", "summary", default={})
        matrix = _g(c, "levels", "matrix", "best")
        rows.append(
            f"<tr>{_name_td(c, i)}"
            + _td(gain_text, "chroma_gain_pct", gain)
            + _td(_num(chroma.get("hue_deg"), "{:+.1f}", "\u00b0"), "hue_deg",
                  chroma.get("hue_deg"))
            + _td(err_text, "color_vector_error_pct", verr)
            + _clip_cell(_g(c, "levels", "clipping", "chroma"))
            + _td(_num(stair.get("max_step_deviation_pct"), "{:.1f}", "%"))
            + _td(_num(stair.get("differential_phase_deg"), "{:.1f}", "\u00b0"))
            + _td(_e(_MATRIX_WORD.get(matrix, matrix or DASH)), cls="txt",
                  level=None if matrix in (None, "rec601") else "warn")
            + "</tr>")

    # swatches: ideal against as delivered
    names: List[str] = []
    for c in captures:
        for col in c.get("colors") or []:
            if col["id"] not in names:
                names.append(col["id"])
    sw_rows = []
    for i, c in enumerate(captures):
        by_id = {col["id"]: col for col in c.get("colors") or []}
        norm = {x["id"]: x for x in _g(c, "levels", "colors_normalized", default=[])}
        cells = []
        for name in names:
            col = by_id.get(name)
            if not col or not col.get("measured_yuv10") or col.get("status") not in ("ok", "partial"):
                why = "; ".join(col.get("reasons") or []) if col else ""
                cells.append(_td('<span class="muted">not measured</span>', cls="txt", tip=why))
                continue
            err = _g(norm, name, "vector_error_pct")
            sat = col.get("sat_pct_vs_ideal")
            cells.append(
                '<td class="sw"><span class="swatch" title="chart" style="background:'
                f'{_css_rgb(col["ideal_yuv10"])}"></span><span class="swatch" '
                f'title="as delivered" style="background:{_css_rgb(col["measured_yuv10"])}">'
                f'</span><div class="small">saturation {_num(sat, "{:.0f}", "%")}'
                f'<br>after correction {_pct(err)}</div></td>')
        sw_rows.append(f"<tr>{_name_td(c, i)}{''.join(cells)}</tr>")
    swatches = ""
    if names:
        swatches = (
            "<h3>The six 75% colors</h3>"
            '<p class="legend">Left swatch: the chart. Right swatch: as delivered, level '
            "errors included. Saturation is relative to the chart; the last figure is the "
            "error that remains after the gain, offset and hue errors are removed.</p>"
            + _table("<tr><th>Capture</th>" + "".join(f"<th>{_e(n)}</th>" for n in names)
                     + "</tr>", sw_rows, "data swatches"))
    return _section(
        "color", 4, "Color accuracy",
        "Saturation and hue from the color patches at both ends of the top row. Gain and "
        "hue errors are visible but mostly correctable; clipped color is not, and the "
        "error after correction shows what is left once the simple errors are taken out.",
        _table(head, rows) + swatches)


# =====================================================================
# 5. chroma resolution and Y/C timing
# =====================================================================

def render_chroma_resolution(captures: List[Dict[str, Any]]) -> str:
    if not any(c.get("chroma_resolution") for c in captures):
        return ""
    head = ("<tr><th rowspan='2'>Capture</th><th colspan='3' class='grp'>Chroma response</th>"
            "<th rowspan='2'>\u22123 dB point</th>"
            "<th colspan='2' class='grp'>Y/C delay</th></tr><tr>"
            "<th>0.5 MHz</th><th>1.0 MHz</th><th>1.5 MHz</th>"
            + _th("red/cyan", "From the 1.0 and 1.5 MHz bursts, which alternate red and "
                  "cyan (mostly Cr). Positive: chroma late, to the right of luma.")
            + _th("blue/yellow", "From the 0.5 MHz burst, which alternates blue and yellow "
                  "(mostly Cb). One burst of about two cycles: less certain than red/cyan.")
            + "</tr>")
    rows, notes = [], []
    for i, c in enumerate(captures):
        cr = c.get("chroma_resolution") or {}
        bursts = cr.get("bursts") or []
        cells = []
        for k in range(3):
            b = bursts[k] if k < len(bursts) else {}
            text = _num(b.get("chroma_db"), "{:+.1f}", " dB")
            if b.get("chroma_pct") is not None:
                text += f' <span class="small">({b["chroma_pct"]:.0f}%)</span>'
            cells.append(_td(text))
        delay = cr.get("delay") or {}
        rows.append(
            f"<tr>{_name_td(c, i)}{''.join(cells)}"
            + _crossing_cell(cr.get("minus_3db"), "chroma_minus3db_mhz")
            + _td(_num(delay.get("red_cyan_ns"), "{:+.0f}", " ns"), "yc_delay_ns",
                  delay.get("red_cyan_ns"))
            + _td(_num(delay.get("blue_yellow_ns"), "{:+.0f}", " ns"), "yc_delay_ns",
                  delay.get("blue_yellow_ns"))
            + "</tr>")
        text = _status_text(cr)
        if text:
            notes.append(f"{_e(_label(c))}: color bursts {text}.")
    return _section(
        "chroma", 5, "Chroma resolution and Y/C timing",
        "The color bursts in the bottom row alternate between two colors at 0.5, 1.0 and "
        "1.5 MHz, luma and chroma in step. A sinusoid is fitted to luma and to chroma: the "
        "chroma amplitude, against what the capture's own chroma gain predicts, is the "
        "chroma response; the phase between the two is the Y/C delay. One pixel is 74 ns. "
        "A delay that differs between the two color pairs points to separate Cb and Cr "
        "paths, as on a component connection.",
        _table(head, rows) + "".join(f'<p class="legend">{n}</p>' for n in notes)
        + _figures(captures, "_overview_chroma_bursts.png",
                   "Color bursts as captured (3x): 0.5, 1.0 and 1.5 MHz", "strip"))


# =====================================================================
# 6. transient response
# =====================================================================

_PULSES = (("PULSE_WOG", "white on gray"), ("PULSE_WOB", "white on black"),
           ("PULSE_BOW", "black on white"))


def _pulse(c, pid) -> Optional[Dict[str, Any]]:
    return next((r for r in _g(c, "pulse_response", "regions", default=[])
                 if r.get("id") == pid), None)


def _pulse_profile(r: Dict[str, Any], half: int = 12) -> Optional[List[Optional[float]]]:
    """Pulse profile as a percentage of its own height, centered on the
    peak, `half` samples either side."""
    prof = r.get("profile")
    base, peak = r.get("background_y10"), r.get("peak_y10")
    if not prof or base is None or peak is None or abs(peak - base) < 1.0:
        return None
    norm = [(v - base) / (peak - base) * 100.0 for v in prof]
    k = max(range(len(norm)), key=lambda j: norm[j])
    return [round(norm[j], 1) if 0 <= j < len(norm) else None
            for j in range(k - half, k + half + 1)]


def render_transient(captures: List[Dict[str, Any]]) -> str:
    if not any(c.get("pulse_response") for c in captures):
        return ""
    ring_tip = ("The furthest the level swings past the background, to the opposite side "
                "from the line, within 3 to 8 pixels of it; as a percentage of the line's "
                "depth, pooled over the grid lines. ")
    trail_tip = ("What is left 5 to 16 pixels from the line (RMS, as a percentage of the "
                 "line's depth): a smear, or a long weak ripple. ")
    head = ("<tr><th rowspan='2'>Capture</th>"
            "<th colspan='3' class='grp'>2T pulse width at half height</th>"
            + _th("Ringing beside the grid lines",
                  ring_tip + tp_tolerances.describe("ringing_2t_pct"),
                  colspan="2", **{"class": "grp"})
            + _th("Trail beside the grid lines", trail_tip, colspan="2", **{"class": "grp"})
            + "<th colspan='2' class='grp'>Pulse on gray</th>"
            + _th("Undershoot below black", "The dip below black beside the white-on-black "
                  "pulse, as a percentage of the pulse height and relative to the "
                  "capture's own black. A path that clips at black removes it.",
                  rowspan="2") + "</tr><tr>"
            + "".join(f"<th>{_e(name)}</th>" for _, name in _PULSES)
            + _th("before", ring_tip + "Before: to the left of the line.")
            + _th("after", ring_tip + "After: to the right of the line.")
            + _th("before", trail_tip + "Before: to the left of the line.")
            + _th("after", trail_tip + "After: to the right of the line.")
            + _th("ringing", "The same ringing measure on the one pulse on gray.")
            + _th("echo", "Largest disturbance 15 to 25 pixels from the pulse.")
            + "</tr>")
    rows, footnotes = [], []
    for i, c in enumerate(captures):
        cells = []
        for pid, _ in _PULSES:
            r = _pulse(c, pid) or {}
            cells.append(_td(_num(r.get("fwhm_ns"), "{:.0f}", " ns")))
        grid = _g(c, "pulse_response", "grid_lines", default={})
        for key in ("ringing_before_pct", "ringing_after_pct"):
            cells.append(_td(_pct(grid.get(key)), "ringing_2t_pct", grid.get(key)))
        for key in ("trail_before_pct", "trail_after_pct"):
            cells.append(_td(_num(grid.get(key), "{:.2f}", "%")))
        if c.get("pulse_response") and grid.get("status") != "ok":
            footnotes.append(f"{_e(_label(c))}: too few grid lines are in the picture; "
                             "the pulse on gray gives the ringing figure.")
        wog = _pulse(c, "PULSE_WOG") or {}
        summary = _g(c, "pulse_response", "summary", default={})
        clipper = summary.get("black_clipper_present")
        under = _pct(summary.get("wob_undershoot_pct"))
        if clipper is not None:
            under += (' <span class="small">('
                      + ("removed: black clipper" if clipper else "kept") + ")</span>")
        rows.append(
            f"<tr>{_name_td(c, i)}{''.join(cells)}"
            + _td(_pct(wog.get("ringing_pct")), "ringing_2t_pct", wog.get("ringing_pct"))
            + _td(_pct(wog.get("echo_pct")))
            + _td(under, level="warn" if clipper else None)
            + "</tr>")

    # the pooled grid line, magnified so that the base of the line fills the chart
    half = 12
    datasets = []
    for i, c in enumerate(captures):
        prof = _g(c, "pulse_response", "grid_lines", "profile_pct")
        mid = (len(prof) - 1) // 2 if prof else 0
        pts = [{"x": round(d * NS_PER_PX),
                "y": round(prof[mid + d], 2) if prof and 0 <= mid + d < len(prof) else None}
               for d in range(-half, half + 1)]
        datasets.append(_dataset(c, i, pts))
    grid_chart = _chart("chart-grid-line", "Grid line, pooled, foot of the line magnified",
                        "Time from the center of the line (ns)", "Level (% of line depth)",
                        datasets, x_unit=" ns", y_unit="%", y_digits=2,
                        ref_lines=[(0.0, "")], y_min=-3.0, y_max=6.0,
                        markers=True)
    charts = []
    half = 8
    for pid, name in _PULSES:
        datasets = []
        for i, c in enumerate(captures):
            r = _pulse(c, pid)
            prof = _pulse_profile(r, half) if r else None
            pts = [{"x": round((j - half) * NS_PER_PX), "y": prof[j] if prof else None}
                   for j in range(2 * half + 1)]
            datasets.append(_dataset(c, i, pts))
        charts.append(_chart(f"chart-pulse-{pid.lower()}", f"2T pulse, {name}",
                             "Time from the peak (ns)", "Level (% of pulse height)",
                             datasets, x_unit=" ns", y_unit="%", y_digits=0,
                             ref_lines=[(0.0, ""), (100.0, "")], cls="third",
                             y_min=-20.0, y_max=110.0, markers=True))
    charts = [x for x in charts if x]
    chart_html = (_series_key(captures) + grid_chart
                  + ('<div class="chart-row">' + "".join(charts) + "</div>" if charts else "")
                  ) if charts or grid_chart else ""
    notes = "".join(f'<p class="legend">{n}</p>' for n in footnotes)
    legend = (
        '<p class="legend">A 2T line never crosses its own background: beside it the level '
        "only returns to the background, and a line that is merely wide is not ringing. "
        "Ringing does cross it, which is what the two ringing columns measure. The first "
        "chart below shows the foot of the pooled line: the line itself rises to 100%, off "
        "the top of the chart, 0% is the background, and anything below 0% is ringing. "
        "These lines carry almost "
        "nothing above 4 MHz, so they do not provoke ringing at the very top of the band; the "
        "ripple some captures show beside the bottom of the frequency wedge (section 1) is of "
        "that kind and is not measured here.</p>")
    return _section(
        "transient", 6, "Transient response",
        "The chart's grid lines and its three pulse cells are narrow (2T) pulses. Their "
        "width shows how sharp an edge stays; ringing beside them is the mark of sharpening "
        "or of a steep filter. Ringing is measured on the grid lines, pooled over several, "
        "because neither side of a grid line can be clipped. Each pulse profile is drawn as "
        "a percentage of its own height and lined up on its highest sample, so an offset of "
        "half a sample between captures means nothing.",
        _table(head, rows) + notes + legend
        + _figures(captures, "_overview_pulses.png",
                   "2T pulses as captured (3x): on gray, on black, on white", "strip")
        + chart_html)


# =====================================================================
# 7. vertical resolution
# =====================================================================

def render_vertical(captures: List[Dict[str, Any]]) -> str:
    if not any(c.get("vertical_resolution") for c in captures):
        return ""
    head = ("<tr><th rowspan='2'>Capture</th>"
            "<th colspan='3' class='grp'>Vertical burst amplitude</th>"
            + _th("Radial wedge, vertical limit", "From the left and right of the star.",
                  rowspan="2") + "</tr>"
            "<tr><th>100 TVL</th><th>200 TVL</th><th>300 TVL</th></tr>")
    rows, notes = [], []
    for i, c in enumerate(captures):
        vr = c.get("vertical_resolution") or {}
        cells = []
        for tvl in ("100", "200", "300"):
            v = _g(vr, "response_at", tvl)
            cells.append(_td(_pct(v), "vertical_response_300_pct" if tvl == "300" else None, v))
        rows.append(f"<tr>{_name_td(c, i)}{''.join(cells)}"
                    + _td(_num(_g(c, "radial_wedge", "resolution_limit_vertical", "tvl"),
                               "{:.0f}", " TVL")) + "</tr>")
        text = _status_text(vr)
        if text:
            notes.append(f"{_e(_label(c))}: vertical bursts {text}.")
    return _section(
        "vertical", 7, "Vertical resolution",
        "Three bursts of near-horizontal stripes at 100, 200 and 300 TV lines, as a "
        "percentage of the capture's black-to-white span. Line doublers, scalers and "
        "field-based processing show up here; a plain capture should pass all three.",
        _table(head, rows) + "".join(f'<p class="legend">{n}</p>' for n in notes)
        + _figures(captures, "_overview_vertical.png",
                   "Vertical bursts as captured (3x): 100, 200 and 300 TV lines", "strip"))


# =====================================================================
# 8. picture position and active area
# =====================================================================

def _lines_lost(raster: Dict[str, Any], edge: str) -> str:
    n = _g(raster, "lines_lost", edge, default=0)
    if not n:
        return "0"
    parts = []
    for key, word in (("lines_off_raster", "off-raster"), ("lines_blanked", "blanked"),
                      ("lines_other_content", "other content")):
        k = _g(raster, key, edge, default=0)
        if k:
            parts.append(f"{k} {word}")
    return f'{n} <span class="small">({", ".join(parts)})</span>' if parts else str(n)


def render_position(captures: List[Dict[str, Any]]) -> str:
    head = ("<tr><th rowspan='2'>Capture</th><th rowspan='2'>Raster</th>"
            + _th("Vertical position", "Whole lines the chart sits above or below its "
                  "nominal place in a 486-line frame.", rowspan="2")
            + _th("Horizontal position", "Sub-pixel shift of the chart, and the same in "
                  "nanoseconds.", rowspan="2")
            + _th("Horizontal scale", "Width of the chart against nominal.", rowspan="2")
            + "<th colspan='4' class='grp'>Chart lost at each edge</th>"
            + _th("Circle", "Width to height of the chart's circle against a true circle "
                  "at this pixel shape.", rowspan="2")
            + _th("Located", "Whether the chart was found with confidence, and whether "
                  "the independent landmark fit agrees.", rowspan="2")
            + "</tr><tr><th>top (lines)</th><th>bottom (lines)</th><th>left (px)</th>"
              "<th>right (px)</th></tr>")
    rows, lost_rows = [], []
    for i, c in enumerate(captures):
        meta = c.get("_meta") or {}
        raster = meta.get("raster") or {}
        reg = meta.get("registration") or {}
        size = meta.get("raster_in") or raster.get("raster") or []
        off = raster.get("row_offset")
        if off is None:
            vert = DASH
        elif size and size[1] != 486:
            vert = f'chart rows {raster.get("chart_rows_visible", ["?", "?"])[0]} to ' \
                   f'{raster.get("chart_rows_visible", ["?", "?"])[1]}'
        elif off == 0:
            vert = "nominal"
        else:
            vert = f"{abs(off)} line{'s' if abs(off) != 1 else ''} {'low' if off > 0 else 'high'}"
        if raster.get("field_parity_swapped") and size and size[1] == 486:
            vert += '<br><span class="small">odd shift: field parity reversed</span>'
        sx = raster.get("shift_x_px")
        horiz = (f'{_num(sx, "{:+.2f}", " px")} <span class="small">'
                 f'({_num(raster.get("shift_x_ns"), "{:+.0f}", " ns")})</span>'
                 if sx is not None else DASH)
        scale = raster.get("scale_x")
        circ = _g(c, "geometry", "derived", "summary", "circle", "displayed_circularity")
        located = _e(reg.get("quality_flag") or DASH)
        check = reg.get("landmark_check") or {}
        if check.get("available"):
            located += (' <span class="small">(landmarks '
                        + ("agree" if check.get("agrees") else "disagree")
                        + f', {check.get("max_disagreement_px", 0):.1f} px)</span>')
        rows.append(
            f"<tr>{_name_td(c, i)}"
            + _td("\u00d7".join(str(v) for v in size) if size else DASH, cls="txt")
            + _td(vert, cls="txt") + _td(horiz)
            + _td(_num((scale - 1.0) * 100.0, "{:+.2f}", "%") if scale else DASH)
            + _td(_lines_lost(raster, "top")) + _td(_lines_lost(raster, "bottom"))
            + _td(str(_g(raster, "px_lost", "left", default=0)))
            + _td(str(_g(raster, "px_lost", "right", default=0)))
            + _td(_num(circ, "{:.3f}"))
            + _td(located, cls="txt",
                  level=None if reg.get("quality_flag") in (None, "ok") else "warn")
            + "</tr>")
        affected = [(rid, v) for rid, v in (c.get("region_validity") or {}).items()
                    if v.get("status") not in (None, "ok")]
        if affected:
            items = "".join(
                f"<li><b>{_e(rid)}</b>: {_e(v['status'].replace('_', ' '))}"
                + (f" ({_e('; '.join(v.get('reasons') or []))})" if v.get("reasons") else "")
                + "</li>" for rid, v in affected)
            lost_rows.append(f"<h4>{_e(_label(c))}</h4><ul class='legend'>{items}</ul>")
    regions = _details(
        "Chart regions not wholly in the picture",
        '<p class="legend">A partial region is measured on the part that is picture; a '
        "region outside the picture is not measured and is left out of its section.</p>"
        + "".join(lost_rows)) if lost_rows else ""
    return _section(
        "position", 8, "Picture position and active area",
        "Where the chart sits in the frame and how much of it arrived. These are facts "
        "about the capture, not quality grades: every other section is measured on the "
        "picture that is present, at the position found here. Lines are <i>off-raster</i> "
        "when the frame simply does not contain them, <i>blanked</i> when the frame has "
        "them but they are black, and <i>other content</i> when something else (such as "
        "closed-caption data or head-switching noise) occupies them.",
        _table(head, rows) + regions
        + _details("Fiducial marks as captured",
                   _figures(captures, "_fiducials.png", "Corner triangles, center cross and "
                            "circle crossings", "wide")))


# =====================================================================
# 9. decoder guess
# =====================================================================

def render_decoder(captures: List[Dict[str, Any]]) -> str:
    if not any(c.get("decoder_class") for c in captures):
        return ""
    order = ("notch", "comb_2d", "comb_3d", "component")
    names = {"notch": "notch", "comb_2d": "2D comb", "comb_3d": "3D comb",
             "component": "component"}
    head = ("<tr><th rowspan='2'>Capture</th><th rowspan='2'>Guess</th>"
            "<th rowspan='2'>Why</th>"
            "<th colspan='4' class='grp'>How well each type fits (0 to 1)</th></tr><tr>"
            + "".join(f"<th>{names[k]}</th>" for k in order) + "</tr>")
    rows = []
    for i, c in enumerate(captures):
        dc = c.get("decoder_class") or {}
        cands = _g(dc, "evidence", "candidate_confidences", default={})
        best = dc.get("decoder_class")
        cells = "".join(
            _td(("<b>" if k == best else "") + _num(cands.get(k), "{:.2f}")
                + ("</b>" if k == best else "")) for k in order)
        label, detail = dc.get("label") or DASH, dc.get("detail") or ""
        if _is_svideo(c):
            # nothing was separated: say what the figures look like, not what the decoder is
            if best in ("component", "not_applicable", None):
                label, detail = "none needed (S-Video)", "no sign of Y/C separation"
            else:
                detail = (f"S-Video input, yet the figures resemble a {label}: "
                          f"{detail}" if detail else
                          f"S-Video input, yet the figures resemble a {label}")
                label = "none needed (S-Video)"
        rows.append(f"<tr>{_name_td(c, i)}" + _td(_e(label), cls="txt")
                    + _td(_e(detail), cls="txt") + cells + "</tr>")
    return _section(
        "decoder", 9, "Decoder guess",
        "What kind of Y/C separation the measurements in section 3 point to. This is an "
        "inference, offered for orientation: each candidate is scored by how many of its "
        "expected signatures are present, and none is reported when no candidate fits "
        "better than half. A capture whose file name says the signal arrived as S-Video "
        "had nothing to separate; if its figures still resemble a comb filter, the "
        "processor filtered luma that needed no filtering.", _table(head, rows))


# =====================================================================
# appendix
# =====================================================================

def render_sampling(captures: List[Dict[str, Any]]) -> str:
    panels = []
    for c in captures:
        url = _sidecar(c, "_overlay.png")
        if not url:
            continue
        panels.append(
            f"<div class='diag-panel'><h4>{_e(_label(c))} "
            f"<span class='diag-zoom-readout'></span></h4>"
            f"<div class='diag-zoom-container' tabindex='0'>"
            f"<img class='diag-img' src='{url}' draggable='false' "
            f"alt='Sampling windows on {_e(_label(c))}'/>"
            f"<div class='diag-coord-readout'>(\u2013, \u2013)</div></div></div>")
    if not panels:
        return ""
    return (
        "<h3>Where each measurement was taken</h3>"
        '<p class="legend">Each capture on the chart canvas with the sample windows drawn '
        "at the positions used. A window that straddles two patches would explain an odd "
        "figure above. Hover an image and use the mouse wheel to zoom, drag to pan, "
        "<kbd>R</kbd> to reset.</p>"
        '<ul class="legend"><li>Level patches: outlined by status (complete, partial, '
        "outside the picture).</li><li>Green: luma level references.</li>"
        "<li>White box: the valid picture, when edges are missing.</li>"
        "<li>Magenta crosses: grid landmarks; green crosses: fiducial marks.</li></ul>"
        + "".join(panels))


def render_bands() -> str:
    rows = []
    for key, b in tp_tolerances.BANDS.items():
        kind = {"abs": "within \u00b1", "upper": "at most ", "lower": "at least "}[b["kind"]]
        unit = b["unit"] if b["unit"] == "%" else " " + b["unit"]
        rows.append(
            f"<tr><th class='cap'>{_e(b['label'])}</th>"
            + _td(kind + _num(b["good"], "{:g}", _e(unit)), cls="txt")
            + _td(kind + _num(b["warn"], "{:g}", _e(unit)), cls="txt")
            + _td(_e(b["source"]), cls="txt") + "</tr>")
    return ("<h3>Tolerance bands</h3>"
            '<p class="legend">The bands only decide the mark beside a figure. Those with a '
            "source come from references; the rest are proposals, kept in one table "
            "(<code>tp_tolerances.py</code>) so that they can be tuned.</p>"
            + _table("<tr><th>Quantity</th><th>Good</th><th>Warning</th><th>Source</th></tr>",
                     rows))


def _name_fields(c: Dict[str, Any]) -> List[str]:
    """Source, link, processor, settings and output for the Sources table."""
    f = _capture_fields(c)
    if not f:
        return [DASH] * 5
    return [f["source"] or DASH, f["link"], _device(c),
            ", ".join(f["settings"]) or DASH, f["output"] or DASH]


def _name_problems(captures: List[Dict[str, Any]]) -> str:
    stems = [_stem(c) for c in captures]
    problems = check_capture_names(stems)
    if any(capture_names.parse(stem) for stem in stems):
        if not problems:
            return ('<p class="legend"><b>File names.</b> Every name follows the naming '
                    "standard, and every recording is here once.</p>")
        return ('<p class="legend"><b>File names.</b> These do not follow the naming '
                'standard, or name a recording twice:</p><ul class="legend">'
                + "".join(f"<li>{_e(p)}</li>" for p in problems) + "</ul>")
    if not problems:
        return ('<p class="legend"><b>File names.</b> Every name follows the convention '
                "and every device, settings and output has one composite and one "
                "S-Video capture.</p>")
    return ('<p class="legend"><b>File names.</b> Names should follow '
            "<code>tpgSw2_link_device_settings_output</code>, one composite and one "
            "S-Video capture for each device, settings and output. These do not:</p>"
            '<ul class="legend">' + "".join(
                f"<li>{_e(p).replace('_', '_<wbr>')}</li>" for p in problems) + "</ul>")


def render_sources(captures: List[Dict[str, Any]], check_names: bool = False) -> str:
    rows = []
    for i, c in enumerate(captures):
        meta = c.get("_meta") or {}
        size = meta.get("raster_in") or []
        rows.append(
            f"<tr>{_name_td(c, i)}"
            + "".join(_td(_e(v), cls="txt") for v in _name_fields(c))
            + _td(_e(os.path.basename(meta.get("capture") or "")).replace("_", "_<wbr>"),
                  cls="txt")
            + _td("\u00d7".join(str(v) for v in size) if size else DASH, cls="txt")
            + _td(_e(meta.get("codec_name") or DASH), cls="txt")
            + _td(_e({"standard": "analog chart", "dvd": "DVD version of the chart"}.get(
                meta.get("chart_variant"), meta.get("chart_variant") or DASH)), cls="txt")
            + _td(f'{meta.get("frame_index", DASH)} '
                  f'<span class="small">(+{max(0, (meta.get("frames_read") or 1) - 1)} '
                  f'following)</span>', cls="txt")
            + _td(_e(os.path.basename(c.get("_source_json_path") or "") or DASH), cls="txt")
            + "</tr>")
    convention = ("content_player_cable_device-settings_version" if any(
        (_capture_fields(c) or {}).get("recording") for c in captures)
        else "source_link_processor_settings_output")
    return ("<h3>Sources</h3>"
            '<p class="legend">The first five columns are read from the file name, where '
            f"it follows <code>{convention}</code>: what produced "
            "the chart signal, how it reached the processor, the processor and its "
            "settings, and how the processor's output was captured.</p>"
            + (_name_problems(captures) if check_names else "")
            + _table("<tr><th>Capture</th><th>Signal source</th><th>Link</th>"
                     "<th>Processor</th><th>Settings</th><th>Output</th>"
                     "<th>File</th><th>Raster</th><th>Codec</th>"
                     "<th>Chart</th><th>Frame</th><th>Measurement file</th></tr>", rows))


def render_appendix(captures: List[Dict[str, Any]], check_names: bool = False) -> str:
    return ('<section id="appendix"><h2>Appendix</h2>'
            + render_sources(captures, check_names)
            + render_bands() + render_sampling(captures) + "</section>")


def render_measures() -> str:
    """The last appendix: what each unit in the report means, with one
    row of pictures drawn from the ideal chart."""
    import tp_explain
    try:
        pictures = tp_explain.figures()
    except Exception:                   # the text still stands without them
        pictures = {}
    parts = []
    for entry in tp_explain.EXPLAINERS:
        figs = "".join(
            f'<figure class="explain"><img src="{url}" alt="{_e(label)}">'
            f"<figcaption>{_e(label)}</figcaption></figure>"
            for label, url in pictures.get(entry["id"], []))
        row = (f'<div class="figs"><div class="figs-title">{_e(entry["caption"])}</div>'
               f'<div class="figs-row">{figs}</div></div>') if figs else ""
        parts.append(f'<h3 id="measure-{entry["id"]}">{_e(entry["title"])}</h3>'
                     + "".join(f'<p class="legend">{t}</p>' for t in entry["text"]) + row)
    return ('<section id="measures"><h2>Appendix: reading the measures</h2>'
            '<p class="intro">What the units in this report mean. Each picture row is '
            "drawn from the ideal chart, with a known amount of the thing being measured "
            "applied to it.</p>" + "".join(parts) + "</section>")


# =====================================================================
# page
# =====================================================================

_CSS = """
:root {
  --bg: #181a1f; --surface: #1d2026; --surface-2: #21252b; --line: #2a2e36;
  --text: #d8dde6; --text-strong: #ffffff; --text-2: #b8c0cc; --muted: #8a929f;
  --good: #0aac23; --warn: #fbb315; --bad: #dc3c3d;
}
* { box-sizing: border-box; }
body { background: var(--bg); color: var(--text); margin: 24px auto; padding: 0 24px;
  max-width: 1500px; font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { color: var(--text-strong); font-size: 24px; margin: 0 0 4px; }
h2 { color: var(--text-strong); font-size: 19px; border-bottom: 1px solid var(--line);
  padding-bottom: 4px; margin: 36px 0 8px; }
h3 { color: var(--text-strong); font-size: 15px; margin: 22px 0 6px; }
h4 { color: var(--text-strong); font-size: 13px; margin: 12px 0 4px; }
p.sub { color: var(--text-2); margin: 0 0 12px; max-width: 95ch; }
p.intro { color: var(--text-2); max-width: 110ch; margin: 6px 0 12px; }
p.legend, ul.legend { font-size: 12.5px; color: var(--text-2); max-width: 110ch; }
ul.legend { margin: 6px 0 12px 18px; padding: 0; }
nav.toc { font-size: 13px; color: var(--muted); margin: 0 0 8px; }
nav.toc a { color: var(--text-2); margin-right: 14px; white-space: nowrap; }
a { color: #6aabf1; }
.scroll { overflow-x: auto; }
.scroll.fits { overflow-x: visible; }
.scroll.fits thead th { position: sticky; z-index: 2; box-shadow: 0 1px 0 var(--line); }
table.data { border-collapse: collapse; margin: 10px 0; font-variant-numeric: tabular-nums; }
table.data th, table.data td { border: 1px solid var(--line); padding: 5px 9px;
  vertical-align: top; }
table.data thead th { background: var(--surface-2); color: var(--text-strong);
  font-weight: 600; font-size: 12.5px; text-align: center; }
table.data thead th[title] { text-decoration: underline dotted var(--muted);
  text-underline-offset: 3px; cursor: help; }
table.data thead th.grp { font-size: 11.5px; letter-spacing: .04em; text-transform: uppercase;
  color: var(--text-2); }
table.data th.cap { text-align: left; font-weight: 600; color: var(--text-strong);
  background: var(--surface); min-width: 22ch; overflow-wrap: break-word;
  position: relative; padding-left: 26px; }
table.data th.cap .key { position: absolute; left: 9px; top: 0.85em; margin: 0; }
table.data th.dev { text-align: left; font-weight: 600; color: var(--text-strong);
  background: var(--surface); white-space: nowrap; }
table.data td.rank { font-weight: 600; color: var(--text-strong); cursor: help; }
table.sortable thead th[data-col] { cursor: pointer; user-select: none; }
table.sortable thead th[data-col]:hover { color: var(--text-strong); }
table.sortable thead th[aria-sort]::after { font-size: 9px; margin-left: 3px;
  vertical-align: 1px; text-decoration: none; display: inline-block; }
table.sortable thead th[aria-sort="descending"]::after { content: "▼"; }
table.sortable thead th[aria-sort="ascending"]::after { content: "▲"; }
table.glance th, table.glance td { padding-left: 5px; padding-right: 5px; }
table.glance th.cap { padding-left: 5px; min-width: 13ch; font-weight: 400;
  font-size: 12.5px; color: var(--text-2); }
table.glance th.dev { white-space: normal; position: relative; padding-left: 21px; }
table.glance th.dev .small { display: block; }
table.pairs th, table.pairs td { padding-left: 5px; padding-right: 5px; }
table.pairs th.cap { padding-left: 9px; }
table.pairs th.cap .small { display: block; }
table.glance th.dev .key { position: absolute; left: 5px; top: 0.85em; margin: 0; }
table.data td.num { text-align: right; white-space: nowrap; }
table.data td.txt { text-align: left; max-width: 34ch; overflow-wrap: break-word; }
table.data td.g-good { background: rgba(10,172,35,0.09); }
table.data td.g-warn { background: rgba(251,179,21,0.11); }
table.data td.g-bad  { background: rgba(220,60,61,0.16); }
table.glance tr.notes td { font-size: 12.5px; color: var(--text-2); background: var(--surface);
  border-top: none; padding: 4px 9px 8px; }
.notes-label { color: var(--muted); font-size: 11px; letter-spacing: .06em;
  text-transform: uppercase; margin-right: 4px; }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 7px; }
.mk { font-size: 11px; font-weight: 700; }
.mk-good { color: var(--good); } .mk-warn { color: var(--warn); } .mk-bad { color: var(--bad); }
.small { font-size: 11.5px; color: var(--text-2); font-weight: 400; }
.muted { color: var(--muted); }
details { margin: 10px 0; }
details > summary { cursor: pointer; color: var(--text-2); font-size: 13px; }
figure { margin: 0; }
figure.chart { background: var(--surface); border: 1px solid var(--line); border-radius: 6px;
  padding: 10px 12px 6px; margin: 8px 0 12px; max-width: 1000px; }
figure.chart figcaption { font-size: 13px; color: var(--text-strong); font-weight: 600;
  margin-bottom: 4px; }
.canvas-wrap { position: relative; height: 340px; }
.chart-row { display: flex; flex-wrap: wrap; gap: 12px; }
figure.chart.third { flex: 1 1 320px; max-width: 480px; }
figure.chart.third .canvas-wrap { height: 250px; }
.series-key { display: flex; flex-wrap: wrap; gap: 4px 18px; font-size: 12.5px;
  color: var(--text-2); margin: 14px 0 4px; }
.series-key .hint { color: var(--muted); }
.series-key .stroke { display: inline-block; width: 18px; height: 3px; border-radius: 2px;
  vertical-align: middle; margin-right: 6px; }
.figs { margin: 14px 0; }
.figs-title { font-size: 13px; font-weight: 600; color: var(--text-strong); margin-bottom: 6px; }
.figs-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-start; }
.figs-row figure { background: var(--surface); border: 1px solid var(--line); padding: 6px; }
.figs-row img { display: block; image-rendering: pixelated; max-width: 100%; height: auto; }
/* Crops of fine stripes are shown at their own size: a pixelated image
   scaled by a fraction draws a pattern that is not in the capture. The
   two that are scaled down are smoothed instead. */
.figs-row figure.explain { width: min-content; }
.figs-row figure.explain img { max-width: none; }
.figs-row figure.explain figcaption { white-space: normal; }
.figs-row figure.tall img { max-height: 520px; width: auto; image-rendering: auto; }
.figs-row figure.wide img { max-width: 720px; image-rendering: auto; }
.figs-hint { font-size: 12px; color: var(--muted); margin: -2px 0 8px; max-width: 110ch; }
.figs-row img.swap, .figs-row figure.swap-all { cursor: pointer; }
.figs-row figure.diff { border-color: var(--warn); }
.figs-row figure.diff figcaption::after { content: " · difference"; color: var(--warn); }
.figs-row figure.ideal { border-style: dashed; }
.figs-row figure.ideal figcaption { font-style: italic; }
.figs-row figcaption { font-size: 11.5px; color: var(--text-2); margin-top: 4px;
  max-width: 220px; overflow-wrap: anywhere; }
td.sw { text-align: center; }
.swatch { display: inline-block; width: 30px; height: 30px; border: 1px solid var(--line); }
.swatch + .swatch { margin-left: -1px; }
.diag-panel { margin: 14px 0; padding: 8px; background: var(--surface);
  border: 1px solid var(--line); }
.diag-zoom-readout { font-size: 11px; color: var(--muted); font-weight: 400; margin-left: 6px; }
.diag-zoom-container { position: relative; overflow: hidden; cursor: grab; outline: none;
  border: 1px solid var(--line); background: #000; width: 720px; height: 540px;
  max-width: 100%; }
.diag-zoom-container:focus { outline: 1px solid var(--good); }
.diag-img { display: block; max-width: none; transform-origin: 0 0;
  image-rendering: pixelated; user-select: none; -webkit-user-drag: none; }
.diag-coord-readout { position: absolute; top: 4px; right: 4px; background: rgba(0,0,0,0.75);
  color: #fff; padding: 2px 8px; font-family: monospace; font-size: 12px;
  pointer-events: none; border-radius: 3px; }
kbd { background: var(--line); padding: 1px 6px; border-radius: 3px; font-family: monospace;
  font-size: 11px; }
code { font-size: 12px; color: var(--text-2); }
p.nochart { font-size: 12.5px; color: var(--muted); }
"""

_CHART_JS = r"""
(function () {
  var charts = __CHARTS__;
  var css = getComputedStyle(document.documentElement);
  var ink = css.getPropertyValue('--text-2').trim() || '#b8c0cc';
  var muted = css.getPropertyValue('--muted').trim() || '#8a929f';
  var grid = css.getPropertyValue('--line').trim() || '#2a2e36';
  var surface = css.getPropertyValue('--surface').trim() || '#1d2026';
  if (typeof Chart === 'undefined') {
    charts.forEach(function (cfg) {
      var el = document.getElementById(cfg.id);
      if (!el) return;
      var p = document.createElement('p');
      p.className = 'nochart';
      p.textContent = 'Chart not drawn (Chart.js could not be loaded); the tables carry the same figures.';
      el.parentNode.replaceWith(p);
    });
    return;
  }
  var crosshair = {
    id: 'crosshair',
    afterDatasetsDraw: function (chart) {
      var active = chart.tooltip && chart.tooltip.getActiveElements();
      if (!active || !active.length) return;
      var x = active[0].element.x, area = chart.chartArea, c = chart.ctx;
      c.save(); c.strokeStyle = muted; c.lineWidth = 1; c.setLineDash([3, 3]);
      c.beginPath(); c.moveTo(x, area.top); c.lineTo(x, area.bottom); c.stroke(); c.restore();
    }
  };
  var refLines = {
    id: 'refLines',
    beforeDatasetsDraw: function (chart) {
      var lines = chart.options.plugins.refLines || [];
      var area = chart.chartArea, c = chart.ctx, y = chart.scales.y;
      lines.forEach(function (l) {
        var py = y.getPixelForValue(l.y);
        if (py < area.top || py > area.bottom) return;
        c.save(); c.strokeStyle = muted; c.lineWidth = 1; c.setLineDash([6, 4]);
        c.beginPath(); c.moveTo(area.left, py); c.lineTo(area.right, py); c.stroke();
        if (l.label) {
          c.fillStyle = muted; c.font = '11px system-ui, sans-serif';
          c.textAlign = 'right'; c.fillText(l.label, area.right - 4, py - 4);
        }
        c.restore();
      });
    }
  };
  function fmt(v, digits) {
    return (v < 0 ? '\u2212' : '') + Math.abs(v).toFixed(digits);
  }
  // With more captures than colors a line is named by pointing at it.
  // Lines that run together cannot be told apart by eye, so the tooltip
  // names every line that passes within a few pixels of the pointer, and
  // those are drawn heavier; with none that close, the nearest one.
  var REACH_PX = 7;
  Chart.Interaction.modes.under = function (chart, e, options, useFinalPosition) {
    var modes = Chart.Interaction.modes;
    var column = modes.index(chart, e, { axis: 'x', intersect: false }, useFinalPosition);
    var y = Chart.helpers.getRelativePosition(e, chart).y;
    var near = column.filter(function (item) {
      return !item.element.skip && Math.abs(item.element.y - y) <= REACH_PX;
    });
    if (near.length) return near;
    return modes.nearest(chart, e, { axis: 'xy', intersect: false }, useFinalPosition);
  };
  function pointAt(event, active, chart) {
    var at = active.map(function (a) { return a.datasetIndex; }).sort().join(',');
    if (chart.$pointed === at) return;
    chart.$pointed = at;
    var on = {};
    active.forEach(function (a) { on[a.datasetIndex] = true; });
    chart.data.datasets.forEach(function (d, k) {
      d.borderWidth = on[k] ? 3 : 1.25;
      d.order = on[k] ? 0 : 1;
    });
    chart.update('none');
  }
  charts.forEach(function (cfg) {
    var el = document.getElementById(cfg.id);
    if (!el) return;
    var many = cfg.datasets.some(function (d) { return d.many; });
    new Chart(el, {
      type: 'line',
      data: {
        datasets: cfg.datasets.map(function (d) {
          return {
            label: d.label, data: d.data, borderColor: d.color, backgroundColor: d.color,
            borderWidth: many ? 1.25 : 2, order: 1,
            pointRadius: cfg.markers ? (many ? 2.5 : 4) : 0, pointBorderColor: surface,
            pointBorderWidth: many ? 1 : 2,
            pointHoverRadius: 4, pointHitRadius: 12, tension: 0, spanGaps: false
          };
        })
      },
      options: {
        parsing: false, responsive: true, maintainAspectRatio: false, animation: false,
        interaction: many ? { mode: 'under' } : { mode: 'index', intersect: false },
        onHover: many ? pointAt : undefined,
        scales: {
          x: { type: 'linear',
               title: { display: true, text: cfg.xTitle, color: ink },
               ticks: { color: muted }, grid: { color: grid }, border: { color: grid } },
          y: { title: { display: true, text: cfg.yTitle, color: ink },
               min: cfg.yMin === null ? undefined : cfg.yMin,
               max: cfg.yMax === null ? undefined : cfg.yMax,
               suggestedMin: cfg.yLow === null ? undefined : cfg.yLow,
               suggestedMax: cfg.yHigh === null ? undefined : cfg.yHigh,
               ticks: { color: muted }, grid: { color: grid }, border: { color: grid } }
        },
        plugins: {
          legend: { display: false },
          refLines: cfg.refLines,
          tooltip: {
            filter: function (item) { return item.raw && item.raw.y !== null; },
            itemSort: function (a, b) { return b.raw.y - a.raw.y; },
            callbacks: {
              title: function (items) {
                if (!items.length) return '';
                var raw = items[0].raw;
                return raw.x + cfg.xUnit + (raw.note ? ' (' + raw.note + ')' : '');
              },
              label: function (item) {
                return ' ' + fmt(item.raw.y, cfg.yDigits) + cfg.yUnit + '  ' + item.dataset.label;
              }
            }
          }
        }
      },
      plugins: [crosshair, refLines]
    });
  });
})();
"""

# A long table keeps its headings in view while the page scrolls. That
# only works when the table is not in a sideways-scrolling box, so the
# box is given up wherever the table fits the page.
_HEAD_JS = r"""
(function () {
  function fit() {
    document.querySelectorAll('.scroll').forEach(function (box) {
      var table = box.querySelector('table');
      if (!table || !table.tHead) return;
      box.classList.remove('fits');
      var fits = table.scrollWidth <= box.clientWidth + 1;
      box.classList.toggle('fits', fits);
      var top = 0;
      Array.prototype.forEach.call(table.tHead.rows, function (row) {
        Array.prototype.forEach.call(row.cells, function (th) {
          th.style.top = fits ? top + 'px' : '';
        });
        top += row.getBoundingClientRect().height;
      });
    });
  }
  fit();
  window.addEventListener('resize', fit);
})();
"""

# Click a heading of a sortable table to order its captures by that
# column. Each capture is a <tbody>, so its notes row travels with it.
# Numbers go highest first, then lowest first; text A to Z, then Z to A.
# A capture with nothing in the column stays at the bottom either way.
_SORT_JS = r"""
(function () {
  document.querySelectorAll('table.sortable').forEach(function (table) {
    var heads = Array.prototype.slice.call(table.querySelectorAll('thead th[data-col]'));
    heads.forEach(function (th) {
      th.tabIndex = 0;
      function sort() {
        var col = +th.getAttribute('data-col');
        var text = th.getAttribute('data-sort') === 'text';
        var first = text ? 'ascending' : 'descending';
        var dir = th.getAttribute('aria-sort') === first
          ? (text ? 'descending' : 'ascending') : first;
        heads.forEach(function (h) { h.removeAttribute('aria-sort'); });
        th.setAttribute('aria-sort', dir);
        var sign = dir === 'ascending' ? 1 : -1;
        var keyed = Array.prototype.map.call(table.tBodies, function (body, i) {
          var cell = body.rows[0].cells[col];
          var v = cell ? cell.getAttribute('data-v') : null;
          if (v !== null && !text) { v = parseFloat(v); if (isNaN(v)) v = null; }
          return { body: body, i: i, v: v };
        });
        keyed.sort(function (a, b) {
          if (a.v === null || b.v === null) {
            return ((a.v === null) - (b.v === null)) || (a.i - b.i);
          }
          if (a.v < b.v) return -sign;
          if (a.v > b.v) return sign;
          return a.i - b.i;
        });
        keyed.forEach(function (k) { table.appendChild(k.body); });
      }
      th.addEventListener('click', sort);
      th.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); sort(); }
      });
    });
  });
})();
"""

# Click a capture's crop to swap it for its difference from the ideal
# chart and back; click the ideal to switch every capture in its row.
_SWAP_JS = r"""
(function () {
  function flip(img) {
    var other = img.getAttribute('data-other');
    img.setAttribute('data-other', img.getAttribute('src'));
    img.setAttribute('src', other);
    var on = img.parentNode.classList.toggle('diff');
    img.setAttribute('aria-pressed', on ? 'true' : 'false');
  }
  function act(target) {
    if (!target || !target.closest) return false;
    var img = target.closest('img.swap');
    if (img) { flip(img); return true; }
    var ideal = target.closest('figure.swap-all');
    if (!ideal) return false;
    var row = ideal.parentNode;
    var on = !row.classList.contains('all-diff');
    row.classList.toggle('all-diff', on);
    Array.prototype.forEach.call(row.querySelectorAll('img.swap'), function (each) {
      if (each.parentNode.classList.contains('diff') !== on) flip(each);
    });
    return true;
  }
  document.addEventListener('click', function (e) { act(e.target); });
  document.addEventListener('keydown', function (e) {
    if ((e.key === 'Enter' || e.key === ' ') && act(e.target)) e.preventDefault();
  });
})();
"""

_ZOOM_JS = r'''
(function() {
    function initZoom(container) {
        var img = container.querySelector('.diag-img');
        var readout = container.parentElement.querySelector('.diag-zoom-readout');
        var coordReadout = container.querySelector('.diag-coord-readout');
        var scale = 1, tx = 0, ty = 0;
        var panning = false, lastX = 0, lastY = 0;
        function apply() {
            img.style.transform = 'translate(' + tx + 'px, ' + ty + 'px) scale(' + scale + ')';
            if (readout) readout.textContent = '[zoom ' + scale.toFixed(2) + 'x]';
        }
        function reset() { scale = 1; tx = 0; ty = 0; apply(); }
        function updateCoord(e) {
            if (!coordReadout) return;
            var rect = container.getBoundingClientRect();
            var mx = e.clientX - rect.left;
            var my = e.clientY - rect.top;
            // Inverse of: container_x = image_x * scale + tx
            var imgX = (mx - tx) / scale;
            var imgY = (my - ty) / scale;
            if (imgX >= 0 && imgX < img.naturalWidth && imgY >= 0 && imgY < img.naturalHeight) {
                coordReadout.textContent = '(' + Math.round(imgX) + ', ' + Math.round(imgY) + ')';
            } else {
                coordReadout.textContent = '(–, –)';
            }
        }
        container.addEventListener('wheel', function(e) {
            e.preventDefault();
            var rect = container.getBoundingClientRect();
            var mx = e.clientX - rect.left;
            var my = e.clientY - rect.top;
            var oldScale = scale;
            var factor = e.deltaY < 0 ? 1.25 : 1.0 / 1.25;
            scale = Math.max(0.25, Math.min(40, scale * factor));
            tx = mx - (mx - tx) * (scale / oldScale);
            ty = my - (my - ty) * (scale / oldScale);
            apply();
        }, { passive: false });
        container.addEventListener('mousedown', function(e) {
            panning = true; lastX = e.clientX; lastY = e.clientY;
            container.style.cursor = 'grabbing';
            container.focus();
            e.preventDefault();
        });
        window.addEventListener('mousemove', function(e) {
            if (panning) {
                tx += e.clientX - lastX;
                ty += e.clientY - lastY;
                lastX = e.clientX; lastY = e.clientY;
                apply();
            }
        });
        container.addEventListener('mousemove', updateCoord);
        container.addEventListener('mouseleave', function() {
            if (coordReadout) coordReadout.textContent = '(–, –)';
        });
        window.addEventListener('mouseup', function() {
            if (panning) { panning = false; container.style.cursor = 'grab'; }
        });
        container.addEventListener('mouseenter', function() { container.focus(); });
        container.addEventListener('keydown', function(e) {
            if (e.key === 'r' || e.key === 'R') { reset(); e.preventDefault(); }
        });
        // Double-click toggles zoom: identity <-> 4x at cursor.
        container.addEventListener('dblclick', function(e) {
            var rect = container.getBoundingClientRect();
            var mx = e.clientX - rect.left;
            var my = e.clientY - rect.top;
            if (scale > 1.05) {
                reset();
            } else {
                var oldScale = scale;
                scale = 4;
                tx = mx - (mx - tx) * (scale / oldScale);
                ty = my - (my - ty) * (scale / oldScale);
                apply();
            }
        });
        apply();
    }
    document.querySelectorAll('.diag-zoom-container').forEach(initZoom);
})();
'''


_SECTIONS = [("glance", "At a glance"), ("resolution", "1 Luma resolution"),
             ("levels", "2 Levels and clipping"), ("yc", "3 Y/C separation"),
             ("color", "4 Color"), ("chroma", "5 Chroma resolution, Y/C timing"),
             ("transient", "6 Transient response"), ("vertical", "7 Vertical resolution"),
             ("position", "8 Picture position"), ("decoder", "9 Decoder guess"),
             ("repeats", "10 Repeat captures"), ("settings", "11 One setting at a time"),
             ("source", "12 The source"),
             ("appendix", "Appendix"), ("measures", "Reading the measures")]


def render_page(captures: List[Dict[str, Any]], check_names: bool = False,
                frames: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> str:
    """The whole report. Raises SchemaError for a capture measured by an
    older tp_measure. `check_names` lists, with the sources, the file
    names that break the naming convention or lack a partner. `frames`
    holds measurements of the same captures at other frames (see
    tp_pairs.load_frames)."""
    import tp_pairs
    for c in captures:
        check_schema(c, c.get("_source_json_path"))
    captures = [dict(c) for c in captures]
    for c, label, device in zip(captures, capture_labels(captures), device_names(captures)):
        c["_label"], c["_device"] = label, device
    assign_series(captures)
    del _CHARTS[:]
    body = "".join(part for part in (
        render_glance(captures), render_resolution(captures), render_levels(captures),
        render_yc(captures), render_color(captures), render_chroma_resolution(captures),
        render_transient(captures), render_vertical(captures), render_position(captures),
        render_decoder(captures), tp_pairs.render(captures, frames),
        render_appendix(captures, check_names), render_measures()))
    present = [(sid, name) for sid, name in _SECTIONS if f'<section id="{sid}">' in body]
    toc = " ".join(f'<a href="#{sid}">{_e(name)}</a>' for sid, name in present)
    n = len(captures)
    title = (f"Snell &amp; Wilcox chart comparison: {n} capture{'s' if n != 1 else ''}")
    charts_json = json.dumps(_CHARTS).replace("<", "\\u003c")     # inert inside <script>
    del _CHARTS[:]
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>{_CSS}</style>
</head><body>
<h1>{title}</h1>
<p class="sub">Each capture is compared with the Snell &amp; Wilcox Test Chart #2 (NTSC) it
was fed. Sections run from the most important measurement to the least; picture position is
reported as fact and does not count against a capture.</p>
<nav class="toc">{toc}</nav>
{body}
<script>{_CHART_JS.replace("__CHARTS__", charts_json)}</script>
<script>{_ZOOM_JS}</script>
<script>{_HEAD_JS}</script>
<script>{_SORT_JS}</script>
<script>{_SWAP_JS}</script>
</body></html>
"""


def _main():
    import argparse
    import sys
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("inputs", nargs="+", help="per-capture JSON files from tp_measure")
    p.add_argument("--output", required=True, help="output HTML path")
    p.add_argument("--check-names", action="store_true",
                   help="list the capture file names that break the naming convention "
                        "or lack a composite or S-Video partner, here and in the report")
    p.add_argument("--frames", metavar="DIR",
                   help="folder with measurements of the same captures at other frames, "
                        "<recording>_f<frame>.json, for how far a figure moves by itself")
    args = p.parse_args()
    import tp_pairs
    try:
        captures = [load_capture(path) for path in args.inputs]
        frames = tp_pairs.load_frames(args.frames, captures) if args.frames else None
    except SchemaError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    if args.check_names:
        for problem in check_capture_names([_stem(c) for c in captures]):
            print(f"file name: {problem}")
    with open(args.output, "w") as f:
        f.write(render_page(captures, check_names=args.check_names, frames=frames))
    print(f"wrote {args.output} ({len(captures)} captures)")


if __name__ == "__main__":
    _main()
