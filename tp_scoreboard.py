#!/usr/bin/env python3
"""Scoreboard of Snell & Wilcox chart captures: one table, best Rank first.

A one-page summary of the measurements tp_compare reports in full. Each
capture is one row: its device, input and Rank, the measurements it is
best in, how many it is among the three best values in, the ones in the
warning band and outside both bands, and where its picture sits.

The figures, grades and Rank are tp_compare's at-a-glance ones, so the
two pages always agree.

Usage:
    python tp_scoreboard.py REPORT_DIR
    python tp_scoreboard.py a_stage2.json b_stage2.json --output scoreboard.html

    REPORT_DIR          A directory of per-capture JSON files from tp_measure
                        (what tp_report.py writes); the page is written
                        there as scoreboard.html unless --output says otherwise
"""

import glob
import html
import os
import re
from typing import Any, Dict, List, Optional

import tp_compare as tc
import tp_locate

TOP = 3         # "among the best" means one of this many best values
RANK_TIP = ("The average of this capture's place in each at-a-glance measurement of the "
            "full report: 1 for the best figure, captures that tie share a place, and the "
            "next one counts everyone ahead of it (after eight tied for first comes "
            "ninth). Lower is better.")
_ORDINAL = {1: "best", 2: "second best", 3: "third best"}


def value_places(badness: List[Optional[float]]) -> List[Optional[int]]:
    """Each capture's place in one column counted in values, not in
    captures: every capture with the best value is 1, every capture with
    the next value is 2, however many share each. None stays None."""
    values = sorted({b for b in badness if b is not None})
    return [None if b is None else values.index(b) + 1 for b in badness]


def _shown(cell: str) -> str:
    """What a table cell reads, without its grade mark."""
    text = re.sub(r'<span class="mk[^>]*>.*?</span>', "", cell).replace("<br>", " ")
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", text))).strip()


def position_notes(c: Dict[str, Any]) -> List[str]:
    """Where the picture sits and what of the chart is missing, as plain
    phrases; empty when it is in place and whole."""
    meta = c.get("_meta") or {}
    raster = meta.get("raster")
    notes = list(tp_locate.describe(raster)) if raster else []
    size = meta.get("raster_in") or (raster or {}).get("raster")
    if size and tuple(size) != (720, 486):
        notes.insert(0, f"{size[0]}\u00d7{size[1]} frame")
    if raster and raster.get("field_parity_swapped") and size and size[1] == 486:
        notes.append("field parity reversed")
    flag = (meta.get("registration") or {}).get("quality_flag")
    if flag not in (None, "ok"):
        notes.append(f"position found with less confidence ({flag})")
    return notes


def prepare(captures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The captures named as tp_compare names them."""
    for c in captures:
        tc.check_schema(c, c.get("_source_json_path"))
    captures = [dict(c) for c in captures]
    for c, label, device in zip(captures, tc.capture_labels(captures),
                                tc.device_names(captures)):
        c["_label"], c["_device"] = label, device
    return captures


def scoreboard_rows(captures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per capture, best Rank first. `captures` as from prepare().

    best:   [(metric, alone)] it has the best value in; `alone` when no
            other capture shares that value
    top:    {metric: place} for the metrics where its value is one of
            the TOP best values
    warn, bad: [(metric, figure as printed)] by grade
    """
    table, places = tc.glance_places(captures)
    names = tc.GLANCE_NAMES
    by_value = [value_places([row[k][2] for row in table]) for k in range(len(names))]
    rows = []
    for i, c in enumerate(captures):
        fields = tc._capture_fields(c)
        row = {"capture": tc._label(c), "device": tc._device(c) or tc._label(c),
               "link": fields["link"] if fields else None,
               "settings": ("_".join(fields["settings"]) if fields else ""),
               "numbered": bool(fields) and tc._device(c) != fields["processor"],
               "rank": tc.glance_rank(places, i), "best": [], "top": {},
               "warn": [], "bad": [], "position": position_notes(c)}
        for k, name in enumerate(names):
            place = by_value[k][i]
            if place is not None and place <= TOP:
                row["top"][name] = place
            if place == 1:
                row["best"].append((name, by_value[k].count(1) == 1))
            level = tc.cell_level(table[i][k][0])
            if level in ("warn", "bad"):
                row[level].append((name, _shown(table[i][k][0])))
        rows.append(row)
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0.0,
                             r["device"].lower(), (r["link"] or "").lower()))
    return rows


def shared_best(captures: List[Dict[str, Any]]) -> List[int]:
    """For each at-a-glance metric, how many captures have its best value."""
    table, _ = tc.glance_places(captures)
    return [value_places([row[k][2] for row in table]).count(1)
            for k in range(len(tc.GLANCE_NAMES))]


_CSS = """
table.score { width: 100%; }
table.score td.txt { max-width: none; }
table.score td.place { color: var(--muted); }
table.score td.rank { cursor: default; }
table.score th.dev { white-space: normal; }
table.score th.dev .small { display: block; }
table.score thead th.nowrap { white-space: nowrap; }
table.score b { color: var(--text-strong); font-weight: 600; }
table.score .fig { color: var(--text-2); white-space: nowrap; }
table.score td.count { cursor: help; }
"""

_SEP = ' <span class="muted">\u00b7</span> '


def _items(pairs, level: Optional[str] = None) -> str:
    """A cell listing metrics with their figures."""
    if not pairs:
        return tc._td(f'<span class="muted">{tc.DASH}</span>', cls="txt")
    # what is clipped names the measurement by itself: "white clipped"
    body = _SEP.join(tc._e(figure) if name == "clipping" else
                     f'{tc._e(name)} <span class="fig">{tc._e(figure)}</span>'
                     for name, figure in pairs)
    return tc._td(body, level=level, cls="txt").replace(
        ">", f' data-v="{len(pairs)}">', 1)


def render_table(captures: List[Dict[str, Any]]) -> str:
    rows = scoreboard_rows(captures)
    sort = lambda kind, col: {"data-sort": kind, "data-col": col}
    head = ("<tr>"
            + tc._th("#", "Order by Rank, best first.", **sort("num", 0))
            + tc._th("Device", "The processor, from the capture's file name. A device "
                     "captured with more than one group of settings is numbered, with "
                     "the settings beneath.", **sort("text", 1))
            + tc._th("Input", "How the signal reached the processor.", **sort("text", 2))
            + tc._th("Rank", RANK_TIP, **sort("num", 3))
            + tc._th("Best in", "Measurements in which this capture has the best value "
                     "of all the captures, or shares it. In bold: no other capture has "
                     "that value.", **sort("num", 4))
            + tc._th(f"In the top {TOP}", f"How many of the {len(tc.GLANCE_NAMES)} "
                     f"measurements this capture has one of the {TOP} best values in. "
                     "Captures with the same value share a place, so all the captures "
                     "with the best value count as first. Hover a count for the list.",
                     **{"class": "nowrap"}, **sort("num", 5))
            + tc._th("Warning", "Measurements " + tc.MARK_WORD["warn"] + ".",
                     **sort("num", 6))
            + tc._th("Outside the bands", "Measurements " + tc.MARK_WORD["bad"] + ".",
                     **sort("num", 7))
            + tc._th("Picture position and cropping", "Where the chart sits in the frame "
                     "and how much of it is missing. Facts about the capture: they do not "
                     "count toward Rank.", **sort("num", 8))
            + "</tr>")
    bodies = []
    for n, r in enumerate(rows, 1):
        best = (_SEP.join(f"<b>{tc._e(name)}</b>" if alone else tc._e(name)
                          for name, alone in r["best"])
                or f'<span class="muted">{tc.DASH}</span>')
        by_place = {}
        for name, place in r["top"].items():
            by_place.setdefault(place, []).append(name)
        top_tip = "; ".join(f"{_ORDINAL.get(p, f'place {p}')} value: " + " \u00b7 ".join(by_place[p])
                            for p in sorted(by_place))
        position = ("; ".join(tc._e(note) for note in r["position"])
                    or f'<span class="muted">in place, whole</span>')
        cells = [
            tc._sort_attr(tc._td(str(n), cls="num place"), n),
            f'<th class="dev" scope="row" data-v="{tc._e(r["device"].lower())}"'
            + (f' title="{tc._e(r["settings"])}"' if r["settings"] else "")
            + f'>{tc._breakable(r["device"])}'
            + (f'<span class="small">{tc._breakable(r["settings"] or "no settings named")}'
               "</span>" if r["numbered"] else "") + "</th>",
            tc._sort_attr(tc._td(tc._e(r["link"] or tc.DASH), cls="txt"),
                          (r["link"] or "").lower() or None),
            tc._sort_attr(tc._td(tc._num(r["rank"], "{:.1f}"), cls="num rank"),
                          None if r["rank"] is None else round(r["rank"], 4)),
            tc._sort_attr(tc._td(best, cls="txt"), len(r["best"])),
            tc._sort_attr(tc._td(str(len(r["top"])), cls="num count", tip=top_tip),
                          len(r["top"])),
            _items(r["warn"], "warn"),
            _items(r["bad"], "bad"),
            tc._sort_attr(tc._td(position, cls="txt"), len(r["position"])),
        ]
        bodies.append(f"<tbody><tr>{''.join(cells)}</tr></tbody>")
    return ('<div class="scroll"><table class="data score sortable"><thead>' + head
            + "</thead>" + "".join(bodies) + "</table></div>")


def render_page(captures: List[Dict[str, Any]], report_link: Optional[str] = None) -> str:
    """The whole page. `report_link` is the full tp_compare report, when
    there is one beside this page. Raises tc.SchemaError for a capture
    measured by an older tp_measure."""
    captures = prepare(captures)
    n = len(captures)
    title = f"Snell &amp; Wilcox chart scoreboard: {n} capture{'s' if n != 1 else ''}"
    shared = shared_best(captures)
    widely = [f"{tc._e(name)} ({k})" for name, k in zip(tc.GLANCE_NAMES, shared)
              if k > 1]
    full = (f' The figures behind every entry are in the <a href="{tc._e(report_link)}">'
            "full report</a>." if report_link else "")
    legend = (
        f'<p class="legend"><b>Rank.</b> {tc._e(RANK_TIP)} There are '
        f"{len(tc.GLANCE_NAMES)} of those measurements: "
        + ", ".join(tc._e(name) for name in tc.GLANCE_NAMES) + ". Every one weighs the "
        "same, so Rank does not say which differences matter for your material.</p>"
        '<p class="legend"><b>Best in, and in the top '
        f"{TOP}.</b> Captures are compared on each figure as the full report prints it, "
        "and captures with the same figure share a place: all of those with the best "
        f"figure are first, all with the next figure second. A capture is in the top {TOP} "
        f"when its figure is one of the {TOP} best. A measurement in bold is one this "
        "capture is alone at the top of."
        + (" The best figure is shared by more than one capture in: " + ", ".join(widely)
           + "." if widely else "") + "</p>"
        '<p class="legend"><b>Warning and outside the bands.</b> '
        f'<span class="mk mk-warn">{tc.MARK["warn"]}</span> {tc.MARK_WORD["warn"]}, '
        f'<span class="mk mk-bad">{tc.MARK["bad"]}</span> {tc.MARK_WORD["bad"]}; each '
        "is listed with the figure measured.</p>"
        '<p class="legend"><b>Picture position and cropping.</b> A shift under half a '
        "pixel is not listed. These are facts about the capture and do not count toward "
        "Rank.</p>"
        +
        '<p class="legend"><b>Sorting.</b> Click a column heading to sort by it; a list '
        "column sorts by how many entries it has.</p>")
    return f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{tc._CSS}{_CSS}</style>
</head><body>
<h1>{title}</h1>
<p class="sub">One row per capture of the Snell &amp; Wilcox Test Chart #2 (NTSC), best Rank
first.{full}</p>
{render_table(captures)}
{legend}
<script>{tc._HEAD_JS}</script>
<script>{tc._SORT_JS}</script>
</body></html>
"""


def measurement_files(inputs: List[str]) -> List[str]:
    """The per-capture JSON files named by `inputs`: a directory stands
    for the measurement files in it."""
    paths: List[str] = []
    for item in inputs:
        if os.path.isdir(item):
            paths.extend(sorted(glob.glob(os.path.join(item, "*_stage2.json"))))
        else:
            paths.append(item)
    return paths


def _main():
    import argparse
    import sys
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("inputs", nargs="+",
                   help="a report directory, or per-capture JSON files from tp_measure")
    p.add_argument("--output", help="output HTML path (default: scoreboard.html in the "
                                    "directory given)")
    args = p.parse_args()
    output = args.output
    if output is None:
        if len(args.inputs) == 1 and os.path.isdir(args.inputs[0]):
            output = os.path.join(args.inputs[0], "scoreboard.html")
        else:
            p.error("--output is needed unless one report directory is given")
    paths = measurement_files(args.inputs)
    if not paths:
        print("error: no measurement files found", file=sys.stderr)
        sys.exit(2)
    try:
        captures = [tc.load_capture(path) for path in paths]
        beside = os.path.join(os.path.dirname(os.path.abspath(output)), "report.html")
        page = render_page(captures, "report.html" if os.path.exists(beside) else None)
    except tc.SchemaError as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(2)
    with open(output, "w") as f:
        f.write(page)
    print(f"wrote {output} ({len(captures)} captures)")


if __name__ == "__main__":
    _main()
