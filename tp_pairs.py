"""tp_pairs: chart captures compared two at a time.

For captures named by the naming standard (capture_names), three
comparisons the at-a-glance table cannot make:

  repeats    captures of one path at the same settings (take2, take3)
  settings   captures whose names give the same settings but for one
  source     the same path fed by another player

Each gives the change in every at-a-glance measure, unrounded: second
capture minus first. Beside them stands how far each figure moves between
frames of one capture (measurements of the same file at other frames), so
that a change can be told from the noise of measuring.

tp_report adds these sections to its page when the names give any pairs,
and writes them as data with --data.
"""

import glob
import json
import os
import re
from itertools import combinations
from typing import Any, Dict, List, Optional

import capture_names
import tp_compare as tc

MIN_FRAMES = 5          # fewer frames than this say little about a spread
# How a change is printed: unit and decimals, one more than the table has.
_PRINT = {"luma_m6db": (" MHz", 2), "luma_4p2": (" dB", 2), "luma_gain": ("%", 2),
          "black": (" IRE", 2), "cc_still": ("%", 2), "cc_moving": ("%", 2),
          "diag_luma": (" dB", 2), "c_gain": ("%", 2), "hue": ("\u00b0", 2),
          "c_err": ("%", 2), "c_m3db": (" MHz", 2), "yc_delay": (" ns", 1),
          "ring": ("%", 2), "v300": ("%", 2)}
_FIRST = ("Off", "Syn", "Normal")       # the state a pair starts from, where it has one


# =====================================================================
# which captures make a pair
# =====================================================================

def _named(captures: List[Dict[str, Any]]):
    """(capture, its parsed name) for the captures named by the standard."""
    pairs = ((c, capture_names.parse(tc._stem(c))) for c in captures)
    return [(c, name) for c, name in pairs if name and name.legs]


def _devices(name):
    """The path without any settings: cables and devices in order."""
    return (name.content, tuple((leg.link, leg.device) for leg in name.legs))


def _settings(name) -> Dict[Any, str]:
    """{(place in the path, control): state} over the player and every device."""
    out = {}
    for at, settings in enumerate([name.settings] + [leg.settings for leg in name.legs]):
        for control, state in capture_names.controls(settings).items():
            out[(at, control)] = state
    return out


def repeat_pairs(captures) -> List[Dict[str, Any]]:
    """Captures of one path at the same settings: each later take against the first."""
    groups: Dict[Any, list] = {}
    for c, name in _named(captures):
        key = (_devices(name), name.source, tuple(sorted(_settings(name).items())))
        groups.setdefault(key, []).append((name.take, c))
    out = []
    for takes in groups.values():
        takes.sort(key=lambda t: t[0])
        out += [{"first": takes[0][1], "second": c} for _, c in takes[1:]]
    return out


def setting_pairs(captures) -> List[Dict[str, Any]]:
    """Captures alike in everything their names give but one setting. A
    name that leaves a setting out does not say how it was set, so two
    names make a pair only when both give the same controls. A first take
    is not paired with a later one: what differs between takes would be
    counted as the setting's doing."""
    out = []
    for (a, one), (b, two) in combinations(_named(captures), 2):
        if (_devices(one), one.source, one.take) != (_devices(two), two.source, two.take):
            continue
        x, y = _settings(one), _settings(two)
        differ = [k for k in x if x[k] != y.get(k)]
        if set(x) != set(y) or len(differ) != 1:
            continue
        key = differ[0]
        if (y[key] in _FIRST) > (x[key] in _FIRST):
            a, b, x, y = b, a, y, x
        at, control = key
        out.append({"first": a, "second": b, "control": control, "from": x[key], "to": y[key],
                    "device": one.legs[max(at, 1) - 1].device, "link": one.legs[0].link})
    return sorted(out, key=lambda p: (p["device"], p["link"], p["control"],
                                      tc._stem(p["first"]), tc._stem(p["second"])))


def source_pairs(captures) -> List[Dict[str, Any]]:
    """Captures of one path at the same settings from another player: each
    against every capture fed by the player most of the captures have."""
    named = _named(captures)
    if not named:
        return []
    players = [name.source for _, name in named]
    usual = max(sorted(set(players)), key=players.count)
    out = []
    for c, name in named:
        if name.source == usual:
            continue
        out += [{"first": other, "second": c} for other, its in named
                if its.source == usual and _devices(its) == _devices(name)
                and _settings(its) == _settings(name)]
    return out


def idle_comb_pairs(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The setting pairs in which only a comb filter was switched on an
    S-Video input. Luma and color arrive apart there, so the filter has
    nothing to separate, and the two captures are close to plain repeats."""
    return [p for p in pairs if p["link"] == "svideo" and "comb" in p["control"].lower()]


# =====================================================================
# how much a figure changes
# =====================================================================

def changes(first: Dict[str, Any], second: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """For each measure: `change` (second minus first, unrounded), how it
    reads (`text`), both figures as the report prints them (`from`, `to`)
    and their bands. `change` is None where a figure is missing, where both
    resolution points lie beyond the pattern, and for clipping, which is in
    words. A change to or from beyond the pattern is `at_least` that much."""
    raw = [tc.glance_raw(c) for c in (first, second)]
    beyond = [tc.beyond_range(c) for c in (first, second)]
    cells = [[cell for cell, _, _ in tc._glance_cells(c)] for c in (first, second)]
    out = {}
    for k, m in enumerate(tc.MEASURES):
        a, b = raw[0][k], raw[1][k]
        was, now = (tc.cell_text(cells[n][k]) for n in (0, 1))
        entry = {"change": None, "from": was, "to": now,
                 "bands": [tc.BAND_WORDS.get(tc.cell_level(cells[n][k])) for n in (0, 1)]}
        over = [side.get(m.id, False) for side in beyond]
        if m.id == "clipping":
            entry["text"] = "same" if was == now else f"{was} \u2192 {now}"
        elif a is None or b is None:
            entry["text"] = tc.DASH
        elif all(over):
            entry["text"] = "both beyond"
        else:
            entry["change"] = b - a
            entry["text"] = amount(m.id, b - a, signed=True)
            if any(over):
                entry["at_least"] = True
                entry["text"] = "at least " + entry["text"]
        out[m.id] = entry
    return out


def amount(mid: str, value: Optional[float], signed: bool = False) -> str:
    if value is None:
        return tc.DASH
    unit, digits = _PRINT[mid]
    return tc._num(value, f"{{:{'+' if signed else ''}.{digits}f}}", unit)


def largest(compared: List[Dict[str, Dict[str, Any]]]) -> Dict[str, Optional[float]]:
    """The largest change either way in each measure over several pairs."""
    out = {}
    for m in tc.MEASURES:
        sizes = [abs(c[m.id]["change"]) for c in compared if c[m.id]["change"] is not None]
        out[m.id] = max(sizes) if sizes else None
    return out


def load_frames(directory: str, captures) -> Dict[str, List[Dict[str, Any]]]:
    """{recording: its measurements at other frames} from the files
    <recording>_f<frame>.json in `directory`, for the captures given."""
    out = {}
    for c in captures:
        key = capture_names.recording(tc._stem(c))
        paths = [p for p in sorted(glob.glob(os.path.join(directory, f"{glob.escape(key)}_f*.json")))
                 if re.fullmatch(r"_f\d+\.json", os.path.basename(p)[len(key):])]
        if paths:
            out[key] = [tc.load_capture(p) for p in paths]
    return out


def spreads(captures, frames: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """How far each figure moves within one capture, for every capture
    measured at MIN_FRAMES or more frames: its range (largest minus
    smallest) and its mean over those frames."""
    out = []
    for c in captures:
        key = capture_names.recording(tc._stem(c))
        every = {d["_meta"]["frame_index"]: d for d in [c, *frames.get(key, [])]}
        if len(every) < MIN_FRAMES:
            continue
        columns = list(zip(*(tc.glance_raw(d) for d in every.values())))
        over = [tc.beyond_range(d) for d in every.values()]
        entry = {"recording": key, "frames": sorted(every), "range": {}, "mean": {}}
        for m, values in zip(tc.MEASURES, columns):
            # beyond the pattern on every frame: nothing was measured
            unseen = m.id == "clipping" or None in values or all(o.get(m.id) for o in over)
            entry["range"][m.id] = None if unseen else max(values) - min(values)
            entry["mean"][m.id] = None if unseen else sum(values) / len(values)
        out.append(entry)
    return out


def compare(captures, frames: Optional[Dict[str, list]] = None) -> Optional[Dict[str, Any]]:
    """Every comparison the names of the captures allow, or None when they
    allow none. `noise` is the size of change in each measure that says
    nothing of a setting: the most the figure moved within one capture, or
    between two captures that differ only in a comb filter with nothing to
    do, whichever is more."""
    repeats, settings, source = (f(captures) for f in (repeat_pairs, setting_pairs, source_pairs))
    if not (repeats or settings or source):
        return None
    for pair in repeats + settings + source:
        pair["changes"] = changes(pair["first"], pair["second"])
    spread = spreads(captures, frames or {})
    means = {s["recording"]: s["mean"] for s in spread}
    for pair in repeats:
        a, b = (means.get(capture_names.recording(tc._stem(pair[k]))) for k in ("first", "second"))
        pair["mean_change"] = None if a is None or b is None else {
            mid: None if a[mid] is None or b[mid] is None else b[mid] - a[mid] for mid in a}
    idle = idle_comb_pairs(settings)
    within = {m.id: max((s["range"][m.id] for s in spread if s["range"][m.id] is not None),
                        default=None) for m in tc.MEASURES}
    between = largest([p["changes"] for p in idle])
    noise = {}
    for m in tc.MEASURES:
        known = [v for v in (within[m.id], between[m.id]) if v is not None]
        noise[m.id] = max(known) if known else None
    return {"repeats": repeats, "settings": settings, "source": source, "idle": idle,
            "spread": spread, "within": within, "between_idle": between,
            "largest_repeat": largest([p["changes"] for p in repeats]), "noise": noise}


def as_data(result: Dict[str, Any]) -> Dict[str, Any]:
    """compare() as plain data, keyed by recording, with no local path."""
    key = lambda c: capture_names.recording(tc._stem(c))
    tidy = lambda v: None if v is None else float(f"{v:.4g}")
    figures = lambda d: {k: tidy(v) for k, v in d.items()}

    def pair(p, **more):
        return {"first": key(p["first"]), "second": key(p["second"]), **more,
                "changes": {mid: {**c, "change": tidy(c["change"])}
                            for mid, c in p["changes"].items()}}

    return {
        "repeats": {"pairs": [pair(p, change_of_means=p["mean_change"] and figures(p["mean_change"]))
                              for p in result["repeats"]],
                    "largest": figures(result["largest_repeat"])},
        "frames": {"captures": [{"recording": s["recording"], "frames": s["frames"],
                                 "range": figures(s["range"]), "mean": figures(s["mean"])}
                                for s in result["spread"]],
                   "largest_range": figures(result["within"])},
        "comb_with_nothing_to_do": {
            "pairs": [[key(p["first"]), key(p["second"])] for p in result["idle"]],
            "largest": figures(result["between_idle"])},
        "noise": figures(result["noise"]),
        "settings": [pair(p, device=p["device"], cable=p["link"], control=p["control"],
                          **{"from": p["from"], "to": p["to"]}) for p in result["settings"]],
        "source": [pair(p) for p in result["source"]],
    }


# =====================================================================
# the sections of the report
# =====================================================================

def _key(c) -> str:
    return re.sub(r"([_-])", r"\1<wbr>", tc._e(capture_names.recording(tc._stem(c))))


def _names_table(pairs, words=("First", "Second")) -> str:
    rows = [f'<tr><th class="cap">{n}</th><td class="txt"><code>{_key(p["first"])}</code></td>'
            f'<td class="txt"><code>{_key(p["second"])}</code></td></tr>'
            for n, p in enumerate(pairs, 1)]
    return tc._table(f"<tr><th>Pair</th><th>{words[0]}</th><th>{words[1]}</th></tr>", rows)


def _change_td(mid: str, entry: Dict[str, Any], noise: Optional[float]) -> str:
    """One change. Gray when it is no more than the noise; the mark of the
    second figure's band when that is not the first one's."""
    was, now = entry["bands"]
    level = next((k for k, word in tc.BAND_WORDS.items() if word == now), None)
    change = entry["change"]
    if change is None:
        small = entry["text"] in ("same", "both beyond", tc.DASH)
    else:
        small = not re.search("[1-9]", entry["text"]) or (noise is not None
                                                          and abs(change) <= noise)
    text = tc._e(entry["text"])
    return tc._td(f'<span class="muted">{text}</span>' if small else text,
                  level=level if was != now else None,
                  tip=f'{entry["from"]} \u2192 {entry["to"]}',
                  cls="txt" if mid == "clipping" else "num")


def _measure_heads() -> str:
    return "".join(tc._th(tc._e(m.name), m.meaning) for m in tc.MEASURES)


def _by_measure(columns, tail=()) -> str:
    """A table with one row for each measure. `columns`: (heading, {id: cell})."""
    head = "<tr><th>Measure</th>" + "".join(f"<th>{h}</th>" for h, _ in columns) + "</tr>"
    rows = [f'<tr><th class="cap">{tc._e(m.name)}</th>'
            + "".join(cells[m.id] for _, cells in columns) + "</tr>" for m in tc.MEASURES]
    return tc._table(head, rows + list(tail))


def _plain(figures: Dict[str, Optional[float]], signed=False) -> Dict[str, str]:
    return {m.id: tc._td(tc.DASH if m.id == "clipping" else amount(m.id, figures[m.id], signed))
            for m in tc.MEASURES}


def render_repeats(result, ranks: Dict[str, Optional[float]]) -> str:
    pairs, spread, noise = result["repeats"], result["spread"], result["noise"]
    if not pairs:
        return ""
    key = lambda c: capture_names.recording(tc._stem(c))
    n = len(pairs)
    devices = sorted({leg.device for p in pairs
                      for leg in capture_names.parse(tc._stem(p["first"])).legs})
    columns = [(f"Pair {i}", {m.id: _change_td(m.id, p["changes"][m.id], noise[m.id])
                              for m in tc.MEASURES}) for i, p in enumerate(pairs, 1)]
    columns.append((f"Largest of the {n}", _plain(result["largest_repeat"])))
    if any(p["mean_change"] for p in pairs):
        columns += [(f"Pair {i}, mean of frames", _plain(p["mean_change"], True))
                    for i, p in enumerate(pairs, 1) if p["mean_change"]]
    if spread:
        columns.append(("Most a figure moved within one capture", _plain(result["within"])))
    if result["idle"]:
        columns.append(("Largest change with an idle comb", _plain(result["between_idle"])))
    rank_cells = [tc._td(f'{tc._num(ranks[key(p["first"])])} \u2192 '
                         f'{tc._num(ranks[key(p["second"])])}') for p in pairs]
    tail = [f'<tr><th class="cap">Rank</th>{"".join(rank_cells)}'
            + tc._td(tc.DASH) * (len(columns) - n) + "</tr>"]
    floors = [name for name, there in (("Most a figure moved", spread),
                                       ("Largest change with an idle comb", result["idle"]))
              if there]
    gray = ("In gray: no more than the noise, which is the "
            + ("larger of the last two columns. " if len(floors) == 2 else "last column. ")
            if floors else "")
    # Which measures moved the same way in every pair by more than the noise:
    # chance does not do that.
    same_way = [m.name for m in tc.MEASURES if n > 1 and noise[m.id] is not None
                and all(p["changes"][m.id]["change"] is not None
                        and abs(p["changes"][m.id]["change"]) > noise[m.id] for p in pairs)
                and len({p["changes"][m.id]["change"] > 0 for p in pairs}) == 1]
    warning = ""
    if same_way:
        warning = (
            '<p class="legend"><b>These pairs are not plain repeats.</b> In every pair the '
            "second capture differs from the first in the same direction, by more than the "
            f"noise, in: {tc._e(', '.join(same_way))}. Chance does not do that. Something in "
            "the path was not the same for the two captures although their names say it was. "
            "So the largest difference here is how far two captures under one name can be "
            "apart, not how closely a measurement repeats. For that, use the columns on the "
            "right.</p>")
    frames_text = ""
    if spread:
        frames_text = (
            '<p class="legend"><b>Within one capture.</b> '
            f"{len(spread)} captures were measured at {min(len(s['frames']) for s in spread)} "
            "or more frames spread over their length: "
            + "; ".join(f"<code>{tc._e(s['recording'])}</code> at "
                        f"{', '.join(map(str, s['frames']))}" for s in spread)
            + ". The column gives the most any one of them moved, largest figure minus "
            "smallest. The mean of frames is the difference between the two captures' "
            "averages, with most of that noise taken out.</p>")
    idle_text = ""
    if result["idle"]:
        idle_text = (
            '<p class="legend"><b>Idle comb.</b> On S-Video, luma and color arrive apart and a '
            "comb filter has nothing to separate. Captures that differ only in that setting "
            "are the nearest thing to a plain repeat in this set: "
            + "; ".join(f"<code>{tc._e(key(p['first']))}</code> and "
                        f"<code>{tc._e(key(p['second']))}</code>" for p in result["idle"])
            + ".</p>")
    return tc._section(
        "repeats", 10, "Repeat captures",
        f"Captures of one path at the same settings, by their names. There are {n} such "
        f"pair{'s' if n != 1 else ''}, all through one device ({tc._e(', '.join(devices))}), "
        "which is a small sample: it says nothing of how another device would repeat."
        if len(devices) == 1 else
        f"Captures of one path at the same settings, by their names: {n} pairs, a small sample.",
        _names_table(pairs)
        + f'<p class="legend">Each change is the second capture minus the first. {gray}'
          "A mark means the second figure is in another band than the first. Hover a change "
          "for both figures.</p>"
        + warning + _by_measure(columns, tail) + frames_text + idle_text)


def render_settings(result) -> str:
    pairs, noise = result["settings"], result["noise"]
    if not pairs:
        return ""
    parts = []
    for device in sorted({p["device"] for p in pairs}):
        rows = []
        for p in (p for p in pairs if p["device"] == device):
            first = capture_names.parse(tc._stem(p["first"]))
            second = capture_names.parse(tc._stem(p["second"]))
            held = [s for leg in first.legs for s in leg.settings if s in
                    [t for its in second.legs for t in its.settings]]
            takes = [f"take {first.take}"] if first.take > 1 else []
            tip = f"{first.recording} \u2192 {second.recording}"
            rows.append(
                f'<tr><th class="cap" title="{tc._e(tip)}">{tc._e(p["control"])}: '
                f'{tc._e(p["from"])} \u2192 {tc._e(p["to"])}'
                f'<span class="small"> {tc._e(", ".join(held + takes))}</span></th>'
                + tc._td(tc._e(capture_names.fields(tc._stem(p["first"]))["link"]), cls="txt")
                + "".join(_change_td(m.id, p["changes"][m.id], noise[m.id])
                          for m in tc.MEASURES) + "</tr>")
        parts.append(f"<h3>{tc._e(capture_names.device_in_words(device))}</h3>"
                     + tc._table("<tr><th>Setting</th><th>Input</th>" + _measure_heads()
                                 + "</tr>", rows, "data pairs"))
    return tc._section(
        "settings", 11, "One setting at a time",
        "What each measure changes by when one setting is changed and every other setting the "
        "names give is held. Two captures are a pair only when both names give the same "
        "settings: a name that leaves one out does not say how it was set. A first take is "
        "compared with first takes only.",
        '<p class="legend">Under each setting are the ones held. In gray: a change no larger '
        "than the noise of section 10. A mark means the change took the figure into another "
        "band. Hover a change for both figures, and a setting for both recordings. One pair "
        "is one try: a change just above the noise is not proof that the setting made it.</p>"
        + "".join(parts))


def render_source(result) -> str:
    pairs, noise = result["source"], result["noise"]
    if not pairs:
        return ""
    known = capture_names.tool().SOURCES
    named = sorted({known[capture_names.parse(tc._stem(p["second"])).source] for p in pairs})
    columns = [(f"Pair {i}", {m.id: _change_td(m.id, p["changes"][m.id], noise[m.id])
                              for m in tc.MEASURES}) for i, p in enumerate(pairs, 1)]
    firsts = {id(p["first"]) for p in pairs}
    between = [p for p in result["repeats"] if id(p["first"]) in firsts and id(p["second"]) in firsts]
    columns += [("The two direct captures apart",
                 {m.id: _change_td(m.id, p["changes"][m.id], noise[m.id]) for m in tc.MEASURES})
                for p in between]
    return tc._section(
        "source", 12, "The source",
        f"The same path at the same settings, fed by {tc._e('; '.join(named))}, against the "
        "captures fed by the generator itself. The change is what recording the signal and "
        "playing it back adds, so far as the direct captures agree with each other.",
        _names_table(pairs, ("Fed by the generator", "Fed by the playback"))
        + _by_measure(columns))


def render(captures, frames: Optional[Dict[str, list]] = None) -> str:
    """The three sections as HTML; empty when the names give no pairs."""
    result = compare(captures, frames)
    if result is None:
        return ""
    _, places = tc.glance_places(captures)
    ranks = {capture_names.recording(tc._stem(c)): tc.glance_rank(places, i)
             for i, c in enumerate(captures)}
    return render_repeats(result, ranks) + render_settings(result) + render_source(result)


def write_data(directory: str, captures, frames: Optional[Dict[str, list]] = None) -> List[str]:
    """Write glance.json, and comparisons.json when there are pairs."""
    result = compare(captures, frames)
    files = {"glance.json": tc.glance_data(captures)}
    if result:
        files["comparisons.json"] = as_data(result)
    written = []
    for name, data in files.items():
        path = os.path.join(directory, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
            f.write("\n")
        written.append(path)
    return written
