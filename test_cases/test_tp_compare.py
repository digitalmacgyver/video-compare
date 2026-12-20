#!/usr/bin/env python3
"""Tests for tp_compare: the comparison report.

The captures used here are real tp_measure output for a synthesized
chart, copied and altered per test, so the tests break if the report and
the measurement layout drift apart."""

import sys, os, copy, json, re, shutil, subprocess, tempfile
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import tp_compare
import tp_measure
import tp_tolerances
from test_tp_measure import _write_synthesized_prores

MINUS = "\u2212"
_BASE = {}


def _base():
    """One real measurement of the synthesized chart, measured once."""
    if not _BASE:
        tmp = tempfile.mkdtemp(prefix="tp_compare_test_")
        try:
            path = os.path.join(tmp, "ideal.mov")
            _write_synthesized_prores(path, 720, 486, frames=5)
            data = tp_measure.measure(path, 0)
            _BASE["data"] = json.loads(json.dumps(data, default=float))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return _BASE["data"]


def _cap(name="ideal", **changes):
    c = copy.deepcopy(_base())
    c["_meta"]["capture"] = f"/captures/{name}.mov"
    for path, value in changes.items():
        node = c
        keys = path.split("__")
        for k in keys[:-1]:
            node = node[int(k) if k.isdigit() else k]
        node[int(keys[-1]) if keys[-1].isdigit() else keys[-1]] = value
    return c


def _section(html, sid):
    m = re.search(rf'<section id="{sid}">.*?</section>', html, re.S)
    assert m, f"section {sid} missing"
    return m.group(0)


def _name(label):
    """A capture name as a row heading carries it: free to wrap after an underscore."""
    return label.replace("_", "_<wbr>")


def _row(section_html, label):
    """The table row whose header cell carries `label`."""
    for row in re.findall(r"<tr>.*?</tr>", section_html, re.S):
        if f"</span>{_name(label)}</th>" in row:
            return row
    raise AssertionError(f"no row for {label}")


# --- schema ----------------------------------------------------------

def test_schema_version_matches_tp_measure():
    assert tp_compare.SCHEMA_VERSION == tp_measure.SCHEMA_VERSION
    assert _base()["_meta"]["schema_version"] == tp_measure.SCHEMA_VERSION


def test_old_measurement_files_are_rejected_with_instructions():
    old = _cap("old")
    del old["_meta"]["schema_version"]
    for bad in (old, _cap("older", _meta__schema_version=1)):
        try:
            tp_compare.render_page([_cap("new"), bad])
        except tp_compare.SchemaError as e:
            assert "Re-measure" in str(e) and "tp_measure.py" in str(e), str(e)
        else:
            raise AssertionError("old layout accepted")
    tmp = tempfile.mkdtemp(prefix="tp_compare_test_")
    try:
        path = os.path.join(tmp, "old_stage2.json")
        with open(path, "w") as f:
            json.dump(old, f)
        try:
            tp_compare.load_capture(path)
        except tp_compare.SchemaError as e:
            assert path in str(e)
        else:
            raise AssertionError("old file loaded")
        out = os.path.join(tmp, "r.html")
        proc = subprocess.run([sys.executable, "tp_compare.py", path, "--output", out],
                              cwd=PROJECT_ROOT, capture_output=True, text=True)
        assert proc.returncode == 2 and "Re-measure" in proc.stderr, proc.stderr
        assert not os.path.exists(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_report_tool_measures_again_when_the_file_is_old():
    import tp_report
    tmp = tempfile.mkdtemp(prefix="tp_compare_test_")
    calls = []
    real = tp_measure.measure
    try:
        path = os.path.join(tmp, "x_stage2.json")
        with open(path, "w") as f:
            json.dump({"_meta": {"capture": "x.mov"}}, f)
        tp_measure.measure = lambda cap, frame: calls.append(cap) or _cap("x")
        assert tp_report._ensure_json("x.mov", path, 0, force=False, with_overlays=False)
        assert calls == ["x.mov"]
        assert tp_report._ensure_json("x.mov", path, 0, force=False, with_overlays=False)
        assert calls == ["x.mov"], "a current file must be reused"
    finally:
        tp_measure.measure = real
        shutil.rmtree(tmp, ignore_errors=True)


# --- page structure --------------------------------------------------

def test_sections_come_in_order_of_importance_with_no_score():
    html = tp_compare.render_page([_cap("alpha"), _cap("beta")])
    ids = re.findall(r'<section id="([a-z]+)">', html)
    assert ids == ["glance", "resolution", "levels", "yc", "colour", "chroma",
                   "transient", "vertical", "position", "decoder", "appendix",
                   "measures"], ids
    for word in ("Overall", "overall score</th>", "/100", "Score"):
        assert word not in html, word
    assert "There is no overall score" in html
    for n, title in enumerate(("Luma resolution", "Luma levels and clipping",
                               "Y/C separation", "Colour accuracy",
                               "Chroma resolution and Y/C timing", "Transient response",
                               "Vertical resolution", "Picture position and active area",
                               "Decoder guess"), 1):
        assert f"<h2>{n}. {title}</h2>" in html, title


def test_row_labels_are_the_same_everywhere():
    html = tp_compare.render_page([
        _cap("tpg_composite_alpha_sdi"), _cap("tpg_composite_beta_sdi"),
        _cap("dvd_rip")])
    assert tp_compare.capture_labels(
        [_cap("tpg_composite_alpha_sdi"), _cap("tpg_composite_beta_sdi"),
         _cap("dvd_rip")]) == ["alpha_sdi", "beta_sdi", "dvd_rip"]
    for sid in ("glance", "resolution", "levels", "yc", "colour", "chroma",
                "transient", "vertical", "position", "decoder"):
        sec = _section(html, sid)
        for label in ("alpha_sdi", "beta_sdi", "dvd_rip"):
            assert f"</span>{_name(label)}</th>" in sec, (sid, label)
        assert "tpg_composite_alpha_sdi<" not in sec, sid
    # the full file name is in the appendix
    assert _name("tpg_composite_alpha_sdi.mov") in _section(html, "appendix")


def test_capture_labels():
    L = tp_compare.capture_labels
    assert L([_cap("one")]) == ["one"]
    assert L([_cap("a_b_x"), _cap("a_b_y"), _cap("a_b_z")]) == ["x", "y", "z"]
    # a prefix shared by a minority is kept
    assert L([_cap("a_x"), _cap("b_y"), _cap("c_z")]) == ["a_x", "b_y", "c_z"]
    # labels that would collide fall back to the full names
    assert L([_cap("a_b"), _cap("a_b")]) == ["a_b", "a_b"]
    # a token that only splits the set in two stays in the label
    assert L([_cap("tpg_composite_x_sdi"), _cap("tpg_composite_y_sdi"),
              _cap("tpg_svideo_x_sdi"), _cap("tpg_svideo_y_sdi"),
              _cap("rp_replay_of_composite_x_sdi")]) == [
        "composite_x_sdi", "composite_y_sdi", "svideo_x_sdi", "svideo_y_sdi",
        "rp_replay_of_composite_x_sdi"]


def test_an_svideo_capture_is_not_given_a_decoder_guess():
    plain = _cap("tpgSw2_svideo_one_sdi")
    plain["decoder_class"].update({"decoder_class": "component", "label": "component"})
    odd = _cap("tpgSw2_svideo_two_sdi")
    odd["decoder_class"].update({"decoder_class": "comb_2d", "label": "2D (line) comb",
                                 "detail": "no hanging dots: an adaptive comb"})
    comp = _cap("tpgSw2_composite_three_sdi")
    comp["decoder_class"].update({"decoder_class": "comb_2d", "label": "2D (line) comb"})
    html = tp_compare.render_page([plain, odd, comp, _cap("tpgSw2_composite_four_sdi")])
    dec = _section(html, "decoder")
    assert "none needed (S-Video)" in _row(dec, "svideo_one_sdi")
    assert "no sign of Y/C separation" in _row(dec, "svideo_one_sdi")
    row = _row(dec, "svideo_two_sdi")
    assert "none needed (S-Video)" in row and "resemble a 2D (line) comb" in row
    assert "none needed" not in _row(dec, "composite_three_sdi")
    glance = _section(html, "glance")
    assert "S-Video input: luma and colour arrived apart, yet the Y/C figures resemble " \
           "a 2D (line) comb" in glance
    assert glance.count("decoder guess: 2D (line) comb") == 1          # composite "three"
    assert glance.count("S-Video input") == 2


def test_more_captures_than_colours_are_coloured_by_how_the_signal_arrived():
    few = [_cap(f"tpgSw2_composite_p{k}_sdi") for k in range(8)]
    html = tp_compare.render_page(few)
    charts = json.loads(re.search(r"var charts = (\[.*?\]);\n", html, re.S).group(1))
    assert [d["color"] for d in charts[0]["datasets"]] == tp_compare.SERIES
    assert not any(d["many"] for d in charts[0]["datasets"])
    assert "point at a line" not in html

    many = ([_cap(f"tpgSw2_composite_p{k}_sdi") for k in range(6)]
            + [_cap(f"tpgSw2_svideo_p{k}_sdi") for k in range(5)])
    html = tp_compare.render_page(many)
    charts = json.loads(re.search(r"var charts = (\[.*?\]);\n", html, re.S).group(1))
    a, b = tp_compare.SERIES[:2]
    for chart in charts:
        assert [d["color"] for d in chart["datasets"]] == [a] * 6 + [b] * 5, chart["id"]
        assert all(d["many"] for d in chart["datasets"])
        assert len({d["label"] for d in chart["datasets"]}) == 11      # still one line each
    res = _section(html, "resolution")
    key = res[res.index('class="series-key"'):res.index("</div>", res.index('class="series-key"'))]
    assert key.count('class="stroke"') == 2
    assert "composite (6)" in key and "S-Video (5)" in key and "point at a line" in key
    # the swatch beside a name is the colour its line wears
    assert f'style="background:{a}"></span>{_name("composite_p0_sdi")}</th>' in res
    assert f'style="background:{b}"></span>{_name("svideo_p4_sdi")}</th>' in res
    # names that say nothing about the link: one colour, one group
    html = tp_compare.render_page([_cap(f"clip{k}") for k in range(9)])
    charts = json.loads(re.search(r"var charts = (\[.*?\]);\n", html, re.S).group(1))
    assert {d["color"] for d in charts[0]["datasets"]} == {a}
    assert "other (9)" in html


def test_capture_names_are_read_into_their_fields():
    P = tp_compare.parse_capture_name
    assert P("tpgSw2_composite_dps_syncmodeTbc_tbcNormal_sdi") == {
        "source": "test pattern generator", "link": "composite", "processor": "dps",
        "settings": ["syncmodeTbc", "tbcNormal"], "output": "sdi"}
    assert P("tpgSw2_svideo_es35v_component") == {
        "source": "test pattern generator", "link": "S-Video", "processor": "es35v",
        "settings": [], "output": "component"}
    rp = P("rp_replay_of_sw2_composite_snellhd_ctiOn_anrOn_syncOn_sdi")
    assert rp["source"] == "replay of a captured waveform" and rp["processor"] == "snellhd"
    assert rp["settings"] == ["ctiOn", "anrOn", "syncOn"]
    assert P("other_composite_x_sdi")["source"] == "other"       # unknown source: as written
    for name in ("sw2_dvdrip_sample", "composite_x_sdi", "tpg_composite_x", "plain"):
        assert P(name) is None, name
    html = tp_compare.render_page([_cap("tpgSw2_svideo_dps_syncmodeTbc_sdi"),
                                   _cap("sw2_dvdrip_sample")])
    app = _section(html, "appendix")
    assert "<th>Signal source</th><th>Link</th><th>Processor</th>" in app
    for cell in (">test pattern generator</td>", ">S-Video</td>", ">dps</td>",
                 ">syncmodeTbc</td>", ">sdi</td>"):
        assert cell in app, cell


def test_names_are_escaped_in_html_and_in_the_chart_script():
    html = tp_compare.render_page([_cap("<b>x<script>")])
    assert "<b>x" not in html
    assert "&lt;b&gt;x&lt;script&gt;" in html
    script = html[html.index("var charts = "):]
    assert "\\u003cb>x\\u003cscript>" in script
    charts = json.loads(re.search(r"var charts = (\[.*?\]);\n", html, re.S).group(1))
    assert charts[0]["datasets"][0]["label"] == "<b>x<script>"


# --- at a glance -----------------------------------------------------

def test_ideal_capture_is_all_good_with_nothing_to_note():
    html = tp_compare.render_page([_cap("ideal")])
    glance = _section(html, "glance")
    row = _row(glance, "ideal")
    assert row.count("mk-good") >= 11, row.count("mk-good")
    assert "mk-bad" not in row and "mk-warn" not in row, row
    assert "&gt;5.4 MHz" in row
    assert " none</td>" in row                    # clipping
    assert "zone plate" not in row
    # the synthesized chart has no moving zone plate: that cell is a dash
    assert tp_compare.DASH in row


def test_gain_error_is_signed_and_marked():
    c = _cap("dim", levels__luma__gain_pct=-9.4, levels__luma__gain_db=-0.86)
    html = tp_compare.render_page([c])
    row = _row(_section(html, "glance"), "dim")
    assert f"{MINUS}9.4%" in row and "+9.4" not in html
    cell = next(td for td in re.findall(r"<td.*?</td>", row, re.S) if f"{MINUS}9.4%" in td)
    assert "g-bad" in cell and "mk-bad" in cell
    lev = _row(_section(html, "levels"), "dim")
    assert f"{MINUS}9.4%" in lev and f"{MINUS}0.86 dB" in lev


def test_clipping_and_notes_are_reported_beside_the_capture():
    c = _cap("hot")
    c["levels"]["clipping"]["white"].update({
        "verdict": "clipping",
        "alert": "white is clipped at code 940: source levels above 93.8% are lost"})
    c["levels"]["alerts"] = ["white is clipped at code 940: source levels above 93.8% are lost"]
    c["levels"]["headroom_notes"] = ["at this gain, source levels above 104% would be lost"]
    r = c["_meta"]["raster"]
    r["lines_lost"]["top"] = 3
    r["lines_off_raster"]["top"] = 3
    html = tp_compare.render_page([c])
    glance = _section(html, "glance")
    row = _row(glance, "hot")
    assert "white clipped" in row and "g-bad" in row
    notes = glance[glance.index('class="notes"'):]
    assert "top 3 chart lines missing (3 off-raster)" in notes
    assert "white is clipped at code 940" in notes
    assert "source levels above 104% would be lost" in notes
    lev = _row(_section(html, "levels"), "hot")
    assert "clipped" in lev and "source levels above 93.8% are lost" in lev
    # a compressed end is a warning, not a failure
    c2 = _cap("soft")
    c2["levels"]["clipping"]["black"]["verdict"] = "compressed"
    row = _row(_section(tp_compare.render_page([c2]), "glance"), "soft")
    assert "black compressed" in row and "g-warn" in row


def test_regions_outside_the_picture_are_noted_not_scored():
    c = _cap("cut")
    c["region_validity"]["YEL"] = {"status": "out_of_frame", "coverage": 0.0,
                                   "reasons": ["top 30 chart lines missing"]}
    c["region_validity"]["CYN"] = {"status": "partial", "coverage": 0.6,
                                   "reasons": ["top 30 chart lines missing"]}
    html = tp_compare.render_page([c])
    assert "1 chart region outside the picture and not measured" in _section(html, "glance")
    pos = _section(html, "position")
    assert "<b>YEL</b>: out of frame (top 30 chart lines missing)" in pos
    assert "<b>CYN</b>: partial" in pos


# --- sections --------------------------------------------------------

def test_resolution_points_are_graded_and_beyond_range_is_good():
    lo = _cap("soft")
    lo["resolution"]["minus_6db"] = {"mhz": 2.5, "tvl": 198.0, "limit": None,
                                     "text": "2.50 MHz (198 TVL)"}
    lo["resolution"]["response_at"]["4.2"]["response_db"] = -9.0
    html = tp_compare.render_page([_cap("sharp"), lo])
    res = _section(html, "resolution")
    sharp, soft = _row(res, "sharp"), _row(res, "soft")
    assert "&gt;5.4 MHz" in sharp and "mk-bad" not in sharp
    assert "2.50 MHz" in soft and "198 TVL" in soft
    assert soft.count("mk-bad") == 2, soft           # 4.2 MHz and the -6 dB point
    # radial wedge limits in TV lines, with how to read them
    assert re.search(r">4\d\d</td>", sharp)
    assert "Reading the radial wedge limit" in res and "Y/C separation loss" in res
    assert re.search(r'<th title="[^"]*Y/C separation[^"]*" colspan="3"', res)
    # the curve is charted and tabulated
    assert 'id="chart-resolution"' in res
    assert "Response curve as a table" in res and "Fixed bursts" in res
    assert "3.58 MHz" in res


def test_a_deep_notch_does_not_flatten_the_response_chart():
    def charted(caps):
        html = tp_compare.render_page(caps)
        charts = json.loads(re.search(r"var charts = (\[.*?\]);\n", html, re.S).group(1))
        return next(c for c in charts if c["id"] == "chart-resolution"), _section(html, "resolution")
    chart, res = charted([_cap("flat")])
    assert chart["yMin"] is None and "The chart stops at" not in res
    notch = _cap("with_notch")
    notch["resolution"]["curve"][len(notch["resolution"]["curve"]) // 2]["response_db"] = -48.0
    chart, res = charted([_cap("flat"), notch])
    assert chart["yMin"] == -12.0 and chart["yMax"] == 2.0
    assert "The chart stops at \u221212 dB" in res and "with_notch falls below it" in res
    # the point itself is still in the data, for the tooltip and the table
    assert min(p["y"] for p in chart["datasets"][1]["data"] if p["y"] is not None) == -48.0


def test_partial_wedge_is_explained():
    c = _cap("short")
    c["resolution"]["status"] = "partial"
    res = _section(tp_compare.render_page([c]), "resolution")
    assert "short: frequency wedge measured on the part of the pattern" in res


def test_yc_section_values_and_not_applicable_sources():
    comb = _cap("comb")
    xc = comb["yc_separation"]["cross_color"]
    xc.update({"static_diagonal_pct": 93.4, "static_vertical_pct": 0.3, "moving_pct": 39.0,
               "radial_wedge_pct": 21.4})
    xc["zone_plate"].update({"status": "ok", "moving": True, "chroma_pct": 39.0})
    comb["yc_separation"]["luma_loss"].update(
        {"diagonal_300tvl_db": -17.2, "diagonal_400tvl_db": -24.1, "worst_diagonal_db": -24.1})
    comb["yc_separation"]["cross_luma"]["hanging_dots_pct"] = 10.7
    dvd = _cap("dvd")
    dvd["yc_separation"].update({"applicable": False,
                                 "reason": "digital component source"})
    dvd["decoder_class"] = {"decoder_class": "not_applicable", "label": "not applicable",
                            "detail": "digital component source", "confidence": None,
                            "evidence": {"candidate_confidences": {}}}
    html = tp_compare.render_page([comb, dvd])
    yc = _section(html, "yc")
    row = _row(yc, "comb")
    assert "93%" in row and "39%" in row and f"{MINUS}24.1 dB" in row and "11%" in row
    assert row.count("mk-bad") >= 6, row.count("mk-bad")
    drow = _row(yc, "dvd")
    assert "mk-" not in drow, "a non-composite source is not graded"
    assert "dvd: not graded (digital component source)" in yc
    g = _row(_section(html, "glance"), "dvd")
    assert g.count("n/a") == 3
    gc = _row(_section(html, "glance"), "comb")
    assert "93%" in gc and "39%" in gc and f"{MINUS}24 dB" in gc
    assert "Y/C separation not applicable: digital component source" in _section(html, "glance")
    # a zone plate that was found but does not move says so
    still = _cap("still")
    still["yc_separation"]["cross_color"]["zone_plate"].update(
        {"status": "ok", "moving": False, "chroma_pct": 0.1})
    assert "zone plate not moving" in _row(_section(tp_compare.render_page([still]), "yc"),
                                           "still")
    assert "zone plate not found" in _row(yc, "dvd")


def test_colour_section_shows_swatches_errors_and_matrix():
    c = _cap("sat", levels__chroma__gain_pct=31.6, levels__chroma__hue_deg=-6.0)
    c["levels"]["matrix"]["best"] = "conv_601_to_709"
    c["levels"]["clipping"]["chroma"].update(
        {"verdict": "clipping", "alert": "chroma is clipped at code 960"})
    html = tp_compare.render_page([c])
    col = _section(html, "colour")
    row = _row(col, "sat")
    assert "+31.6%" in row and f"{MINUS}6.0\u00b0" in row
    assert row.count("mk-bad") == 3, row            # gain, hue, clipping
    assert "fits a 601-to-709 conversion better" in row and "mk-warn" in row
    assert "chroma is clipped at code 960" in row
    assert col.count('class="swatch"') == 12        # six colours, chart and delivered
    for name in ("yellow", "cyan", "blue", "red", "magenta", "green"):
        assert f"<th>{name}</th>" in col
    assert tp_compare._css_rgb([940, 512, 512]) == "rgb(255,255,255)"
    assert tp_compare._css_rgb([64, 512, 512]) == "rgb(0,0,0)"
    # a colour that could not be measured says so
    c2 = _cap("cut")
    c2["colors"][0].update({"status": "out_of_frame", "measured_yuv10": None,
                            "reasons": ["top 30 chart lines missing"]})
    col = _section(tp_compare.render_page([c2]), "colour")
    assert "not measured" in col and col.count('class="swatch"') == 10


def test_chroma_resolution_and_delay():
    c = _cap("late")
    c["chroma_resolution"]["delay"] = {"red_cyan_ns": -177.0, "blue_yellow_ns": -53.0,
                                       "worst_ns": -177.0}
    c["chroma_resolution"]["minus_3db"] = {"mhz": 0.4, "limit": "below_range",
                                           "text": "<0.5 MHz"}
    html = tp_compare.render_page([c])
    row = _row(_section(html, "chroma"), "late")
    assert f"{MINUS}177 ns" in row and f"{MINUS}53 ns" in row
    assert "&lt;0.5 MHz" in row
    assert row.count("mk-bad") == 2 and row.count("mk-warn") == 1, row
    g = _row(_section(html, "glance"), "late")
    assert f"{MINUS}177 ns" in g
    ideal = _row(_section(tp_compare.render_page([_cap("ideal")]), "chroma"), "ideal")
    assert "&gt;1.5 MHz" in ideal and "mk-bad" not in ideal


def test_transient_section():
    c = _cap("clip")
    c["pulse_response"]["summary"].update(
        {"black_clipper_present": True, "wob_undershoot_pct": 0.0})
    html = tp_compare.render_page([c, _cap("plain")])
    tr = _section(html, "transient")
    assert "removed: black clipper" in _row(tr, "clip")
    assert " ns</td>" in _row(tr, "plain")
    for pid in ("wog", "wob", "bow"):
        assert f'id="chart-pulse-pulse_{pid}"' in tr
    assert 'id="chart-grid-line"' in tr


def test_ringing_comes_from_the_grid_lines_and_a_wide_line_is_not_ringing():
    ring = _cap("ringing", pulse_response__grid_lines__ringing_before_pct=0.4,
                pulse_response__grid_lines__ringing_after_pct=6.2,
                pulse_response__grid_lines__trail_before_pct=0.12,
                pulse_response__grid_lines__trail_after_pct=0.55,
                pulse_response__summary__ringing_pct=6.2)
    html = tp_compare.render_page([ring, _cap("ideal")])
    tr = _section(html, "transient")
    row = _row(tr, "ringing")
    assert "6.2%" in row and "0.4%" in row and "0.55%" in row and "0.12%" in row
    assert row.count("mk-bad") == 1 and row.count("mk-good") == 2, row   # after; before, pulse
    assert "mk-bad" not in _row(tr, "ideal")
    assert "Ringing beside the grid lines" in tr and "Trail beside the grid lines" in tr
    glance = _row(_section(html, "glance"), "ringing")
    assert "6.2%" in glance
    # the pooled profile is charted for both captures
    assert '"id": "chart-grid-line"' in html

    # too few grid lines in the picture: the pulse on grey stands in, and the report says so
    few = _cap("few")
    few["pulse_response"]["grid_lines"] = {"status": "not_measured", "segments_used": 2,
                                           "segments_total": 8}
    few["pulse_response"]["summary"].update({"ringing_pct": 1.3,
                                             "ringing_source": "pulse_on_grey"})
    html = tp_compare.render_page([few])
    tr = _section(html, "transient")
    assert "too few grid lines are in the picture" in tr
    assert "1.3%" in _row(_section(html, "glance"), "few")


def test_vertical_and_position_sections():
    c = _cap("dvd", _meta__raster_in=[720, 480])
    r = c["_meta"]["raster"]
    r.update({"row_offset": -5, "chart_rows_visible": [5, 484]})
    r["lines_lost"].update({"top": 5, "bottom": 1})
    r["lines_off_raster"].update({"top": 5, "bottom": 1})
    moved = _cap("moved")
    m = moved["_meta"]["raster"]
    m.update({"row_offset": -3, "shift_x_px": -0.46, "shift_x_ns": -34.0,
              "field_parity_swapped": True})
    m["lines_lost"].update({"top": 6})
    m["lines_off_raster"].update({"top": 3})
    m["lines_blanked"].update({"top": 1})
    m["lines_other_content"] = {"top": 2, "bottom": 0}
    m["px_lost"].update({"left": 10})
    html = tp_compare.render_page([c, moved, _cap("plain")])
    pos = _section(html, "position")
    assert "chart rows 5 to 484" in _row(pos, "dvd") and "720\u00d7480" in _row(pos, "dvd")
    assert "field parity" not in _row(pos, "dvd")
    mrow = _row(pos, "moved")
    assert "3 lines high" in mrow and "field parity reversed" in mrow
    assert "3 off-raster, 1 blanked, 2 other content" in mrow
    assert f"{MINUS}0.46 px" in mrow and f"{MINUS}34 ns" in mrow
    assert "nominal" in _row(pos, "plain")
    assert "mk-bad" not in pos, "picture position is not graded"
    ver = _section(html, "vertical")
    assert _row(ver, "plain").count("100%") == 3
    assert "TVL</td>" in _row(ver, "plain")


def test_decoder_section_marks_the_best_candidate():
    c = _cap("comb")
    c["decoder_class"] = {
        "decoder_class": "comb_2d", "label": "2D (line) comb",
        "detail": "no hanging dots: an adaptive comb", "confidence": 1.0,
        "evidence": {"candidate_confidences": {"comb_2d": 1.0, "comb_3d": 0.5,
                                               "component": 0.25, "notch": 0.0}}}
    html = tp_compare.render_page([c])
    row = _row(_section(html, "decoder"), "comb")
    assert "2D (line) comb" in row and "an adaptive comb" in row
    assert "<b>1.00</b>" in row and "<b>0.50</b>" not in row
    assert "decoder guess: 2D (line) comb" in _section(html, "glance")


def test_tolerance_bands_are_listed():
    html = tp_compare.render_page([_cap("ideal")])
    app = _section(html, "appendix")
    for band in tp_tolerances.BANDS.values():
        assert band["label"].replace("&", "&amp;") in app, band["label"]
    assert "within \u00b12%" in app and f"at least {MINUS}1 dB" in app


def test_charts_carry_one_dataset_per_capture_in_fixed_colours():
    html = tp_compare.render_page([_cap("a"), _cap("b"), _cap("c")])
    m = re.search(r"var charts = (\[.*?\]);\n", html, re.S)
    charts = json.loads(m.group(1))
    ids = [c["id"] for c in charts]
    assert ids == ["chart-resolution", "chart-levels", "chart-grid-line",
                   "chart-pulse-pulse_wog", "chart-pulse-pulse_wob",
                   "chart-pulse-pulse_bow"], ids
    for chart in charts:
        assert [d["label"] for d in chart["datasets"]] == ["a", "b", "c"]
        assert [d["color"] for d in chart["datasets"]] == tp_compare.SERIES[:3]
        n = {len(d["data"]) for d in chart["datasets"]}
        assert len(n) == 1, "datasets share their x positions by index"
    res = charts[0]
    assert [r["y"] for r in res["refLines"]] == [-3.0, -6.0]
    assert 1.5 < res["datasets"][0]["data"][0]["x"] < 1.7
    assert abs(res["datasets"][0]["data"][0]["y"]) < 0.3
    # the same colours key the rows
    assert f'style="background:{tp_compare.SERIES[1]}"></span>b</th>' in html
    # rendering again starts from a clean list
    again = tp_compare.render_page([_cap("a")])
    assert again.count('"id": "chart-resolution"') == 1


def test_a_capture_with_nothing_measured_still_renders():
    bare = {"_meta": {"capture": "/c/bare.mov",
                      "schema_version": tp_compare.SCHEMA_VERSION}}
    html = tp_compare.render_page([bare, _cap("full")])
    assert tp_compare.DASH in _row(_section(html, "glance"), "bare")
    assert "</span>bare</th>" in _section(html, "position")
    alone = tp_compare.render_page([bare])
    assert '<section id="glance">' in alone and "canvas" not in alone.split("<body>")[1]


def test_sidecar_images_are_embedded_when_present():
    tmp = tempfile.mkdtemp(prefix="tp_compare_test_")
    try:
        import cv2
        import numpy as np
        c = _cap("pic")
        path = os.path.join(tmp, "pic_stage2.json")
        with open(path, "w") as f:
            json.dump(c, f)
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        for suffix in ("_overlay.png", "_wedge.png", "_overview_burst_300TVL.png"):
            cv2.imwrite(os.path.join(tmp, "pic_stage2" + suffix), img)
        # the last appendix draws its own pictures: leave it out of the count
        measured = lambda page: page[:page.index('<section id="measures">')]
        html = measured(tp_compare.render_page([tp_compare.load_capture(path)]))
        # three sidecars, and the ideal chart's crop beside the burst
        assert html.count("data:image/png;base64,") == 4
        assert html.count('class="burst ideal"') == 1
        assert "Frequency wedge as captured" in html
        assert "300 TVL diagonal burst as captured" in html
        assert "400 TVL diagonal burst as captured" not in html
        assert "Where each measurement was taken" in html
        plain = measured(tp_compare.render_page([_cap("pic")]))
        assert "data:image/png" not in plain
        assert "Where each measurement was taken" not in plain
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_every_measured_section_shows_its_crops_with_the_ideal_first():
    """Sections 2, 5, 6 and 7 each show the chart feature they measure,
    as captured, after the same crop from the ideal chart."""
    import cv2
    import numpy as np
    import tp_overview_crops
    tmp = tempfile.mkdtemp(prefix="tp_compare_test_")
    try:
        caps = []
        for name in ("one", "two"):
            path = os.path.join(tmp, f"{name}_stage2.json")
            with open(path, "w") as f:
                json.dump(_cap(name), f)
            for suffix in tp_overview_crops.output_suffixes().values():
                cv2.imwrite(os.path.splitext(path)[0] + suffix,
                            np.zeros((8, 8, 3), dtype=np.uint8))
            caps.append(tp_compare.load_capture(path))
        html = tp_compare.render_page(caps)
        for sid, caption in (
                ("levels", "PLUGE as captured (3x): white, grey and black cells"),
                ("chroma", "Colour bursts as captured (3x): 0.5, 1.0 and 1.5 MHz"),
                ("transient", "2T pulses as captured (3x): on grey, on black, on white"),
                ("vertical", "Vertical bursts as captured (3x): 100, 200 and 300 TV lines")):
            sec = _section(html, sid)
            assert f'<div class="figs-title">{caption}</div>' in sec, sid
            figs = re.findall(r'<figure class="strip[^"]*">.*?<figcaption>(.*?)</figcaption>',
                              sec, re.S)
            assert figs == [tp_compare.IDEAL_LABEL, "one", "two"], (sid, figs)
        ideal = re.findall(r'<figure class="[^"]*ideal"><img src="([^"]+)"', html)
        assert len(ideal) == len(tp_overview_crops.output_suffixes())
        assert len(set(ideal)) == len(ideal), "each crop has its own reference"
        assert "cannot be told from its surround" in _section(html, "levels")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_level_references_are_shown_as_swatches():
    dim = _cap("dim")
    for p in dim["levels"]["points"]:
        p["measured_y10"] = 64.0 + (p["ideal_y10"] - 64.0) * 0.9
    cut = _cap("cut")
    for p in cut["levels"]["points"]:
        if p["pct"] == 100.0:
            p.update({"status": "out_of_frame", "measured_y10": None})
    html = tp_compare.render_page([_cap("ideal"), dim, cut])
    lev = _section(html, "levels")
    table = lev[lev.index("<h3>The level references</h3>"):]
    table = table[:table.index("</table>")]
    heads = re.findall(r"<th>([^<]*%[^<]*)</th>", table)
    assert heads[0] == "0% black" and heads[-1] == "100% white", heads
    assert heads == sorted(heads, key=lambda h: float(h.split("%")[0]))
    assert "20%" in heads and "50%" in heads and "7.5%" in heads
    # one pair of swatches per level: the chart, then as delivered
    row = _row(table, "ideal")
    assert row.count('class="swatch"') == 2 * len(heads)
    assert 'title="chart" style="background:rgb(255,255,255)"' in row
    assert 'title="as delivered" style="background:rgb(0,0,0)"' in row
    # a 10% gain loss: white is delivered at 90% and says so
    drow = _row(table, "dim")
    assert 'title="as delivered" style="background:rgb(230,230,230)"' in drow
    assert f"{MINUS}10.0%" in drow and f"{MINUS}5.0%" in drow
    # a reference outside the picture is not drawn
    crow = _row(table, "cut")
    assert crow.count('class="swatch"') == 2 * (len(heads) - 1)
    assert "not measured" in crow


def test_number_formatting():
    assert tp_compare._num(-0.04, "{:+.1f}", " dB") == "0.0 dB"
    assert tp_compare._num(0.04, "{:+.1f}", " dB") == "0.0 dB"
    assert tp_compare._num(-1.26, "{:+.1f}", " dB") == f"{MINUS}1.3 dB"
    assert tp_compare._num(None) == tp_compare.DASH
    assert tp_compare._num(float("nan")) == tp_compare.DASH
    assert tp_compare._pct(93.4) == "93%" and tp_compare._pct(0.84) == "0.8%"
    assert "mk-" not in tp_compare._td("1", "luma_gain_pct", None)
    assert "mk-warn" in tp_compare._td("1", "luma_gain_pct", 3.0)
    assert 'aria-label="outside both bands"' in tp_compare._td("1", "luma_gain_pct", -9.0)


TESTS = [
    test_schema_version_matches_tp_measure,
    test_old_measurement_files_are_rejected_with_instructions,
    test_report_tool_measures_again_when_the_file_is_old,
    test_sections_come_in_order_of_importance_with_no_score,
    test_row_labels_are_the_same_everywhere,
    test_capture_labels,
    test_capture_names_are_read_into_their_fields,
    test_more_captures_than_colours_are_coloured_by_how_the_signal_arrived,
    test_an_svideo_capture_is_not_given_a_decoder_guess,
    test_names_are_escaped_in_html_and_in_the_chart_script,
    test_ideal_capture_is_all_good_with_nothing_to_note,
    test_gain_error_is_signed_and_marked,
    test_clipping_and_notes_are_reported_beside_the_capture,
    test_regions_outside_the_picture_are_noted_not_scored,
    test_resolution_points_are_graded_and_beyond_range_is_good,
    test_a_deep_notch_does_not_flatten_the_response_chart,
    test_partial_wedge_is_explained,
    test_yc_section_values_and_not_applicable_sources,
    test_colour_section_shows_swatches_errors_and_matrix,
    test_chroma_resolution_and_delay,
    test_transient_section,
    test_ringing_comes_from_the_grid_lines_and_a_wide_line_is_not_ringing,
    test_vertical_and_position_sections,
    test_decoder_section_marks_the_best_candidate,
    test_tolerance_bands_are_listed,
    test_charts_carry_one_dataset_per_capture_in_fixed_colours,
    test_a_capture_with_nothing_measured_still_renders,
    test_sidecar_images_are_embedded_when_present,
    test_every_measured_section_shows_its_crops_with_the_ideal_first,
    test_level_references_are_shown_as_swatches,
    test_number_formatting,
]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {str(e)[:600]}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
