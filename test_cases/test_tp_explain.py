#!/usr/bin/env python3
"""Tests for tp_explain: the example pictures show the stated amount of
the thing they illustrate, and the report carries them."""

import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tp_chart
import tp_explain


def _grey(image):
    return image.astype(np.float64).mean(axis=2)


def _rows(key):
    entry = next(e for e in tp_explain.EXPLAINERS if e["id"] == key)
    return entry["examples"]()


def test_every_explainer_has_text_and_a_row_of_same_sized_pictures():
    ids = [e["id"] for e in tp_explain.EXPLAINERS]
    assert ids == ["db", "mhz", "levels", "rms", "ns", "colour", "ringing"], ids
    for e in tp_explain.EXPLAINERS:
        assert e["title"] and e["caption"] and len(e["text"]) >= 2, e["id"]
        examples = e["examples"]()
        assert 4 <= len(examples) <= 6, e["id"]
        shapes = {image.shape for _, image in examples}
        assert len(shapes) == 1, (e["id"], shapes)
        for label, image in examples:
            assert label and image.dtype == np.uint8 and image.shape[2] == 3
            assert image.shape[0] >= 40 and image.shape[1] >= 100


def test_decibel_examples_have_the_stated_contrast():
    examples = _rows("db")
    assert len(examples) == len(tp_explain.DB_STEPS)
    full = _grey(examples[0][1]).std()
    assert full > 60.0                                  # a full-contrast burst
    for db, (label, image) in zip(tp_explain.DB_STEPS, examples):
        want = 10.0 ** (db / 20.0)
        got = _grey(image).std() / full
        assert abs(got - want) < 0.02, (db, got, want)
        assert f"{want * 100:.0f}%" in label or db == 0, label
    assert "71%" in examples[2][0] and "50%" in examples[3][0]


def test_frequency_examples_are_labelled_in_both_units_and_get_finer():
    examples = _rows("mhz")
    widths = []
    for mhz, (label, image) in zip(tp_explain.FREQUENCIES_MHZ, examples):
        assert f"{mhz:g} MHz" in label
        assert f"{mhz * tp_chart.TVL_PER_MHZ:.0f} TV lines" in label
        row = _grey(image)[image.shape[0] // 2]
        mid = (row.max() + row.min()) / 2.0
        assert row.max() > 200 and row.min() < 60       # the slice holds stripes only
        edges = np.flatnonzero(np.diff((row > mid).astype(int)) != 0)
        assert 9 <= len(edges) <= 12, (mhz, len(edges))  # five cycles at every frequency
        widths.append(int(edges[-1] - edges[0]))
    assert all(b < a for a, b in zip(widths, widths[1:])), widths    # ... ever narrower
    # no tick mark: the grey either side of the stripes is plain
    for _, image in examples:
        g = _grey(image)
        for flank in (g[:, :12], g[:, -12:]):
            assert flank.std() < 1.0 and 100.0 < flank.mean() < 150.0


def test_level_examples_show_gain_clipping_and_setup():
    chart, low, clipped, setup = [_grey(image) for _, image in _rows("levels")]
    third = chart.shape[1] // 3
    white, black = slice(8, third - 8), slice(2 * third + 8, chart.shape[1] - 8)
    # the white cell: an inner 100% square on a 94% surround
    assert chart[:, white].max() == 255.0
    assert 235.0 < np.percentile(chart[:, white], 30) < 250.0
    assert low[:, white].max() < 250.0                   # gain -5%: white no longer white
    inner = clipped[20:-20, white]
    assert np.percentile(inner, 30) == 255.0             # surround now at the clip level
    # the black cell: raised by 7.5 IRE
    assert chart[20:-20, black].min() == 0.0
    assert 15.0 < setup[20:-20, black].min() < 25.0      # 7.5% of 255


def _colourfulness(image):
    f = image.astype(np.float64)
    return float(np.abs(f - f.mean(axis=2, keepdims=True)).mean())


def test_rms_examples_grow_from_no_colour():
    examples = _rows("rms")
    amounts = [_colourfulness(image) for _, image in examples]
    assert amounts[0] < 0.5                              # the chart: black and white
    assert all(b > a for a, b in zip(amounts, amounts[1:])), amounts
    assert amounts[-1] > 10.0 * amounts[1]
    for pct, (label, _) in zip(tp_explain.RMS_STEPS_PCT[1:], examples[1:]):
        assert f"{pct:g}% RMS" in label


def test_delay_examples_move_the_colour_and_not_the_brightness():
    examples = _rows("ns")
    base = examples[0][1].astype(np.float64)
    moved = [np.abs(image.astype(np.float64) - base).mean() for _, image in examples]
    assert moved[0] == 0.0
    assert all(b > a for a, b in zip(moved, moved[1:])), moved
    assert "75 ns" in examples[1][0] and "1 px" in examples[1][0]
    assert "300 ns" in examples[3][0] and "4 px" in examples[3][0]


def test_colour_examples_turn_the_hue_and_then_fade():
    chart, hue5, hue15, fade10, fade30 = [image.astype(np.float64)
                                           for _, image in _rows("colour")]
    d5, d15 = np.abs(hue5 - chart).mean(), np.abs(hue15 - chart).mean()
    assert 0.0 < d5 < d15
    c = [_colourfulness(x) for x in (chart, fade10, fade30)]
    assert c[0] > c[1] > c[2]
    assert abs(_colourfulness(hue15) - c[0]) < 0.15 * c[0]     # turned, not faded


def test_ringing_examples_ring_by_the_stated_amount():
    import tp_measure
    for pct, (label, image) in zip(tp_explain.RINGING_STEPS_PCT, _rows("ringing")):
        g = _grey(image)
        scale = 4
        profile = g[g.shape[0] // 2, scale // 2::scale]          # one sample per chart pixel
        line = tp_measure.line_transient(profile, 0.0, float(np.argmax(profile)), +1) \
            if len(profile) > 2 * tp_measure._RING_MARGIN_PX else None
        if line is None:                                         # crop narrower than the measure
            base = float(np.median(np.r_[profile[:6], profile[-6:]]))
            height = profile.max() - base
            lobe = max(0.0, (base - profile.min()) / height * 100.0)
        else:
            lobe = line["ringing_pct"]
        assert abs(lobe - pct) < 1.5, (pct, lobe)
        assert (f"{pct:g}%" in label) or pct == 0


def test_figures_are_png_data_urls_keyed_by_explainer():
    figs = tp_explain.figures()
    assert set(figs) == {e["id"] for e in tp_explain.EXPLAINERS}
    for key, row in figs.items():
        assert row, key
        for label, url in row:
            assert url.startswith("data:image/png;base64,") and len(url) > 200


def test_report_ends_with_the_explainers():
    import tp_compare
    from html import escape as html_escape
    html = tp_compare.render_page([])
    assert '<a href="#measures">Reading the measures</a>' in html
    section = html[html.index('<section id="measures">'):]
    assert html.index('<section id="measures">') > html.index('<section id="appendix">')
    for e in tp_explain.EXPLAINERS:
        assert f'id="measure-{e["id"]}"' in section
        assert html_escape(e["caption"]) in section
    assert "20 &times; log10" in section and "One IRE is 1%" in section
    assert section.count('<figure class="explain">') == sum(
        len(e["examples"]()) for e in tp_explain.EXPLAINERS)
    assert len(re.findall(r'<img src="data:image/png;base64,', section)) == \
        section.count('<figure class="explain">')


TESTS = [
    test_every_explainer_has_text_and_a_row_of_same_sized_pictures,
    test_decibel_examples_have_the_stated_contrast,
    test_frequency_examples_are_labelled_in_both_units_and_get_finer,
    test_level_examples_show_gain_clipping_and_setup,
    test_rms_examples_grow_from_no_colour,
    test_delay_examples_move_the_colour_and_not_the_brightness,
    test_colour_examples_turn_the_hue_and_then_fade,
    test_ringing_examples_ring_by_the_stated_amount,
    test_figures_are_png_data_urls_keyed_by_explainer,
    test_report_ends_with_the_explainers,
]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
