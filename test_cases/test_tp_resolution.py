#!/usr/bin/env python3
"""Tests for luma resolution: the frequency wedge, the fixed bursts and
the radial wedge, validated against filters of known response."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import scipy.ndimage as ndi
import tp_chart
import tp_fixtures
import tp_freq
import tp_measure
import tp_synthesize

FS = tp_chart.NTSC_SAMPLE_RATE_MHZ
SIGMA = 0.62          # px; the blur used as a filter of known response


def _gauss_response(mhz, sigma_px):
    """Amplitude response of the blur _blurred_source applies: that of
    the sampled, truncated kernel, taken from its impulse response."""
    impulse = np.zeros(65)
    impulse[32] = 1.0
    k = ndi.gaussian_filter1d(impulse, sigma_px, mode="constant")
    n = np.arange(65) - 32
    return float(np.sum(k * np.cos(2.0 * np.pi * mhz / FS * n)))


def _freq_at(db, sigma_px):
    """Frequency at which the blur's response is `db`."""
    fs = np.linspace(0.5, 6.5, 6001)
    resp = np.array([20.0 * math.log10(_gauss_response(f, sigma_px)) for f in fs])
    return float(fs[np.argmax(resp < db)])


F6 = _freq_at(-6.0, SIGMA)
F3 = _freq_at(-3.0, SIGMA)


def _raster(x0=0.0, x1=719.0, y0=0.0, y1=485.0):
    """A raster report for a capture that has lost picture at the edges."""
    return {"valid_box": {"x0": x0, "x1": x1, "y0": y0, "y1": y1},
            "px_lost": {"left": int(x0), "right": int(719 - x1)},
            "lines_lost": {"top": int(y0), "bottom": int(485 - y1)}}


IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _blurred_source(sigma_px, variant="standard"):
    Y, U, V = tp_synthesize.synthesize(720, 486, variant=variant)
    Yb = ndi.gaussian_filter1d(Y.astype(np.float64), sigma_px, axis=1, mode="nearest")
    return np.rint(Yb).astype(Y.dtype), U, V


def _capture(sigma_px=None, **kw):
    if sigma_px:
        kw["source"] = _blurred_source(sigma_px)
    Y, U, V, truth = tp_fixtures.simulate_capture(**kw)
    Yc, Uc, Vc, loc, _ = tp_measure.locate_and_place(Y, U, V)
    assert loc["quality_flag"] in ("ok", "degraded"), loc["quality_reason"]
    return Yc, Uc, Vc, loc, truth


def _resolution(sigma_px=None, span="truth", **kw):
    Yc, Uc, Vc, loc, truth = _capture(sigma_px, **kw)
    if span == "truth":
        span = truth["luma_gain"] * 876.0
    return tp_freq.measure_resolution(
        [(Yc, Uc, Vc)], np.asarray(loc["affine_matrix"], dtype=np.float64),
        loc["raster"], float(loc["scale_x"]), span)


# ---------------------------------------------------------------------
# the wedge
# ---------------------------------------------------------------------

def test_ideal_wedge_reads_full_amplitude_to_the_tip():
    r = _resolution()
    assert r["status"] == "ok" and r["coverage"] == 1.0
    assert len(r["curve"]) >= 40
    assert r["min_measured_mhz"] < 1.7 and r["max_measured_mhz"] > 5.3
    for c in r["curve"]:
        assert abs(c["amplitude_pct"] - 100.0) < 1.0, c
        assert abs(c["tvl"] - c["mhz"] * tp_chart.TVL_PER_MHZ) < 1e-6
    for key in ("minus_3db", "minus_6db"):
        assert r[key]["limit"] == "beyond_range"
        assert r[key]["text"].startswith(">5.4 MHz (>42"), r[key]["text"]
    assert abs(r["low_frequency_amplitude_pct"] - 100.0) < 0.5
    assert set(r["response_at"]) == {"3", "3.58", "4.2", "5"}
    assert all(abs(v["response_db"]) < 0.1 for v in r["response_at"].values())
    assert r["reference"] == "capture black-to-white span"


def test_wedge_matches_a_filter_of_known_response():
    """A Gaussian blur whose -3 and -6 dB points fall inside the wedge."""
    sigma = SIGMA
    assert 2.5 < F3 < F6 < 5.2, (F3, F6)
    r = _resolution(sigma)
    for c in r["curve"]:
        want = _gauss_response(c["mhz"], sigma) * 100.0
        assert abs(c["amplitude_pct"] - want) < 0.5, (c["mhz"], c["amplitude_pct"], want)
    m6 = r["minus_6db"]
    assert m6["limit"] is None and abs(m6["mhz"] - F6) < 0.03, (m6, F6)
    assert abs(m6["tvl"] - m6["mhz"] * tp_chart.TVL_PER_MHZ) < 1e-6
    assert "MHz" in m6["text"] and "TVL" in m6["text"]
    assert abs(r["minus_3db"]["mhz"] - F3) < 0.03, (r["minus_3db"], F3)
    for key, v in r["response_at"].items():
        want_db = 20.0 * math.log10(_gauss_response(v["mhz"], sigma))
        assert abs(v["response_db"] - want_db) < 0.3, (key, v, want_db)


def test_response_is_relative_to_the_captures_own_levels():
    """A gain and black-level error must not move the curve."""
    sigma = SIGMA
    ref = _resolution(sigma)
    r = _resolution(sigma, luma_gain=0.88, luma_offset=25)
    for a, b in zip(ref["curve"], r["curve"]):
        assert abs(a["amplitude_pct"] - b["amplitude_pct"]) < 0.6, (a, b)
    assert abs(r["minus_6db"]["mhz"] - ref["minus_6db"]["mhz"]) < 0.03
    # Against the nominal 876 codes the same capture reads 12% low
    # everywhere, which is the error this normalisation removes.
    nominal = _resolution(sigma, span=None, luma_gain=0.88, luma_offset=25)
    assert nominal["reference"].startswith("nominal")
    assert abs(nominal["low_frequency_amplitude_pct"]
               - 0.88 * ref["low_frequency_amplitude_pct"]) < 1.0


def test_wedge_follows_the_picture():
    """Shifted, scaled and trimmed pictures read the same curve. (Whole
    pixel shifts: the fixture's sub-pixel shift is itself a filter.)"""
    sigma = SIGMA
    ref = _resolution(sigma)
    r = _resolution(sigma, shift_x=3.0, shift_y=-4, blank_top=3)
    for a, b in zip(ref["curve"], r["curve"]):
        assert abs(a["amplitude_pct"] - b["amplitude_pct"]) < 1.0, (a, b)
    assert r["status"] == "ok"
    # The DVD chart is 0.37% narrower: the same fan against a frequency
    # axis that much higher.
    r = _resolution(scale_x=0.9963)
    full = _resolution()
    assert abs(r["max_measured_mhz"] / full["max_measured_mhz"] - 1 / 0.9963) < 5e-4
    assert all(abs(c["amplitude_pct"] - 100.0) < 2.0
               for c in r["curve"] if c["mhz"] < 2.5)


def test_truncated_wedge_reports_what_it_could_measure():
    frames = [tp_synthesize.synthesize(720, 486)]
    r = tp_freq.measure_resolution(frames, IDENTITY, _raster(y1=325.0), 1.0, 876.0)
    assert r["status"] == "partial" and 0.5 < r["coverage"] < 1.0
    assert 4.5 < r["max_measured_mhz"] < 5.0
    assert r["minus_6db"]["limit"] == "beyond_range"
    assert r["minus_6db"]["text"].startswith(f">{r['max_measured_mhz']:.1f} MHz")
    assert r["response_at"]["5"]["amplitude_pct"] is None      # not reached
    assert r["response_at"]["4.2"]["amplitude_pct"] is not None

    # the whole wedge is blanked
    r = tp_freq.measure_resolution(frames, IDENTITY, _raster(x1=530.0), 1.0, 876.0)
    assert r["status"] == "out_of_frame" and r["curve"] == []
    assert r["minus_6db"]["mhz"] is None and r["minus_6db"]["text"] == "not measured"
    assert r["max_measured_mhz"] is None


def test_noise_does_not_move_the_curve():
    sigma = SIGMA
    ref = _resolution(sigma)
    r = _resolution(sigma, noise_sigma=8.0)
    for a, b in zip(ref["curve"], r["curve"]):
        assert abs(a["amplitude_pct"] - b["amplitude_pct"]) < 2.5, (a, b)
    assert abs(r["minus_6db"]["mhz"] - ref["minus_6db"]["mhz"]) < 0.08


def test_crossing_rules():
    def curve(points):
        return [{"mhz": f, "response_db": d} for f, d in points]
    cross = tp_freq._crossing
    # one noisy bin below the line is not a crossing
    c = cross(curve([(2, 0), (3, -1), (3.5, -7), (4, -1), (5, -2)]), -6.0)
    assert c["limit"] == "beyond_range" and c["mhz"] == 5
    # falls and stays: interpolated between the bracketing points
    c = cross(curve([(2, 0), (3, -2), (4, -4), (5, -8), (5.4, -12)]), -6.0)
    assert c["limit"] is None and abs(c["mhz"] - 4.5) < 1e-6, c
    # already below at the first point
    c = cross(curve([(1.6, -9), (2, -10), (3, -12)]), -6.0)
    assert c["limit"] == "below_range" and c["text"].startswith("<1.6 MHz")
    assert cross([], -6.0)["text"] == "not measured"


# ---------------------------------------------------------------------
# the fixed bursts, as cross-checks
# ---------------------------------------------------------------------

def test_bursts_agree_with_the_wedge():
    for sigma in (None, SIGMA):
        r = _resolution(sigma)
        vertical = [b for b in r["bursts"] if b["direction"] == "vertical"]
        assert {b["id"] for b in vertical} == {
            "BURST_3p58", "BURST_300TVL_V", "BURST_400TVL_V", "BURST_4p43",
            "BURST_4p286_SECAM"}
        for b in r["bursts"]:
            want = 100.0 * (_gauss_response(b["mhz"], sigma) if sigma else 1.0)
            assert b["status"] == "ok"
            assert abs(b["amplitude_pct"] - want) < 0.5, (b["id"], b["amplitude_pct"], want)
        for b in vertical:
            assert abs(b["difference_pct"]) < 0.5, (b["id"], b["difference_pct"])
        for b in r["bursts"]:
            if b["direction"] == "diagonal":
                assert b["difference_pct"] is None


def test_burst_out_of_picture_is_not_measured():
    frames = [tp_synthesize.synthesize(720, 486)]   # the top 110 lines are lost
    r = tp_freq.measure_resolution(frames, IDENTITY, _raster(y0=110.0), 1.0, 876.0)
    by = {b["id"]: b for b in r["bursts"]}
    assert by["BURST_3p58"]["status"] == "out_of_frame"
    assert by["BURST_3p58"]["amplitude_pct"] is None
    assert by["BURST_4p286_SECAM"]["status"] == "ok"        # row 8 survives


# ---------------------------------------------------------------------
# the radial wedge
# ---------------------------------------------------------------------

def _radial(sigma_px=None, variant="standard", **kw):
    if variant != "standard":
        kw["source"] = tp_synthesize.synthesize(720, 486, variant=variant)
    Yc, Uc, Vc, loc, truth = _capture(sigma_px, **kw)
    return tp_measure.measure_radial_wedge(
        Yc, Uc, Vc, loc["affine_matrix"], span=truth["luma_gain"] * 876.0,
        scale_x=float(loc["scale_x"]), variant=loc["chart_variant"])


def test_radial_wedge_on_the_ideal_chart():
    rw = _radial()
    assert rw["n_wedge_pairs"] == 20 and rw["n_wedge_pairs_detected"] == 20
    assert rw["resolution_limit"]["tvl"] > 440, rw["resolution_limit"]
    assert abs(rw["hv_ratio"] - 1.0) < 0.03, rw["hv_ratio"]
    assert rw["cross_color_chroma_rms"] < 1.0
    rim = rw["radial_modulation_curve"][-1]
    assert rim["modulation_pct"] > 95.0, rim
    # finer detail lies toward the hub
    tvls = [g["tvl"] for g in rw["radial_modulation_curve"]]
    assert tvls == sorted(tvls, reverse=True)


def test_radial_wedge_separates_horizontal_from_vertical_loss():
    """A horizontal blur costs horizontal detail and leaves vertical."""
    ideal = _radial()
    rw = _radial(0.8)
    h, v = rw["resolution_limit_horizontal"], rw["resolution_limit_vertical"]
    assert h["tvl"] < 300 and h["limit"] is None, h
    assert v["tvl"] > h["tvl"] + 80, (h, v)
    assert abs(v["tvl"] - ideal["resolution_limit_vertical"]["tvl"]) < 60
    assert rw["hv_ratio"] < 0.9
    # The limit is found walking inward: every ring outside it resolves.
    lim = rw["resolution_limit_horizontal"]["radius_px"]
    for g in rw["radial_modulation_curve"]:
        if g["radius_px"] > lim + 0.5:
            assert g["modulation_h_pct"] >= 50.0, g


def test_radial_wedge_follows_the_picture_and_the_gain():
    ref = _radial()
    rw = _radial(shift_x=3.0, shift_y=-2, luma_gain=0.9)
    assert rw["n_wedge_pairs_detected"] == 20
    assert abs(rw["center_xy_capture"][0] - (626.5 + 3.0)) < 0.1
    assert abs(rw["hv_ratio"] - 1.0) < 0.05
    assert rw["cross_color_chroma_rms"] < 1.0
    a = ref["radial_modulation_curve"][-1]["modulation_pct"]
    b = rw["radial_modulation_curve"][-1]["modulation_pct"]
    assert abs(a - b) < 3.0, (a, b)


def test_dvd_star_has_19_spoke_pairs():
    rw = _radial(variant="dvd")
    assert rw["n_wedge_pairs"] == 19 and rw["n_wedge_pairs_detected"] == 19
    assert rw["radial_modulation_curve"][-1]["modulation_pct"] > 95.0
    assert tp_chart.radial_wedge("dvd")["n_wedge_pairs"] == 19
    assert tp_chart.radial_wedge("standard")["n_wedge_pairs"] == 20


# ---------------------------------------------------------------------
# chroma resolution and Y/C delay (row-9 colour bursts)
# ---------------------------------------------------------------------

def _kernel_response(cycles_per_sample, sigma):
    impulse = np.zeros(65)
    impulse[32] = 1.0
    k = ndi.gaussian_filter1d(impulse, sigma, mode="constant")
    return float(np.sum(k * np.cos(2.0 * np.pi * cycles_per_sample * (np.arange(65) - 32))))


def _ideal():
    return tuple(p.copy() for p in tp_synthesize.synthesize(720, 486))


def test_ideal_chroma_bursts_read_full_response_and_no_delay():
    c = tp_freq.measure_chroma_resolution([_ideal()], IDENTITY)
    assert c["status"] == "ok"
    assert [round(b["mhz"], 1) for b in c["bursts"]] == [0.5, 1.0, 1.5]
    for b in c["bursts"]:
        assert abs(b["chroma_pct"] - 100.0) < 0.5, b
        assert abs(b["luma_pct"] - 100.0) < 0.5, b
        assert abs(b["delay_ns"]) < 1.0, b
    assert c["minus_3db"]["limit"] == "beyond_range"
    assert c["minus_3db"]["text"] == ">1.5 MHz"
    assert abs(c["delay"]["worst_ns"]) < 1.0


def test_chroma_delay_is_measured_in_nanoseconds():
    """Chroma one chroma sample (two luma pixels) to the right is
    148 ns late; to the left, 148 ns early."""
    Y, U, V = _ideal()
    for shift, want in ((1, 148.1), (-1, -148.1)):
        frames = [(Y, np.roll(U, shift, axis=1), np.roll(V, shift, axis=1))]
        c = tp_freq.measure_chroma_resolution(frames, IDENTITY)
        for b in c["bursts"]:
            assert abs(b["delay_ns"] - want) < 2.0, (shift, b)
            assert abs(b["chroma_pct"] - 100.0) < 0.5
        assert abs(c["delay"]["red_cyan_ns"] - want) < 2.0
        assert abs(c["delay"]["blue_yellow_ns"] - want) < 2.0
    # Only Cr late: the red/cyan bursts (mostly Cr) show it, the
    # blue/yellow burst (mostly Cb) much less.
    c = tp_freq.measure_chroma_resolution([(Y, U, np.roll(V, 1, axis=1))], IDENTITY)
    assert c["delay"]["red_cyan_ns"] > 100.0, c["delay"]
    assert abs(c["delay"]["blue_yellow_ns"]) < 40.0, c["delay"]
    assert abs(c["delay"]["worst_ns"] - c["delay"]["red_cyan_ns"]) < 1e-9


def test_chroma_response_matches_a_filter_of_known_response():
    sigma = 0.8                                   # chroma samples
    Y, U, V = _ideal()
    Ub = np.rint(ndi.gaussian_filter1d(U.astype(np.float64), sigma, axis=1,
                                       mode="nearest")).astype(U.dtype)
    Vb = np.rint(ndi.gaussian_filter1d(V.astype(np.float64), sigma, axis=1,
                                       mode="nearest")).astype(V.dtype)
    c = tp_freq.measure_chroma_resolution([(Y, Ub, Vb)], IDENTITY)
    for b in c["bursts"]:
        want = _kernel_response(b["mhz"] / (FS / 2.0), sigma) * 100.0
        assert abs(b["chroma_pct"] - want) < 1.0, (b["mhz"], b["chroma_pct"], want)
        assert abs(b["luma_pct"] - 100.0) < 0.5
        assert abs(b["delay_ns"]) < 2.0
    # response falls through -3 dB between 1.0 and 1.5 MHz
    r10 = _kernel_response(c["bursts"][1]["mhz"] / (FS / 2.0), sigma)
    r15 = _kernel_response(c["bursts"][2]["mhz"] / (FS / 2.0), sigma)
    assert 20 * math.log10(r10) > -3.0 > 20 * math.log10(r15)
    assert c["minus_3db"]["limit"] is None
    assert 1.0 < c["minus_3db"]["mhz"] < 1.5


def test_chroma_response_is_relative_to_the_captures_own_gains():
    Y, U, V = _ideal()
    Ug = np.rint(512 + 1.3 * (U.astype(np.float64) - 512)).astype(U.dtype)
    Vg = np.rint(512 + 1.3 * (V.astype(np.float64) - 512)).astype(V.dtype)
    Yg = np.rint(64 + 0.9 * (Y.astype(np.float64) - 64)).astype(Y.dtype)
    c = tp_freq.measure_chroma_resolution([(Yg, Ug, Vg)], IDENTITY,
                                          luma_gain=0.9, chroma_gain=1.3)
    for b in c["bursts"]:
        assert abs(b["chroma_pct"] - 100.0) < 0.6, b
        assert abs(b["luma_pct"] - 100.0) < 0.6, b


def test_chroma_bursts_follow_the_picture_and_report_loss():
    Y, U, V, truth = tp_fixtures.simulate_capture(shift_x=6, shift_y=-4)
    Yc, Uc, Vc, loc, _ = tp_measure.locate_and_place(Y, U, V)
    c = tp_freq.measure_chroma_resolution(
        [(Yc, Uc, Vc)], np.asarray(loc["affine_matrix"], dtype=np.float64),
        loc["raster"], float(loc["scale_x"]))
    for b in c["bursts"]:
        assert abs(b["chroma_pct"] - 100.0) < 1.0, b
        assert abs(b["delay_ns"]) < 3.0, b
    # the bottom 60 lines blanked: the colour bursts are gone
    c = tp_freq.measure_chroma_resolution([_ideal()], IDENTITY, _raster(y1=425.0))
    assert c["status"] == "out_of_frame"
    assert all(b["chroma_pct"] is None for b in c["bursts"])
    assert c["minus_3db"]["mhz"] is None and c["delay"]["worst_ns"] is None


# ---------------------------------------------------------------------
# vertical resolution (100 / 200 / 300 TVL bursts)
# ---------------------------------------------------------------------

def test_ideal_vertical_bursts_read_full_amplitude():
    """The old FFT read 99 / 89 / 76% on a perfect chart: the 28-line
    window does not hold a whole number of cycles."""
    v = tp_freq.measure_vertical_resolution([_ideal()], IDENTITY)
    assert v["status"] == "ok"
    assert [b["tvl"] for b in v["bursts"]] == [100, 200, 300]
    for b in v["bursts"]:
        assert abs(b["amplitude_pct"] - 100.0) < 0.5, b
        assert b["residual_pct"] < 0.5
    assert set(v["response_at"]) == {"100", "200", "300"}


def test_vertical_response_matches_a_filter_of_known_response():
    sigma = 0.7                                   # lines
    Y, U, V = _ideal()
    Yb = np.rint(ndi.gaussian_filter1d(Y.astype(np.float64), sigma, axis=0,
                                       mode="nearest")).astype(Y.dtype)
    v = tp_freq.measure_vertical_resolution([(Yb, U, V)], IDENTITY)
    for b in v["bursts"]:
        want = _kernel_response(b["cycles_per_line"], sigma) * 100.0
        assert abs(b["amplitude_pct"] - want) < 1.0, (b["tvl"], b["amplitude_pct"], want)
    assert v["bursts"][2]["amplitude_pct"] < 60.0
    # a horizontal blur leaves them (almost: they are tilted 5 degrees) alone
    Yh = np.rint(ndi.gaussian_filter1d(Y.astype(np.float64), 0.8, axis=1,
                                       mode="nearest")).astype(Y.dtype)
    v = tp_freq.measure_vertical_resolution([(Yh, U, V)], IDENTITY)
    assert all(abs(b["amplitude_pct"] - 100.0) < 1.5 for b in v["bursts"])


def test_vertical_bursts_follow_levels_picture_and_loss():
    Y, U, V = _ideal()
    Yg = np.rint(64 + 0.85 * (Y.astype(np.float64) - 64)).astype(Y.dtype)
    v = tp_freq.measure_vertical_resolution([(Yg, U, V)], IDENTITY, span=0.85 * 876)
    assert all(abs(b["amplitude_pct"] - 100.0) < 0.6 for b in v["bursts"])
    # left 12 px of the chart missing: measured on the columns that remain
    v = tp_freq.measure_vertical_resolution([_ideal()], IDENTITY, _raster(x0=12.0))
    assert v["status"] == "partial"
    assert all(abs(b["amplitude_pct"] - 100.0) < 0.6 for b in v["bursts"])
    # everything left of x=60 missing: nothing to measure
    v = tp_freq.measure_vertical_resolution([_ideal()], IDENTITY, _raster(x0=60.0))
    assert v["status"] == "out_of_frame"
    assert all(b["amplitude_pct"] is None for b in v["bursts"])


TESTS = [
    test_ideal_wedge_reads_full_amplitude_to_the_tip,
    test_wedge_matches_a_filter_of_known_response,
    test_response_is_relative_to_the_captures_own_levels,
    test_wedge_follows_the_picture,
    test_truncated_wedge_reports_what_it_could_measure,
    test_noise_does_not_move_the_curve,
    test_crossing_rules,
    test_bursts_agree_with_the_wedge,
    test_burst_out_of_picture_is_not_measured,
    test_radial_wedge_on_the_ideal_chart,
    test_radial_wedge_separates_horizontal_from_vertical_loss,
    test_radial_wedge_follows_the_picture_and_the_gain,
    test_dvd_star_has_19_spoke_pairs,
    test_ideal_chroma_bursts_read_full_response_and_no_delay,
    test_chroma_delay_is_measured_in_nanoseconds,
    test_chroma_response_matches_a_filter_of_known_response,
    test_chroma_response_is_relative_to_the_captures_own_gains,
    test_chroma_bursts_follow_the_picture_and_report_loss,
    test_ideal_vertical_bursts_read_full_amplitude,
    test_vertical_response_matches_a_filter_of_known_response,
    test_vertical_bursts_follow_levels_picture_and_loss,
]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {str(e)[:500]}")
    if failed:
        print(f"\n{failed}/{len(TESTS)} tests failed")
        sys.exit(1)
    print(f"\nAll {len(TESTS)} tests passed")


if __name__ == "__main__":
    main()
