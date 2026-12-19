#!/usr/bin/env python3
"""Tests for tp_measure: frame extraction, padding, sampling, JSON."""

import sys, os, json, tempfile, shutil, subprocess
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tp_chart
import tp_synthesize
import tp_measure


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write_synthesized_prores(path, width, height, frames=10):
    """Encode a synthesized SW2 frame as ProRes 422 HQ at the given raster.

    The synthesizer produces a single frame; we write `frames` copies so the
    extractor can pick frame 0 (or any small index).
    """
    Y, U, V = tp_synthesize.synthesize(width, height)
    raw = (Y.astype("<u2").tobytes()
           + U.astype("<u2").tobytes()
           + V.astype("<u2").tobytes())
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
        "-s", f"{width}x{height}",
        "-r", "30000/1001",
        "-i", "pipe:0",
        "-frames:v", str(frames),
        "-c:v", "prores_ks", "-profile:v", "3",
        "-pix_fmt", "yuv422p10le", "-vendor", "apl0",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for _ in range(frames):
        proc.stdin.write(raw)
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0


def test_extract_frame_yuv422p10le_720x486(tmp_dir):
    path = os.path.join(tmp_dir, "ideal.mov")
    _write_synthesized_prores(path, 720, 486)
    Y, U, V, meta = tp_measure.extract_frame(path, frame_index=0)
    assert Y.shape == (486, 720)
    assert U.shape == (486, 360)
    assert V.shape == (486, 360)
    assert meta["raster_in"] == [720, 486]
    # Center pixel of YEL tartan box should be at the expected Y10.
    yel = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "YEL")
    x, y, w, h = yel["ideal_box"]
    cx, cy = x + w // 2, y + h // 2
    assert abs(int(Y[cy, cx]) - yel["expected"]["y10"]) < 5


def test_pad_to_486_centers_when_no_chart_found():
    # A frame with no chart in it cannot be located; it is centred.
    Y_in = np.full((480, 720), 200, dtype=np.uint16)
    U_in = np.full((480, 360), 512, dtype=np.uint16)
    V_in = np.full((480, 360), 512, dtype=np.uint16)
    Y, U, V, offsets = tp_measure.pad_to_486(Y_in, U_in, V_in)
    assert Y.shape == (486, 720)
    assert offsets == {"top": 3, "bottom": 3, "left": 0, "right": 0,
                       "row_offset": -3}
    # Top 3 rows are grey-background; rows 3..483 are 200; bottom 3 are grey.
    assert (Y[:3, :] == tp_chart.GREY_BACKGROUND_Y10).all()
    assert (Y[3:483, :] == 200).all()
    assert (Y[483:, :] == tp_chart.GREY_BACKGROUND_Y10).all()


def test_extract_pad_720x480_dvd_like(tmp_dir):
    path = os.path.join(tmp_dir, "dvd.mov")
    Y, U, V = tp_synthesize.synthesize(720, 486)
    Y480 = Y[3:483, :]
    U480 = U[3:483, :]
    V480 = V[3:483, :]
    raw = (Y480.astype("<u2").tobytes()
           + U480.astype("<u2").tobytes()
           + V480.astype("<u2").tobytes())
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
        "-s", "720x480", "-r", "30000/1001",
        "-i", "pipe:0", "-frames:v", "5",
        "-c:v", "prores_ks", "-profile:v", "3",
        "-pix_fmt", "yuv422p10le", "-vendor", "apl0",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for _ in range(5):
        proc.stdin.write(raw)
    proc.stdin.close()
    proc.wait()
    Y, U, V, meta = tp_measure.extract_frame(path, frame_index=0)
    Y_padded, U_padded, V_padded, offsets = tp_measure.pad_to_486(Y, U, V)
    assert Y_padded.shape == (486, 720)
    assert offsets["top"] == 3 and offsets["bottom"] == 3


def test_pad_to_486_places_chart_rows_on_chart_rows():
    """Whatever lines a 480-line source dropped, chart row r lands on
    canvas row r."""
    import tp_fixtures
    Yi, Ui, Vi = tp_synthesize.synthesize(720, 486)
    for drop_top in (3, 4, 5):
        Y, U, V, _ = tp_fixtures.simulate_capture(out_height=480,
                                                  drop_top=drop_top)
        Yc, Uc, Vc, offsets = tp_measure.pad_to_486(Y, U, V)
        assert offsets["row_offset"] == -drop_top
        assert offsets["top"] == drop_top and offsets["bottom"] == 6 - drop_top
        lo, hi = drop_top, 480 + drop_top
        assert np.array_equal(Yc[lo:hi], Yi[lo:hi])
        assert np.array_equal(Vc[lo:hi], Vi[lo:hi])
    # A 486-line capture with the picture 3 lines high.
    Y, U, V, _ = tp_fixtures.simulate_capture(shift_y=-3)
    Yc, _, _, offsets = tp_measure.pad_to_486(Y, U, V)
    assert offsets["row_offset"] == -3 and offsets["top"] == 3
    assert np.array_equal(Yc[3:486], Yi[3:486])
    # An explicit offset is honoured without locating.
    Yc2, _, _, offsets2 = tp_measure.pad_to_486(Y, U, V, row_offset=-3)
    assert np.array_equal(Yc2, Yc) and offsets2 == offsets


def test_landmark_cross_check_flags_disagreement():
    ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    same = {"affine_matrix": np.array([[1.0, 0.0, 0.3], [0.0, 1.0, 0.0]])}
    out = tp_measure._landmark_cross_check(ident, same)
    assert out["available"] and out["agrees"] is True
    assert abs(out["max_disagreement_px"] - 0.3) < 1e-6
    # A fit with vertical scale 1.033 (what the old free affine produced
    # on a capture missing its top lines) disagrees by several px.
    wrong = {"affine_matrix": np.array([[1.0, 0.0, 0.0], [0.0, 1.033, -7.5]])}
    out = tp_measure._landmark_cross_check(ident, wrong)
    assert out["agrees"] is False and out["max_disagreement_px"] > 1.0
    none = {"affine_matrix": None, "quality_reason": "only 1 landmark(s) detected"}
    out = tp_measure._landmark_cross_check(ident, none)
    assert out["available"] is False and out["agrees"] is None


def _encode_prores(path, Y, U, V, n_frames=5):
    h = Y.shape[0]
    raw = (Y.astype("<u2").tobytes() + U.astype("<u2").tobytes()
           + V.astype("<u2").tobytes())
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
        "-s", f"720x{h}", "-r", "30000/1001",
        "-i", "pipe:0", "-frames:v", str(n_frames),
        "-c:v", "prores_ks", "-profile:v", "3",
        "-pix_fmt", "yuv422p10le", "-vendor", "apl0",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for _ in range(n_frames):
        proc.stdin.write(raw)
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0


def test_measure_shifted_capture_reports_position_and_measures_content(tmp_dir):
    """The headline requirement: a picture that is moved and truncated is
    reported as moved and truncated, and its content still measures
    correctly."""
    import tp_fixtures
    path = os.path.join(tmp_dir, "shifted.mov")
    Y, U, V, truth = tp_fixtures.simulate_capture(shift_y=-3, shift_x=2.0)
    _encode_prores(path, Y, U, V)
    data = tp_measure.measure(path, 0)
    reg = data["_meta"]["registration"]
    assert reg["method"] == "picture_locator"
    assert reg["quality_flag"] == "ok", reg["quality_reason"]
    assert reg["row_offset"] == -3
    assert abs(reg["shift_x_px"] - 2.0) < 0.1
    assert abs(reg["scale_x"] - 1.0) < 5e-4
    assert reg["landmark_check"]["agrees"] is True
    raster = data["_meta"]["raster"]
    assert raster["lines_lost"] == {"top": 3, "bottom": 0}
    assert raster["lines_off_raster"]["top"] == 3
    assert raster["chart_rows_visible"] == [3, 485]
    # Content: every colour and grey level reads as on an unshifted chart.
    assert [c["id"] for c in data["colors"]] == \
        ["yellow", "cyan", "blue", "red", "magenta", "green"]
    for c in data["colors"]:
        assert c["status"] == "ok", c
        assert max(abs(d) for d in c["delta_yuv10"]) < 4.0, c
    for g in data["gray_levels"]:
        assert g["status"] == "ok" and abs(g["delta_y10"]) < 3.0, g
    # Per-patch detail is kept for both sets, with the frames averaged.
    assert len(data["tartan"]) == 8 and len(data["tartan_right"]) == 8
    assert len(data["grays"]) == 4 and len(data["grays_right"]) == 4
    assert data["tartan"][0]["n_frames"] == 5
    assert all(v["status"] == "ok" for v in data["region_validity"].values())
    assert data["frequency_response"]["validity"]["status"] == "ok"
    assert data["pulse_response"]["regions"][0]["validity"]["status"] == "ok"
    assert abs(data["luma_scale"]["slope"] - 1.0) < 0.01
    assert abs(data["level_diagnosis"]["luma"]["gain"] - 1.0) < 0.01


def test_measure_survives_heavy_truncation_and_blanking(tmp_dir):
    """Top 20 lines gone, 12 px blanked at the left, two lines of other
    content, and a 6% gain error. What can be measured is measured
    correctly, what cannot is reported with the reason, and the level fit
    sees only the gain error."""
    import tp_fixtures
    path = os.path.join(tmp_dir, "heavy.mov")
    Y, U, V, truth = tp_fixtures.simulate_capture(
        shift_y=-20, blank_left=12, junk_top=2, luma_gain=0.94)
    _encode_prores(path, Y, U, V)
    data = tp_measure.measure(path, 0)
    assert data["_meta"]["registration"]["quality_flag"] == "ok"
    raster = data["_meta"]["raster"]
    assert raster["lines_lost"]["top"] == 22
    assert raster["lines_off_raster"]["top"] == 20
    assert raster["lines_other_content"]["top"] == 2
    assert raster["px_lost"]["left"] == 9
    by = {c["id"]: c for c in data["colors"]}
    # Blue exists only in the top tartan row, which is gone.
    assert by["blue"]["status"] == "out_of_frame"
    assert by["blue"]["measured_yuv10"] is None
    assert by["blue"]["reasons"] == ["top 22 chart lines missing"]
    black = tp_chart.BLACK_Y10
    for cid in ("yellow", "cyan", "red", "magenta", "green"):
        c = by[cid]
        assert c["status"] in ("ok", "partial"), c
        want_y = black + 0.94 * (c["ideal_yuv10"][0] - black)
        assert abs(c["measured_yuv10"][0] - want_y) < 4.0, c
        assert abs(c["delta_yuv10"][1]) < 4.0 and abs(c["delta_yuv10"][2]) < 4.0, c
    # Magenta's left-hand patch is half in the blanked columns: it is
    # measured on the half that is picture, and says so.
    mag = next(p for p in data["tartan"] if p["id"] == "MAG")
    assert mag["status"] == "partial" and mag["coverage"] < 0.7
    assert "left 9 px of the chart missing" in mag["reasons"]
    assert max(abs(mag["delta_yuv10"][1]), abs(mag["delta_yuv10"][2])) < 4.0
    for g in data["gray_levels"]:
        want = black + 0.94 * (g["ideal_y10"] - black)
        assert g["status"] == "ok" and abs(g["measured_y10"] - want) < 3.0, g
    assert abs(data["luma_scale"]["slope"] - 0.94) < 0.01
    assert abs(data["level_diagnosis"]["luma"]["gain"] - 0.94) < 0.01
    assert abs(data["level_diagnosis"]["chroma"]["gain"] - 1.0) < 0.02
    # The levels block sees the same gain error and no clipping.
    lv = data["levels"]
    assert abs(lv["luma"]["gain_pct"] + 6.0) < 0.5, lv["luma"]["gain_pct"]
    assert abs(lv["luma"]["black_ire"]) < 0.3
    assert {k: v["verdict"] for k, v in lv["clipping"].items()} == \
        {"white": "none", "black": "none", "chroma": "none"}
    assert lv["alerts"] == []
    assert all(p["windows_capture"] for p in lv["points"]
               if p["measured_y10"] is not None and "windows_capture" in p)
    # Resolution is measured against this capture's own span, so the gain
    # error does not show in it.
    res = data["resolution"]
    assert res["status"] == "ok" and res["validity"]["status"] == "ok"
    assert res["minus_6db"]["limit"] == "beyond_range"
    assert abs(res["span_codes"] - 0.94 * 876) < 5
    assert all(abs(c["amplitude_pct"] - 100.0) < 3.0 for c in res["curve"]), \
        [round(c["amplitude_pct"], 1) for c in res["curve"]]
    assert data["radial_wedge"]["n_wedge_pairs_detected"] == 20
    json.dumps(data, default=float)                 # the whole result serialises


def test_extract_frames_reads_consecutive_frames(tmp_dir):
    """One ffmpeg pass returns the requested run of frames, in order."""
    path = os.path.join(tmp_dir, "ramp.mov")
    h = 486
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
        "-s", f"720x{h}", "-r", "30000/1001",
        "-i", "pipe:0",
        "-c:v", "prores_ks", "-profile:v", "3",
        "-pix_fmt", "yuv422p10le", "-vendor", "apl0",
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(8):                       # frame i is flat grey 200 + 60 i
        Y = np.full((h, 720), 200 + 60 * i, dtype="<u2")
        C = np.full((h, 360), 512, dtype="<u2")
        proc.stdin.write(Y.tobytes() + C.tobytes() + C.tobytes())
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0
    frames, meta = tp_measure.extract_frames(path, 2, 4)
    assert meta["frames_read"] == 4 and meta["frame_index"] == 2
    levels = [float(f[0].mean()) for f in frames]
    for i, lv in enumerate(levels):
        assert abs(lv - (200 + 60 * (2 + i))) < 3.0, levels
    # Asking past the end returns what there is.
    frames, meta = tp_measure.extract_frames(path, 6, 5)
    assert meta["frames_read"] == 2
    Y1, U1, V1, meta1 = tp_measure.extract_frame(path, 3)
    assert abs(float(Y1.mean()) - 380.0) < 3.0 and "frames_read" not in meta1


def test_measure_480_line_5_1_crop(tmp_dir):
    import tp_fixtures
    path = os.path.join(tmp_dir, "dvd51.mov")
    Y, U, V, _ = tp_fixtures.simulate_capture(out_height=480, drop_top=5,
                                              scale_x=0.9962, shift_x=3.5)
    _encode_prores(path, Y, U, V)
    data = tp_measure.measure(path, 0)
    reg = data["_meta"]["registration"]
    assert reg["quality_flag"] == "ok", reg["quality_reason"]
    assert reg["row_offset"] == -5
    assert abs(reg["scale_x"] - 0.9962) < 5e-4
    assert abs(reg["shift_x_px"] - 3.5) < 0.15
    assert data["_meta"]["padding_offsets"]["top"] == 5
    assert data["_meta"]["padding_offsets"]["bottom"] == 1
    assert data["_meta"]["raster"]["lines_lost"] == {"top": 5, "bottom": 1}
    assert data["_meta"]["chart_variant"] == "standard"
    for g in data["grays"]:
        assert abs(g["delta_y10"]) < 4.0, g


def test_measure_dvd_variant(tmp_dir):
    import tp_fixtures
    path = os.path.join(tmp_dir, "dvdvar.mov")
    dvd = tp_synthesize.synthesize(720, 486, variant="dvd")
    Y, U, V, _ = tp_fixtures.simulate_capture(source=dvd, out_height=480,
                                              drop_top=5, scale_x=0.9962,
                                              shift_x=3.5)
    _encode_prores(path, Y, U, V)
    data = tp_measure.measure(path, 0)
    assert data["_meta"]["chart_variant"] == "dvd"
    assert data["_meta"]["registration"]["quality_flag"] == "ok"
    tris = data["geometry"]["fiducials"]["triangles"]
    assert all(tris[k] is not None for k in ("TL", "TR", "BL", "BR")), tris
    assert data["geometry"]["quality_flag"] == "ok", data["geometry"]["quality_reason"]
    circle = data["geometry"]["fiducials"]["circle"]
    assert abs(circle["rx_horizontal_px"] / circle["ry_vertical_px"]
               - 1.1 * 0.9962) < 0.004


def test_sample_region_on_synthesized_identity():
    Y, U, V = tp_synthesize.synthesize(720, 486)
    identity = np.array([[1, 0, 0], [0, 1, 0]], dtype=np.float32)
    yel = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "YEL")
    measurement = tp_measure.sample_region(Y, U, V, yel, identity)
    assert abs(measurement["measured_yuv10"][0] - yel["expected"]["y10"]) < 1.0
    assert abs(measurement["measured_yuv10"][1] - yel["expected"]["u10"]) < 1.0
    assert abs(measurement["measured_yuv10"][2] - yel["expected"]["v10"]) < 1.0
    assert abs(measurement["delta_yuv10"][0]) < 1.0
    assert abs(measurement["delta_yuv10"][1]) < 1.0
    assert abs(measurement["delta_yuv10"][2]) < 1.0


def test_sample_region_with_translation():
    Y, U, V = tp_synthesize.synthesize(720, 486)
    # Translate ideal -> capture by (5, 7): a YEL pixel at ideal (cx,cy) is
    # actually at (cx+5, cy+7) in the capture. So affine = [[1,0,5],[0,1,7]].
    M = np.array([[1, 0, 5], [0, 1, 7]], dtype=np.float32)
    # Roll the synthesized frame by (5, 7) to simulate a shifted capture.
    Y_shifted = np.roll(np.roll(Y, 5, axis=1), 7, axis=0)
    U_shifted = np.roll(np.roll(U, 5 // 2, axis=1), 7, axis=0)
    V_shifted = np.roll(np.roll(V, 5 // 2, axis=1), 7, axis=0)
    yel = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "YEL")
    measurement = tp_measure.sample_region(Y_shifted, U_shifted, V_shifted, yel, M)
    assert abs(measurement["delta_yuv10"][0]) < 5.0


# ---------------------------------------------------------------------
# Region validity and level patches
# ---------------------------------------------------------------------

_IDENT = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _raster_for(**kw):
    """Locate a simulated capture; returns (canvases, affine, raster, truth)."""
    import tp_fixtures
    Y, U, V, truth = tp_fixtures.simulate_capture(**kw)
    Yc, Uc, Vc, loc, _ = tp_measure.locate_and_place(Y, U, V)
    return [(Yc, Uc, Vc)], loc["affine_matrix"], loc["raster"], truth


def test_region_validity_statuses_and_reasons():
    frames, M, raster, _ = _raster_for(shift_y=-8)       # top 8 lines gone
    # Rows 4..15: usable rows start at 9 (8 lost + 1 guard line).
    v = tp_measure.region_validity((40, 4, 16, 12), M, raster)
    assert v["status"] == "partial"
    assert abs(v["coverage"] - 7.0 / 12.0) < 1e-6
    assert v["window"] == [40, 9, 56, 16]
    assert v["reasons"] == ["top 8 chart lines missing"]
    # Wholly inside the picture.
    v = tp_measure.region_validity((40, 22, 16, 14), M, raster)
    assert v["status"] == "ok" and v["coverage"] == 1.0 and v["reasons"] == []
    # Wholly above it.
    v = tp_measure.region_validity((40, 1, 16, 6), M, raster)
    assert v["status"] == "out_of_frame" and v["coverage"] == 0.0
    assert v["reasons"] == ["top 8 chart lines missing"]
    # No raster report: everything on the canvas is picture.
    v = tp_measure.region_validity((40, 1, 16, 6), _IDENT, None)
    assert v["status"] == "ok"

    # A blanked left edge keeps windows 4 px clear of the transition.
    frames, M, raster, _ = _raster_for(blank_left=20)
    v = tp_measure.region_validity((10, 60, 28, 28), M, raster)
    assert v["status"] == "partial" and v["window"][0] == 24
    assert v["reasons"] == ["left 17 px of the chart missing"]
    # A nominal capture: nothing lost, no guard, nothing flagged.
    frames, M, raster, _ = _raster_for()
    assert tp_measure.usable_area(raster) == (0.0, 719.0, 0.0, 485.0)
    allv = tp_measure.all_region_validity(M, raster)
    assert len(allv) > 60
    assert all(v["status"] == "ok" for v in allv.values()), \
        {k: v for k, v in allv.items() if v["status"] != "ok"}


def test_all_region_validity_flags_exactly_the_truncated_regions():
    """Losing the top 20 lines takes out the top tartan row and nothing
    else; losing the bottom 40 takes out row 9 and nothing else."""
    frames, M, raster, _ = _raster_for(shift_y=-20)
    allv = tp_measure.all_region_validity(M, raster)
    gone = {k for k, v in allv.items() if v["status"] == "out_of_frame"}
    assert gone == {"YEL", "CYN", "BLU", "RED",
                    "R_RED", "R_GRN", "R_BLU", "R_CYN"}, gone
    partial = {k for k, v in allv.items() if v["status"] == "partial"}
    assert partial == set(), partial        # the second tartan row is intact

    frames, M, raster, _ = _raster_for(blank_bottom=40)
    allv = tp_measure.all_region_validity(M, raster)
    not_ok = {k for k, v in allv.items() if v["status"] != "ok"}
    # (The top edge of the row-9 blocks, rows 436..443, is still picture.)
    row9 = {"MAG_33", "MAG_66", "MAG_100", "RED_100",
            "YC_BURST_1p0MHZ", "YC_BURST_0p5MHZ", "YC_BURST_1p5MHZ",
            "XL_RED_INTERIOR", "XL_MAGENTA_INTERIOR"}
    assert not_ok == row9, not_ok ^ row9
    assert tp_measure.worst_validity(allv, ["MAG_33", "BURST_3p58"])["status"] \
        in ("partial", "out_of_frame")
    assert tp_measure.worst_validity(allv, ["BURST_3p58"])["status"] == "ok"


def test_sample_patch_exact_on_ideal_and_reports_window():
    Y, U, V = tp_synthesize.synthesize(720, 486)
    for r in (tp_chart.TARTAN_REGIONS + tp_chart.TARTAN_REGIONS_RIGHT
              + tp_chart.GRAY_REGIONS + tp_chart.GRAY_REGIONS_RIGHT):
        m = tp_measure.sample_patch([(Y, U, V)], r, _IDENT)
        assert m["status"] == "ok" and m["coverage"] == 1.0, r["id"]
        assert max(abs(d) for d in m["delta_yuv10"]) < 1.0, (r["id"], m["delta_yuv10"])
        x, y, w, h = r["ideal_box"]
        assert m["window_capture"] == [x, y, x + w, y + h]
        assert m["nonuniform_frac_yuv"] == [0.0, 0.0, 0.0]
        assert m["temporal_std_yuv10"] is None and m["n_frames"] == 1


def test_sample_patch_partial_window_still_reads_true():
    """A patch that is partly cut off is measured on what remains."""
    frames, M, raster, _ = _raster_for(shift_y=-8)
    yel = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "YEL")
    m = tp_measure.sample_patch(frames, yel, M, raster)
    assert m["status"] == "partial" and 0.5 < m["coverage"] < 0.65
    assert max(abs(d) for d in m["delta_yuv10"]) < 1.5, m["delta_yuv10"]
    assert m["reasons"] == ["top 8 chart lines missing"]
    # Entirely gone: no number at all, and a reason.
    frames, M, raster, _ = _raster_for(shift_y=-20)
    m = tp_measure.sample_patch(frames, yel, M, raster)
    assert m["status"] == "out_of_frame"
    assert m["measured_yuv10"] is None and m["delta_yuv10"] is None
    assert m["reasons"] == ["top 20 chart lines missing"]


def test_sample_patch_flags_a_window_that_is_not_flat():
    """A window that straddles two patches must not produce a confident
    number."""
    Y, U, V = tp_synthesize.synthesize(720, 486)
    yel = next(r for r in tp_chart.TARTAN_REGIONS if r["id"] == "YEL")
    # Misplace the window 12 px right: 40% of it is on the cyan patch.
    wrong = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, 0.0]])
    m = tp_measure.sample_patch([(Y, U, V)], yel, wrong)
    assert m["status"] == "contaminated", m
    assert "not uniform" in m["reasons"][0]
    # A gray step misplaced onto its neighbour likewise (luma differs).
    g2 = next(r for r in tp_chart.GRAY_REGIONS if r["id"] == "G2")
    m = tp_measure.sample_patch([(Y, U, V)], g2, wrong)
    assert m["status"] == "contaminated"
    # Up to a quarter of the window being something else is tolerated,
    # and the value is unaffected.
    Y2 = Y.copy()
    x, y, w, h = yel["ideal_box"]
    Y2[y:y + h, x:x + 3] = 64
    m = tp_measure.sample_patch([(Y2, U, V)], yel, _IDENT)
    assert m["status"] == "ok"
    assert abs(m["delta_yuv10"][0]) < 1.0
    assert 0.15 < m["nonuniform_frac_yuv"][0] < 0.25


def test_sample_patch_averages_frames_and_reports_noise():
    import tp_fixtures
    frames = []
    for seed in range(5):
        Y, U, V = tp_synthesize.synthesize(720, 486)
        rng = np.random.default_rng(seed)
        Y = np.clip(Y + rng.normal(0, 8.0, Y.shape), 0, 1023).astype(np.uint16)
        frames.append((Y, U, V))
    g3 = next(r for r in tp_chart.GRAY_REGIONS if r["id"] == "G3")
    m = tp_measure.sample_patch(frames, g3, _IDENT)
    assert m["n_frames"] == 5 and m["status"] == "ok"
    assert abs(m["delta_yuv10"][0]) < 1.0
    assert 5.0 < m["spread_yuv10"][0] < 11.0          # spatial noise, codes
    assert 0.0 < m["temporal_std_yuv10"][0] < 2.0     # frame-to-frame


def _fake_patch(pid, name, yuv, status="ok", coverage=1.0, reasons=()):
    return {"id": pid, "name": name, "ideal_yuv10": [500.0, 400.0, 600.0],
            "measured_yuv10": yuv, "status": status, "coverage": coverage,
            "reasons": list(reasons)}


def test_combine_colors_prefers_full_patches_and_checks_agreement():
    a = _fake_patch("RED", "red_75", [300.0, 400.0, 800.0])
    b = _fake_patch("RED2", "red_75", [302.0, 402.0, 799.0])
    c = _fake_patch("R_RED", "red_75", [303.0, 399.0, 801.0], "partial", 0.6,
                    ["top 5 chart lines missing"])
    out = tp_measure.combine_colors([a, b, c])
    assert len(out) == 1 and out[0]["id"] == "red"
    red = out[0]
    assert red["status"] == "ok" and red["reasons"] == []
    assert red["measured_yuv10"] == [301.0, 401.0, 799.5]      # full patches only
    assert [p["used"] for p in red["patches"]] == [True, True, False]
    assert red["patch_range_yuv10"] == [3.0, 3.0, 2.0]         # over all usable

    # Only a partial patch left: measured, marked partial, reason carried.
    red = tp_measure.combine_colors([c])[0]
    assert red["status"] == "partial"
    assert red["reasons"] == ["top 5 chart lines missing"]
    assert red["measured_yuv10"] == [303.0, 399.0, 801.0]

    # Patches that disagree: flagged, because one of them is wrong.
    d = _fake_patch("R_RED", "red_75", [340.0, 400.0, 800.0])
    red = tp_measure.combine_colors([a, d])[0]
    assert red["status"] == "contaminated"
    assert "disagree by 40 codes in luma" in red["reasons"][0]
    e = _fake_patch("R_RED", "red_75", [300.0, 430.0, 800.0])
    red = tp_measure.combine_colors([a, e])[0]
    assert red["status"] == "contaminated" and "chroma" in red["reasons"][0]

    # Nothing measurable: no number, the reason why.
    gone = _fake_patch("BLU", "blue_75", None, "out_of_frame", 0.0,
                       ["top 20 chart lines missing"])
    blue = tp_measure.combine_colors([gone])[0]
    assert blue["status"] == "out_of_frame" and blue["measured_yuv10"] is None
    assert blue["delta_yuv10"] is None and blue["sat_pct_vs_ideal"] is None
    assert blue["reasons"] == ["top 20 chart lines missing"]
    assert tp_measure._trusted([red, blue, tp_measure.combine_colors([a])[0]]) \
        == [tp_measure.combine_colors([a])[0]]


def test_combine_gray_levels_ignores_chroma_disagreement():
    a = _fake_patch("G2", "gray_step_40", [414.0, 500.0, 512.0])
    b = _fake_patch("R_G2", "gray_step_40", [416.0, 530.0, 512.0])
    g = tp_measure.combine_gray_levels([a, b])[0]
    assert g["id"] == "G2" and g["status"] == "ok"
    assert g["measured_y10"] == 415.0 and g["u10"] == 515.0
    c = _fake_patch("R_G2", "gray_step_40", [440.0, 512.0, 512.0])
    g = tp_measure.combine_gray_levels([a, c])[0]
    assert g["status"] == "contaminated"


def test_pad_to_486_raises_on_oversized_height():
    Y = np.zeros((576, 720), dtype=np.uint16)
    U = np.zeros((576, 360), dtype=np.uint16)
    V = np.zeros((576, 360), dtype=np.uint16)
    raised = False
    try:
        tp_measure.pad_to_486(Y, U, V)
    except ValueError:
        raised = True
    assert raised, "expected ValueError for height > 486"


def test_measure_end_to_end_zero_deltas(tmp_dir):
    capture_path = os.path.join(tmp_dir, "ideal.mov")
    json_path = os.path.join(tmp_dir, "out.json")
    _write_synthesized_prores(capture_path, 720, 486, frames=5)
    cmd = [
        "python", "tp_measure.py", capture_path,
        "--frame", "0",
        "--output", json_path,
    ]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    with open(json_path) as f:
        data = json.load(f)
    assert data["_meta"]["raster_in"] == [720, 486]
    assert data["_meta"]["registration"]["quality_flag"] == "ok"
    assert len(data["tartan"]) == 8
    assert len(data["grays"]) == 4
    # On the synthesized ideal, all deltas should be tiny.
    for patch in data["tartan"]:
        assert abs(patch["delta_yuv10"][0]) < 2.0, patch
    # Gray-delta tolerance widened to 2.0 to absorb ProRes 422 HQ round-trip
    # quantization (the synthesized frame goes through encode -> decode before
    # being measured). Pure ideal-frame sampling (test_sample_region_on_synthesized_identity)
    # stays sub-pixel.
    for g in data["grays"]:
        assert abs(g["delta_y10"]) < 2.0, g
    # The luma_scale block should be present with sensible identity-ish values.
    assert "luma_scale" in data and data["luma_scale"] is not None
    ld = data["level_diagnosis"]
    assert ld["matrix"]["best"] == "rec601"
    assert abs(ld["luma"]["gain_db"]) < 0.1 and abs(ld["chroma"]["gain_db"]) < 0.2
    ls = data["luma_scale"]
    for key in ("slope", "intercept", "gain_pct_loss",
                "predicted_y10_at_black", "predicted_y10_at_white",
                "rms_linear", "rms_pedestal_a", "rms_pedestal_b"):
        assert key in ls, key
    assert abs(ls["slope"] - 1.0) < 0.01
    assert abs(ls["intercept"]) < 2.0
    assert ls["rms_linear"] < 2.0


def test_fit_gray_ramp_unit_pure_gain_signature():
    # 9% pure luma gain reduction (snellld-like signature).
    grays = [
        {"id": "G1", "ideal_y10": 239.2, "measured_y10": 64 + 0.91 * (239.2 - 64)},
        {"id": "G2", "ideal_y10": 414.4, "measured_y10": 64 + 0.91 * (414.4 - 64)},
        {"id": "G3", "ideal_y10": 589.6, "measured_y10": 64 + 0.91 * (589.6 - 64)},
        {"id": "G4", "ideal_y10": 764.8, "measured_y10": 64 + 0.91 * (764.8 - 64)},
    ]
    fit = tp_measure.fit_gray_ramp(grays)
    assert fit is not None
    assert abs(fit["slope"] - 0.91) < 0.001
    assert fit["rms_linear"] < 0.5
    # Pedestal hypotheses should fit much worse than the linear model.
    assert fit["rms_pedestal_a"] > 10 * fit["rms_linear"]
    assert fit["rms_pedestal_b"] > 10 * fit["rms_linear"]


def _synthetic_patches(transform=lambda yuv: yuv):
    """Tartan + gray patch records as tp_measure emits them, with `transform`
    applied to each ideal (y, u, v) to produce the 'measured' value."""
    tartan = []
    for r in tp_chart.TARTAN_REGIONS:
        e = r["expected"]
        ideal = (e["y10"], e["u10"], e["v10"])
        tartan.append({"id": r["id"], "ideal_yuv10": list(ideal),
                       "measured_yuv10": list(transform(ideal))})
    grays = []
    for i, y in enumerate(tp_chart.GRAY_IDEAL_Y10):
        grays.append({"id": f"G{i + 1}", "ideal_y10": y,
                      "measured_y10": transform((y, 512.0, 512.0))[0]})
    return tartan, grays


def test_diagnose_levels_identity_is_nominal():
    d = tp_measure.diagnose_levels(*_synthetic_patches())
    assert abs(d["luma"]["gain_db"]) < 1e-6
    assert abs(d["chroma"]["gain_db"]) < 1e-6
    assert abs(d["chroma"]["hue_deg"]) < 1e-6
    assert d["matrix"]["best"] == "rec601"
    assert d["matrix"]["rms_yuv"]["rec601"] < 1e-6
    assert abs(d["gamma"]["exponent"] - 1.0) < 1e-6


def test_diagnose_levels_luma_only_gain():
    # snellld-like: luma 0.905 about black, chroma untouched.
    d = tp_measure.diagnose_levels(*_synthetic_patches(
        lambda p: (64 + 0.905 * (p[0] - 64), p[1], p[2])))
    assert abs(d["luma"]["gain"] - 0.905) < 1e-6
    assert abs(d["luma"]["gain_db"] - (-0.867)) < 0.01
    assert abs(d["luma"]["offset_at_black_y10"]) < 1e-6
    assert abs(d["chroma"]["gain_db"]) < 1e-6
    # A pure gain error must not be mistaken for a matrix or gamma error.
    assert d["matrix"]["best"] == "rec601"
    assert abs(d["gamma"]["exponent"] - 1.0) < 1e-6


def test_diagnose_levels_chroma_gain_and_hue():
    import cmath, math
    rot = 1.2 * cmath.exp(1j * math.radians(5.0))

    def xf(p):
        z = complex(p[1] - 512, p[2] - 512) * rot
        return (p[0], 512 + z.real, 512 + z.imag)
    d = tp_measure.diagnose_levels(*_synthetic_patches(xf))
    assert abs(d["chroma"]["gain"] - 1.2) < 1e-6
    assert abs(d["chroma"]["hue_deg"] - 5.0) < 1e-6
    assert abs(d["luma"]["gain_db"]) < 1e-6


def test_diagnose_levels_detects_matrix_mismatch_despite_gain():
    for name, src, dst in (
            ("conv_601_to_709", tp_measure._KR_KB_601, tp_measure._KR_KB_709),
            ("conv_709_to_601", tp_measure._KR_KB_709, tp_measure._KR_KB_601)):
        def xf(p):
            y, u, v = tp_measure._convert_matrix(p, src, dst)
            return (64 + 0.9 * (y - 64), u, v)
        d = tp_measure.diagnose_levels(*_synthetic_patches(xf))
        assert d["matrix"]["best"] == name, d["matrix"]
        assert d["matrix"]["rms_yuv"][name] < 1e-6
        assert d["matrix"]["rms_yuv"]["rec601"] > 20


def test_diagnose_levels_gamma_and_malformed():
    d = tp_measure.diagnose_levels(*_synthetic_patches(
        lambda p: (64 + 876 * ((p[0] - 64) / 876) ** 1.2, p[1], p[2])))
    assert abs(d["gamma"]["exponent"] - 1.2) < 1e-6
    assert d["gamma"]["rms_power_law"] < 0.1 * d["gamma"]["rms_linear"]
    assert tp_measure.diagnose_levels([], []) is None
    assert tp_measure.diagnose_levels(None, None) is None


def test_fit_gray_ramp_returns_none_on_malformed_input():
    assert tp_measure.fit_gray_ramp([]) is None
    assert tp_measure.fit_gray_ramp([{"id": "G1", "ideal_y10": 100, "measured_y10": 100}]) is None


def test_measure_end_to_end_dvd_padding(tmp_dir):
    capture_path = os.path.join(tmp_dir, "dvd.mov")
    json_path = os.path.join(tmp_dir, "dvd.json")
    Y, U, V = tp_synthesize.synthesize(720, 486)
    Y480, U480, V480 = Y[3:483, :], U[3:483, :], V[3:483, :]
    raw = (Y480.astype("<u2").tobytes()
           + U480.astype("<u2").tobytes()
           + V480.astype("<u2").tobytes())
    enc_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "yuv422p10le",
        "-s", "720x480", "-r", "30000/1001",
        "-i", "pipe:0", "-frames:v", "5",
        "-c:v", "prores_ks", "-profile:v", "3",
        "-pix_fmt", "yuv422p10le", "-vendor", "apl0",
        capture_path,
    ]
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
    for _ in range(5):
        proc.stdin.write(raw)
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0
    cmd = [
        "python", "tp_measure.py", capture_path,
        "--frame", "0", "--output", json_path,
    ]
    subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)
    with open(json_path) as f:
        data = json.load(f)
    assert data["_meta"]["raster_in"] == [720, 480]
    assert data["_meta"]["padding_offsets"] == {"top": 3, "bottom": 3, "left": 0,
                                                "right": 0, "row_offset": -3}
    assert data["_meta"]["registration"]["quality_flag"] == "ok"
    assert data["_meta"]["raster"]["lines_off_raster"] == {"top": 3, "bottom": 3}


def test_measure_end_to_end_includes_geometry_block(tmp_dir):
    capture_path = os.path.join(tmp_dir, "ideal.mov")
    json_path = os.path.join(tmp_dir, "out.json")
    _write_synthesized_prores(capture_path, 720, 486, frames=5)
    subprocess.run(
        ["python", "tp_measure.py", capture_path,
         "--frame", "0", "--output", json_path],
        check=True, cwd=PROJECT_ROOT,
    )
    with open(json_path) as f:
        data = json.load(f)
    assert "geometry" in data
    g = data["geometry"]
    assert "fiducials" in g
    assert "derived" in g
    assert set(g["fiducials"]["triangles"].keys()) == {"TL", "TR", "BL", "BR"}
    assert g["fiducials"]["cross"] is not None
    assert g["fiducials"]["circle"] is not None
    assert g["derived"]["active_picture_box"] is not None
    # On the synthesized ideal, no clipping detected.
    for tid in ("TL", "TR", "BL", "BR"):
        assert g["derived"]["clip_detected"][tid]["apex_visible"] is True
    # Quality flag present.
    assert g["quality_flag"] in ("ok", "warn", "partial", "failed")
    # Refit benefit reporting.
    rrf = g["registration_refit"]
    assert "inlier_count_initial" in rrf
    assert "inlier_count_final" in rrf
    assert rrf["inlier_count_final"] >= rrf["inlier_count_initial"]


def _make_geom(n_tris=4, cross=True, circle_rms=None):
    tris = {tid: ({"dummy": True} if i < n_tris else None)
            for i, tid in enumerate(("TL", "TR", "BL", "BR"))}
    rc = {"dummy": True} if cross else None
    bc = None if circle_rms is None else {"fit_rms": circle_rms}
    return {"fiducials": {"triangles": tris, "cross": rc, "circle": bc}}


def test_geometry_quality_ok_with_4_tris_cross_no_circle():
    geom = _make_geom(n_tris=4, cross=True, circle_rms=None)
    final = {"residuals_px": {"mean": 0.4}}
    flag, _ = tp_measure._compute_geometry_quality(geom, final)
    assert flag == "ok"


def test_geometry_quality_ok_when_circle_fits_poorly():
    # PAR-elliptical ring: circle_fit_rms is inflated, but triangles+cross
    # are clean and residuals are tight -> quality stays "ok".
    geom = _make_geom(n_tris=4, cross=True, circle_rms=4.5)
    final = {"residuals_px": {"mean": 0.4}}
    flag, _ = tp_measure._compute_geometry_quality(geom, final)
    assert flag == "ok"


def test_geometry_quality_warn_when_residual_above_1px():
    geom = _make_geom(n_tris=4, cross=True, circle_rms=None)
    final = {"residuals_px": {"mean": 1.3}}
    flag, _ = tp_measure._compute_geometry_quality(geom, final)
    assert flag == "warn"


def test_geometry_quality_failed_when_residual_above_2px():
    geom = _make_geom(n_tris=4, cross=True, circle_rms=None)
    final = {"residuals_px": {"mean": 2.5}}
    flag, _ = tp_measure._compute_geometry_quality(geom, final)
    assert flag == "failed"


def test_geometry_quality_partial_when_cross_missing():
    geom = _make_geom(n_tris=4, cross=False, circle_rms=1.0)
    final = {"residuals_px": {"mean": 0.4}}
    flag, _ = tp_measure._compute_geometry_quality(geom, final)
    assert flag == "partial"


def test_geometry_quality_partial_when_only_2_triangles():
    geom = _make_geom(n_tris=2, cross=True, circle_rms=1.0)
    final = {"residuals_px": {"mean": 0.4}}
    flag, _ = tp_measure._compute_geometry_quality(geom, final)
    assert flag == "partial"


def test_geometry_quality_failed_when_cross_and_tris_all_missing():
    geom = _make_geom(n_tris=1, cross=False, circle_rms=None)
    final = {"residuals_px": {"mean": 0.4}}
    flag, _ = tp_measure._compute_geometry_quality(geom, final)
    assert flag == "failed"


def test_measure_end_to_end_includes_decoder_class(tmp_dir):
    capture_path = os.path.join(tmp_dir, "ideal.mov")
    json_path = os.path.join(tmp_dir, "out_cls.json")
    _write_synthesized_prores(capture_path, 720, 486, frames=5)
    subprocess.run(
        ["python", "tp_measure.py", capture_path,
         "--frame", "0", "--output", json_path],
        check=True, cwd=PROJECT_ROOT,
    )
    with open(json_path) as f:
        data = json.load(f)
    assert "decoder_class" in data
    dc = data["decoder_class"]
    assert dc is not None
    # The ideal chart is clean and has no moving zone plate.
    assert dc["decoder_class"] == "clean_static", dc
    assert "evidence" in dc
    assert "candidate_confidences" in dc["evidence"]
    yc = data["yc_separation"]
    assert yc["applicable"] and yc["cross_color"]["static_diagonal_pct"] < 1.0
    assert yc["cross_color"]["zone_plate"]["status"] == "not_found"
    assert abs(yc["luma_loss"]["worst_diagonal_db"]) < 0.5


def test_measure_end_to_end_includes_artifacts(tmp_dir):
    capture_path = os.path.join(tmp_dir, "ideal.mov")
    json_path = os.path.join(tmp_dir, "out_art.json")
    _write_synthesized_prores(capture_path, 720, 486, frames=5)
    subprocess.run(
        ["python", "tp_measure.py", capture_path,
         "--frame", "0", "--output", json_path],
        check=True, cwd=PROJECT_ROOT,
    )
    with open(json_path) as f:
        data = json.load(f)
    assert "artifacts" in data
    art = data["artifacts"]
    assert art is not None
    assert "regions" in art
    assert "summary" in art
    assert "ZP_CHROMA_LEAK" in art["regions"]
    assert art["summary"]["zone_plate_chroma_present"] is False


def test_measure_end_to_end_includes_frequency_response(tmp_dir):
    capture_path = os.path.join(tmp_dir, "ideal.mov")
    json_path = os.path.join(tmp_dir, "out_freq.json")
    _write_synthesized_prores(capture_path, 720, 486, frames=5)
    subprocess.run(
        ["python", "tp_measure.py", capture_path,
         "--frame", "0", "--output", json_path],
        check=True, cwd=PROJECT_ROOT,
    )
    with open(json_path) as f:
        data = json.load(f)
    assert "frequency_response" in data
    fr = data["frequency_response"]
    assert fr is not None
    assert "regions" in fr
    assert "summary" in fr
    assert "BURST_3p58" in fr["regions"]
    assert fr["regions"]["BURST_3p58"]["modulation_pct"] > 30.0


TESTS_TMPDIR = [
    test_extract_frame_yuv422p10le_720x486,
    test_extract_pad_720x480_dvd_like,
    test_measure_end_to_end_zero_deltas,
    test_measure_end_to_end_dvd_padding,
    test_measure_end_to_end_includes_geometry_block,
    test_measure_end_to_end_includes_frequency_response,
    test_measure_end_to_end_includes_artifacts,
    test_measure_end_to_end_includes_decoder_class,
    test_measure_shifted_capture_reports_position_and_measures_content,
    test_measure_480_line_5_1_crop,
    test_measure_dvd_variant,
    test_measure_survives_heavy_truncation_and_blanking,
    test_extract_frames_reads_consecutive_frames,
]
TESTS_NO_TMPDIR = [
    test_pad_to_486_centers_when_no_chart_found,
    test_pad_to_486_places_chart_rows_on_chart_rows,
    test_landmark_cross_check_flags_disagreement,
    test_region_validity_statuses_and_reasons,
    test_all_region_validity_flags_exactly_the_truncated_regions,
    test_sample_patch_exact_on_ideal_and_reports_window,
    test_sample_patch_partial_window_still_reads_true,
    test_sample_patch_flags_a_window_that_is_not_flat,
    test_sample_patch_averages_frames_and_reports_noise,
    test_combine_colors_prefers_full_patches_and_checks_agreement,
    test_combine_gray_levels_ignores_chroma_disagreement,
    test_sample_region_on_synthesized_identity,
    test_sample_region_with_translation,
    test_pad_to_486_raises_on_oversized_height,
    test_fit_gray_ramp_unit_pure_gain_signature,
    test_fit_gray_ramp_returns_none_on_malformed_input,
    test_diagnose_levels_identity_is_nominal,
    test_diagnose_levels_luma_only_gain,
    test_diagnose_levels_chroma_gain_and_hue,
    test_diagnose_levels_detects_matrix_mismatch_despite_gain,
    test_diagnose_levels_gamma_and_malformed,
    test_geometry_quality_ok_with_4_tris_cross_no_circle,
    test_geometry_quality_ok_when_circle_fits_poorly,
    test_geometry_quality_warn_when_residual_above_1px,
    test_geometry_quality_failed_when_residual_above_2px,
    test_geometry_quality_partial_when_cross_missing,
    test_geometry_quality_partial_when_only_2_triangles,
    test_geometry_quality_failed_when_cross_and_tris_all_missing,
]


def main():
    failed = 0
    for t in TESTS_NO_TMPDIR:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    tmp = tempfile.mkdtemp(prefix="tp_measure_test_")
    try:
        for t in TESTS_TMPDIR:
            try:
                t(tmp)
                print(f"PASS  {t.__name__}")
            except Exception as e:
                failed += 1
                print(f"FAIL  {t.__name__}: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    total = len(TESTS_NO_TMPDIR) + len(TESTS_TMPDIR)
    if failed:
        print(f"\n{failed}/{total} tests failed")
        sys.exit(1)
    print(f"\nAll {total} tests passed")


if __name__ == "__main__":
    main()
