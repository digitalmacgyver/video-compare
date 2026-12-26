# Video Compare

Tools for answering one question: **which analog video capture chain gives the best picture?**

If you digitize VHS, S-VHS or other analog sources, every piece of the chain (VCR, time-base corrector, processor, decoder, capture card) changes the result. This project measures those differences so you can compare devices with numbers and side-by-side images instead of squinting at two windows. It contains two independent toolsets:

| Toolset | Use it when | Input | Output |
|---------|-------------|-------|--------|
| **Quality metrics** (`quality_report.py`) | You captured the same real footage through several devices | Any set of clips of the same material | Ranked HTML report: 14 no-reference metrics, charts, A/B comparison frames |
| **Test-chart comparison** (`tp_report.py`) | You can feed a Snell & Wilcox Test Chart #2 (NTSC) signal through each device | One capture of the chart per device | HTML report of measured quantities against the ideal chart: luma resolution, levels and clipping, Y/C separation, color, timing and picture position |

The quality-metrics pipeline needs no reference: it scores what is in the picture (sharpness, detail, ringing, noise-like texture, clipping and so on) and all of its metrics are brightness-agnostic, so clips do not need to be level-matched first. The test-chart pipeline is the opposite approach: it synthesizes a perfect copy of the chart, lines each capture up against it, and reports exactly where and by how much each device deviates.

## Example Reports

- **Quality metrics:** [sample report](https://digitalmacgyver.github.io/video-compare/example_report/) comparing 16 VCR/TBC configurations capturing the same source material.
- **Test-chart comparison:** [examples/sw2_chart_comparison/](examples/sw2_chart_comparison/) compares six composite decoders and a DVD copy of the chart. Download `report.html` from that folder to explore it.

![SW2 test-chart report: the at-a-glance table for seven sources](examples/sw2_chart_comparison/overview.png)

## Quick Start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # also needs ffmpeg / ffprobe on PATH

# Real footage: rank every clip in a directory
python quality_report.py /path/to/clips/ --screenshots 5

# Test chart: measure every chart capture in a directory
python tp_report.py /path/to/chart_captures/ --output chart_report.html
```

The rest of this README covers the quality-metrics pipeline first, then the [test-chart pipeline](#test-chart-comparison-sw2).

## Quality Metrics Workflow

```bash
# Activate the virtual environment
source venv/bin/activate

# Run quality analysis directly on clips (no normalization needed)
python quality_report.py /path/to/clips/ --screenshots 5

# For non-.mov files, use --pattern; use --skip for timing alignment
python quality_report.py /path/to/clips/ --pattern "*_sls.mp4" --name sls_report --skip jvctbc1:1

# Compute metrics only (no HTML) — useful for incremental workflows
python quality_metrics.py /path/to/clips/ --pattern "new_clip*.mov" --name new_clip

# Generate report from pre-computed JSON files (merge multiple runs)
python quality_report.py --from-json existing.json new_clip.json --name combined

# Compare across multiple clip sets
python cross_clip_report.py set1.json set2.json set3.json --output comparison.html
```

## Scripts

### quality_report.py — Full Analysis + Report

Computes metrics and generates HTML/JSON reports in one step. Also supports `--from-json` to generate reports from pre-computed metric JSON files.

```
python quality_report.py <src_dir> [options]
python quality_report.py --from-json <json1> [json2 ...] [options]

Options:
  --output-dir DIR              Where to write reports (default: same as src_dir)
  --name PREFIX                 Report filename prefix (default: "quality_report")
  --pattern GLOB                File glob pattern (default: "*.mov")
  --text                        Also generate a plain-text report
  --screenshots N               Embed N evenly-spaced sample frames per clip in HTML (default: 0)
  --skip PATTERN:N              Skip N initial frames for clips matching PATTERN (repeatable)
  --extra-detail-metrics CSV    Extra detail metrics to compute (default: detail_perceptual,detail_blur_inv,detail_sml)
  --report-metrics CSV          Metric keys to include in report (default: all 14)
  --from-json JSON [JSON ...]   Generate report from pre-computed JSON files instead of analyzing clips
```

**Always produces:**
- `<name>_YYYYMMDD_HHMMSS.json` — timestamped metric data with provenance metadata
- `<name>.html` — interactive HTML report with Chart.js charts, heatmap, comparison frames, and A/B slider

### quality_metrics.py — Metrics Only (No Report)

Computes metrics and outputs a timestamped JSON file. Useful for incremental workflows — analyze a single new clip, then merge with existing data via `quality_report.py --from-json`.

```
python quality_metrics.py <src_dir> [options]

Options:
  --output-dir DIR              Output directory for JSON (default: same as src_dir)
  --name PREFIX                 JSON filename prefix (default: "quality_metrics")
  --pattern GLOB                File glob pattern (default: "*.mov")
  --skip PATTERN:N              Skip N initial frames for clips matching PATTERN (repeatable)
  --extra-detail-metrics CSV    Extra detail metrics to compute (default: detail_perceptual,detail_blur_inv,detail_sml)
```

### cross_clip_report.py — Cross-Clip Comparison

Generates a comparison HTML report from two or more quality report JSONs, showing how the same devices perform across different source material.

```
python cross_clip_report.py <json1> <json2> [json3...] --output PATH
```

### normalize.py / normalize_linear.py — Brightness Normalization (Optional)

Brings clips to a common brightness baseline. Not required for metrics (all are brightness-agnostic), but useful for visual side-by-side comparison. `normalize.py` uses histogram matching; `normalize_linear.py` uses simple linear Y scaling.

```
python normalize.py <src_dir> [--reference CLIP] [--output-dir DIR] [--pattern GLOB]
```

### common.py — Shared Module

Shared constants (ALL_KEYS, METRIC_INFO, color palettes), composite ranking logic, and video I/O functions used by all scripts.

## Metrics

All metrics are brightness-agnostic — they normalize by mean Y or use inherently scale-invariant computations.

### Core Metrics (11)

| Metric | Method | Direction |
|--------|--------|-----------|
| Sharpness | Laplacian variance / mean Y² | Higher = better |
| Edge Strength | Sobel gradient mean / mean Y | Higher = better |
| Blocking | 8x8 DCT boundary ratio | Closer to 1.0 = better |
| Detail | Local coefficient of variation median (16x16) | Higher = better |
| Texture Quality | Structure/noise ratio | Higher = better |
| Ringing | Near-edge Laplacian energy / mean Y | Lower = better |
| Temporal Stability | Frame-to-frame diff / mean Y | Lower = better |
| Colorfulness | Hasler-Susstrunk metric (chroma planes) | Higher = better |
| Naturalness | MSCN kurtosis | Higher = better |
| Crushed Blacks | Shadow headroom ratio (%) | Lower = better |
| Blown Whites | Highlight headroom ratio (%) | Lower = better |

### Extra Detail Metrics (3, computed by default)

| Metric | Method | Direction |
|--------|--------|-----------|
| Detail VHS-SD | Perceptual detail tuned for SD analog VHS | Higher = better |
| Detail BlurInv | Inverse blur effect — directional blur resistance | Higher = better |
| Detail SML | Modified Laplacian — fine transition clarity | Higher = better |

The overall composite uses rank-based scoring: each clip is ranked 1 (best) to N (worst) per metric, and the overall score is the average rank. Metrics with near-zero discrimination (CV < 1%) are automatically excluded from the composite.

## Test-Chart Comparison (SW2)

Reference-based analysis of captures of the Snell & Wilcox Test Chart #2 (NTSC version). The chart is located in each capture, every measurement is taken where the chart actually is, and the results are reported as physical quantities (MHz, TV lines, IRE, percent, dB, nanoseconds) against a synthesized ideal chart.

```bash
# Measure every capture in a directory and render one combined report
python tp_report.py /path/to/captures/ --output report.html

# Options: --pattern "*.avi,*.mov"  --exclude "*_at61*"  --outdir DIR  --force  --frame-index N  --no-overlays

# Also write the at-a-glance table and the comparisons as data (glance.json, comparisons.json),
# and measure some captures at six more frames, to say how far a figure moves within one capture
python tp_report.py /path/to/captures/ --outdir DIR --output DIR/report.html --data --spread "*machhd-pedOn*"

# Or run the two steps separately
python tp_measure.py capture.avi --output capture.json
python tp_compare.py capture1.json capture2.json --output report.html

# One-table summary of a finished report: writes scoreboard.html beside it
python tp_scoreboard.py /path/to/report_dir/
```

`tp_scoreboard.py` lists the captures of a report in one table, best Rank first. Each row gives the measurements the capture is best in (in bold when no other capture shares the figure), how many it is among the three best figures in, the ones in the warning band and the ones outside both bands with the figure measured, and where its picture sits and what of the chart is missing. Captures with the same figure share a place, so all those with the best figure count as first. The figures, grades and Rank are the full report's.

Capture file names may say how each capture was made. Names in the owner's current naming standard, such as `sw2_tpg21_cvbs_x50-combOn-tbcOff_orig.mov`, are read with the tool that defines the standard (`source_names.py`, in a separate repository; `capture_names.py` looks for it beside this one, or at the path in the `SOURCE_NAMES` environment variable). Such a capture is known everywhere by its recording, the name up to its version: it is the label in the report, and the measurements and crops are written as `<recording>_stage2.json` and `<recording>_<kind>.png`. `--check-names` then holds the names to the standard. When the names allow it, the report has three more sections:

- **Repeat captures:** two takes of one path at the same settings, with the change in every measure beside how far each figure moves between frames of one capture. This says how small a difference is too small to mean anything.
- **One setting at a time:** every pair whose names give the same settings but for one.
- **The source:** the same path fed by another player.

Without that tool such a name is treated like any other file name. The tools do not write into the shared folder that holds the captures (the one with `source-history.csv` in it): give `--outdir` or `--output-dir`.

Older names say it as `source_link_processor_settings_output`, for example `tpgSw2_svideo_dps_syncmodeTbc_tbcNormal_sdi.avi`: the signal source, `composite` or `svideo` for how it reached the processor, the processor, any settings, and how its output reached the capture card (`sdi` or `component`). A device that appears with more than one group of settings is numbered in the at-a-glance table, `DPS-470 (1)`, `DPS-470 (2)`, with a line under the table saying which settings each number stands for. `--check-names` (on `tp_report.py` and `tp_compare.py`) lists the names that break `tpgSw2_link_device_settings_output` or lack a composite or S-Video partner, and says where two unpartnered names that are nearly alike differ, since one of them is probably misspelled. A capture made straight into the capture card, with no processor before it, names the card as the processor and repeats the link as the output: `tpgSw2_composite_BlackMagicDecklinkStudio4k_pedestalOn_composite` and `tpgSw2_svideo_BlackMagicDecklinkStudio4k_pedestalOn_svideo`, which count as a composite and S-Video pair. Spaces in a name separate its fields as underscores do. A comparison of one processor's settings may name its files `processor_link_settings` instead, for example `snellmhd_composite_pedOn_combOff_nrOff.mov`. The report lists those fields in its Sources table, does not guess a decoder type for a capture that arrived as S-Video, and, when there are more captures than line colors (eight), draws one chart for composite and one for S-Video, where pointing at the lines names every capture that passes under the pointer.

The report opens with an at-a-glance table, one row per capture: device, input, Rank, then each figure marked good / warning / outside against a tolerance band. Click a column heading to sort by it. **Rank** is the average of the capture's place in each column (1 for the best figure; captures that tie share a place, and the next one counts everyone ahead of it), lower is better. Every column weighs the same, so Rank does not say which differences matter for your material or which can be corrected afterward. The report then goes through the measurements in order of importance:

1. **Luma resolution:** the response curve from the frequency wedge (1.5 to 5.5 MHz), the -3 and -6 dB points in MHz and TV lines, and the radial-wedge limit.
2. **Luma levels and clipping:** gain, black level and linearity, whether white or black is clipped in the capture, and what a full-range source would lose at this gain.
3. **Y/C separation:** cross-color on still and moving patterns, luma lost near the subcarrier, dot crawl and hanging dots.
4. **Color accuracy:** saturation, hue, the error left after those are corrected, and chroma clipping.
5. **Chroma resolution and Y/C timing:** chroma response at 0.5 / 1.0 / 1.5 MHz and the Y/C delay in nanoseconds.
6. **Transient response:** 2T pulse width, and ringing beside the chart's grid lines (pooled over several, before and after the line) with the fainter trail further out.
7. **Vertical resolution:** the 100 / 200 / 300 TVL bursts.
8. **Picture position and active area:** where the chart sits and how many lines or pixels are missing at each edge. This is reported as fact and never graded: a capture that drops three lines is described as such and measured on the picture that is there.
9. **Decoder guess:** notch, 2D comb, 3D comb or component, inferred from section 3.

Beside the tables each section shows the chart feature it measured, cut from every capture, after the same crop from the ideal chart. Click a capture's picture to swap it for its difference from the ideal (black where they agree), and click the ideal to switch the whole row. Before differencing, the capture is moved onto the chart to a fraction of a pixel and, except for the levels crop, brought to the chart's black and white levels and color gain, so the picture shows what happened to the detail.

The report ends with an appendix that explains each unit it uses (dB, MHz and TV lines, IRE, RMS, nanoseconds, degrees of hue, ringing as a percentage), each with a row of pictures drawn from the ideal chart: for example the same burst at 0, -3 and -6 dB.

Everything after the levels is measured relative to the capture's own levels, so one gain error is counted once. Supported sources are 720x486 and 720x480, including the DVD version of the chart.

| Script | Role |
|--------|------|
| `tp_report.py` | Directory-driven wrapper: measure all captures, write one report |
| `tp_measure.py` | Measure one capture, write JSON and the sidecar PNGs the report embeds |
| `tp_compare.py` | Render the HTML comparison from measurement JSONs |
| `tp_scoreboard.py` | One-table summary of the same measurements, best Rank first |
| `tp_pairs.py` | Repeat captures, one-setting pairs and source comparison, for captures named by the naming standard |
| `capture_names.py` | Reads names that follow the naming standard; used by both toolsets |
| `tp_locate.py` | Find the chart in the frame; report picture position and missing edges |
| `tp_levels.py` | Luma and chroma levels, clipping and headroom |
| `tp_freq.py` | Luma resolution, chroma resolution and Y/C delay, vertical resolution |
| `tp_artifacts.py`, `tp_classify.py` | Y/C separation and the decoder guess |
| `tp_tolerances.py` | The one table of tolerance bands that mark figures in the report |
| `tp_explain.py` | What each unit in the report means, with example pictures drawn from the ideal chart |
| `tp_chart.py`, `tp_synthesize.py` | Chart definition and the ideal chart (`tp_synthesize.py --output ideal.png`) |
| `tp_register.py` | Fiducial marks and an independent check on the located position |
| `tp_calibrate.py` | Interactive pixel inspector for calibrating chart coordinates (needs matplotlib) |

Status: working, with synthetic test suites that check each measurement against a known answer (a filter of known response, a known shift, a known gain), and exercised on six real NTSC captures and a DVD copy of the chart. Limits to keep in mind: the tolerance bands are mostly proposals and are meant to be tuned in `tp_tolerances.py`; the decoder guess is an inference; the blue/yellow Y/C delay rests on a single burst. The design and the evidence behind it are in `docs/superpowers/specs/2026-12-18-sw2-analysis-architecture-review.md`.

## Testing

Synthetic test suites validate the quality metrics (including brightness invariance) and each test-chart module:

```bash
python test_cases/test_metrics.py                          # quality metrics
for t in test_cases/test_tp_*.py test_cases/test_geometry_summary.py; do python "$t"; done   # test-chart tools
```

See [test_cases/README.md](test_cases/README.md) for details.

## Requirements

- Python 3.8+
- ffmpeg / ffprobe
- Python dependencies listed in `requirements.txt`

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
