# Video Compare

Tools for answering one question: **which analog video capture chain gives the best picture?**

If you digitize VHS, S-VHS or other analog sources, every piece of the chain (VCR, time-base corrector, processor, decoder, capture card) changes the result. This project measures those differences so you can compare devices with numbers and side-by-side images instead of squinting at two windows. It contains two independent toolsets:

| Toolset | Use it when | Input | Output |
|---------|-------------|-------|--------|
| **Quality metrics** (`quality_report.py`) | You captured the same real footage through several devices | Any set of clips of the same material | Ranked HTML report: 14 no-reference metrics, charts, A/B comparison frames |
| **Test-chart comparison** (`tp_report.py`) | You can feed a Snell & Wilcox Test Chart #2 (NTSC) signal through each device | One capture of the chart per device | HTML report scoring color, levels, geometry, frequency response and decoder artifacts against an ideal chart |

The quality-metrics pipeline needs no reference: it scores what is in the picture (sharpness, detail, ringing, noise-like texture, clipping and so on) and all of its metrics are brightness-agnostic, so clips do not need to be level-matched first. The test-chart pipeline is the opposite approach: it synthesizes a perfect copy of the chart, lines each capture up against it, and reports exactly where and by how much each device deviates.

## Example Reports

- **Quality metrics:** [sample report](https://digitalmacgyver.github.io/video-compare/example_report/) comparing 16 VCR/TBC configurations capturing the same source material.
- **Test-chart comparison:** [examples/sw2_chart_comparison/](examples/sw2_chart_comparison/) compares four composite decoders on the SW2 chart. Download `report.html` from that folder to explore it.

![SW2 test-chart report: overall scores, color swatches and frequency-response crops](examples/sw2_chart_comparison/overview.png)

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

Reference-based analysis of captures of the Snell & Wilcox Test Chart #2 (NTSC version). Each capture is registered against a synthesized ideal chart and measured region by region.

```bash
# Measure every capture in a directory and render one combined report
python tp_report.py /path/to/captures/ --output report.html

# Options: --pattern "*.avi,*.mov"  --outdir DIR  --force  --frame-index N  --no-overlays

# Or run the two steps separately
python tp_measure.py capture.avi --output capture.json
python tp_compare.py capture1.json capture2.json --output report.html
```

The report covers:

- **Color and grayscale:** the eight 75% color patches and four gray steps against their ideal values, plus a level diagnosis that separates gain, color-matrix and gamma errors.
- **Geometry:** picture position, scale and shape in the raster, from the chart's triangles, registration cross and circle.
- **Frequency response:** horizontal bursts, the frequency wedge, vertical bursts, the radial wedge and 2T pulse-and-bar response.
- **Decoder artifacts:** cross-color, cross-luma, hanging dots, dot crawl, Y/C timing and zone-plate behavior, with a rule-based guess at the decoder type.

| Script | Role |
|--------|------|
| `tp_report.py` | Directory-driven wrapper: measure all captures, write one report |
| `tp_measure.py` | Measure one capture, write JSON and diagnostic PNGs |
| `tp_compare.py` | Render the HTML comparison from measurement JSONs |
| `tp_synthesize.py` | Render the ideal chart (`--output ideal.png`) |
| `tp_chart.py` | Chart definition: region, landmark and fiducial coordinates |
| `tp_register.py` | Landmark detection and capture-to-chart registration |
| `tp_freq.py`, `tp_artifacts.py`, `tp_classify.py` | Frequency, artifact and decoder-class measurements |
| `tp_calibrate.py` | Interactive pixel inspector for calibrating chart coordinates (needs matplotlib) |

Status: working, with a synthetic test suite, and exercised on a handful of real 720x486 NTSC captures. Known limitations, under active rework (see `docs/superpowers/specs/2026-12-18-sw2-analysis-architecture-review.md`): a capture whose picture is shifted by even a few lines can be mis-registered while still flagged "ok", so check the sampling-diagnostics appendix in each report; clipped white, black or chroma is not reported; the frequency-wedge response reads low; and the decoder-class guess is unreliable.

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
