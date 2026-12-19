# Example: SW2 test-chart comparison of four composite decoders

Real output from the test-pattern toolchain (`tp_report.py` / `tp_measure.py` /
`tp_compare.py`). The same Snell & Wilcox Test Chart #2 (NTSC) composite signal
was fed through four different composite-to-digital processors, each output was
captured as 10-bit 720x486 video, and every capture was measured against a
software-synthesized ideal chart.

![Top of the report: overall scores, color swatches, and frequency crops](overview.png)

## What is here

| File | What it is |
|------|------------|
| `report.html` | The full comparison report. Self-contained (images embedded, about 8 MB); download it and open it in a browser. Needs network access only for Chart.js. |
| `overview.png` | Screenshot of the top of the report. |
| `tpgSw2_composite_*_stage2.json` | The per-capture measurements the report was rendered from (one per processor). |

The four captures are named after the processor that decoded the signal:
`dps`, `iq`, `snellhd` and `snellld`.

## What to look at

- **Frequency response at a glance.** The `dps` and `iq` captures turn the
  300/400 TVL diagonal gratings into rainbow cross-color and put color fringes
  on the radial wedge; the two `snell` captures keep them black and white. That
  is the difference between a simple decoder and a comb-filter decoder, visible
  without reading a single number.
- **Level diagnosis.** `snellld` shows a luma gain error of about -0.9 dB
  (white lands near code 856 instead of 940) while its chroma is unaffected;
  the other three are within a fraction of a dB.
- **Overall Summary.** Each category is scored 0-100 against the ideal chart
  and every column is sortable.

## Caveats

- This is a subset. Two further captures from the same session (`dvsc`,
  `es35v`) were left out: their picture sits high in the raster, so the top-row
  color and gray patches were sampled in the wrong place and their level
  numbers were not trustworthy.
- The decoder-class guess is the least mature section: it calls the two `snell`
  captures `line_comb` but leaves `dps` and `iq` as `undetermined` even though
  their cross-color is obvious.

## Regenerating

```bash
# Measure every capture in a directory and render one combined report
python tp_report.py /path/to/captures/ --pattern "*.avi" \
    --outdir out/ --output out/report.html

# Or re-render a report from existing measurement JSONs.
# Sidecar PNGs written by tp_report must sit next to the JSONs for the
# image crops and overlays to appear.
python tp_compare.py out/*_stage2.json --output out/report.html
```

Generated on 2026-12-18 from commit `6ae81ce`, frame 60 of each capture.
