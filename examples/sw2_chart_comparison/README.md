# Example: SW2 test-chart comparison of six composite decoders

Real output from the test-pattern toolchain (`tp_report.py` / `tp_measure.py` /
`tp_compare.py`). The same Snell & Wilcox Test Chart #2 (NTSC) composite signal
was fed through six composite-to-digital processors, each output was captured as
10-bit 720x486 video, and every capture was measured against a
software-synthesized ideal chart. A seventh source, a 720x480 rip of the DVD
version of the chart, never went through a composite decoder and serves as a
near-ideal reference.

![Top of the report: the at-a-glance table](overview.png)

## What is here

| File | What it is |
|------|------------|
| `report.html` | The full comparison report. Self-contained (images embedded, about 19 MB); download it and open it in a browser. Its last appendix explains the units it uses (dB, TV lines, IRE, RMS and so on) with example pictures. Needs network access only for Chart.js; without it the tables still carry every figure. |
| `overview.png` | Screenshot of the top of the report. |
| `*_stage2.json` | The per-capture measurements the report was rendered from. |

The six captures are named after the processor that decoded the signal: `dps`,
`dvsc`, `es35v`, `iq`, `snellhd` and `snellld`. `sw2_dvdrip_sample` is the DVD
source.

## Using the report

- Click a column heading of the at-a-glance table to sort by it. **Rank** is the
  average of a capture's place in each column, lower is better; here the DVD
  source leads (1.8) and `dvsc` trails (6.1).
- Click any crop of a chart feature to swap it for its difference from the ideal
  chart (black where they agree); click the ideal to switch the whole row.

## What to look at

- **Resolution separates one device from the rest.** Five captures are within
  1.3 dB of flat at 5 MHz. `dvsc` is down 1.9 dB at 4.2 MHz and reaches -6 dB
  at 5.3 MHz (419 TV lines).
- **Two captures clip.** `dvsc` and `es35v` did not remove NTSC setup (black sits
  7 to 8 IRE high) and both clip white at code 940, losing the top 4.6% and
  6.2% of the range. `dvsc` also runs chroma 32% hot and clips it. `snellld` is 9.4%
  dark, but nothing is clipped, so that error can be corrected afterward.
- **Y/C separation splits the decoders into two groups.** `dps`, `dvsc` and `iq`
  turn the diagonal bursts into rainbows (82 to 99% of a full color) and lose
  the luma there: 2D comb filters. `es35v` and the two `snell` decoders are
  clean on every still pattern and show color only on the moving zone plate:
  3D comb filters. Section 3 of the report shows the bursts as captured.
- **Picture position is reported, not penalized.** `dvsc` sits three lines high
  and has lost six lines at the top and bottom and ten pixels on the left;
  `es35v` sits one line high and has lost five lines at the top. Their other
  figures are measured on the picture that is there.
- **Y/C delay.** Four decoders place chroma within 10 ns of luma. The two
  component-output captures differ between color pairs (`dvsc`: -177 ns on
  red/cyan, -53 ns on blue/yellow), which suggests separate Cb and Cr paths.
- **Transients are clean everywhere.** `es35v` leaves a 1.6% lobe after each
  line and `dps` a faint trail (0.55% RMS) to the right of it; the rest are
  under 1%.
- **The DVD source reads as it should:** flat to the end of the wedge, levels
  within 0.5%, colors within 0.1%, no cross-color. Its Y/C separation columns
  are marked not applicable.

## Caveats

- The tolerance bands that mark each figure are mostly proposals (the appendix
  of the report lists them with their sources). They decide a mark, not a score.
- The decoder type is inferred from the Y/C measurements; treat it as a guess.
- The blue/yellow Y/C delay comes from one burst of about two cycles and is less
  certain than the red/cyan figure.
- Ringing is measured beside the chart's 2T grid lines, which carry almost
  nothing above 4 MHz. No source rings by more than 1.6% there (`es35v`). The
  ripple that `dps` shows beside the bottom of the frequency wedge is ringing at
  the top of the band, which those lines do not provoke, and it is not measured.

## Regenerating

```bash
# Measure every capture in a directory and render one combined report
python tp_report.py /path/to/captures/ --pattern "*.avi" \
    --outdir out/ --output out/report.html

# Or re-render a report from existing measurement JSONs.
# The sidecar PNGs written by tp_measure / tp_report must sit next to the
# JSONs for the image crops and overlays to appear.
python tp_compare.py out/*_stage2.json --output out/report.html
```

Measurement files written by an older version of `tp_measure.py` are refused
with a message; measure the capture again.

Generated on 2026-12-19, frame 60 of each source.
