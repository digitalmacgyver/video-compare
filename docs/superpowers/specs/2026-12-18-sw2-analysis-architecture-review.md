# SW2 Test-Pattern Analysis — Architecture and Design Review

**Status:** Review, approved 2026-12-18 with the decisions in section 8.

**Date:** 2026-12-18

**Reviews:** the `tp_*` toolchain on `feat/sw2-tp-stage2` (Stages 1-3 plus the later
pulse, wedge, zone-plate, Y/C timing, vertical-response and level-diagnosis additions).

**Evidence base:** six real 720x486 captures in `/wintmp/analog_video/tp_compare/`
(`dps`, `dvsc`, `es35v`, `iq`, `snellhd`, `snellld`), the 720x480 DVD rip
(`sample/sw2_dvdrip_sample.mov`), all documents in `/wintmp/analog_video/tp_compare/ref/`,
and the web sources listed in section 9. All experiments were read-only and used frame 60
unless stated.

## 1. Summary

The toolchain's structure (synthesize an ideal chart, register each capture, measure named
regions, render a comparison) is sound. Three things in it are not:

1. **Registration fits distortion that does not exist.** The real captures differ from each
   other only by small shifts. The six-parameter fit invents scale and skew, misplaces the
   sample windows, and still reports "ok".
2. **Levels are measured but not understood.** Two captures hard-clip white at code 940 and
   retain NTSC setup. The report shows neither; it shows low scores instead.
3. **The luma frequency response is biased.** The wedge is measured with a window wider
   than the wedge, and its cataloged position is half a cell too high, so every point is
   labeled 0.5 MHz too high and the 5.0-5.5 MHz end is never measured. Every device
   appears to roll off more than it does.

The recommended changes are a constrained picture locator, per-region validity, a
levels-first measurement chain with explicit clipping analysis, a re-done resolution
measurement, and a report ordered by importance with physical quantities instead of scores.

One earlier conclusion is corrected here. The example-report caveat says the `dvsc` and
`es35v` level numbers were "not trustworthy" because of sampling. With correct placement
their level errors are real and are the most important finding in the data set (section 3.3).

## 2. First principles

### 2.1 What a user wants to learn

A person choosing between capture chains wants to know, for each chain:

- How much picture detail survives.
- Whether brightness and color come through at the right levels, and whether anything is
  destroyed at the extremes.
- What the chain adds that was not in the source (rainbows, crawling dots, ringing).
- Where the picture sits in the frame and how much of it is missing.

The last item is a fact about the chain, not a quality judgment. It must never change the
other three.

### 2.2 The measurement chain

Broadcast practice measures in a fixed order, each step relying on the previous one:

1. **Locate the picture** in the raster. SMPTE RP 187 treats picture position and blanking
   separately from picture content.
2. **Decide which regions are measurable.** A region that is truncated, or that sits on a
   blank or padded line, is reported as such and left out.
3. **Establish levels** (insertion gain and black level). The Tektronix primer is explicit:
   "It is important to verify insertion gain before doing any other tests. If there are
   insertion gain errors and they are not corrected, subsequent tests will be incorrect."
4. **Measure everything else relative to those levels**: linearity, color vectors,
   frequency response against the capture's own low-frequency amplitude, artifacts.

The current code does step 1 with too much freedom, has no step 2, and does steps 3 and 4
independently, so a level error is counted again in every section.

## 3. Findings

### 3.1 Registration

**What the captures actually do.** Grid lines were located by median projection of the
whole frame (every one of the chart's 2T grid lines contributes). Positions are in capture
pixels; the SDI Snell captures are the reference.

| Capture | Vertical shift | Horizontal shift | Blank L/R/T/B | Fit reported by `tp_register` |
|---|---|---|---|---|
| snellhd | 0 | 0 | 2/3/1/1 | near identity |
| snellld | 0 | -0.05 px | 2/3/1/1 | near identity |
| iq | 0 | -0.04 px | 2/3/1/1 | near identity |
| dps | 0 | +2.05 px | 4/1/1/1 | near identity |
| es35v | 1 line up | -0.28 px | 2/4/4/2 | skew -0.030, vertical scale 1.006 |
| dvsc | 3 lines up | -0.41 px | 11/4/0/9 | vertical scale 1.033, shift -7.5 |
| dvdrip (480 lines) | 5 lines up | +3.5 px, pitch 0.9955 | 4/19/0/0 | not run |

- Vertical grid pitch is 54.00 lines in every capture. No capture shows vertical scale,
  rotation or skew.
- A 3.3% vertical scale (dvsc) moves a sample window 1.5 lines at y=46 and 16 lines at the
  bottom of the frame. A skew of -0.030 (es35v) moves it 21 lines across the frame width.

**Why the fit goes wrong** (`tp_register.py`):

- `fit_affine` (line 503) is a free six-parameter RANSAC fit over 11 grid landmarks that
  span only x=180..540, each searched in a 24 px window (`tp_chart.GRID_LANDMARKS`).
- `register_with_geometry` (line 905) then adds boundary-triangle corners and the cross.
  When top lines are missing the triangle corners are mis-detected (es35v reports the TR
  back corner at y=3 and the TL back corner at y=14, 11 lines apart) and RANSAC accepts
  them.
- `_assign_quality_flag` (line 600) checks inlier residuals only. Ten self-consistent wrong
  points give sub-pixel residuals and an "ok".

**The catalog mixes two coordinate systems.** On the real chart the ten interior grid
columns have a pitch of 59.48 px (lines at 61.78, 121.34, 180.73 ... 537.64, 597.19,
656.59); the two edge columns are about 61 px. `tp_synthesize` draws lines at multiples of
60, and `GRID_LANDMARKS` uses 180/240/480/540, which are 0.7, 0.2, -1.9 and -2.4 px away
from the real lines. The measurement regions (tartan, grays, pulses, PLUGE) were
calibrated by an operator against a real capture, so they are in real coordinates. A
single transform cannot satisfy both, which is why only 15 of 20 anchors are inliers even
on the reference capture, and why the fitted horizontal scale (0.9993) matches neither.
Horizontal grid lines are at 54k - 0.5 on real captures and 54k in the ideal.

**480-line sources.** `pad_to_486` (`tp_measure.py:90`) pads 3 lines top and bottom. The
DVD rip is 5 lines up (5 dropped at the top, 1 at the bottom, the ATSC / RP 202
convention), so it is padded 2 lines out of place. Published conventions are 4/2 (DV),
5/1 (ATSC) and 3/3 (RP 187 clean aperture); the offset must be detected, not assumed. An
odd vertical shift also swaps field parity, which is worth reporting.

**The DVD variant differs in content**, not only in arrow polarity: it reads "525 D1", has
white arrows on black boxes, has a slightly different horizontal pitch (59.24 px) and no
composite artifacts at all. (An earlier draft of this review said it also carried extra
vertical bursts in cells (2,4) and (2,9). That was wrong: those are the chart's 300 and
400 TVL bursts, present in every variant, and were simply missing from our catalog. See
the audit in `docs/sw2_chart_layout.md`.)

### 3.2 Sampling

**Windows are tiny and one catalog center is off.** `tp_chart._SAMPLE` (line 117) takes
20% of the box: 6x4 px for tartan and 6x2 px for grays (`tp_measure.sample_region`, lines
143-145). Measured patch extents on snellhd:

| Patch row | Real rows | Catalog center | Margin below center |
|---|---|---|---|
| Tartan top | 1-18 | 12 | 6 |
| Tartan bottom | 19-38 | 29-30 | 8 |
| Gray strip | 39-48 | 46-47 | 2 |

The gray center sits 2.5 lines below the strip's true center (43.5). A reading of G1
(233.8 with correct placement) becomes 363 with a 3-line error and 493 with 4 lines.
Horizontally the patches are flat over about 24 px, so the 6 px width is needlessly small.

**Failures are silent.**
- Windows are clamped to the frame without a flag; a fully-outside window returns NaN.
- Padded rows are gray 502/512 and are measured as picture.
- Only the box center is projected; the window keeps its ideal size and orientation.
- The only validity signal in the JSON is the capture-level registration flag.

**Unused redundancy.** The chart carries a second, mirrored tartan and gray set at the top
right (gray strip rows 39-48, x=597..716, levels 751/579/405/233 left to right). It gives
an independent reading of every level patch.

**Edge contamination.** dvsc has 11 blank columns on the left; its yellow patch (x=1..31)
reads U=121 where its other patches imply about 75. A patch near a blank edge needs a
coverage check and the mirrored patch as a fallback.

### 3.3 Levels and clipping

With shift-only placement, gray steps, PLUGE and pulse-and-bar levels were read from all
six captures. Nominal values: black 64, white 940, PLUGE near-white pair 885/940 (55
apart), PLUGE near-black pair 130/64 (66 apart).

| Capture | Luma gain | Black (0%) | White (100%) predicted | PLUGE 93.75 / 100 (apart) | PLUGE 7.5 / 0 (apart) | Y max | U, V range |
|---|---|---|---|---|---|---|---|
| dps | 0.998 | 62 | 936 | 878 / 935 (58) | 134 / 66 (68) | 1003 | 28-990, 170-939 |
| iq | 1.010 | 63 | 948 | 890 / 947 (57) | 132 / 62 (70) | 1016 | 4-1019, 142-962 |
| snellhd | 0.986 | 61 | 925 | 870 / 925 (54) | 127 / 61 (66) | 971 | 16-913, 162-968 |
| snellld | 0.909 | 61 | 857 | 806 / 856 (50) | 126 / 64 (62) | 895 | 16-915, 162-968 |
| es35v | 0.967 | 134 | 981 | 932 / 940 (**8**) | 195 / 132 (63) | **943** | **64**-963, 161-952 |
| dvsc | 0.994 | 125 | 996 | 938 / 940 (**2**) | 196 / 128 (68) | **943** | **64-963**, **64-963** |

What this shows:

- **es35v and dvsc retain NTSC setup.** Black sits about 61-70 codes high (7.5 IRE is 66
  codes). Their gain is near unity, so white would land at 981-996.
- **Both then hard-clip at 940.** The 93.75% and 100% white patches, which should be 55
  codes apart, are 8 and 2 codes apart. Luma never exceeds 943 and never goes below 64.
  The top 6% of the luma range is gone.
- **dvsc also clips chroma.** Its chroma gain is about +31% (blue U=947, red V=952 against
  848) and U and V are pinned at exactly 64 and 963.
- **snellld is the opposite case**: a 9% gain loss with nothing clipped. Its near-white
  pair is still 50 codes apart.
- iq and dps pass super-white overshoots (Y up to 1003-1016). The Y, U and V extremes in
  the table are whole-frame and include blank edge pixels, so only the upper luma limit
  and the pinned 64/963 values are meaningful as evidence.

This is the user's point in measured form. A level error matters twice: as a correction a
colorist must apply, and as a sign of information destroyed in the direction of the error.
The chart has purpose-built detectors for the second (the PLUGE pairs, the three 2T
pulses, the 100% chroma patches) and the tool uses none of them.

**What the current report says instead.** `_score_grayscale` (`tp_compare.py:222`) is
`100 - min(2.5 x mean|dY|, 80) - cast`; the luma term saturates at a mean error of 32
codes (3.7%). `_score_color` (line 213) uses the raw YUV distance. So snellld scores 20,
dvsc 0 and es35v 18.7 on Grayscale, with no indication that one is merely dim and two are
clipping. The gain, offset and gamma fits in `fit_gray_ramp` (`tp_measure.py:207`) and
`diagnose_levels` (line 337) are displayed in two tables and feed no summary. A NaN patch
becomes a score of 0 through `_clamp` (line 188).

### 3.4 Luma frequency response

**The wedge is narrower than its measurement window.** The frequency wedge is a
converging fan of about five cycles: roughly 45 px wide at the top and 15-18 px at the
bottom. `tp_freq` (lines 43-68, 160-206) takes one row of a fixed 28 px box
(x=556..584) and runs a 28-sample FFT (bin spacing 0.48 MHz). Low in the wedge the fan
fills about 60% of the window, so the amplitude is under-read.

**The wedge is cataloged half a cell too high.** The frequency of the fan was measured
row by row from its period (windowed FFT of each row, 0.008 MHz rms about a straight line)
on snellhd, iq and the DVD rip. All three agree:

| Frequency | Measured row | Catalog row (`wedge_column_freq_at_y`) |
|---|---|---|
| 1.5 MHz (top of fan) | 135.5 | 108 |
| 3.0 MHz | 217 | 189 |
| 4.0 MHz | 272 | 243 |
| 5.0 MHz | 327 | 297 |
| 5.5 MHz (tip of fan) | 353-355 | 324 |

- The S&W description is correct: the fan covers 1.5 to 5.5 MHz, at 0.99 MHz per 54 rows.
- The 3, 4 and 5 MHz points fall on the horizontal grid lines at rows 216, 270 and 324,
  which act as tick marks; the printed numerals sit just above their lines.
- `WEDGE_COLUMN` assumes the fan spans rows 108-324. It actually spans rows 135-353, so
  every cataloged wedge point is labeled 0.5 MHz too high, the "2.0 MHz" box straddles
  the top of the fan (hence its 10% reading), and the 5.0-5.5 MHz end is never measured.
- That top end is where the pipelines differ most. At 5.2 MHz snellhd's row amplitude is
  down to about 645 codes peak-to-peak while iq and the DVD rip still show about 855.
  Frequency is set by the pattern, so a band-limited pipeline shows the same period with
  less amplitude; it does not shorten the frequency axis.

**Effect.** A per-row least-squares sine fit restricted to the fan, normalized to each
capture's own black-to-white amplitude, was compared with the stored results:

| Capture | 3.0 MHz new / old | 4.0 MHz new / old | 4.5 MHz new / old |
|---|---|---|---|
| snellhd | 85% / 87% | 84% / 65% | 85% / 59% |
| iq | 85% / 89% | 92% / 67% | 92% / 59% |
| dps | 85% / 89% | 84% / 65% | 92% / 57% |
| snellld | 83% / 79% | 81% / 59% | 87% / 53% |
| es35v | 88% / 81% | 89% / 66% | 87% / 59% |
| dvsc | 86% / 83% | 74% / 56% | 65% / 47% |

The "old" figures are listed under the catalog's labels, so each was really taken 0.5 MHz
lower than its column heading, which makes the gap larger than it looks. The "new" column
is from a quick prototype and is indicative only (its support detection
is crude and it must be validated against a synthetic wedge of known amplitude). The
conclusion it supports is robust: most of the roll-off the report shows today is
measurement geometry, and with it removed dvsc is the only capture that rolls off
noticeably below 4.5 MHz. Both methods repeat to better than 0.1% across frames 56-64, so
the problem is bias, not noise.

**Other issues.**
- Response is normalized to an absolute 876 codes (`tp_freq.measure`), not to the
  capture's low-frequency amplitude, so a gain error shifts every dB figure. The 2.0 MHz
  wedge point reads about 10% on every capture, a search-band failure.
- Three different limiting-resolution figures exist (`tp_freq._summarize`,
  `tp_compare._wedge_minus_n_db_freq`, radial `resolution_limit`), none in TVL for
  horizontal luma. `_summarize` mixes vertical, diagonal and wedge points into one curve.
- `measure_radial_wedge` (`tp_measure.py:882`): the chroma and H/V boxes are taken in
  chart coordinates without the transform (lines 942-959); the resolution-limit loop
  starts at r=2 and walks outward although documented as walking inward (lines 914-937);
  a chart comment still assumes 16 spokes where there are 20.
- Diagonal bursts read near zero on notch decoders (iq 300 TVL diagonal: 0.8%). That is a
  true result, since the luma there has been decoded as color, and it belongs under Y/C
  separation as "luma detail lost near subcarrier", not under generic roll-off.

### 3.5 Y/C separation and the decoder guess

- The artifact measures in `tp_artifacts.py` are in raw codes with no reference level.
  `hanging_dots` is max-min of row-mean-removed luma, which responds to any texture. At
  the red box the four well-registered captures read 132-168 regardless of decoder type
  (notch or comb), so the measure does not separate them.
- `tp_classify.py` (lines 60-132): the notch rule requires low luma at the 5 MHz wedge
  point, which a notch at 3.58 MHz does not imply. Each rule is a geometric mean with
  terms clamped to 1e-6, so one failed term vetoes it. dps and iq, with cross-color chroma
  RMS near 400, come out "undetermined" at confidence 0.01.

### 3.6 Report

- "Overall" is an unweighted mean of ten 0-100 scores (`render_overall_summary`,
  `tp_compare.py:245`); NaN categories drop out silently.
- Picture shift and truncation are not shown. `padding_offsets` is never rendered and
  `_score_geometry` (line 192) ignores the center offset it computes.
- Row labels: the two at-a-glance tables use the JSON basename (lines 482, 628); every
  other table uses the capture name.
- Sign convention: the Luma Scale table prints `gain_pct_loss` with a plus sign (line
  4012), so a 9.2% loss reads "+9.2%"; the level diagnosis beside it prints -0.90 dB.
- `artifact-table`, `decoder-table` and `freq-table` have no CSS.

### 3.7 Tests

`tp_fixtures.py` can shift, rotate, blur, add noise and clip edges, but no test shifts or
crops the chart asymmetrically and then asserts that measurements stay correct or are
flagged. The 480-line test crops 3+3, which the blind padding restores exactly, and it
asserts only metadata. Clipped rows are set to 0, not to black.

## 4. Feature priorities

Criteria: how easily and reliably the chart lets us check a feature, and how much it
matters to archivists and enthusiasts. Sentiment sources (section 9) are consistent on two
points: clipped levels are the most-cited unrecoverable capture fault, and for composite
sources the quality of Y/C separation (rainbows, dot crawl) is the most-discussed
difference between devices. S-Video paths avoid the latter entirely; this chart tests the
composite path, where it is the main differentiator. Our own data points the same way: in
the prototype measurement of section 3.4 five of the six captures are within about 1 dB of
each other up to 4 MHz, while their cross-color differs by two orders of magnitude.

Proposed report order:

| # | Section | Ease | Importance | Chart features |
|---|---|---|---|---|
| 1 | Luma resolution: response curve, -3/-6 dB, limiting TVL | medium | highest | frequency wedge, 3.58/4.43/4.286 bursts, radial wedge |
| 2 | Luma levels and clipping: black level, gain, linearity, headroom, clip evidence | easy | highest | gray steps (both sets), PLUGE, pulse-and-bar, gray background |
| 3 | Y/C separation: cross-color, luma lost near subcarrier, dot crawl, hanging dots | medium | high for composite | diagonal bursts, zone plate, radial wedge, tartan edges, red box |
| 4 | Color accuracy: saturation, hue, per-color vectors, chroma clipping | easy | medium-high | tartan (both sets), magenta staircase, red box |
| 5 | Chroma resolution and Y/C timing | medium | medium | 0.5/1.0/1.5 MHz color bursts, tartan transitions |
| 6 | Transient response: 2T pulse width, ringing, echo, black clipper | medium | medium | three 2T pulses, grid lines |
| 7 | Vertical resolution | easy | medium | 100/200/300 TVL bursts |
| 8 | Picture position and active area | easy | factual | grid, triangles, circle, blank-edge scan |
| 9 | Decoder-type guess | derived | informative | sections 1 and 3 |

Section 8 is last because it is not a quality measure, but its key facts (lines truncated,
field parity) also appear in a notes column at the top of the report.

## 5. Proposed architecture

### 5.1 One chart coordinate system

Re-base every catalog in `tp_chart.py` and the renderer in `tp_synthesize.py` on the
geometry of the real TPG output as captured over SDI: interior grid pitch 59.48 x 54.00,
horizontal lines at 54k - 0.5, edge columns as measured. A nominal capture then maps to the
ideal with the identity transform. The catalog is audited region by region against the four
reference captures and the audit table is kept in `docs/sw2_chart_layout.md`. Chart variant
(`standard` or `dvd`) becomes an explicit property with its own region list.

### 5.2 Picture locator

Replaces the free affine in `tp_register.py`.

- **Model:** horizontal shift (sub-pixel), vertical shift (whole lines), one horizontal
  scale. Vertical scale is fixed at 1. Rotation and skew are estimated only as a diagnostic
  and are never used to place windows.
- **Estimation:** median projections of luma give sub-pixel positions for every grid
  line. These are matched to the chart's grid model over a search of about +/-20 lines and
  +/-16 px. The match is refined by correlating luma against the synthesized ideal over
  the interior. *As built (`tp_locate.py`):* the row offset is the whole-line shift that
  best correlates the capture's per-row mean darkness with the ideal chart's (search
  +/-40 lines); the horizontal shift and scale are a robust straight-line fit through the
  sub-pixel centers of all 56 vertical grid-line segments; the correlation with the placed
  ideal is one of the self-checks. Darkness is measured relative to the frame's own gray
  and black, so level errors do not affect the result.
- **Quality:** the flag is based on agreement between independent estimates (grid model,
  correlation, existing landmark fit as a cross-check) and on self-checks of the result
  (section 5.3), not on inlier residuals alone.
- **480-line sources:** the picture is placed in the 486-line canvas at the detected
  offset. `pad_to_486` no longer guesses.
- **Triangles, cross and circle** stop being registration anchors and become measured
  features. Triangle detection is made polarity-agnostic for the DVD variant.
- **Output, a raster report:** active picture box, blank lines and columns per edge, chart
  lines truncated top and bottom, horizontal and vertical offset in lines, pixels and
  nanoseconds, field parity relative to nominal, horizontal scale.

### 5.3 Region validity

- Every region gets a `status` (`ok`, `partial`, `out_of_frame`, `contaminated`) and a
  coverage fraction, computed against the valid picture area. Blank and padded rows and
  columns are not picture.
- A region that is not measurable is reported with the reason ("top 3 lines truncated")
  and excluded from its section's summary. No zeros and no NaN-to-0.
- Level patches use larger inset windows (about 60% of the measured patch), a trimmed mean,
  several frames, and self-checks: spread within the patch, neutrality of gray patches,
  agreement between the left and the mirrored right set.
- `contaminated` is set when a self-check fails, so a misplaced window can no longer
  produce a confident number.

*As built (`tp_measure.py`):* the valid picture area is not inferred from dark edges but
from agreement with the placed ideal chart, row by row and column by column inward from
each edge. That catches a third way of losing picture besides falling off the raster and
being blanked: dvsc puts two lines of a test signal and a black line where chart rows 3-5
should be. Level patches are measured by interquartile mean over five frames on the part
of the cataloged window that is picture, kept 4 px and 1 line clear of any edge where
picture was lost. Each color and gray level is then one result from its two or three
patches. Self-checks are uniformity of the window and agreement between patches. Gray
neutrality is recorded but does not disqualify a patch: dvsc shows real chroma disturbance
on its gray steps, which is a finding about the device, not a misplaced window.

### 5.4 Levels first

- **As delivered:** black level in codes and IRE, luma gain, linearity residual after the
  gain and offset fit, chroma gain, hue. A black level near +7.5 IRE with unity gain is
  named as "setup not removed". Built on `fit_gray_ramp` and `diagnose_levels`, extended
  with PLUGE, pulse-and-bar and gray-background levels.
- **Clipping, two separate alerts per end (white, black, chroma):**
  - **Actual clipping** (primary): chart content was destroyed in this capture. Evidence:
    collapsed separation of the PLUGE pairs, flat-topped 2T pulses, the black-clipper
    pulse, compression of the 100% magenta and red patches, pile-up at a single code.
    Reports the direction and the fraction of the chart's range lost.
  - **Headroom limit** (secondary): what would clip if the source used the full legal
    range, even though this chart did not reach it. The fitted gain and offset are
    combined with the observed clip ceiling and floor to give the highest and lowest
    source level that survives. Example: a chart peaking at 90% of maximum through a
    pipeline with 5% excess gain shows no actual clipping, but the report states that
    source levels above 100/1.05 = 95.2% would be clipped.
  - The clip ceiling and floor are measured where the capture shows them (codes at which
    values pile up) and otherwise taken as the hard limits (4-1019).
- **Everything else is normalized** by the fitted gain and offset before comparison, so
  one level error is reported once.

*As built (`tp_levels.py`, bands in `tp_tolerances.py`):*

- The luma line is fitted through seven mid-range references only (four gray steps, the
  35% PLUGE box, the gray background, the 20% pulse background). The 0, 7.5, 93.75 and
  100% references are kept out of the fit, so a clipped end cannot bend it; they are
  then compared with where the line puts them.
- An end is **clipping** when its PLUGE pair has lost more than half its separation or
  the end patch falls more than 3% of the range short of the line, **compressed** at 80%
  and 1.5%. The pair comparison is relative to the capture's own gain, so a dim capture
  is not mistaken for a clipping one. If the PLUGE is out of picture the pulse-cell
  backgrounds still give the shortfall.
- Chroma gain and hue are one complex gain fitted to the U and V of the six 75% colors.
  A component is clipped when it sits on the most extreme value its plane reaches in the
  picture and the fit puts it more than 3% of a 100% color beyond. Clipped components
  are dropped and the fit repeated, so dvsc reads its true +32% and not the clipped
  figure. The 100% red and the two upper staircase steps are clip detectors only.
- Flat-topped pulses and the black-clipper pulse are not used yet; they belong with the
  transient measurements.
- Measured on the seven sources: es35v and dvsc retain setup (+8.0 and +7.2 IRE) and
  clip white at 940, losing 4.6% and 6.2% of the range; dvsc also clips chroma at 960,
  losing color above 76% saturation; snellld is 9.4% low with nothing clipped. After
  normalization every color on every source is within 2.1% of a 100% color.
- The DVD chart's bottom-left staircase is blue, not magenta; the catalog carries both.

### 5.5 Resolution

- Horizontal luma response from the wedge over its whole height (rows 135-353, 1.5 to
  5.5 MHz), fitted per row along the fan's actual width, relative to the capture's own
  black-to-white amplitude. The frequency axis comes from the chart definition and is
  checked against the measured period. One curve per capture, running to the 5.5 MHz tip
  so that each pipeline's upper limit is visible.
- Headline figures: response at 3.0, 3.58, 4.0 and 4.2 MHz, the -3 and -6 dB points, and
  one limiting resolution in MHz and TVL (about 79 TVL per MHz; 4.2 MHz is about 330 TVL).
- Fixed bursts and the radial wedge are cross-checks on the same axis. The radial-wedge
  bugs are fixed.
- The method is validated on synthetic wedges of known amplitude before it is trusted.

*As built (`tp_freq.measure_resolution`, radial wedge in `tp_measure`):*

- Each row of the fan gets a least-squares fit of dc plus a sinusoid of that row's
  frequency over the central 3.5 of its 5 cycles; the phase is free. Rows are binned in
  fives, giving 43 curve points from 1.6 to 5.4 MHz (the fan's first and last two rows
  are not full rows). The five frames are averaged first.
- Amplitude is relative to the capture's own black-to-white span (fitted gain x 876).
- Validation: against a blur of known response the curve is right to 0.1% of full
  amplitude at every point and the -3 and -6 dB points to 0.01 MHz; a 12% gain error
  moves nothing. On the DVD rip the curve is 100% +/- 1 from end to end, which confirms
  both the method and that the chart's fan is full amplitude throughout.
- Measured: only dvsc reaches -6 dB inside the wedge (5.3 MHz, 419 TVL; -3 dB at
  4.6 MHz). dps and iq are flat to the tip. snellhd, snellld and es35v are flat to
  4.6 MHz and about -1 dB at 5 MHz. The headline therefore reads ">5.4 MHz" for five of
  the six devices, and the response at 4.2 and 5.0 MHz carries the comparison.
- The fixed vertical-stripe bursts, fitted the same way over every row of their box,
  agree with the wedge within 1% up to 4.4 MHz. At 5.04 MHz the 400 TVL burst reads 3 to
  5% above the wedge on the devices that are rolling off there: a five-cycle fan is a
  short burst, and a steep filter smears it more than a long one. The difference is
  reported next to each burst.
- Radial wedge: rings are sampled as ellipses (the star has the chart's pixel aspect
  ratio), the boxes follow the picture, the limit is found walking inward from the rim,
  and horizontal and vertical detail are read separately from the top/bottom and
  left/right quadrants. The chart's own star falls to half amplitude at about 460 TVL
  (DVD rip 465, snell and es35v 454-455), so that figure means "as good as the chart".
  dps, dvsc and iq read 280-345 TVL because their decoders turn diagonal detail into
  color; that belongs with Y/C separation. The DVD chart's star has 19 spoke pairs.

### 5.6 Y/C separation and decoder guess

- Artifact measures expressed relative to the capture's full-scale luma and chroma.
- "Luma lost near subcarrier" taken from the diagonal bursts and the wedge notch depth.
- Static against moving behavior from the zone plate across frames.
- Classifier rules rewritten on those quantities, without a single-term veto.

*As built (`tp_artifacts.measure_yc`, `tp_classify.classify_yc`):*

- **Cross-color** is chroma RMS where the chart has none, as a percentage of a 100%
  color at the capture's own chroma gain, with the capture's chroma noise (read on plain
  gray) reported beside it as the floor. Static: the two diagonal bursts, five
  vertical-stripe bursts and the radial wedge. Moving: the zone plate, whose disk is
  located in every frame so the figure does not depend on where it is.
- **Luma lost** near the subcarrier: the diagonal bursts' amplitude from the resolution
  fits, in dB, and the depth of any dip in the wedge between 3.2 and 4.0 MHz against a
  line through its shoulders.
- **Subcarrier left in luma**: a sine fit at 3.58 MHz on every row, frame by frame (dot
  crawl inverts each frame, so averaging frames first would cancel it). The median row
  inside flat color is dot crawl; the strongest row across a horizontal color edge is
  hanging dots. The old measure was the peak-to-peak of any texture.
- **Decoder guess**: four rules (notch, 2D comb, 3D comb, component), each the plain
  average of ramped terms, noise floor removed first. A source with no moving pattern
  and clean still patterns is reported as "clean on still patterns", not guessed.
- Measured on the six devices:

  | Capture | Diagonal cross-color | Diagonal luma | Moving zone plate | Hanging dots | Guess |
  |---|---|---|---|---|---|
  | dps | 93% | -24 dB | 39% | 10.7% | 2D comb, plain |
  | dvsc | 82% | -43 dB | 35% | 0.9% | 2D comb, adaptive |
  | iq | 99% | -65 dB | 53% | 0.2% | 2D comb, adaptive |
  | es35v | 0.8% (floor) | -0.1 dB | 38% | 0.6% | 3D comb |
  | snellhd | 0.4% | -0.1 dB | 26% | 1.0% | 3D comb |
  | snellld | 0.4% | -0.3 dB | 28% | 0.8% | 3D comb |

  No device shows a notch (vertical stripes at 3.58 MHz pass untouched everywhere). The
  three 2D combs turn the diagonal bursts almost entirely into color; the three frame
  combs are clean on still patterns and show 26-38% color on the moving zone plate.
  The old classifier called dps and iq "undetermined".
- The DVD rip is marked not applicable: its zone plate does not move and the chart was
  never composite-encoded.

### 5.7 Report

- No Overall and no 0-100 category scores.
- At-a-glance table first: one row per capture, columns in the order of section 4, each
  cell a physical quantity colored by a tolerance band, plus a notes column ("top 3 lines
  truncated", "white clipped at 940", "setup not removed").
- Detail sections follow in the same order.
- Row labels, sign conventions and table styling made consistent.

*As built (`tp_compare.py`, rewritten; `tp_measure.SCHEMA_VERSION = 2`):*

- The page opens with the at-a-glance table: fifteen quantities in the order of section 4,
  each marked good / warning / outside against `tp_tolerances` with a glyph as well as a
  tint, and under each capture a notes line (picture position, clipping alerts, headroom
  notes, what could not be measured, the decoder guess). Picture position carries no mark.
- Nine sections follow in the same order, each with one table of physical quantities and
  the picture that explains it: the response curves, the level error by source level (a
  clipped end bends back to the nominal line), the diagonal bursts as captured, color
  swatches as delivered, the 2T pulse profiles.
- Every measured section shows the chart feature it measured, as captured, after the same
  crop from the synthesized chart: PLUGE cells and level swatches (2), diagonal bursts (3),
  color swatches (4), color bursts (5), 2T pulses (6), vertical bursts (7). Crops of fine
  stripes are shown at a whole-number scale, because a fractional one draws a pattern that
  is not in the capture.
- Row labels are the capture file names without the prefix most of them share, the same in
  every table and chart; a capture keeps one color throughout. Gain is signed (negative is
  below nominal) everywhere.
- The JSON has a schema version. `tp_compare` refuses a file from another layout with a
  message that says to re-measure; `tp_report` re-measures such a file by itself.
- The measurements the old layout carried in raw codes or against the nominal 876 codes are
  gone (`frequency_response`, `artifacts`, `yc_timing`, `zone_plate`, `vertical_response`,
  `luma_scale`, `level_diagnosis`). Three were replaced while the report was rebuilt,
  because their numbers did not survive a check against the DVD source:

  | Was | Read on a clean source | Now |
  |---|---|---|
  | Vertical bursts by FFT over a 28-line window | 99 / 89 / 76% (window does not hold whole cycles) | sine fit down each column: 100 / 100 / 100% |
  | Chroma bursts by single-row FFT against 896 codes | 62 / 48 / 71%, not monotonic | sine fit of U and V along the two colors, against the capture's chroma gain: 100 / 99 / 99% |
  | Black clipper: any background sample below code 64 | "present" on both captures that retain setup | undershoot beside the white-on-black pulse relative to the capture's own black: kept on all six |

- **Ringing, corrected after the first report (schema version 3).** The first measure
  took the largest deviation of either sign from 3 px out beside the pulse on gray. On
  most sources that is the skirt of the pulse itself, which has the pulse's own sign: it
  read 4.1% on dps, 3.0% on the DVD source and 2.6 to 2.8% on the Snell decoders, none
  of which ring by that much. A 2T line never crosses its background, so ringing is now
  the largest excursion of the *opposite* sign 3 to 8 px from the line, and whatever is
  left 5 to 16 px out is reported apart as the trail (RMS). Both are measured on the
  vertical grid lines, which are 2T pulses like the pulse cells but can be pooled: eight
  segments with plain gray for 25 px either side (`tp_chart.RINGING_GRID_SEGMENTS`), each
  aligned on its own sub-pixel center, median across segments, mean of the frames read.
  Results: es35v 1.0% before and 1.6% after the line; dps 0.2% ringing but a 0.55% trail
  to the right; everything else under 0.7%; the DVD source 0.3%. The pulse on gray gives
  the figure when fewer than five segments are in the picture.
- The same check corrected two widths in the catalog. Every source, the DVD version
  included, measures the grid lines and the pulses on gray and on white at 250 ns at half
  height (the chart description's NTSC 2T) and the pulse on black at 205 ns; the catalog
  had 168 ns and 200 ns.
- 2T lines carry almost nothing above 4 MHz and do not provoke ringing at the top of the
  band. dps shows that kind beside the bottom of the frequency wedge (about 1.2% RMS, 3 to
  14 px beyond the fan at 5.2 to 5.4 MHz, alternating pixel to pixel). It is noted in the
  report and deliberately not measured yet: further artifacts are to be taken as a batch.
- **Changes asked for after the first 36-capture report (2026-12-19).** These revise the
  "no overall score" decision above at the user's request.
  - The at-a-glance table leads with Device, Input and **Rank**, and ends with the capture
    name. Rank is the mean of the capture's place in each of the fifteen columns: places
    are taken on the figures as printed, best first (nearest zero for an error, highest
    for a resolution point, fewest ends clipped), ties share a place and the next place
    counts everyone ahead (`tp_compare.ordinal_places`). A capture is not placed in a
    column it has no figure for. Every column weighs the same.
  - Every column sorts on a click (highest first, then lowest); each capture is its own
    `<tbody>` so its notes row moves with it.
  - Each crop has a difference image (`*_diff.png`): |capture - ideal|, black where they
    agree. The capture is resampled onto the chart first with a 48-tap windowed sinc
    along the line (OpenCV's Lanczos takes about a tenth off 5.5 MHz stripes for a
    fractional shift, which would show as a difference the capture does not have), and,
    for every crop but the levels one, its fitted black level, luma gain and chroma gain
    are taken out. The measured position is a fit to the whole chart and was found
    0.35 px out at the wedge on the DVD source, enough to light up every fine stripe, so
    each chart box is then nudged along the line, by at most 1 px, to where it differs
    least (`tp_overview_crops.box_difference`). The drawn chart is not band-limited and
    its wedge ends at a hard, stepped edge where the real one fades, so even a clean
    source leaves faint outlines there. Clicking a crop swaps it with its difference; clicking
    the ideal switches the row.
  - With more captures than colors each chart is drawn once per input group on a common
    vertical scale, and the tooltip names every line within 7 px of the pointer.
  - American spellings throughout, including the measurement files' keys (schema 4).
- The report ends with an appendix that explains each unit it uses, with one row of
  pictures per unit drawn from the synthesized chart by `tp_explain.py` (a burst at 0, -3
  and -6 dB, a pulse with 2 and 5% ringing, and so on).
- New from the same fit: **Y/C delay**, the phase of the chroma sinusoid against the luma
  one in each color burst. Four devices are within 10 ns. The two component-output
  captures differ between color pairs (dvsc: red/cyan -177 ns, blue/yellow -53 ns; es35v:
  -47 and +83 ns), which is what separate Cb and Cr paths would give.

## 6. Tolerance bands (proposed, for discussion)

These color the cells; they are not scores. Bands marked with a source are from
references; the rest are proposals to be tuned.

| Quantity | Good | Warn | Source |
|---|---|---|---|
| Luma gain | within 2% | within 5% | proposal |
| Black level | within 1 IRE | within 2.5 IRE | SMPTE 170M setup tolerance; FCC 7.5 +/- 2.5 |
| White or black clipping | none | at risk | proposal |
| Chroma gain | within 5% | within 10% | proposal (NTSC 1953 allows 20%) |
| Hue | within 2 degrees | within 5 degrees | proposal (FCC limit 10 degrees) |
| Luma response at 4.2 MHz | within 1 dB | within 3 dB | proposal |
| 2T ringing | under 2% | under 5% | Tektronix graticule marks |
| Y/C delay | under 40 ns | under 75 ns | unverified; needs a primary source |
| Cross-color (added in step 7) | under 2% | under 10% | proposal |
| Luma kept near the subcarrier (step 7) | above -1 dB | above -3 dB | proposal |
| Subcarrier left in luma (step 7) | under 1% | under 3% | proposal |
| Chroma -3 dB point (step 8) | at least 1.0 MHz | at least 0.5 MHz | proposal; NTSC I is 1.3 MHz, Q 0.5 MHz |
| Vertical response at 300 TVL (step 8) | at least 90% | at least 70% | proposal |

The 2.6 to 4.1% first read on the pulse on gray for the DVD source, the Snell decoders
and dps was not ringing: see the correction under 5.7. Measured as below, no source
exceeds 1.6% and the 2% line marks none of them.

## 7. Implementation plan

Each step on `feat/sw2-tp-stage2`, tests first, existing suites kept green. Order follows
the dependency chain in section 2.2.

1. **Fixtures and tests.** Extend `tp_fixtures.py`: asymmetric crop, blank bars, 480-line
   variants (4/2, 3/3, 5/1), sub-pixel horizontal shift, gain and offset, hard clip, setup
   retained. Write the invariance tests that must pass at the end.
2. **Chart coordinate system** (5.1) and catalog audit.
3. **Picture locator and raster report** (5.2). Regression expectations: es35v 1 line up,
   dvsc 3 lines up, dps 2 px right, dvdrip 5 lines up.
4. **Region validity and robust sampling** (5.3).
5. **Levels, clipping and normalization** (5.4). Regression expectations: es35v and dvsc
   flagged as setup retained and white clipped; snellld as low gain, not clipped.
6. **Resolution** (5.5).
7. **Y/C separation and classifier** (5.6).
8. **Report** (5.7).
9. **Regenerate** all six captures and the DVD rip, refresh
   `examples/sw2_chart_comparison/` and the README, then decide on pushing.

Verification at the end:

- All suites pass (`test_cases/test_metrics.py`, every `test_cases/test_tp_*.py`,
  `test_geometry_summary.py`).
- Synthetic invariance: shifting or truncating the chart leaves every measurable quantity
  unchanged within tolerance and flags exactly the truncated regions.
- Real captures meet the regression expectations in steps 3 and 5, and the four reference
  captures' level figures stay within noise of today's.
- The regenerated report is checked in a browser; the sampling appendix shows every window
  on its patch for all seven sources.

*Status (2026-12-19):* all nine steps are done, one commit each, and the verification
above was carried out: every suite passes; the regenerated measurements for the seven
sources match the regression expectations recorded under each step; the report was read
in a browser section by section. The example in `examples/sw2_chart_comparison/` is that
report.

## 8. Decisions and open questions

Decided by the user on 2026-12-18:

1. **Re-base on the real chart geometry.** `tp_chart` and `tp_synthesize` move to the
   geometry of the real TPG output (section 5.1). The ideal-frame MD5 and pinned test
   coordinates change accordingly.
2. **Example README caveat** corrected immediately rather than at regeneration.
3. **Clipping is reported two ways**: actual clipping as the primary alert, and a
   headroom limit as a secondary alert (section 5.4).
4. **Wedge frequency axis: the documentation stands.** The fan covers 1.5-5.5 MHz. The
   measurement in section 3.4 confirms it and locates the error in the catalog's row
   range, not in the chart. A pipeline's bandwidth limit shows as lost amplitude toward
   the tip, which is exactly what the wedge is for, so the measured curve must run to the
   tip at 5.5 MHz.

5. **DVD variant is a supported source.** It registers, is measured and appears in
   reports as a chart variant with its own region list; Y/C-separation sections read
   "not applicable". It serves as a near-ideal baseline row.
6. **Tolerance bands:** broadcast-style for levels (gain good within 2%, warn within 5%;
   black good within 1 IRE, warn within 2.5 IRE) and the section 6 proposals for the
   rest, kept in one table in the code for tuning.
7. **Headline resolution figure:** the -6 dB point in MHz and TVL, reading
   ">5.5 MHz" when the response never falls that far within the wedge.
8. **JSON schema:** new versioned layout; `tp_compare` rejects old files with a message
   to re-measure.
9. **Cadence:** one local commit per completed step with tests passing, no push,
   continuing through all steps unless something contradicts this review.

## 9. Sources

Local references (`/wintmp/analog_video/tp_compare/ref/`):

- `tp2_description_updated_ntsc.txt`, `The_Snell_and_Wilcox_Test_Chart_2_What_is_it.pdf`:
  purpose of each chart region.
- `tpg20_21_page_58.pdf` (pp. 4.25-4.26): chart layout and levels, PAL version.
- `compositedecoder_wp_tp2_sections_explained.pdf`: decoder types and where each shows
  artifacts on the chart.
- `25W_7247_1_rfs.pdf` (Tektronix, NTSC Video Measurements): measurement order, insertion
  gain, multiburst method, chrominance-to-luminance gain, non-linearity.
- `eg0027-2004_stable2010.pdf` (SMPTE EG 27): color-bar levels with and without setup,
  NTSC 1953 tolerances.
- `R-REP-BT.2575-2026-PDF-E.pdf` (ITU-R BT.2575): roles of test-pattern elements; active
  image border checks as a separate element.
- `engineer_guide_*.pdf`: background only; not relied on for a specific claim here.

Web sources:

- SMPTE RP 187 (apertures, picture center, blanking): https://pub.smpte.org/latest/rp187/rp0187-1995.PDF
- SMPTE 170M (levels and timing tolerances): https://pub.smpte.org/pub/st170/st0170-2004_stable2010.pdf
- 480-line conventions and field dominance: https://lurkertech.com/lg/video-systems/ and https://lurkertech.com/lg/fields/
- Tektronix NTSC measurements (multiburst reference, K-factor): https://wiki.millersville.edu/download/attachments/37946381/NTSC+Measurements.pdf
- Renesas AN9644, composite video separation techniques: https://renesas.com/us/en/document/apn/an9644-composite-video-separation-techniques
- TV lines and MHz: https://www.tvtechnology.com/miscellaneous/horizontal-resolution-pixels-or-lines and https://en.wikipedia.org/wiki/Television_lines
- Imatest on MTF and chart detection: https://www.imatest.com/docs/sharpness/ and https://docs.imatest.com/docs/sfrplus_instructions
- Enthusiast sentiment, levels and clipping: https://www.digitalfaq.com/forum/video-capture/10658-luminance-clipping-capture.html and https://www.digitalfaq.com/forum/video-capture/9190-comparing-capture-cards.html
- Enthusiast sentiment, comb filters, dot crawl and rainbows: https://www.digitalfaq.com/forum/video-capture/12144-vcr-composite-output-print.html , https://www.digitalfaq.com/forum/video-capture/7947-testing-laserdisc-equipment-print.html and https://doom9.org/capture/chroma_artifacts.html
- Software composite decoders (ld-decode / vhs-decode chroma decoders): https://github.com/oyvindln/vhs-decode/wiki/CVBS-Composite-Decode

Not verified from a primary source: formal limits for Y/C delay and K-factor (EIA-250-C
was not obtained), and typical horizontal offset between capture devices.
