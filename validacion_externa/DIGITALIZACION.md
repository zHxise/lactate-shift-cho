# How the curves were extracted

Written before running the detector on them. It complements `PROTOCOLO.md`; what
departs from the protocol here is marked as a **deviation**.

`curvas.csv` is generated with `python validacion_externa/digitalizar.py`
(requires the PDFs in `fuentes/` and `pip install pymupdf`). With `--control` it
draws the extracted points over each original figure for visual review.

## Summary

| Paper | Figure | Curves | Method | Points |
|---|---|---|---|---|
| Lularevic 2019 (thesis, UCL) | 4.4 B and D | CY01, 3C12, R33A, EB7 | vector, exact | 9, 11, 11, 11 |
| Becker et al. 2019 | 2D | NOB, COP | automatic by colour and shape | 26, 15 |
| Becker et al. 2019 | 2D | REF | manual reading | 14 |
| Yin et al. 2025 | 2d | vvm_bajo, vvm_alto | manual reading | 15, 15 |

9 curves from 3 papers independent of one another and of the case study.

## Lularevic 2019, Figure 4.4 (printed page 110)

The figure is vector: each marker is a PDF object with exact coordinates. They are
identified by fill colour and shape (red circles = CY01 lactate in panel B; black
squares, grey triangles and light-grey diamonds = 3C12, R33A and EB7 in panel D).
Legend symbols are discarded because they have text immediately to the right.

- Time axis: line fitted to the centres of the axis numbers (h).
- Lactate axis: the slope comes from the axis numbers and the zero is anchored on
  the horizontal axis line. Check: the time-0 markers, which are 0, fall on that
  line (error <= 0.01 mM).
- Triangles: the data point is at the centroid of the triangle (with that rule the
  triangles with lactate 0 fall exactly on the axis; with the centre of the
  bounding rectangle they would sit 0.6 points above).
- Sampling does not fall on exact multiples of 24 h (for example 21, 45, 71, 94,
  117 h); it is converted to days by dividing by 24 and the protocol rounds.

## Becker et al. 2019, Figure 2D

The figure is an image (2008 x 1242 px; panel D is the lower right quadrant).
Calibration with the centres of the axis numbers; fit residuals below 0.5 h and
0.1 mM.

- **NOB** (black circles): isolated with a morphological opening with a 13 px
  disc, which erases lines, error bars and text and leaves only the circles
  (~17 px). All 26 markers are fully visible.
- **COP** (red squares): same procedure by colour. Only those visible completely or
  almost (area >= 75% of an isolated square) are accepted. 15 remain, from 142 to
  311 h. Before 142 h the squares are partly covered by the NOB circles and **are
  omitted rather than estimated**.
- **REF** (hollow triangles): they cannot be isolated automatically because they
  overlap the error bars and COP. Manual reading of the triangle centre on the
  enlarged figure; checked with template correlation (differences <= 0.6 mM).
  Before 142 h and at 166 h they are covered and omitted. At 285 and 311 h the COP
  square covers the upper half and the triangle was placed by its visible base.
- Consequence: REF and COP start on day 6. What is omitted is the stretch from 0 to
  130 h, where the three conditions overlap.
- Sampling is every ~12 h. On converting to days, the protocol rounds and averages
  the two samples that fall on the same day.

## Yin et al. 2025, Figure 2d

Greyscale image. The markers (hollow circles for low vvm, filled triangles for
high vvm, per the legend of panel a of the same figure) overlap thick error bars,
so the reading was manual on the enlarged figure, with the grid of the axis ticks
(g/L, days 0-14). The control figure uses those same ticks to draw the values read.

From day 0 to 7 both conditions are the same process (the sparger change starts on
day 7) and their markers overlap: the same value was assigned to both curves.

## Deviations and limitations, recorded before detecting

1. **The extraction was not blind.** To apply criterion 4 of the protocol (that the
   authors state the day) their text had to be read before digitizing, so whoever
   extracted the curves knew the answers. What limits the effect: the detector is
   frozen by its hash; Lularevic (vector) and NOB/COP (automatic) do not depend on
   the reader; the manual values (REF, Yin) can be checked against the figure with
   `--control`. A blind replication would have another person digitize without
   reading the text.
2. **Yin, high vvm: interval per phase, not per day.** The authors say that at high
   vvm lactate switched to consumption in the stationary phase, which they
   themselves define as days 7-14. That interval is taken because the protocol
   allows intervals, but it spans 8 days and the test is not demanding. The result
   is reported with and without this curve (the latter as exploratory).
3. **Yin, Figure 1c excluded** for a reason the protocol did not foresee: 16 runs
   with overlapping symbols that cannot be separated.
4. **Target not reached:** the protocol asked for at least 10 curves; there are 9.
   Brunner 2018 was left out because the PDF could not be obtained.
5. **Different definitions.** Lularevic states the day of the maximum (`pico`).
   Becker and Yin state when consumption starts or occurs (`inicio_consumo`), which
   by definition falls after the maximum. The detector reports the maximum, so on
   those curves a negative bias is expected.
