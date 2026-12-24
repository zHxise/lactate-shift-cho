# External validation of the detector: result

Date: 2026-09-24. Protocol: `PROTOCOLO.md` (commit `5f3dbb8`, fixed before
searching for data; English translation in `PROTOCOLO_EN.md`). Order recorded in
git: curves (`cf33b53`) → detections (`f9ce4cb`) → answers and this result.

## Confirmatory result

**7 of 9 hits (78%), exact 95% CI 40-97%. It does not meet the criterion set in
advance (80%).**

| Paper | Curve | What the authors report | Detector | Hit |
|---|---|---|---|---|
| Lularevic 2019 | CY01 | maximum on day 4 | day 4 | yes |
| Lularevic 2019 | 3C12 | maximum on day 5 | day 5 | yes |
| Lularevic 2019 | R33A | maximum on day 5 | day 5 | yes |
| Lularevic 2019 | EB7 | maximum on day 5 | day 5 | yes |
| Becker 2019 | REF | no shift (rises throughout) | no shift | yes |
| Becker 2019 | COP | no shift (rises throughout) | no shift | yes |
| Yin 2025 | low vvm | no shift (accumulates in stationary phase) | no shift | yes |
| Becker 2019 | NOB | switches to consumption between days 6 and 10 | no shift | **no** |
| Yin 2025 | high vvm | switches to consumption in the days 7-14 phase | no shift | **no** |

The verbatim quotes and their location are in `respuestas.csv`. **Verified** on
2026-09-24 by Braulio Rodriguez against the original pages (Becker p. 5, Yin
pp. 5-6, Lularevic p. 109): the seven sentences appear as written and refer to the
assigned curves. During verification, the previous sentence of the same paragraph
("All four experiments showed a shift in lactate metabolism") was added to the
Lularevic quotes, which makes explicit that the maximum is the shift; it changes
no day and no result.

Minor detail: Lularevic writes that the fed-batch maxima range from 20 to 42 mM,
but in the figure they range from 19 to 38 mM (EB7, 3C12). The day agrees; the
concentration range in the text is approximate.

## Why it failed where it failed

The two missed curves are the only ones where the authors report the **start of
consumption** and the concentration drop is gentle (`exploratorio.csv`,
descriptive):

- Becker NOB: lactate drops 19% from day 5 to 10 (16% in the smoothed series) and
  then rises again. The authors detect consumption with specific rates and carbon
  balances, not with concentration: in fed-batch, feeding can sustain the
  concentration even though the cells are consuming.
- Yin high vvm: it drops 32% from day 10 to 14, but the culture ends halfway
  through the descent and the last day's moving average only averages two points,
  so in the smoothed series the drop stays at 25%. The authors also rely on the
  specific lactate production rate of days 7-14 (their Fig. 2f), which is negative
  at high vvm.

In the four curves where the authors report the **maximum**, the drops are 53% to
100% (smoothed) and the detector gives exactly the same day.

Reading: the detector is conservative. It marks clear shifts (a drop of at least
30%) on the correct day and does not mark gentle ones. That is the definition
chosen for the case study, not a code error, but there is now external evidence of
its cost. No parameter was changed.

## Exploratory analysis announced before detecting

Without the Yin high-vvm curve, whose answer is an 8-day phase and not a day: 7 of
8 (88%), 95% CI 47-100%. It was announced in `DIGITALIZACION.md` before running
the detector. It does not change the verdict: the confirmatory criterion applies
to the 9 curves, and the interval is still too wide to claim anything.

## What this result does not say

- **Few curves.** With 9, the interval runs from 40% to 97%. Not even 9 of 9
  would have been conclusive.
- **They are not 9 independent data points.** Four come from the same thesis (same
  process platform) and all four "maximum" hits are from it.
- **The extraction was not blind** (see `DIGITALIZACION.md`, deviation 1).
- **Mixed definitions.** "Maximum" and "start of consumption" are not the same
  event. The detector reports the maximum.
- **It validates only the detector**, not the predictive model of the case study.

## Consequence for the case study

In the case study "shift" means a drop of at least 30%. The 5 censored cultures
(no shift) may include gentle shifts like the two that were not detected here. The
README adds this to the limitations.

## Later note (2026-10-04)

The docstrings and comments of `src/lactateshift/detect.py` were edited to shorten
them. The code did not change: the syntax tree of the file, without docstrings, is
identical to that of the frozen version. Since the SHA-256 covers the whole file,
it was updated in `comparar.py` (the original is noted there and in
`PROTOCOLO.md`). The detections do not change.

## Reproduce

```bash
pip install pymupdf                              # only for digitizing
python validacion_externa/digitalizar.py         # PDFs in fuentes/ -> curvas.csv
python validacion_externa/comparar.py detectar   # -> detecciones.csv
python validacion_externa/comparar.py comparar   # + respuestas.csv -> resultado.csv
python validacion_externa/exploratorio.py        # -> exploratorio.csv
```
