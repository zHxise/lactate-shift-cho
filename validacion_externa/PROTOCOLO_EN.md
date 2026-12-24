# External validation of the detector: protocol

> English translation. The Spanish original (`PROTOCOLO.md`) was committed before the analysis and is
> the pre-registered, binding version; it is kept unchanged.

Written and saved in git **before** searching for or extracting any data. The date
of the commit that introduces the original file is the proof that the rules were
fixed first. Nothing below is changed after seeing results; if something turns out
to be badly designed, it is reported as a deviation from the protocol, not fixed
silently.

## Question

When a published paper states on which day the lactate shift of a culture
occurred, does the detector find the same day from the lactate curve of that
paper?

This validates **only the detector**. It does not validate the predictive model of
the case study: its variables are on a normalized scale that cannot be reproduced
with data from other laboratories.

## Frozen detector

- Code: `src/lactateshift/detect.py`, SHA-256
  `19e46eaec3035c219dd934018b9bc60d5e60ca1bd2bd73e2d93145cbfd089e13`
  (starting commit `eced148`). `comparar.py` verifies this hash and refuses to run
  if the file changed.
- Parameters: `smooth_window=3`, `n_consecutive=2`, `drop_threshold=0.30`,
  `refine_peak=True`, `min_peak=None`. The same as in the case study.

## Which papers are included

A paper is included if it meets all of the following:

1. Culture of CHO cells (other mammalian cells are recorded separately, as a
   secondary analysis).
2. It shows lactate concentration over time, in a table or a figure.
3. The curve has at least 6 points and no sampling interval longer than 2 days in
   the stretch that includes the maximum.
4. **The authors state the day of the shift**: in the text, in a table or with an
   explicit mark on the figure (arrow, line or label placed by them). Sentences
   such as "lactate reached its maximum on day 5 and was then consumed" count. Our
   reading of the maximum on their plot does NOT count: that would be our answer,
   not theirs.

Every paper reviewed is noted in `articulos.csv`, included or not, with the reason
for exclusion. All that qualify are included, in the order found; none is
discarded because of its result.

Target: at least 10 curves from at least 3 independent papers. If it is not
reached, whatever there is will be reported.

## How the curves are extracted

- If there are numeric values (table or supplement), they are used as they are.
- If there is only a figure, it is digitized. The method is noted and `curvas.csv`
  stores one point per sample, in the units of the paper (the detector uses
  relative drops, so the unit does not matter).
- If the figure shows the mean of replicates, the mean is used: one curve per
  condition.
- Days: if the axis starts at day 0, 1 is added to all days before detecting and 1
  is subtracted from the detected day. If time is in hours, it is converted to
  days. If days are not integers, they are rounded to the nearest integer and, if
  two samples fall on the same day, they are averaged.
- Days without a sample are filled by linear interpolation (the detector already
  does this).

## How the authors' answer is recorded

In `respuestas.csv`, separate from the curves: the day (or interval) the authors
give, the verbatim quote, where it appears (page, figure, table) and the definition
they use (`pico`, `inicio_consumo` or `otra`). Each quote is checked against the
paper.

## Order of work, so that git records it

1. Commit of `curvas.csv` and `articulos.csv`.
2. `python validacion_externa/comparar.py detectar` → commit of
   `detecciones.csv`.
3. Only then is `respuestas.csv` filled in and
   `python validacion_externa/comparar.py comparar` run.

## Success criterion, set in advance

- **Main measure:** the absolute difference between the detected day and the stated
  day. If the authors give an interval [a, b], the difference is 0 inside the
  interval and the distance to the nearest end outside it.
- **Hit:** a difference of 1 day or less (the resolution of daily sampling). If the
  detector finds no shift where the authors do, it is a miss. If the authors state
  there was no shift and the detector does not find one either, it is a hit.
- **Success criterion:** at least 80% hits. It is reported with its exact
  confidence interval (Clopper-Pearson), because with few curves the proportion
  alone is misleading.
- Also reported: exact hits, mean bias (detected − stated) and the breakdown by the
  authors' definition.

## What will not be done

- Changing parameters or code of the detector after seeing results.
- Removing curves or papers because of their result.
- Presenting as confirmatory any analysis that is not in this protocol; if one is
  done, it is marked as exploratory.
