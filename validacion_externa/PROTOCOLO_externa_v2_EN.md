# External validation of the daily risk model: protocol (10 Dec 2026)

> English translation. The Spanish original (`PROTOCOLO_externa_v2.md`) was committed before the analysis and is
> the pre-registered, binding version; it is kept unchanged.

Written before computing any label, any prediction or any metric on the external
data. The date of the commit that introduces the original file is the proof that
the rules were fixed first. What follows is not changed after seeing results; if
something turns out to be badly designed, it is reported as a deviation from the
protocol, not fixed silently.

This protocol is an **explicit exception to the freeze** of the project (10 Oct
2026). The AstraZeneca data remain frozen: the model is only retrained with a
transferable set of variables (see below) and tested, without refitting, on new
data.

## What was seen before writing this (declared)

- Ramm: the structure of the tables and the first 4 rows of experiments EXP001 and
  EXP010 (times, VCD, glucose, lactate). No shift was computed.
- NISTCHO (Schapertons et al. 2026): the mean lactate per condition and sampling
  time (72, 120, 168, 216, 240 and 264 h) and the number of time points. That is why
  NISTCHO can NOT be confirmatory: it was already seen that lactate falls between
  120 and 168 h in several conditions.

## Question

Does a daily shift-risk model, trained only on AstraZeneca data and with variables
that exist in any laboratory (culture age and VCD), rank days at risk better than
the model using culture age alone, in cultures from another laboratory, another
scale and another line?

This does not validate the full model (24 normalized variables, temperature
recipe): those variables do not exist in the external data.

## Data

- **Confirmatory: Ramm et al. 2026** (doi 10.5281/zenodo.20829178, CC-BY).
  12 experiments (9 batch, 3 fed-batch), 2 reactors per experiment, CHO-K1. The
  off-line tables (VCD, lactate, glucose) of the `.xlsx` files are used. The
  independent unit is the **experiment** (the two reactors share a campaign); every
  uncertainty calculation resamples by experiment.
- **Secondary, exploratory only: NISTCHO** (Schapertons et al. 2026, Zenodo record
  18609042, tables in `data/`). See "Exploratory analysis".

## Shift label (computed on the external data with the AZ code)

- Definition of `analysis/11_definicion_final.py` unchanged: last day of net
  per-cell lactate production (q = dL/IVCD negative for 2 consecutive intervals), a
  drop of at least 15% of smoothed lactate, day adjusted to the raw maximum (±1),
  without a dilution term.
- The functions are copied without modification into
  `validacion_externa/etiqueta_externa.py` and their SHA-256 is fixed in the commit
  of step 2.
- Daily grid: day d = hours [24(d-1), 24d). For the label (which may use later
  information) the value at t = 24d h is linearly interpolated, only within the
  sampled range, without extrapolating.
- Lactate in g/L, VCD in cells/mL, time in hours: units cancel in the sign of q;
  nothing is converted.
- **Eligible:** culture with maximum lactate of at least 0.5 g/L (my value, about 50
  times the typical analytical error) and at least 6 days of data. The rest are
  reported separately (no accumulation) and excluded.
- Cultures with a peak but no shift within the window: censored, as in AZ.
- If the shift falls on day 3 or earlier, the culture is excluded, as in AZ.

## Model (retrained on AZ and frozen)

- Same framework as scripts 12, 15 and 22: daily-risk logistic regression (one row
  per culture-day at risk), day as categories (d3 to d12+), same robust scaling and
  same regularization chosen by validation grouped by culture on AZ.
- **Transferable variables** (all computed with data up to day t, without looking
  ahead): vcd_rel = VCD(t) / max VCD(1..t) and dvcd_rel = (VCD(t) - VCD(t-1)) /
  max VCD(1..t). pH, pCO2, temperature and glutamine are not used (other units or
  not measured).
- **Reference:** the same model with the day alone.
- Both models are trained on the 104 AZ cultures, saved to a file and their SHA-256
  fixed in the commit of step 3, before opening the Ramm data. Nothing is refitted
  on Ramm: neither coefficients, scaling nor threshold.
- The internal improvement on AZ (validation grouped by culture, bootstrap CI) of
  this reduced set is also reported, although it does not condition the external
  test.
- The AZ variables remain min-max normalized; the per-culture relative ones
  (vcd_rel, dvcd_rel) are invariant to that transformation, which is why they were
  chosen.

## Predictions on Ramm

- For day d, only information with t <= 24d h: last sampled value (LOCF, without
  forward interpolation). The VCD of the day is that of the last sample of that day
  or earlier.
- A culture contributes its days at risk up to the shift day (label 1 that day) or
  to the end of the window if censored.

## Success criterion, set in advance

- **Main measure:** AUC of the model with VCD minus AUC of the day-only model, over
  all eligible Ramm culture-days.
- **Uncertainty:** bootstrap by experiment (10 000 resamples), 95% CI.
- **Success:** the lower limit of the CI of the improvement is greater than 0.
- **Failure:** the CI includes 0 or the improvement is negative. It is published
  anyway.
- **Inconclusive:** fewer than 6 experiments with a defined shift or fewer than 10
  culture-events in total. It is reported that there was not enough to decide.
- Also reported: AUC of each model, Brier of each model, and the predicted day (that
  of highest cumulative risk) against the true day, with exact and ±1 day, together
  with the constant (AZ median) as reference, because ±1 day is a weak criterion.
- The batch / fed-batch breakdown is reported. AZ is fed-batch only: in batch the
  shift may be due to glucose depletion, so a failure only in batch is read as a
  change of regime, not as a general failure.

## Pre-specified secondary analyses (no success criterion)

1. Frozen detector of the previous validation (`src/lactateshift/detect.py`,
   SHA-256 19e46eae..., drop_threshold 0.30) on the same Ramm cultures: its
   agreement with the script 11 label is reported (exact day and ±1).
2. On AZ, without new models: the same daily risk model with three validation
   schemes (random rows, grouped by culture, leaving out a volume group). The AUC of
   each scheme and its difference with bootstrap-by-culture CI are reported. It is a
   methodological result, not a test of the model.

## Exploratory analysis (not confirmatory)

1. NISTCHO: lactate at only 5 times (every ~48 h) and shifts mixed with glucose
   depletion. It is reported how many cultures have a lactate drop between two
   consecutive samples and whether VCD has already plateaued. No confirmatory AUC.
2. Any other analysis done with Ramm is marked as exploratory.

## What will not be done

- Changing variables, parameters, regularization, thresholds, the shift definition
  or the success criterion after seeing results.
- Removing cultures or experiments because of their result.
- Presenting as confirmatory something not written here.
- Including the files of `fuentes/ramm` (228 MB) in the repo. They are cited by DOI.

## Order of work, so that git records it

1. Commit of this file.
2. Label code (`etiqueta_externa.py`) and transferable model code; commit with the
   SHA-256 of each.
3. Train on AZ, save and fix the model hash; commit.
4. Only then are labels and predictions computed on Ramm.
5. Results and deviations (if any) in `RESULTADO_externa_v2.md`.

## Amendment 1 (10 Dec 2026, before computing anything on external data)

While writing the code of step 2, two sentences of the protocol were corrected so
that they match what scripts 12 and 15 do on AZ. They change neither the success
criterion nor any analysis.

- Regularization is NOT chosen by validation: C = 1.0 is used, as in scripts 12 and
  15 (no hyperparameter tuning).
- The transferable variables are invariant to AZ's min-max normalization because
  the minimum of VCD in AZ is exactly 0 (verified), not because of the
  transformation itself.
- The code refuses to label Ramm if `MODELO_HASH.txt` (the frozen model) does not
  exist, so that the order of work cannot be skipped by accident.
- Test of the label code: applied to the daily AZ series it reproduces exactly the
  script 11 labels (106 of 106 cultures).
