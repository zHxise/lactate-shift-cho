# Case study, version 1 (historical)

This is the first version of the case study, with scripts `analysis/02` to
`analysis/09`. It is kept as it was because it documents what was tried and what
did not work, and because `docs/verificar_readme.py` still checks its figures.
**It is not the current analysis**: the README describes the current version
(scripts 10 to 19).

What changed and why:

- **The event definition.** Here the shift is detected on lactate concentration
  (a 30% drop). Concentration mixes how much each cell produces with how many
  cells there are; the current version uses the per-cell specific rate, which is
  the one that matches the physiological question.
- **The formulation.** Here the shift day is predicted from days 1-4 and the 16
  cultures that switch inside that window are excluded. The current version uses
  a daily risk model, which does not need to exclude them.
- **A claim that was withdrawn.** The recipe and temperature analysis
  (`analysis/09`) suggested that the shift coincided with the temperature
  change. With the current definition and a chance control, the coincidence is
  barely higher than expected and adds nothing over early growth (see the
  README).

![Version 1 pipeline](pipeline.png)

## The case study (version 1)

Dataset: 106 CHO cultures from 5 to 500 L, 9 to 18 days, 24 normalized process
variables, from the supplementary material of Gangadharan et al. (2021).
**The file is not distributed here: it is under Elsevier copyright.** See
[`data/raw/README.md`](../data/raw/README.md) for how to get it, with SHA-256
verification.

```bash
python analysis/00_verificar_datos.py        # check the file
python analysis/01_exploracion.py            # structure, missing values, coverage
python analysis/02_definicion_evento.py      # label + sensitivity
python analysis/02b_figura_evento.py         # visual check
python analysis/03_features.py               # variables from days 1-4
python analysis/04_modelado.py               # regression, Cox and controls
python analysis/05_shap.py                   # interpretation and its limits
python analysis/06_respuesta_auditoria.py    # additional controls
python analysis/07_baseline_por_escala.py    # do the variables add anything beyond scale?
python analysis/08_puntos_aislados.py        # does any label depend on a measurement error?
python docs/verificar_readme.py              # every figure in this README against the outputs
```

All figures in this section are saved in `outputs/tablas/` and
`docs/verificar_readme.py` checks that each one appears here as written.

### The question this work answers, and the one it does not

With the definition frozen, **101 of 106 cultures shift**. Asking "does it or
does it not" gives 95 against 5 and has no content: what varies is **when**. That
is why the problem was posed as time-to-event.

In addition, 16 cultures shift **inside** the observation window and are
excluded: there is nothing to anticipate when the outcome is already in the
variables themselves. That leaves **90 cultures: 85 with an event and 5
censored**.

This work does **not** answer "can the lactate shift in CHO cultures be
predicted". It answers a conditional question:

> Given a culture that **has not yet shifted** at the close of day 4, on which
> day will it do so?

The 16 excluded cultures are not predicted. There is also an operational
consequence: **knowing that a culture belongs to that population requires
information after day 4.** The rule itself needs later days to confirm that a
decline is sustained. In a plant, applying this model would first require a
classifier for that decision, with its own errors. As it stands, the entry
condition is a retrospective oracle.

Event day: median 6, range 5 to 11 (20 cultures on day 5, 32 on day 6, 22 on day
7, 6 on day 8, 4 on day 9 and 1 on day 11). The effective anticipation over the
window is **2 days in median**, and 20 of 85 events occur only one day after the
close. It is a short anticipation.

### What came out

Prediction of the event day, mean absolute error in days
(5×5 repeated cross-validation):

| Variables | Baseline (median) | Ridge | Random Forest |
|---|---|---|---|
| Core (28) | 0.835 | 0.613 | **0.571** |
| + glutamine and osmolality (36) | 0.835 | 0.650 | 0.578 |
| Reactor scale only (control) | 0.835 | 0.928 | 0.795 |

Glutamine and osmolality add nothing: they are the variables with most missing
data in the window and the most imputed by the dataset authors.

Permutation test: the event day is shuffled and the whole procedure is repeated,
hyperparameter selection included. The p-value uses the correction (k+1)/(n+1), so
the smallest possible value depends on the number of shuffles.

| Model | Observed MAE | Null | p | Shuffles |
|---|---|---|---|---|
| Ridge | 0.625 | 0.934 ± 0.022 | 0.005 | 200 |
| Random Forest | 0.607 | 0.974 ± 0.039 | 0.024 | 40 |

In both cases p is the minimum possible: no shuffle matched the real result.

Cox model on the 90 cultures, using the censored ones: c-index 0.829, against a
permuted null of 0.485 ± 0.051 (p = 0.032, 30 shuffles) and a scale-only control
of 0.542. **It is secondary and weak evidence**: 74 of the 85 events fall on
three days and there are only 5 censored, so the c-index mostly measures how ties
are resolved. It is not an independent confirmation of the regression result.

> **About the 0.571.** It is the best of nine combinations of model and variable
> set, chosen after seeing all of them. Without nested cross-validation it is an
> **exploratory** figure, not a confirmatory estimate of future performance. What
> does hold is the order: both models beat the baseline with both variable sets,
> and the scale-only control does not.

### The negative result

Leaving out a whole reactor scale and predicting on it:

| Excluded scale | n | Baseline | Ridge | Random Forest |
|---|---|---|---|---|
| 0.00202 | 43 | 1.023 | 0.947 | 1.074 |
| 0.00181 | 18 | 0.778 | 1.375 | 1.552 |
| 0.00000 | 16 | 0.438 | 0.505 | 0.466 |
| **Weighted** | | **0.844** | 0.955 | 1.059 |

**No model beats the baseline on the weighted average.** Random Forest makes it
worse on all three scales. Ridge beats it on one: on the 43-culture scale it
gets 0.947 against 1.023 for the baseline.

These are **three** scales (43, 18 and 16 cultures), without intervals measuring
the variability of excluding one. What the numbers allow one to say is that **in
these three partitions the model showed no transfer**, not that it does not
transfer in general. Removing `escala` from the variables does not change the
result (Random Forest 1.062 against 1.059), so the degradation does not come from
the model knowing the volume of the new scale.

### Do the variables add anything beyond scale?

The main objection to the result is that predicting the shift day could be the
same as *learning which scale the culture belongs to*. The scale-only control
already showed that scale predicts on its own, so "predict the global median" is a
weak baseline.

`analysis/07_baseline_por_escala.py` uses a stronger baseline, **predict the
median day of the culture's own scale**, which on its own errs by 0.769 days, and
reports uncertainty with a bootstrap over cultures:

| Comparison | Difference (days) | 95% CI |
|---|---|---|
| Random Forest vs global median | +0.265 | [+0.100, +0.423] |
| **Random Forest vs scale median** | **+0.199** | **[+0.052, +0.349]** |
| Ridge vs global median | +0.222 | [+0.066, +0.372] |
| Ridge vs scale median | +0.156 | [+0.014, +0.298] |

Both models beat the strong rival with intervals that do not touch zero.

The most direct test is to work **within a single scale**, where volume is
constant and cannot explain anything. On the 43-culture scale:

| Within one scale (n=43) | MAE (days) |
|---|---|
| Median | 0.810 |
| Ridge | 0.736 |
| Random Forest | 0.713 |

Permuting the event day within that same scale, the null gives 0.963 ± 0.062
(p = 0.024, the minimum with 40 shuffles). **The variables of days 1-4 contain
information about the shift day that scale does not explain.**

Where the advantage comes from:

| True day | n | Error of the scale median | Error of the Random Forest |
|---|---|---|---|
| 5 | 20 | 1.22 | **0.41** |
| 6 | 32 | 0.49 | 0.56 |
| 7 | 22 | 0.19 | 0.33 |
| 8 | 6 | 1.20 | **0.71** |
| 9 | 4 | 2.50 | **1.70** |
| 11 | 1 | 4.00 | 3.99 |

The model does not improve the typical case: on days 6 and 7 the scale median is
already right and the model errs slightly more. What it does is **tell apart the
cultures that switch earlier or later than usual**, above all the early ones on
day 5, where the error drops from 1.22 to 0.41 days. That is the useful part of an
early prediction: detecting the one that departs from the pattern.

**How this fits with leave-one-scale-out.** Both things are true at once: within a
process context, the early variables predict the shift day better than scale;
between contexts, the relationship does not carry over. The conclusion the data
support is neither "the model only learns the scale" nor "there is a universal
physiological signal", but that **the relationship between the early variables and
the shift day exists, but is specific to each process context**.

What this test does not settle: within a scale there may still be confounding by
cell line or batch, which the dataset does not allow one to control. And it is a
single scale; those of 18 and 16 cultures are too small to repeat it with power.

### What the interpretation says, and what it does not

SHAP values are computed **outside the training fold**: SHAP explains the model,
and an overfitted model gives crisp explanations of its own overfitting.
Importance by SHAP and by permutation ranks the variables almost the same (rank
correlation 0.95).

The direction of the effects: more biomass and faster growth on days 1-4, and a
lactate that is higher or rising faster, bring the shift forward. More glutamate,
ammonium or pH delay it.

But the size of the importance must be read with care.

**Importance is not necessity.** Glutamate dominates the SHAP ranking (0.52 of
summed |SHAP|, against 0.18 for the next one, glucose) and also tops permutation
importance. Even so:

| Set | MAE (days) |
|---|---|
| Baseline (median) | 0.835 |
| All variables | 0.571 |
| Glutamate only | 0.667 |
| All **without** glutamate | 0.592 |

Removing it makes almost nothing worse. SHAP and permutation measure how much the
model **uses** a variable, not how much **unique** information it provides: that
of glutamate is also in the others, and the model recovers it from there.

(The variable to remove was chosen after seeing the SHAP results, which biases the
experiment, but in favour of removal making the model worse, and it does not.)

**Part of the glutamate signal is process identity.** Its dependence plot does not
show a continuous relationship but two separate clouds. Splitting the sample at
the median of that variable, 74% of the high group falls in a single reactor
scale, and the two groups differ in event day (median 7 against 6). The variable
works partly as a marker of which family of cultures the batch belongs to. This
does not contradict the within-scale test of the previous section: glutamate is
the model's preferred variable, not its only source of information.

### Review of the code and the analysis

The code and the analysis were reviewed in several rounds looking for errors.

**Errors found and fixed:**

1. `<col>_n` counted filled days as measured. There was a test asserting that
   behaviour.
2. The permutation test froze a Ridge `alpha` chosen with the true labels, which
   biased the p-value in favour of the result.
3. SHAP grouped lactate/glucose and lactate/VCD into one category.
4. This README stated that no model beat the baseline when changing scale; Ridge
   does beat it on one of the three.
5. The sensitivity experiments ran with 27 variables instead of 28.
6. A reported correlation (0.78) was from an earlier run.
7. The permutation covered only Ridge while the Random Forest figure was
   highlighted.
8. The SHAP directions were computed against non-imputed values.
9. The global-median baseline was too weak a rival (see the previous section). A
   first attempt to measure uncertainty against the strong rival used a badly
   built interval and was corrected before reporting it.
10. The slope and mean of the window were computed including filled days, which
    are not measurements. They now use measured days only.
11. P-values could come out exactly 0. They now use (k+1)/(n+1).
12. The explanation of `refine_peak` assumed that smoothing shifts the maximum
    backwards; in the real data it more often shifts it forwards.

**Objections that turned out to be wrong on checking:** that the Cox permutation
broke the (time, event) pair, and that the detector did not guarantee a local
maximum. The second had been accepted on a badly made check (it compared the
already refined day, not the detected point) and was withdrawn later. The option
that had been added to "fix" it made plateaus never be detected, and it was
removed.

**Additional controls** (`analysis/06_respuesta_auditoria.py` and
`analysis/07_baseline_por_escala.py`):

*Does the model only extrapolate the lactate curve that has already started?*

| Set | MAE (days) |
|---|---|
| Baseline | 0.835 |
| All (28 variables) | 0.571 |
| Lactate variables only (6) | 0.684 |
| **No lactate variable at all (22)** | **0.593** |

Performance does not depend on the explicit lactate variables. This does not show
that the model ignores the lactate trajectory: glucose, VCD and ammonium are
mechanical proxies for it.

*Do the conclusions depend on the event definition?* With eight alternative
definitions, each against its own baseline, the improvement is positive in all:
between 0.184 and 0.252 days (median 0.237), including the variant without
`refine_peak`, which excludes 6 cultures instead of 16 (improvement 0.239). The
eight are variations of the **same family of rule**: they support stability with
respect to its parameters, not robustness to a structurally different definition.

### Limitations of version 1

- **The scope is conditional**: cultures that have not shifted at the close of day
  4. The 16 excluded ones are not predicted, and knowing whether a culture belongs
  to that population requires information after day 4.
- **The relationship does not carry over between scales** in the three evaluated.
- **The within-scale signal was tested on a single scale** (43 cultures), and
  within it there may be confounding by cell line or batch.
- **The 0.571 is a selected figure** among nine combinations, without nested
  cross-validation. Exploratory, not confirmatory.
- **The rule does not distinguish a permanent change of regime from a deep
  reversible drop**, and without `min_peak` it does not filter by absolute
  amplitude.
- **A single very low point near the end can create a false shift.** The 3-day
  mean does not cancel it at the edge of the series. A test with invented data
  found it (a plateau with a 0.7 between 3.2 and 4.3). In the case study it was
  checked with `analysis/08_puntos_aislados.py`: 16 of 106 cultures have an
  isolated low point and removing it changes the result of none.
  `lactateshift.isolated_low_points` and the CSV script flag those points for
  review; the detector was not changed.
- **The detector does not mark gentle shifts.** In the external validation it
  failed on the 2 curves where lactate dropped by less than 30%. In the case
  study, the 5 censored cultures may include shifts of that kind.
- **The synthetic data do not reproduce the shape of real cultures**: they
  validate the mechanism of the detector, not its adequacy for real cultures.
- **The "no lactate" experiment does not rule out the proxies** (glucose, VCD,
  ammonium) of the same glycolytic state.
- **The eight alternative definitions belong to the same family of rule**: a
  comparison with a structurally different method, such as change-point detection,
  is missing.
- **The imputation of the source dataset is not causal.** The authors filled gaps
  with Stineman interpolation plus SVR on complete series, which uses the later
  point. That is why the whole analysis starts from the unfilled sheet.
- **Validation cannot be grouped by cell line.** The dataset gives cell line and
  batch for 45 cultures, but with no key to the time series. The reported
  performance is probably optimistic.
- **The data come normalized 0-1 by column over the whole set**: a slight and
  unavoidable leak in the source data.
- **The Cox c-index coexists with massive ties** and only 5 censored.
- **No redox markers** (NAD+, pyruvate): association, not mechanism.
- **Sparse sampling degrades the precision of the day.** With 30% of days missing
  the error in the detected day can reach 2 days.
- The phenomenon is heavily studied and its mechanism is still debated. This is
  not the first work to predict lactate behaviour in CHO; what it contributes is an
  auditable detection and a validation that includes what did not work.
