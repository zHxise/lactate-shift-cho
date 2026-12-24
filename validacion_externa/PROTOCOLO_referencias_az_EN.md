# References a reviewer would ask for, on AZ: protocol (10 Dec 2026)

> English translation. The Spanish original (`PROTOCOLO_referencias_az.md`) was committed before the analysis and is
> the pre-registered, binding version; it is kept unchanged.

Written before computing any of these comparisons. Second exception to the freeze
(authorized by Arturo on 10 Dec 2026): AZ only, without changing definitions or the
base model. The aim is to know, and report whatever the result, whether the daily
risk model without lactate (M3) adds anything over what an operator or a flexible
model would do.

## What is compared (same culture-day rows, 1 day ahead, same gas QC)

Rows: `est.persona_periodo(raw_l, et, adelanto=1)` from scripts 12/15/22 (557 rows, 104 cultures, 100 events).

| id | model | variables | fit |
|---|---|---|---|
| R0 | day only | day indicators | logistic, robust scaling, C = 1.0 |
| R1 | M3 (the article's model, without lactate) | `M3` of script 22 | same |
| R2 | operator, parameter-free rule | score = −dlac_rel (the less lactate rises today, the higher the risk) | no fit |
| R3 | operator, model | day + lac_rel + dlac_rel | as R0 |
| R4 | M3 + lactate | `M3` + lac_rel + dlac_rel | same |
| R5 | black box | `M3` + numeric day | `HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, l2_regularization=1.0, random_state=0)`, no hyperparameter tuning |

- lac_rel = L(t) / max L(1..t); dlac_rel = (L(t) − L(t−1)) / max L(1..t); with lactate carried forward,
  data up to day t only. AZ's min-max lactate has minimum 0, so the ratios are invariant.
- R2 replaces the time-series "persistence" (Kubra 2027), which for a single-day event has no direct
  analogue; R2 is the closest naive rule.
- There is no hyperparameter tuning in any model (avoids nested validation and saves degrees of freedom).

## Validation

- Grouped by culture, 5 folds x 5 repeats averaged (`c15.predicciones_fuera_de_fold`; for R5 the same
  scheme with the classifier above).
- Leaving out each volume group with >= 15 cultures; AUC pooled over those groups.
- 95% CI of AUC and of differences by percentiles of 1 000 resamples of whole cultures (seed 0).

## Metrics

AUC, Brier, calibration slope and intercept (logistic regression of y on out-of-fold logit(p)),
decile calibration table, and per model with thresholds 0.3 and 0.5: among cultures with an event, how many
raise the first alarm on the exact day, 1 day early, 2 or more days early, or do not alarm in time; and among
censored cultures, how many raise any alarm (false alarm per culture). The C-index is not computed: for a
discrete daily risk with a single event row per culture there is no standard definition without rows after
the event, and it is preferred not to invent one.

## Pre-specified contrasts and how they are read (no success criterion)

1. R3 (operator with lactate) vs R1 (M3): if the lower limit of AUC(R3) − AUC(R1) is > 0, it is reported that the
   operator with lactate beats M3 and the value of the model without lactate is left in the 1 to 2 days of lead.
2. R5 (black box) vs R1: if the lower limit of AUC(R5) − AUC(R1) is > 0.02, it is reported that interpretability
   costs performance; if not, that nothing is lost.
3. R1 vs R0: already known; reported with the same resampling.
4. R4 vs R1: how much measured lactate adds on top of M3.
The results are published whatever their sign.

## What will not be done

Changing variables, hyperparameters, thresholds or contrasts after seeing results; removing cultures;
presenting as confirmatory something that is not here. Any extra analysis is marked as exploratory.

Developed by Arturo Rodriguez.
