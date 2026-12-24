# Result of the references on AZ (10 Dec 2026; recomputed on 24 Dec 2026 with scikit-learn 1.9.1)

Protocol: `PROTOCOLO_referencias_az.md` (commit b52645c; English translation in
`PROTOCOLO_referencias_az_EN.md`). Script fixed before running: commit 8f84ed9.
It was run only once, without changes. Same rows as the article model: 557 culture-days, 104 cultures, 100 events.

## Main table (validation grouped by culture; 1 day ahead)

| model | AUC (95% CI) | AUC volume group left out | Brier | calibration slope |
|---|---|---|---|---|
| R0 day only | 0.838 (0.809–0.865) | 0.774 | 0.114 | 1.43 |
| **R1 M3 (the article's model, without lactate)** | **0.949 (0.932–0.965)** | **0.927** | **0.069** | **1.11** |
| R2 operator, parameter-free rule (−dlac_rel) | 0.709 (0.649–0.768) | 0.720 | n/a | n/a |
| R3 operator, model (day + lactate up to today) | 0.850 (0.815–0.883) | 0.797 | 0.111 | 1.30 |
| R4 M3 + lactate | 0.949 (0.930–0.965) | 0.927 | 0.069 | 1.07 |
| R5 black box (boosting, M3 + day) | 0.955 (0.934–0.975) | 0.877 | 0.064 | 0.96 |

## Pre-specified contrasts (AUC difference, 95% CI by cultures)

| contrast | difference | 95% CI | reading (protocol rule) |
|---|---|---|---|
| R3 operator with lactate − M3 | −0.099 | −0.132 to −0.069 | the operator does **not** beat M3 |
| R5 black box − M3 | +0.006 | −0.009 to +0.020 | lower limit not > 0.02: interpretability **does not cost** performance |
| M3 − day only | +0.112 | +0.084 to +0.140 | already known |
| M3 + lactate − M3 | −0.001 | −0.006 to +0.005 | the lactate measured up to today adds nothing to M3 |
| R2 parameter-free rule − M3 | −0.240 | −0.300 to −0.181 | |

## Alarms (first alarm per culture with an event; 100 events, 4 censored)

Threshold 0.5: M3 hits the exact day in 55, 1 day early in 11, 2 or more days early in 1 and does not alarm in 33;
day only: 22, 6, 5 and 67; boosting: 63, 14, 1 and 22. With threshold 0.3 M3 hits 54 exactly and does not alarm in 14.
Of the 4 censored cultures, M3 raises some alarm in 3 (threshold 0.5) or in all 4 (0.3): with so few censored
cultures the false alarm rate cannot be estimated well. Full tables in `referencias_az_alarmas.csv`.

## Reading

- The lactate measured up to today **does not replace** the model: an operator looking only at lactate (AUC 0.71 with
  the simple rule, 0.85 with a model) falls well below M3 (0.949), and adding lactate to M3 changes nothing.
  What M3 uses (growth, gases, metabolites, recipe) contains the information that anticipates the shift by one day.
- A black box does not improve within the platform (0.955 vs 0.949, CI includes 0) and **degrades more when a volume
  group is left out** (0.877 against 0.927). This supports choosing an interpretable logistic model. This
  volume-group comparison is reported as descriptive (the pre-specified contrast was within the platform).
- M3 is well calibrated (slope 1.11, intercept −0.05, Brier 0.069); the day-only model is underdispersed (slope 1.43).

## Limits to declare

- Same population and same data with which the model form was chosen: this is not external validation (that was Ramm's, negative).
- 42 missing lactate values in the rows were imputed with the fold median, like the other variables.
- The C-index was not computed (explained in the protocol). Boosting hyperparameters fixed, without tuning.

Developed by Arturo Rodriguez.
