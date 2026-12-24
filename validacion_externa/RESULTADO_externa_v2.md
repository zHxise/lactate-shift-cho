# Result of external validation v2 (10 Dec 2026; AZ figures recomputed on 24 Dec 2026 with scikit-learn 1.9.1)

Rules: `PROTOCOLO_externa_v2.md` (commits 46848f7 and 49d6973, with amendment 1;
English translation in `PROTOCOLO_externa_v2_EN.md`).
Frozen model: `modelo_transferible.joblib`, SHA-256 `20fd08bc...2754` (commit d567514).
Evaluation script fixed before running Ramm: commit 5602982. It was run only once; the
results are in commit 1c014b5. No parameter, variable or criterion changed after seeing figures.

## Verdict of the primary analysis: FAILURE (under the criterion written in advance)

Question: does adding relative VCD improve the AUC over using the day alone, in cultures from another laboratory?

| | day only | day + relative VCD | improvement (95% CI, bootstrap by experiment) |
|---|---|---|---|
| AUC on Ramm | 0.694 | 0.678 | **-0.016 (-0.075 to +0.028)** |
| Brier on Ramm | 0.104 | 0.125 | worse with VCD |
| AUC on AZ (per-culture validation) | 0.838 | 0.845 | +0.007 (`disenio_validacion_az.csv`) |

- Criterion: success if the lower limit of the CI is greater than 0. It came out -0.075: failure.
- Data: 21 eligible cultures from 11 experiments, 117 culture-days, 11 events in 6 experiments
  (meets the minimum for "conclusive": 6 experiments and 10 events, right at the edge).
- All 11 events are **batch**. The 5 eligible fed-batch cultures (EXP010, EXP011 R01, EXP012)
  had no shift within the window (maximum lactate 7 to 9 g/L): the regime most similar to AZ
  contributes no event. Batch breakdown: improvement -0.016 (-0.099 to +0.037).
- With so few events the CI is wide: it does not rule out a small gain (+0.03) or a loss of -0.07.
  What it does say is that there is no evidence that relative VCD adds anything outside AZ.

## Pre-specified descriptives

- **Predicted day** (implied risk distribution): ±1 day in 9 of 11 with the day alone, 7 of 11 with
  day + VCD, 9 of 11 with the AZ constant (day 6). Exact: 1 of 11 in all three. It does not beat the constant.
- **Frozen detector** (`detect.py`, 0.30) against the script 11 label: they agree on all 21
  cultures (11 with a shift, same exact day in all 11; 10 without a shift in both). The two definitions
  cannot be told apart in these data, whose lactate is much cleaner than AZ's.
- **Validation design contrast on AZ** (`disenio_validacion_az.csv`), same model:

| model | AUC random rows | AUC by culture | difference (95% CI) | AUC volume group left out | difference vs culture (95% CI) |
|---|---|---|---|---|---|
| full (M3) | 0.947 | 0.949 | -0.002 (-0.008 to +0.004) | 0.927 | -0.027 (-0.048 to -0.009) |
| day + relative VCD | 0.830 | 0.845 | -0.015 (-0.020 to -0.009) | 0.790 | -0.054 (-0.075 to -0.034) |
| day only | 0.815 | 0.838 | -0.023 (-0.035 to -0.012) | 0.774 | -0.063 (-0.097 to -0.031) |

  With this model (no culture identifier, only 8 to 20 variables, logistic regression), splitting by
  rows instead of by culture does **not** inflate the AUC of the full model (-0.002, CI includes 0) and lowers it in the two reduced models. What does cost is leaving out a volume group
  (-0.03 to -0.06). The point "random rows inflate results" cannot be sustained with this model;
  it would only apply to models that can memorize cultures (for example with the culture code as a variable).

## Deviations and facts to declare

1. **EXP009 excluded by an unforeseen consequence of the grid rule.** The protocol forbids extrapolation;
   the first lactate of EXP009 is at 24.5 h (that at t = 0 is NaN), so day 1 fell outside the range and
   both reactors fell into "fewer than 6 days". It was detected on reviewing the eligibility table after
   seeing the primary result. The primary analysis was NOT changed. As exploratory (`sensibilidad_exp009.py`,
   written after the result), it was repeated tolerating 1 h at the start: 23 cultures, 12 experiments, 13 events in
   7 experiments; AUC improvement -0.006 (-0.064 to +0.036), Brier 0.111 against 0.130. Same conclusion.
2. **Detector hash.** The earlier protocol fixed `detect.py` with SHA-256 19e46eae... (commit eced148);
   the current file has another hash (1ccbd6b3...) because of later documentation changes (commit 32befff).
   Compared without docstrings, the code is identical (same syntax tree), so behaviour did not change.
3. **Other exclusion reasons** (protocol rules, applied as written): EXP011 R02, shift on day 3
   (the data descriptor note mentions contamination in EXP011); EXP009 (point 1).
4. **What was seen beforehand:** see the protocol section. NISTCHO is still not analysed (exploratory and pending).
5. **The 5 cultures with very high lactate and no shift** (fed-batch, 7 to 9 g/L) are treated as censored, as in AZ.
6. Limitations: few events (11), a single regime with events (batch), one laboratory, one cell line,
   duplicate reactors are not independent (hence the bootstrap by experiment). The reduced model only
   added +0.007 AUC on AZ (0.845 against 0.838 for the day alone), which leaves little margin to detect it outside.

## Reading

Outside AZ, relative VCD does not improve the prediction of the at-risk day over the day alone, and the day-only
model already drops from 0.82 to 0.69. This test neither validates nor refutes the full model (24 variables,
temperature recipe): those variables do not exist in Ramm. It should be presented as a negative or
inconclusive external test of the transferable component, not as a validation.

Developed by Arturo Rodriguez.
