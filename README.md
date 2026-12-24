# lactateshift

Developed by Arturo Rodriguez.

What determines the timing of the *lactate shift* in CHO fed-batch cultures,
and can it be anticipated with an interpretable approach?

The **lactate shift** is the point at which a culture stops being a net lactate
producer and starts consuming it. Lactate accumulation lowers pH, forces base
addition and raises osmolality, which affects growth and productivity (see, for
example, Morrissey et al. 2026, doi:10.1002/bit.70224). Knowing what brings the
switch forward or delays it helps to control it.

This repository has two parts:

1. **`lactateshift`**, a Python package that detects the shift in any lactate
   series and builds features from an early window without letting later
   information into it.
2. **`analysis/`**, a case study on 106 industrial CHO cultures from 5 to
   500 L: a per-cell definition of the shift, a daily risk model and two
   mechanistic models of the lactate profile.

In short: the timing of the shift is associated mostly with early growth, and
also with pH and pCO2. A daily risk model with no lactate variables anticipates
early shifts well and late ones poorly. Using that risk as the switch of a
lactate kinetic model improves the profile and gives a 2-day forecast better
than a simple reference. A kinetic model with no switch, in which lactate itself
slows its production (the form used by Kontoravdi's group), describes the profile
equally well. All of these are associations in normalized data, with the
limitations detailed below.

---

## Installation

```bash
git clone https://github.com/zHxise/lactate-shift-cho
cd lactate-shift-cho
pip install -e ".[dev]"        # package + tests
pip install -e ".[analysis]"   # + what the case study needs
```

Requires Python 3.10 or later. The package depends only on numpy and pandas.

## Usage

No external data is needed: the package generates synthetic cultures with a known
shift day.

```python
from lactateshift import detect_shift, make_synthetic_cultures, detect_shift_batch

# one series
r = detect_shift(days=[1,2,3,4,5,6,7,8], values=[1,2,4,7,9,6,3,2])
print(r.occurred, r.day)      # True 5.0

# many series at once, ready for a survival model
series, truth = make_synthetic_cultures(40, seed=0)
table = detect_shift_batch(series, id_col="culture", day_col="day", value_col="lactate")
print(table[["occurred", "day", "time"]].head())
```

`time` is the event day when it happened and the censoring day when it did not,
which is exactly what `lifelines` or `scikit-survival` expect.

To try it on **your own data**, save a CSV with columns `culture`, `day` and
`lactate` (one row per culture and day, integer days starting at 1) and run:

```bash
pip install matplotlib          # only for the figures
python examples/detectar_en_mi_csv.py examples/ejemplo_cultivos.csv
```

It prints the shift day of each culture and saves one figure per culture with the
curve and the day marked. `examples/ejemplo_cultivos.csv` contains synthetic
cultures that show the format. It also accepts the CSV that Excel saves under a
Spanish locale (semicolon and decimal comma), and if the file has a problem (a
letter instead of a number, repeated days, columns with other names) it says which
one and on which row. It also warns when a culture has a very low isolated
measurement, which could create a false shift (see Limitations).

Predictor variables from an early window:

```python
import pandas as pd
from lactateshift import early_window_features

# two made-up cultures in long format: one row per culture and day
data = pd.DataFrame({
    "culture": ["A"] * 5 + ["B"] * 5,
    "day":     [1, 2, 3, 4, 5] * 2,
    "lactate": [0.5, 1.0, 1.8, 2.6, 3.0,   0.4, 0.7, 1.1, 1.4, 1.6],
    "glucose": [5.0, 4.6, 4.1, 3.5, 3.0,   5.0, 4.8, 4.5, 4.2, 4.0],
    "vcd":     [0.3, 0.6, 1.1, 1.8, 2.4,   0.3, 0.5, 0.8, 1.1, 1.4],
    "scale":   [5] * 5 + [50] * 5,
})

X = early_window_features(
    data, id_col="culture", day_col="day",
    value_cols=["lactate", "glucose", "vcd"],
    window=4,                          # days 1 to 4 only
    ratios=[("lactate", "vcd")],       # ratios at the close of the window
    static_cols=["scale"],             # constants known from the start
)
print(X[["lactate_last", "lactate_slope", "lactate_over_vcd", "scale"]])
```

Nothing it returns depends on data after day 4 or on other series in the set.
What is entirely missing stays `NaN` on purpose: imputation belongs to the
modelling pipeline, where it is fitted on the training fold only.

## How detection works

A shift occurs on the first day `t` such that:

1. the derivative of the smoothed series is negative for `n_consecutive` days
   starting at `t`, and
2. the value falls from `t` by at least `drop_threshold` times its value,
   **before** the series rises above it again.

Condition 2, with that restriction, discards drops that recover before reaching
the threshold.

The point `t` is always a **local maximum** of the smoothed series (on a plateau,
its last point). This is not imposed: it follows from the rule. If `t` were in the
middle of a descent, the previous point would also satisfy both conditions with a
larger drop and would have been chosen first. A test checks this on hundreds of
random series.

**What the rule does not do:** a deep drop that later reverses **does** count as a
shift. This is intentional (in real cultures the switch to consumption is often
reversible and lactate rises again in late phase), but it means the rule detects
*the start of a sustained, deep decline*, not *a permanent change of regime*. It
also does not filter by absolute amplitude unless `min_peak` is passed: without it,
a series oscillating near zero can produce a 30% relative drop that is only
analytical noise.

**Why the first local maximum and not the global one.** Some cultures shift,
consume lactate for several days and then produce it again at the end until they
exceed the initial peak. A rule anchored on the global maximum labels those
cultures as "no shift", which is false: the shift happened, it was just
reversible. In the case study, with the same parameters, the global-maximum rule
detects 76 of 106 cultures and the first-local-maximum rule 101. The problem was
found by plotting the curves.

**Correction of the smoothing offset.** A centred moving average shifts the
maximum towards the side where the curve is smoother. With `refine_peak=True`
(default) the day is readjusted to the maximum of the unsmoothed series, within
one day, which corrects in either direction.

- In the synthetic cultures of `lactateshift.datasets`, where the true day is
  known, the mean bias goes from −0.93 to −0.21 days and exact hits from 9.6% to
  82.7% (400 cultures, 10 seeds; it detects 97.2% of shifts and gives no false
  positives). With seed 1: from −0.91 to −0.18 days, from 3/34 to 29/34 exact
  hits.
- In the real data the refinement moves the day in 40 of 101 cultures: 31
  backwards and 9 forwards.

The synthetic cultures have a flattening rise and a sharp drop, so smoothing
shifts the maximum backwards there. In real cultures the opposite happens more
often: the drop is usually slower than the rise. **The synthetic cultures do not
reproduce the shape of real ones**: they serve to check the detector, not to
describe cultures. The synthetic validation is reproduced with
`python examples/validar_detector_sintetico.py`.

## External validation of the detector

Does the detector find the same day that the authors of published papers report?
It was tested on 9 curves from 3 sources unrelated to the case-study dataset
(Becker et al. 2019, Yin et al. 2025 and Lularevic's 2019 thesis), with a protocol
fixed in git before searching for data (`validacion_externa/PROTOCOLO.md`):
detector frozen by its hash, success criterion of at least 80% hits with a
tolerance of one day, and separate commits for the curves, the detections and the
authors' answers.

**Result: 7 of 9 hits (78%, 95% CI 40-97%). It does not meet the criterion set in
advance.**

| What the authors report | Curves | Hits |
|---|---|---|
| The day of the maximum | 4 | 4, all on the exact day |
| That there was no shift | 3 | 3 |
| The start of consumption, with a gentle drop | 2 | 0 |

Both misses have the same cause: lactate dropped, but less than the 30% the rule
requires (16% in one curve and 25% in the other, in the smoothed series). The
detector is conservative: it marks clear shifts on the correct day and does not
mark gentle ones. No parameter was changed after seeing this.

With 9 curves the interval is wide, four of them come from the same thesis, and
the extraction was not blind: the authors' text had to be read to know whether the
paper met the criteria. Details, quotes and deviations in
`validacion_externa/RESULTADO.md`.

## External validation of the risk model (Dec 2026) and references

With the protocol fixed in git before computing anything
(`validacion_externa/PROTOCOLO_externa_v2.md`), the transferable component of the
daily risk model (day + relative VCD, trained only on AZ and frozen with its
SHA-256) was tested on the open data of Uhlendorff et al. (2026a; the set is
sometimes listed under the first author's maiden name, Ramm; 24 CHO-K1 cultures
from 12 experiments). **Result: failure under the preset criterion.** The AUC
improvement over using the day alone was -0.016 (95% CI -0.075 to +0.028,
bootstrap by experiment) with 11 events, all batch. It neither validates nor
refutes the full model, whose variables do not exist in those data. Details and
deviations in `validacion_externa/RESULTADO_externa_v2.md`.

References a reviewer usually asks for, also with a prior protocol
(`validacion_externa/PROTOCOLO_referencias_az.md`, results in
`RESULTADO_referencias_az.md`), on AZ with per-culture validation: the model
without lactate (AUC 0.949) beats an operator who looks at the lactate measured up
to today (0.850, difference -0.099, CI -0.132 to -0.069); adding lactate to that
model changes nothing (-0.001); and a black box (gradient boosting) does not
improve it within the platform (+0.006, CI -0.009 to +0.020) and degrades more
when a volume group is left out (0.877 versus 0.927). Splitting by random rows
instead of by culture does not inflate this model (0.947 versus 0.949).

## The case study

**Question:** what determines the timing of the lactate shift and the lactate
profile in CHO fed-batch cultures, and can it be anticipated 1-2 days ahead with
an interpretable approach?

Dataset: 106 AstraZeneca CHO cultures, 5 to 500 L and 9 to 18 days, with 24
process variables min-max normalized (0-1) over the whole set and without units,
from the supplementary material of Gangadharan et al. (2021). The *Raw Data*
sheet is used: the *Gap-Filled* sheet fills gaps with information from later days.
**The file is not distributed here: it is under Elsevier copyright.** See
[`data/raw/README.md`](data/raw/README.md) for how to get it, with SHA-256
verification.

```bash
python -m pip install -U pip setuptools wheel  # old setuptools cannot build lifelines
pip install -r requirements-analisis.txt -e .  # pinned analysis versions
# in numeric order and without skipping any: each script writes tables that the
# next ones read, and outputs/tablas/ starts empty
python analysis/00_verificar_datos.py         # check the file
python analysis/01_exploracion.py
python analysis/02_definicion_evento.py       # concentration label and refine_peak
python analysis/03_features.py                # variables from days 1-4
python analysis/04_modelado.py                # regression, permutation, Cox, LOSO
python analysis/05_shap.py                    # importances and ablation
python analysis/06_respuesta_auditoria.py
python analysis/07_baseline_por_escala.py
python analysis/08_puntos_aislados.py
python analysis/09_receta_temperatura.py      # about 3-4 min
python analysis/10_tasa_especifica.py         # per-cell specific lactate rate
python analysis/11_definicion_final.py        # shift label (current definition)
python analysis/12_estado_celular.py          # person-period table and risk model
python analysis/13_asociaciones_por_grupo.py  # associations by volume group
python analysis/14_modelo_cinetico.py         # kinetic model with global parameters
python analysis/15_correcciones_auditoria.py  # gas QC, metrics, temperature
python analysis/16_reversibilidad_glutamina.py
python analysis/17_modelo1_crecimiento.py     # model 1: no switch
python analysis/18_modelo2_dos_estados.py     # model 2: two states
python analysis/19_figuras.py
python analysis/20_consumo_y_mezcla.py
python analysis/21_modelo_kotidis.py
python examples/validar_detector_sintetico.py  # writes detector_sintetico.csv
python -m pytest                               # 63 tests
pip install -e ".[analysis]"                   # lifelines and shap, only for 04 and 05
python docs/verificar_readme.py                # every README figure against the outputs
python docs/verificar_manuscrito.py ARTICLE.docx S13.docx   # every manuscript figure against the outputs
```

`docs/verificar_manuscrito.py` checks the figures and tables of the English
manuscript against `outputs/tablas`, cell by cell; it takes the path of the .docx
and of Supplementary Material S13, which are not in the repository. A sentence that
changed and can no longer be found counts as a failure, so that no figure goes
unchecked. It does not check the references, what is attributed to other papers or
the external test.

Scripts 02 to 09 are the first version of the analysis, with another definition
and another question. They are kept as a record in
[`docs/caso_estudio_v1.md`](docs/caso_estudio_v1.md), and **their outputs are
still part of what this README states**, so the checker needs them: that is why
they are in the list. Scripts 23 to 42 are the post hoc review and audit analyses;
they run afterwards and are not needed to check the README.

### Event definition

This definition is not that of the `lactateshift` package: the package works on
concentration (and is the one validated externally); the case study's works on the
per-cell rate and lives in `analysis/10` and `11`.

The shift is **the last day of net per-cell lactate production**. For each interval
between measurements the specific rate q = ΔL / IVCD is computed, where IVCD is
the integral of viable cell density over the interval. There is a shift when q is
negative for two consecutive intervals and smoothed lactate falls by at least 15%;
the day is adjusted to the maximum of the raw series, within one day.

Why per cell and not per concentration: the per-cell rate is the quantity the
field's kinetic models use (production and consumption per cell), and the IVCD is
what allows the dilution term +D*L of the sensitivity analysis to be added. What
it does NOT do is change the sign: without dilution the IVCD is positive in every
interval, so sign(q) = sign(smoothed ΔL) and no interval changes from production
to consumption by dividing by the IVCD. An earlier version of this paragraph said
that a fast-growing culture can keep accumulating lactate even though every cell
has already changed regime; with D = 0 that is false, because dL/dt = q*X.

The rate does not include feed dilution, because the feeding regime is not in the
dataset. With an assumed dilution of 2% per day, 98 of 100 shift days do not
change; with 5%, 90 of 100 keep it (9 change day and 1 no longer has a defined
day).

Result: **104 cultures, 100 with a shift and 4 censored**. C33 and C34 are
excluded because they never accumulate lactate. Shift day: median 6 (15 cultures on
day 4, 21 on day 5, 31 on day 6, 22 on day 7, 6 on day 8, 4 on day 9 and 1 on
day 11).

Gas quality control, with two rules that do not use the label:

- Readings with pH more than 3 interquartile ranges away are masked (pH, pCO2 and
  pO2 of that day). There are 2: C75 day 2 and C101 day 1.
- An exact 0 in pCO2 or pO2 is treated as a missing reading. There are 89 pCO2
  zeros in 40 cultures and 156 pO2 zeros in 35, in blocks of consecutive days,
  while the lowest non-zero pCO2 value is around 0.09: they are failed readings,
  not real minima.

### Daily risk model

Each day on which a culture has not yet shifted is a row; the outcome is whether
the shift happens that day. A logistic regression with day as categories estimates
the daily probability. The variables are that day's own measurements (VCD,
glutamine, glutamate, ammonium, pH, osmolality, glucose, pO2, pCO2), the VCD change
and the temperature. **No lactate variable enters the model**, so that it cannot
learn to recognise the shift in the very curve that defines it. Validation is
grouped by culture: all rows of a culture fall in the same fold.

| Model | Out-of-fold AUC |
|---|---|
| Day only | 0.838 |
| Day + measurements | **0.949** (95% CI 0.932-0.965) |

Improvement: +0.112 (95% CI +0.084 to +0.140, bootstrap by culture). With an alarm
at probability ≥0.5, the model marks the exact shift day in 55 of 100 cultures.

"Day only" is the right rival: risk rises with the days in any culture, and a high
AUC can come from that alone. Against that rival, the measurements add
information.

Where it works and where it does not:

| Day | Events | At risk | Within-day AUC |
|---|---|---|---|
| 4 | 15 | 104 | 0.958 |
| 5 | 21 | 89 | 0.968 |
| 6 | 31 | 68 | 0.892 |
| 7 | 22 | 37 | 0.679 |
| 8 | 6 | 15 | 0.463 |

**It anticipates early shifts well and late ones poorly.** The within-day AUC
compares only cultures still at risk that day, so it is not inflated by the
calendar effect.

### What is associated with the timing of the shift

Odds ratio per interquartile range, joint model (95% CI by bootstrap of cultures;
the upper end of VCD is unstable and can vary by one unit between computers). A
ratio above 1 brings the shift forward; below 1 delays it.

| Variable | Odds ratio | 95% CI | Holds in all 3 volume groups? |
|---|---|---|---|
| VCD | 15 | 11-45 | Yes |
| pH | 0.16 | 0.08-0.29 | Yes |
| pCO2 | 0.22 | 0.08-0.60 | Yes |
| Glutamine | 1.50 | 1.23-2.12 | No (changes sign) |
| Ammonium | 0.97 | 0.45-0.99 | No |

![Associations](docs/figuras/fig3_asociaciones.png)

- **Growth is the strongest association.** Day-3 VCD alone explains R² 0.46 of the
  shift day in the 100 cultures with a shift (0.66 in the 34 with a temperature
  change and 0.29 in the 65 without it).
- **Higher pH and pCO2 are associated with a later shift**, but they cannot be read
  as causes. Within each culture, their daily change moves with that of lactate
  (Spearman −0.38 for pH and −0.49 for pCO2), perhaps because of pH control
  responding to the acid; the dataset does not say whether pH is controlled with
  CO2 or with base. Although lactate does not enter the model, these odds ratios may
  partly reflect the dynamics of lactate itself.
- **Glutamine and ammonium are not robust.** Glutamine rises with time in most
  cultures, which is not the typical depletion pattern (a GS-CHO line would explain
  it, but that is inference). A low glutamine level, with the threshold set on
  training data only, does not improve AUC (differences below 0.005, with CIs that
  include 0) and coincides with the shift in 8 of 31 cultures, at chance level.
  Note that this is not a test of depletion: 20 of those 31 cultures reach the low
  level on days 1-2, that is, they start low; they do not fall.

These are associations, not causes.

### The temperature shift does not explain the timing

An earlier version of this analysis said the shift almost always occurs together
with the temperature change (36.5 → 33 °C). **This does not hold.**

- In the 34 cultures with a temperature change, the shift falls within ±1 day of the
  change in 82%; by chance, permuting, 67% is expected (p = 0.018). Within each
  volume group chance already gives 70% (p = 0.042).
- In those same 34 cultures, day-3 VCD explains R² 0.663 of the shift day. The day
  of the temperature change alone explains 0.261, and when added to VCD its
  coefficient is 0.023 (CI −0.177 to 0.173): it adds nothing.

In this dataset recipe, growth and process go together and cannot be separated.

### The shift is reversible

43 of 100 cultures produce lactate again in a sustained way after the shift: q
positive for two consecutive intervals and a rise of at least 15% of the culture's
own amplitude, confirmed in the raw values. The median is day 11. In 31 of those 43
the VCD is already below 95% of its maximum: re-production happens mainly in the
decline of the culture.

The figure depends on the definition: it ranges from 43 to 65 of 100. An earlier
version required a 15% rise relative to the post-shift minimum (55 of 100), but in
min-max data that minimum is almost zero and 15% of it is noise. With no rise
filter at all there are 65. In any case late re-production is frequent: a model
with an irreversible switch describes the growth phase well, but not the whole
culture.

### Mechanistic models of the lactate profile

They are compared over the same window (until VCD falls below 85% of its maximum),
with validation grouped by culture:

- **Model 1, no switch.** Lactate is produced in proportion to growth, with an
  additive adjustment for the previous day's pH and pCO2, and consumed in
  proportion to lactate and cells:
  ΔL = α·ΔX⁺ + a_p·ΔX⁺·pH' + a_c·ΔX⁺·pCO2' + β·IVCD − k·L·IVCD.
- **Model 2, two states.** The same kinetics, but production switches off and
  consumption switches on according to F, the cumulative probability of having
  shifted. F comes from the daily risk model fitted on the training cultures only.
- **Kotidis-type, no switch** (next section). Lactate itself slows growth-linked
  production.

In all of them, α is culture-specific: in training one α is fitted per culture, and
in a new culture it is estimated from its days 1-4 and shrunk towards the mean
(empirical Bayes). An earlier version used a single α for all training cultures; a
later review showed that the shared parameters then absorb differences between
cultures and all models were at a disadvantage.

**The models use the measured VCD**, so the full profile is an explanatory
reconstruction, not a forecast. The true 2-day forecast is reported separately,
with extrapolated VCD.

| Model | Profile RMSE | 2-day RMSE |
|---|---|---|
| Average profile (reference) | 0.0636 | 0.0428 |
| Model 1, no switch | 0.0520 | 0.0366 |
| Model 2, day-only risk (control) | 0.0486 | 0.0358 |
| **Model 2, two states** | **0.0452** | **0.0326** |
| Model 2 with the true shift | 0.0426 | 0.0314 |

![Model comparison](docs/figuras/fig5_comparacion_modelos.png)

- **The measurement-informed switch improves on model 1**: −0.0068 on the profile
  (95% CI −0.0090 to −0.0047) and −0.0039 at 2 days (CI −0.0051 to −0.0029). It
  meets the decision rule set before running it.
- **With a risk that only knows the day**, the improvement over model 1 is smaller
  and inconclusive: −0.0034 (CI −0.0069 to 0.0003).
- **The switch does not use measurements after the starting day** (except the
  scheduled temperature recipe for the following day, valid only if the day of the
  temperature change was set in advance): with the next day's measurements frozen,
  the 2-day error stays at 0.0340 and is still better than model 1 (−0.0026, CI
  −0.0037 to −0.0016). The kinetics do use the observed VCD; that is what the
  forecast below is for.
- Without pH, pCO2 or osmolality in the risk, the profile stays at 0.0442.
- Where pH belongs (switch or kinetics) cannot be decided: 0.0334 and 0.0326 at
  2 days.
- **Over the full series**, including decline and late re-production, no advantage
  is clear on the profile (model 2 −0.0067, CI −0.0146 to 0.0005); at 2 days model
  2 does improve slightly (−0.0029, CI −0.0050 to −0.0009).

**True 2-day forecast.** From day 4 onwards, without knowing future VCD
(extrapolated linearly from the last two days) and with the switch frozen:

| Method | 2-day RMSE |
|---|---|
| Today's lactate + mean training increment | 0.0448 |
| Model 1, extrapolated VCD | 0.0427 |
| **Model 2, extrapolated VCD** | **0.0362** |
| Model 2, observed VCD (reference) | 0.0358 |

Model 2 beats the simple reference (−0.0086, CI −0.0119 to −0.0054) and loses
almost nothing by not knowing future VCD. Model 1 does not beat it (−0.0021, CI
−0.0055 to 0.0012). This is the closest to the goal of anticipating 1-2 days, and
it holds from day 4.

**The shift day.** Being right within ±1 day is a weak criterion: 70 of the 95
shifts inside the window fall on days 5 to 7, and always predicting the median day
already gets 74%. A culture with no simulated shift counts as a miss:

| Method | Exact day | Within ±1 day |
|---|---|---|
| Always the median training day | 29% | 74% |
| Model 1, no switch | 44% | 83% |
| Model 2, day-only risk (control) | 48% | 92% |
| Daily risk alone (first day with F ≥ 0.5) | 59% | 94% |
| Model 2, two states | 59% | 93% |

Model 2 dates the shift as well as the daily risk alone does; its simulated day
coincides with that of the risk in 75% of cultures. The timing comes from the risk
model; the kinetics provide the shape of the profile.

**Shape of consumption (script 20).** After the shift, the per-cell consumption
rate rises only weakly with lactate within each culture (median Spearman 0.26),
and is similar while lactate is above a quarter of its peak (median 0.048 to
0.062); it stops near the end (−0.002). A saturable consumption with a floor was
tested, q·(L − L*)⁺/(K + (L − L*)⁺)·IVCD, choosing K and the floor L* on the
training cultures only (first order competes in the same grid):

- It was chosen over first order in the training fit of all 5 folds, with L*
  between 0.03 and 0.04 and K between 0.02 and 0.05 (normalized units; L* is not a
  concentration: it may be depletion or an analytical limit).
- With the true shift and restarting from the lactate observed that day, it
  improves the post-shift error by −0.0071 (CI −0.0090 to −0.0052). With predicted
  F, −0.0044 (CI −0.0067 to −0.0018), and the model 2 profile drops from 0.0452 to
  0.0422. **It is adopted as an exploratory variant** (post hoc: the floor and the
  per-culture estimate were chosen during the later review).
- With this consumption, the day-only-risk control is no longer clearly worse than
  model 2 (+0.0026, CI −0.0017 to 0.0072).
- Averaging trajectories with an abrupt switch instead of mixing rates with F
  changes nothing (+0.0007, CI 0.0004 to 0.0011), but in this class of models both
  forms give nearly the same by construction: the test cannot decide how to
  interpret F.

**An internal trigger: the form of Kotidis et al. (2019, doi:10.1002/bit.26960)
(script 21).** In the kinetics of Kontoravdi's group there is no external switch:
lactate itself slows growth-linked production, (1 − L/Lacmax1), and above Lacmax2
activates consumption. In our balance, the consumption term of that form is that of
model 1; what is new is one parameter, c, which measures how much lactate slows
growth-linked production.

- **Between cultures and within cultures give opposite signs.** With a single α
  for all, c comes out negative (−1.771): cultures that produce more lactate per
  cell also accumulate more. With culture-specific α, c = 2.636: within a culture,
  production per new cell falls as lactate rises. A model-free test is compatible
  with this, although it is biased negative by lactate measurement noise: before
  the shift, lactate produced per unit of growth falls with lactate (median
  Spearman −0.51, negative in 80% of 76 cultures). An earlier version of this
  analysis concluded the opposite by using a single α; the later review detected
  it.
- **Without an external switch, the Kotidis-type form cannot be told apart from
  model 2 on the profile** (both with first-order consumption): 0.0440 versus
  0.0452 (difference −0.0012, CI −0.0038 to 0.0015), and better than model 1
  (−0.0079, CI −0.0103 to −0.0058). It dates the shift somewhat worse (56% exact,
  86% within ±1 day).
- **It is not just the passage of time**: if the brake is tied to culture day or to
  cumulative IVCD instead of lactate, the profile stays at 0.0493 and 0.0511.
- **The two ideas add up**: model 2 with the lactate brake reaches 0.0372 (−0.0080
  against model 2, CI −0.0108 to −0.0054). This is exploratory.

**Caution.** This section is post hoc: the per-culture estimator and the variants
were chosen during an audit, after seeing the data, so the intervals are
optimistic. It is an association: lactate may stand for other things that
accumulate with it, such as added base and osmolality or ammonium. It neither
contradicts Kotidis nor confirms it: their consumed-glucose term cannot be used
here because glucose is controlled and there are no feeding data. It must be
confirmed with other data.

**Related work.** The idea that covariates improve the timing of a phase change
over time alone is already published: Wang, Harcum and Xie (2026, Biotechnol
Bioeng, doi:10.1002/bit.70205) and COSMIC-dFBA (Gopalakrishnan et al. 2024, Metab
Eng, doi:10.1016/j.ymben.2024.02.012). This work is narrower: an industrial set of
100 cultures with grouped validation, an explicit structural control and the
formulation as daily risk. In addition, a form with an internal trigger (the
lactate brake of Kotidis et al. 2019, doi:10.1002/bit.26960) cannot be told apart
from the external switch on the profile (post hoc; with first-order consumption in
both), although it dates the shift somewhat worse.

**Later corrections.** These results include two verification reviews (scripts 15
to 21). The first found two errors in the estimation of α, the second step of the
2-day error using future measurements, the ±1 day criterion being too weak, the
pCO2 and pO2 zeros and a re-production rule relative to a near-zero minimum. The
second found that fitting a single α for all cultures flipped the sign of the
lactate brake and hurt all models, that the argument "the data prefer a shift of 0"
was circular (now the consumption floor is chosen in training) and that the
trajectory-mixing test could not discriminate. All of this is corrected above.
Neither found label leakage.

## Analyses added later (scripts 23 to 38)

These analyses were run AFTER the project was frozen, at the request of a review.
They were in no prior protocol, so they are post hoc and are reported as such in
the manuscript and in Supplementary Material S1.

- `23_sensibilidad_definicion.py`: the drop threshold from 10% to 30% and the
  kinetic window. Between 10% and 30% no culture changes day.
- `24_referencias_pronostico.py`: three references for the 2-day forecast and a
  negative control.
- `25_metricas_evento.py`: calibration, decision curve, discrete-time C-index and
  the model's 24 coefficients.
- `26_rival_receta.py`: the rival of Zalai et al. (2015), day + distance to the
  scheduled temperature change. AUC 0.745 from day 4.
- `27_parsimonia_y_rivales.py`: the parsimony ladder, the within-day AUC and the
  pH-only rival. With 4 variables the 23-variable model is matched.
- `28_pregunta_operativa.py`: at the end of day 4, which cultures will still be
  producing lactate on day 7. AUC 0.828, PPV 0.667 flagging 30%.
- `29_parametros_cineticos.py`: parameters of the switch model, their
  identifiability and the bound of the brake constant in g/L.
- `30_rivales_operativos.py`: the rivals the operator already has for that same
  question. The difference against the model is paired over the rows where each
  rival is defined, so for day-4 lactate (82 cultures) and its slope (75) it is not
  the subtraction of the two AUC columns; the columns `n_cultivos` and
  `auc_modelo_en_esas_filas` put this in writing. Day-4 VCD alone reaches 0.734 and
  the model does not beat it conclusively (+0.099, CI -0.011 to +0.221).
- `32_consecuencia_titulo.py`: the shift day against the final antibody titer,
  which is in the same file. **Negative result**: the crude association is 0.278
  (CI 0.072 to 0.473), it changes sign between volume groups (-0.668 in one, +0.509
  in another) and drops to **0.038 (CI -0.191 to 0.268)** after adjusting for culture
  duration and group. The day-4 score of still producing on day 7 (that of section
  3.9, read from `28_puntaje_por_cultivo.csv`) behaves the same: 0.267 crude (CI
  0.053 to 0.464) and 0.045 adjusted (CI -0.171 to 0.255), over the 86 eligible
  cultures with titer. It is a Simpson effect of product, scale and duration.
  **Within one platform, the shift day carries no consistent information about batch
  yield.**
- `31_benchmark_externos.py`: the benchmark. Seven published hypotheses about what
  anticipates the shift, reimplemented as reduced forms with the variables of this
  set and run through the identical protocol.

### The within-day AUC and the stratification bias

The within-day AUC is the incident AUC of Heagerty and Zheng (2005) computed on the
risk set of each day and averaged with weight = events. It is the only metric in
which a model with covariates and a calendar-only rival are measured alike: the
calendar is constant within a day, so its true value is exactly 0.5 because of
ties. Out of fold that stops holding, and not because the model learns anything: it
is the stratification bias that Parker et al. (2007) described for cross-validation
in low-signal data. That is why this metric also serves as a METER of the bias.

### Benchmark result (script 31)

| Entry | Parameters | AUC from day 4 | Within-day AUC, out of fold | Within-day AUC, all data | Bias |
|---|---|---|---|---|---|
| B0_calendario (protocol reference) | 11 | 0.706 | 0.372 | 0.500 | 0.128 |
| B1_Zalai2015_receta_pH_T (scheduled temperature only; the key keeps the code name) | 14 | 0.731 | 0.450 | 0.533 | 0.082 |
| B2_Li2026_pH | 13 | 0.783 | 0.677 | 0.693 | 0.016 |
| B3_Okamura2024a_O2_glutamina | 15 | 0.750 | 0.616 | 0.657 | 0.041 |
| B4_Kotidis2019_freno_lactato | 13 | 0.724 | 0.577 | 0.630 | 0.053 |
| B5_Sietaram2025_glucosa | 13 | 0.726 | 0.533 | 0.590 | 0.057 |
| B6_Torres2024_glutamina | 13 | 0.730 | 0.511 | 0.578 | 0.067 |
| B7_BenYahia2016_quiebre_segmentado | 0 | 0.622 | 0.623 | 0.623 | 0.000 |
| B8_este_trabajo_4var | 14 | 0.906 | 0.806 | 0.816 | 0.010 |
| B9_este_trabajo_23var | 24 | 0.909 | 0.835 | 0.875 | 0.040 |

The stratification bias is NOT a constant: it ranges from 0.000 to 0.128 and grows
the less culture-specific information the entry carries. The parameter-free rule of
Ben Yahia et al. (2017) has zero bias by construction, because it fits nothing that
can be left out, and even so reaches 0.623 within day, above three of the fitted
signals.

These are not those authors' implementations. None of those groups published code
that runs on this set, and their inputs are not all here: there is no feeding
regime, no measured dissolved oxygen, no transcriptome. What is compared is each
published signal under one protocol, which bounds what that signal can do with
daily data and not what the method can do with its own.

### Warning for anyone reusing this set

Culture duration correlates with final titer at 0.345 and with the shift day. Any
crude correlation between the timing of a metabolic event and titer, over a set with
several products and scales, comes out positive and with an interval excluding zero
by that route. Duration and group must be adjusted for before reading anything.

### The two faithful benchmark entries (script 33)

Script 31 runs seven published hypotheses as reduced daily-risk forms. Two of them
can instead be implemented as the algorithm their authors published, and that is
what script 33 does.

Ben Yahia et al. (2017) do NOT fit lactate against time, as an earlier version of
this repository assumed: they fit the specific metabolic rates against the specific
growth rate mu, with breakpoints in mu space (their equation 9), the number of
breakpoints resolved by an F test at 95% and the restriction that breakpoints be
more than 0.2 per day apart. Reimplemented this way, with breakpoints estimated on
training folds only:

| Version | AUC day >= 4 | Within-day AUC | Parameters |
|---|---|---|---|
| Lactate against time (mislabelled) | 0.622 | 0.623 | 0 |
| Their real form, breakpoints in mu, with centred differences (they look one day ahead; withdrawn, figures computed with the old splitter) | 0.715 | 0.646 | 6 |
| Their real form, breakpoints in mu, using only data up to the day (the one reported) | 0.612 | 0.517 | 6 |

The old version underestimated a competitor. The two faithful entries use only data
up to the day being scored (backward differences and pH smoothed with the day and
the two previous ones); an earlier version used np.gradient and a centred mean,
which look at the next day and favoured them: with them, 0.715 and 0.538, computed
with the previous fold splitter and kept only as a reference for what was
withdrawn. Moreover, their procedure chose two breakpoints, that is three metabolic
phases, in 25 of 25 folds: the same number they report, on an industrial set they
never saw. Since the VCD of this set is normalized over all cultures, the mu
computed from it is a monotone proxy and not the true specific rate, so their
published breakpoints of 0.54 and -0.08 per day do not transfer.

Qin et al. (2026) detect the switch with a RULE, their equation (14): the first
instant at which the derivative of smoothed pH exceeds a threshold. With the daily
pH of this set the rule gives 0.477 from day 4, and its signal inside a risk
regression gives 0.783. The two figures together BOUND their method between 0.48
and 0.78 rather than grade it: they read pH every 30 seconds.

Script 33 also measures the weight of the temporal average. Heagerty and Zheng
(2005) show that the weight that makes the average equal the concordance index is
2 f(t) S(t); this repository averages with weight equal to each day's events, which
is proportional to f(t) and omits S(t). With their weight the full model gives
0.896 instead of 0.835 and the calendar rival 0.385 instead of 0.372, so the
stratification bias is 0.115 and not 0.128. The reported weight is the conservative
one.

Outputs: `outputs/tablas/33_benchmark_fiel.csv`, `33_peso_metrica.csv`,
`33_quiebres_ben_yahia.csv`.

### Nested validation and days without events (script 34)

Two objections that had not been answered.

First: the four-variable model is the maximum of several rungs evaluated on the
same folds whose metric is reported. Script 34 repeats the whole procedure in
nested form: in each of the 25 outer folds the rung is chosen with another
cross-validation done only on the training cultures. The nested procedure gives
**0.903** from day 4 against **0.907** for the best fixed rung and **0.909** for the
full model, differences of **+0.005** and **+0.006 (CI -0.010 to +0.028)**: the
selection optimism is smaller than the width of any interval in this work. What the
inner choice does not do is point to exactly four variables: it chose day + VCD +
dVCD + pH in 5 of 25 folds, those plus pCO2 in 9, plus osmolality in 6 and the full
model in 5. The ladder stops paying off between four and six variables.

Second: **no culture shifts on day 2, 3, 10, or 12 or later**. The day reference
and the indicators d3, d10 and d12p accumulate no event, so their coefficients are
the value the L2 penalty assigns to a level about which the likelihood says nothing,
and an interval excluding 1 there is an artefact of the penalty and not evidence of
risk. They cannot be read as odds ratios. Prediction does not depend on them:
collapsing them into neighbours that do have events moves the AUC from day 4 by
-0.004 and the within-day AUC by +0.002.

Outputs: `outputs/tablas/34_anidada.csv`, `34_dias_eventos.csv`,
`34_dias_colapsados.csv`.

### Where the stratification bias comes from (script 35)

One can object that the bias of the calendar-only rival is a deterministic artefact
of the validation design and not a property of these cultures, and that what
generalizes is the dependence and not the number. **The objection is correct.**

Within a day the calendar predicts the same for every culture at risk, so the only
source of within-day out-of-fold variance is the perturbation of leaving a culture
out: its own event leaves the training frequency of its day, its risk falls, and the
ranking becomes anticorrelated by construction.

Script 35 simulates it. Part C generates the event day culture by culture from the
observed daily risks, so that the risk set shrinks as in the real data, and scores
it with the protocol's own estimator. **No measurement enters anywhere.**

| Source | Within-day AUC | Bias |
|---|---|---|
| Protocol rival, real data | 0.372 | 0.128 |
| Simulation with absorbing event, same design | 0.304 (SD 0.025) | 0.196 |
| Simulation with the label permuted within day | 0.349 | 0.151 |

The simulation does NOT match the observed value: it overestimates it by 0.068,
more than two standard deviations, so it BOUNDS it from above rather than
reproducing it. What the simulated bias depends on: it grows monotonically with the
fineness of the partition (0.061 with 2 folds, 0.151 with 5, 0.225 with 10, 0.313
with 20) and falls as events per day rise (0.376 with a tenth of the events, 0.263
with a quarter, 0.192 with half, 0.157 with all).

Both simulations stay above the observed bias, and the difference between them
still says something: permuting the label within a day leaves at risk cultures that
have already shifted and breaks the absorbing nature of the event, so part of the
bias comes from losing one's own event from the training frequency and part from
the risk set shrinking with that event.

**What to take away is not the figure but the procedure**: any study can simulate
its own bias, in about twenty lines, before seeing its data. And the figure also
depends on the implementation: with scikit-learn 1.7.2, whose StratifiedGroupKFold
did not stratify when shuffling, this same code gave 0.322 instead of 0.128.

Outputs: `outputs/tablas/35_sesgo_simulado.csv`, `35_sesgo_prediccion.csv`.

### How much the preprocessing leaks (script 36)

Three preprocessing steps seem to be fitted on the whole set, which would
contradict the thesis of the work. Measured:

**What turned out FALSE.** Interquartile-range scaling and median imputation were
NOT outside the folds: they live inside `modelo_robusto()`, which is a scikit-learn
Pipeline, and that Pipeline is fitted with `pp.iloc[tr]` in each fold. Taking them
out on purpose (fitting imputer and scaler once on the whole set) changes the AUC
from day 4 and the within-day AUC by **less than 0.0001** in both cases. This README
and the manuscript stated the opposite: that was the error, not the code.

**What turned out true and is already measured.**

1. Gas masking computed the 3 IQR fences of pH on the whole set. Estimating them on
   the training cultures of each fold only, both AUCs stay **equal to four
   decimals**; the per-fold fences range from 0.907 to 0.930 in normalized units.
2. The kinetic window did NOT look into the future: script 17 cuts with the maximum
   VCD seen up to each day, not that of the full series. The two definitions end on
   the same day in 100 of 106 cultures (see script 40).
3. The min-max normalization at source, over the 106 cultures, cannot be fixed: the
   dataset arrives that way.

Outputs: `outputs/tablas/36_fuga_preprocesamiento.csv`, `36_ventana_prospectiva.csv`.

### The stratification bias can be removed entirely (script 37)

**The strongest result of this part.** Parker, Gunter and Bedo (2007), the paper
this work cites as the source of stratification bias, conclude that the bias arises
from POOLING the left-out predictions of all folds into a single estimate, and that
averaging each fold's estimate avoids it. This work pooled them, which is what the
field does, and never reported the averaged version.

Computing the same within-day AUC inside each fold and averaging it over the 25:

| Model | Pooled (what the article reports) | Averaged by fold |
|---|---|---|
| Full (23 variables) | 0.8347 | 0.8427 |
| Calendar rival | 0.3724 | **0.5000** |

The calendar rival falls exactly on 0.5000, its value by construction. **The bias
of 0.128 is removed entirely**, with an estimator that costs nothing extra. And
averaging does not flatten the comparison: the informative model rises 0.008 while
the uninformative one lands where it should.

This turns section 4.1 from a diagnosis ("simulate your own bias") into a recipe
("average within folds instead of pooling them"), which is stronger, cheaper and
easier to adopt.

### The dilution figure was right; the repository invites misreading it

It is easy to conclude that "98 of 100 shift days do not change with 2% dilution" is
false, because `shift_por_tasa_resumen.csv` says `mismo_dia` = 53. **The figure in
the text is correct**: it comes from `etiquetas_evento_tasa.csv`, which is the
manuscript label (the rate-based day already adjusted to the raw maximum), where
`dia_D0.02` matches `dia_D0.00` in 98 of 100 cultures and `dia_D0.05` in 90 of 99.

What is wrong is the repository, because it invites that reading:

1. `shift_por_tasa.csv` stores `dia_q_D*`, the rate-based day WITHOUT the adjustment
   to the raw maximum. It is an intermediate step, not the article's label, and the
   file name does not say so.
2. The columns formerly called `mismo_dia` and `a_1_dia` do not compare each
   dilution against the no-dilution version, which is what their names suggest: they
   compare the rate-based day against the CONCENTRATION-based day, which is another
   definition. That is why with 0% dilution `mismo_dia` is already 60 and not 103.

Script 37 computes both and states which is which. The columns were already renamed
in script 10: `mismo_dia_que_concentracion` and `a_1_dia_de_concentracion`.

Outputs: `outputs/tablas/37_dilucion.csv`, `37_promedio_por_pliegue.csv`.

### Realistic dilution and the operational score (script 38)

**Dilution beyond 5% and non-uniform.** The published sensitivity assumes a
CONSTANT dilution and goes up to 5% per day. In an industrial fed-batch it can
exceed 5%, and above all it is not constant: feeding follows demand, so it grows
with VCD and is almost zero in the first days.

Uniform, the shift day is kept in 98 of 100 cultures at 2%, 90 of 99 at 5%, 79 of 98
at 7%, 74 of 96 at 10% and 57 of 91 at 15%, with shifts of up to six days at the
high end. **The label is robust to the dilution of a well-fed laboratory culture and
not to that of aggressive industrial feeding**, and this is now written in the
limitations with a number.

Coupled to VCD as D(t) = D_pico * X(t)/max(X), it turns out somewhat MORE BENIGN
than a uniform one with the same peak (75 of 97 against 74 of 96 with a 10% peak),
because its average over the culture is lower and it puts the correction after the
VCD maximum, where lactate is already falling. So the published sensitivity is not
optimistic in the shape, only in the range.

Control: the reimplementation of the day with D = 0 reproduces the published label
in **104 of 104 cultures**, so the difference comes from dilution and not from the
code.

**The operational question score is not a probability.** The product of the daily
probabilities of not shifting, with day-4 measurements frozen, has a median of
**0.952** while **0.416** of the cultures were still producing: a factor of 2.29,
with the central half of the score between 0.82 and 0.99. It ranks well (AUC 0.828)
and is not a probability. The manuscript already said it was not calibrated; now it
says how large the mismatch is and reserves the word probability for the daily risk
of section 3.2, which is calibrated.

Outputs: `outputs/tablas/38_dilucion_acoplada.csv`, `38_puntuacion_operativa.csv`.

### Script 39: audit recalculations (post hoc)

It verifies comparisons the article already made; it opens no new questions.

- **Stratification bias with the absorbing simulation** (5 repeats): 0.088 with 2
  folds, 0.205 with 5, 0.315 with 10 and 0.404 with 20.
- **Without the ±1 day adjustment to the raw maximum** the day changes in 41 of 102
  cultures; the improvement over day only drops from +0.202 to +0.132.
- **Full minus four variables, within day**: +0.028 (CI -0.027 to +0.092).
- **Without the future recipe** the model does not get worse (+0.001 in the AUC from
  day 4).
- **Averaging by fold** in the eleven benchmark entries; the calendar gives 0.500.
- **Rungs P4 and P5** with all the columns of Table 3 (AUC 0.907 and 0.906).

Outputs: `outputs/tablas/39_*.csv`.

### Script 40: the window of Tables 6 and 7 (post hoc)

- The published window matches that of the running maximum in **104 of 104**
  cultures, so Tables 6 and 7 do not change.
- What did look ahead was scoring only the origins with t+2 inside the window.
  Scoring every day with the window open, model 2 beats the reference by **-0.0075
  (CI -0.0102 to -0.0050)**, against -0.0086 published.

Outputs: `outputs/tablas/40_*.csv`.

### Script 41: main comparison, ladder order and repeats (post hoc)

- Saves to CSV the figures of the main comparison, which previously came from no
  file: 0.909 against 0.727 for day only fitted with all data (**+0.182, CI +0.135
  to +0.236**).
- Nested forward selection: **0.905** against 0.906 for the four fixed variables. pH
  comes out in 25 of 25 folds, VCD in 24 and the VCD change in 2.
- Between repeats: SD 0.008 in the full model. With the folds already stratified,
  day only scores 0.715 in all five repeats and 0.707 when averaged; within day it
  scores 0.443 per repeat against 0.372 pooling the five, so averaging repeats
  enlarges the stratification bias (from 0.057 to 0.128).
- **32 of 43** re-productions start inside the kinetic window: the monotone switch
  does not represent them.

Script 40 must be run first. Outputs: `outputs/tablas/41_*.csv`.

### Script 42: the signs of alpha and beta (post hoc)

The published fit requires alpha and beta >= 0. Freeing beta gives **-0.005** (CI
-0.020 to 0.006); also freeing alpha gives **+0.029** (CI 0.014 to 0.056). The data
do not separate growth-linked from non-growth-linked production. The advantage of
model 2 in the 2-day forecast holds in both cases. Script 14
(`cinetico_parametros.csv`) is a different model, without pH or pCO2: its alphas and
betas are not those of equation (3).

Outputs: `outputs/tablas/42_*.csv`.

## Limitations

- **Normalized data without units.** Everything is relative within the dataset:
  there are no absolute thresholds, and ratios between normalized variables have no
  physical meaning. Normalization was done over the whole set, a slight and
  unavoidable leak in the source data.
- **Recipe, product, scale and temperature are entangled.** There is no key between
  the series and the cell line or product, so validation is grouped by culture, not
  by product. Performance is probably optimistic.
- **104 heterogeneous cultures.** Every extra model is a chance to overfit; that is
  why comparisons are made against strong rivals, with bootstrap intervals over
  cultures and decision rules set in advance.
- **The risk model fails on late shifts** (day 7 onwards).
- **The mechanistic models are explanatory**: they use the measured VCD. The true
  2-day forecast (extrapolated VCD) was only evaluated from day 4.
- **The lactate brake (script 21) and consumption with a floor (script 20) are post
  hoc**: they were chosen during an audit, after seeing the data. The brake is an
  association: lactate may stand for other things that accumulate with it, and
  measurement noise may inflate its size.
- **No feeding regime or dilution.** The specific rate ignores it. With an assumed
  dilution of 2% per day, 2 of 100 shift days change, and with 5% 9 of 99 change.
- **No redox markers** (NAD+/NADH, pyruvate): the associations do not identify the
  mechanism.
- **The phenomenon is heavily studied** and its mechanism is still debated (see,
  among others, Schmitt et al. 2019, doi:10.1002/bit.27015). This is not the first
  work to model or anticipate the shift in CHO; what it contributes is a per-cell
  definition, an honest comparison between mechanistic structures and the
  documentation of what did not work.

## History of the analysis

The first version of the case study (scripts 02 to 09) used another definition of
the shift (on concentration) and another question (predicting the day from days
1-4). It is documented in full, including what did not work, in
[`docs/caso_estudio_v1.md`](docs/caso_estudio_v1.md). The analysis was reviewed
several times in verification rounds; the corrections that came out of them are in
the commit messages and in `analysis/15_correcciones_auditoria.py`.

## Tests

```bash
pytest
```

63 tests, none depending on the copyrighted dataset: everything they check is built
on the spot. They cover late rebound, a deep reversible drop, missing days, internal
NaNs, invalid inputs (repeated days, non-integer or zero days), the local-maximum
property, peak refinement in both directions, that the count of measured days does
not include filled ones, that the slope uses only real measurements, that the
variables do not change when later days are added, that p-values are never zero,
that the code examples in this README run as written, that the CSV script explains
in plain language what is wrong in a file, and that isolated low points are flagged
without confusing a real drop or noise near zero.

## Dataset citation

> Gangadharan, N., Sewell, D., Turner, R., Field, R., Cheeks, M., Oliver, S.G., Slater,
> N.K.H., Dikicioglu, D. (2021). Data intelligence for process performance
> prediction in biologics manufacturing. *Computers & Chemical Engineering*,
> 146, 107226. https://doi.org/10.1016/j.compchemeng.2021.107226

## Author

Developed by Arturo Rodriguez (Braulio Arturo Rodriguez Angulo), Biochemical
Engineering, ENCB-IPN.

## License

MIT. The code is free; the case-study dataset is not mine and is not
redistributed.
