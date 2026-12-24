# How to get the case-study dataset

This directory is empty on purpose.

The case study uses the supplementary material `mmc3.xlsx` of:

> Gangadharan, N., Sewell, D., Turner, R., Field, R., Cheeks, M., Oliver, S.G., Slater, N.K.H.,
> Dikicioglu, D. (2021). *Data intelligence for process performance prediction in
> biologics manufacturing.* Computers & Chemical Engineering, 146, 107226.
> https://doi.org/10.1016/j.compchemeng.2021.107226

**The article and its supplementary material are under Elsevier copyright and are
not open access.** That is why the file is not redistributed here. To reproduce
the case study you have to download it yourself from the article page
(institutional access or purchase is needed) and place it in this directory.

The accepted manuscript is openly available in the UCL repository:
https://discovery.ucl.ac.uk/id/eprint/10119588/ (useful for reading the method,
although it does not include the data supplement).

## Verification

Once downloaded, it should be:

```
data/raw/1-s2_0-S0098135421000041-mmc3.xlsx
```

with this SHA-256:

```
d572a1aa4a74bbaecb10046e759364d1740dc8731de86661d7646ad14758e839
```

To check it:

```bash
python analysis/00_verificar_datos.py
```

## If you do not have access to the file

The `lactateshift` package does not need it. The tests and the usage example work
with synthetic cultures generated on the spot:

```python
from lactateshift import make_synthetic_cultures, detect_shift_batch
series, truth = make_synthetic_cultures(40, seed=0)
detect_shift_batch(series, id_col="culture", day_col="day", value_col="lactate")
```
