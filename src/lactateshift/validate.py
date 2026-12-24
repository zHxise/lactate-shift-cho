"""Controls against information leakage and overfitting.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

__all__ = ["permutation_test", "leave_one_group_out", "out_of_fold_shap"]


def permutation_test(
    score_fn: Callable[[pd.Series], float],
    y: pd.Series,
    *,
    n_permutations: int = 200,
    seed: int = 0,
    lower_is_better: bool = True,
) -> dict:
    """Compare a real score against its distribution with the label shuffled.

    ``score_fn`` takes a label and returns the already cross-validated score.
    p-value = (k + 1) / (n + 1), with k the number of shuffles at least as good
    as the real result.

    Returns
    -------
    dict with ``observed``, ``null_mean``, ``null_sd``, ``p_value`` and
    ``p_min`` (the smallest p-value reachable with that number of shuffles).
    """
    rng = np.random.default_rng(seed)
    observed = float(score_fn(y))
    nulls = np.array([
        float(score_fn(pd.Series(rng.permutation(y.to_numpy()), index=y.index)))
        for _ in range(n_permutations)
    ])
    k = int((nulls <= observed).sum() if lower_is_better else (nulls >= observed).sum())
    return {"observed": observed, "null_mean": float(nulls.mean()),
            "null_sd": float(nulls.std()),
            "p_value": (k + 1) / (n_permutations + 1),
            "p_min": 1 / (n_permutations + 1),
            "n_permutations": n_permutations}


def leave_one_group_out(
    fit_predict: Callable[[pd.DataFrame, pd.Series, pd.DataFrame], np.ndarray],
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    metric: Callable[[Sequence[float], Sequence[float]], float],
    *,
    min_group_size: int = 1,
) -> pd.DataFrame:
    """Train leaving out a whole group and predict on it.

    Measures whether the model works on a group (for example a scale) that it did
    not see in training.
    """
    tam = groups.value_counts()
    usables = tam[tam >= min_group_size].index
    filas = []
    for g in usables:
        te = groups == g
        tr = ~te
        if tr.sum() == 0:
            continue
        pred = fit_predict(X[tr], y[tr], X[te])
        filas.append({"group": g, "n_test": int(te.sum()),
                      "n_train": int(tr.sum()),
                      "score": float(metric(y[te], pred))})
    d = pd.DataFrame(filas)
    if not d.empty:
        d.attrs["weighted_mean"] = float(np.average(d["score"], weights=d["n_test"]))
    return d


def out_of_fold_shap(
    make_model: Callable[[], object],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int = 5,
    n_repeats: int = 1,
    seed: int = 0,
    impute: str = "median",
):
    """SHAP values always computed outside the training fold.

    ``make_model`` must return a new tree model on each call (TreeExplainer is
    used). Imputation is fitted inside each fold.

    Returns
    -------
    (shap_df, importance, folds)
        ``shap_df``: SHAP values per observation, averaged over the repeats (for
        the direction of the effect).
        ``importance``: mean of ``|SHAP|`` within each fold, averaged across folds.
        ``folds``: importance of each fold, to see the stability.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.model_selection import RepeatedKFold
    import shap as _shap

    acum = pd.DataFrame(0.0, index=X.index, columns=X.columns)
    veces = pd.Series(0, index=X.index)
    por_fold = []

    cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    for tr, te in cv.split(X):
        imp = SimpleImputer(strategy=impute).fit(X.iloc[tr])
        Xtr = pd.DataFrame(imp.transform(X.iloc[tr]), columns=X.columns, index=X.index[tr])
        Xte = pd.DataFrame(imp.transform(X.iloc[te]), columns=X.columns, index=X.index[te])
        m = make_model()
        m.fit(Xtr, y.iloc[tr])
        vals = _shap.TreeExplainer(m).shap_values(Xte, check_additivity=False)
        vals = np.asarray(vals)
        if vals.ndim == 3:  # some models return (n, p, outputs)
            vals = vals[..., 0]
        acum.loc[Xte.index] += vals
        veces.loc[Xte.index] += 1
        por_fold.append(pd.Series(np.abs(vals).mean(axis=0), index=X.columns))

    shap_df = acum.div(veces.replace(0, np.nan), axis=0)
    importancia = pd.concat(por_fold, axis=1).mean(axis=1).sort_values(ascending=False)
    return shap_df, importancia, por_fold
