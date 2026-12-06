"""
Explainability for the feature-based models.

Global:  which features drive predictions overall (mean |SHAP| / permutation).
Local :  per-subject SHAP values are saved to shap_values.csv.

SHAP is used when installed (TreeExplainer = exact & fast for tree models).
Otherwise we fall back to permutation importance, which is model-agnostic.
Doing both and checking they broadly agree is a good robustness check.
"""
from __future__ import annotations

from pathlib import Path

import sys

import matplotlib
# Scripts run without a screen, so use the "Agg" backend (save to file only).
# Inside Jupyter keep the normal backend, otherwise notebook plots disappear.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def _split_pipeline(pipe):
    """(preprocessing-only pipeline or None, final estimator)."""
    if hasattr(pipe, "steps") and len(pipe.steps) > 1:
        from sklearn.pipeline import Pipeline
        return Pipeline(pipe.steps[:-1]), pipe.steps[-1][1]
    return None, pipe


def shap_values(pipe, X: pd.DataFrame, task: str = "classification"):
    """Return (shap_matrix [n, n_features], transformed X) or (None, None)."""
    try:
        import shap
    except ImportError:
        return None, None
    pre, est = _split_pipeline(pipe)
    Xt = pd.DataFrame(pre.transform(X) if pre is not None else X, columns=X.columns, index=X.index)
    try:
        explainer = shap.TreeExplainer(est)
        sv = explainer.shap_values(Xt)
    except Exception:  # non-tree model -> model-agnostic explainer on a background sample
        bg = shap.sample(Xt, min(50, len(Xt)), random_state=0)
        f = (lambda a: est.predict_proba(a)[:, 1]) if task == "classification" else est.predict
        sv = shap.KernelExplainer(f, bg).shap_values(Xt.iloc[:200], nsamples=200)
        Xt = Xt.iloc[:200]
    if isinstance(sv, list):          # older shap: one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer shap: (n, features, classes)
        sv = sv[:, :, 1]
    return sv, Xt


def global_importance(pipe, X: pd.DataFrame, y: np.ndarray, out_dir: Path,
                      task: str = "classification", top: int = 20) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    sv, Xt = shap_values(pipe, X, task)
    if sv is not None:
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns, name="mean_abs_shap")
        method = "mean |SHAP|"
        try:
            import shap
            plt.figure()
            shap.summary_plot(sv, Xt, max_display=top, show=False)
            plt.tight_layout()
            plt.savefig(out_dir / "shap_beeswarm.png", dpi=150)
            plt.close()
        except Exception:
            pass
        pd.DataFrame(sv, columns=X.columns, index=X.index).to_csv(out_dir / "shap_values.csv")
    else:
        # log-loss (not AUC) so importance stays informative even when AUC saturates at 1.0
        scoring = "neg_log_loss" if task == "classification" else "neg_mean_absolute_error"
        r = permutation_importance(pipe, X, y, n_repeats=5, random_state=0, scoring=scoring)
        imp = pd.Series(r.importances_mean, index=X.columns, name="permutation_importance")
        method = "permutation importance (install `shap` for SHAP)"
    imp = imp.sort_values(ascending=False)
    imp.to_csv(out_dir / "feature_importance.csv")

    t = imp.head(top)[::-1]
    plt.figure(figsize=(7, 0.32 * len(t) + 1.2))
    plt.barh(t.index, t.values, color="#3b6ea5")
    plt.xlabel(method)
    plt.title("Top features")
    plt.tight_layout()
    plt.savefig(out_dir / "feature_importance.png", dpi=150)
    plt.close()
    return imp


def importance_by_part(imp: pd.Series, out_dir: Path) -> pd.DataFrame:
    """Feature names look like 'rest|more|gyro_rest_tremor_ratio'. Summing
    importance per task group and per side-summary answers two clinical
    questions: which TASK is most informative, and does ASYMMETRY matter?"""
    parts = imp.index.to_series().str.split("|", expand=True)
    df = pd.DataFrame({"task": parts[0], "side": parts[1], "feature": parts[2], "imp": imp.clip(lower=0)})
    tables = {k: df.groupby(k)["imp"].sum().sort_values(ascending=False) for k in ("task", "side", "feature")}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for a, k in zip(ax, ("task", "side")):
        tables[k][::-1].plot.barh(ax=a, color="#3b6ea5"); a.set_title(f"importance by {k}")
    plt.tight_layout(); plt.savefig(out_dir / "importance_by_task_and_side.png", dpi=150); plt.close()
    for k, t in tables.items():
        t.to_csv(out_dir / f"importance_by_{k}.csv")
    return df
