"""
Step 1 - interpretable IMU features -> subject-level classifier -> SHAP.

  python scripts/01_imu_features_baseline.py --pads-root data/pads --label-mode pd_vs_hc
  python scripts/01_imu_features_baseline.py --pads-root data/pads --label-mode pd_vs_dd
  python scripts/01_imu_features_baseline.py --demo
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.evaluate import binary_metrics, make_model, summarise
from src.explain import global_importance, importance_by_part
from src.imu_data import LABEL_MODES
from src.pipeline import build_subject_matrix
from src.synthetic import make_synthetic_pads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pads-root"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--label-mode", default="pd_vs_hc", choices=list(LABEL_MODES))
    ap.add_argument("--by", default="task_group", choices=["task_group", "task"])
    ap.add_argument("--model", default="rf", choices=["rf", "hgb", "xgb", "logreg"])
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--out", default="results/imu_features")
    a = ap.parse_args()
    if a.demo:
        a.pads_root = make_synthetic_pads("data/synthetic_pads") if not Path("data/synthetic_pads").exists() \
            else "data/synthetic_pads"
    if not a.pads_root:
        ap.error("--pads-root or --demo")

    X, groups = build_subject_matrix(a.pads_root, a.by, a.recompute)
    mapping = LABEL_MODES[a.label_mode]
    keep = groups.isin(mapping)
    X, y = X[keep], groups[keep].map(mapping).astype(int).values
    out = Path(a.out) / a.label_mode; out.mkdir(parents=True, exist_ok=True)
    print(f"{a.label_mode}: {len(y)} subjects (positives {y.sum()}), {X.shape[1]} features")

    # one row per subject -> plain stratified K-fold is already subject-wise
    cv = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
    oof = np.full(len(y), np.nan)
    rows = []
    model = make_model(a.model, a.seed)
    for k, (tr, te) in enumerate(cv.split(X, y)):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        rows.append({"fold": k, **binary_metrics(y[te], oof[te])})
    print("\nSubject-level CV:\n" + summarise(rows).to_string())
    pd.DataFrame(rows).to_csv(out / "cv_metrics.csv", index=False)
    pd.DataFrame({"subject": X.index, "y": y, "prob": oof}).to_csv(out / "oof.csv", index=False)

    imp = global_importance(clone(model).fit(X, y), X, y, out / "explain")
    importance_by_part(imp, out / "explain")
    print(f"\nTop features:\n{imp.head(12).round(4).to_string()}")
    print(f"\noutputs in {out}/  (see explain/importance_by_task_and_side.png)")


if __name__ == "__main__":
    main()
