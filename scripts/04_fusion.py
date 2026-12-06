"""
Step 4 - multimodal late fusion on PADS: IMU motion features + non-motor
symptom questionnaire (same subjects!), with nested weight learning and
per-subject modality contributions.

Optionally add any precomputed out-of-fold modality, e.g. the CNN from step 2:
  python scripts/04_fusion.py --pads-root data/pads --extra-oof results/imu_cnn/pd_vs_hc/oof_subject.csv
  python scripts/04_fusion.py --demo
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.evaluate import binary_metrics, make_model, summarise
from src.fusion import fit_weights, late_fusion, modality_contributions
from src.imu_data import LABEL_MODES, load_questionnaire
from src.pipeline import build_subject_matrix
from src.synthetic import make_synthetic_pads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pads-root"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--label-mode", default="pd_vs_hc", choices=list(LABEL_MODES))
    ap.add_argument("--by", default="task_group", choices=["task_group", "task"])
    ap.add_argument("--model", default="rf")
    ap.add_argument("--extra-oof", nargs="*", default=[], help="CSV(s) with columns subject,prob")
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/fusion")
    a = ap.parse_args()
    if a.demo:
        a.pads_root = "data/synthetic_pads" if Path("data/synthetic_pads").exists() \
            else make_synthetic_pads("data/synthetic_pads")

    X_imu, groups = build_subject_matrix(a.pads_root, a.by)
    Q = load_questionnaire(a.pads_root, list(X_imu.index))
    mapping = LABEL_MODES[a.label_mode]
    subj = [s for s in X_imu.index if groups[s] in mapping and s in Q.index]
    X_imu, Q = X_imu.loc[subj], Q.loc[subj]
    y = groups.loc[subj].map(mapping).astype(int).values
    extras = {}
    for f in a.extra_oof:
        e = pd.read_csv(f, dtype={"subject": str}).set_index("subject")["prob"]
        extras[Path(f).parent.name + "_" + Path(f).stem] = e.reindex(subj)
    out = Path(a.out) / a.label_mode; out.mkdir(parents=True, exist_ok=True)
    print(f"{len(subj)} subjects | IMU {X_imu.shape[1]} feats | questionnaire {Q.shape[1]} items "
          f"| extra modalities: {list(extras) or 'none'}")

    imu_model = make_model(a.model, a.seed)
    q_model = make_model("logreg", a.seed)
    cv = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
    test_probs = pd.DataFrame(index=subj, columns=["imu", "questionnaire", *extras], dtype=float)
    fused = pd.Series(index=subj, dtype=float)
    rows, weights_log = [], []
    for k, (tr, te) in enumerate(cv.split(X_imu, y)):
        s_tr, s_te = [subj[i] for i in tr], [subj[i] for i in te]
        # 1) out-of-fold probs INSIDE the training fold -> used only to learn fusion weights
        inner = StratifiedKFold(5, shuffle=True, random_state=a.seed)
        tr_probs = pd.DataFrame({
            "imu": cross_val_predict(imu_model, X_imu.iloc[tr], y[tr], cv=inner, method="predict_proba")[:, 1],
            "questionnaire": cross_val_predict(q_model, Q.iloc[tr], y[tr], cv=inner, method="predict_proba")[:, 1],
        }, index=s_tr)
        for name, e in extras.items():
            tr_probs[name] = e.loc[s_tr].values
        w = fit_weights(tr_probs, y[tr])
        weights_log.append({"fold": k, **w})
        # 2) base models on the full training fold -> test predictions
        te_probs = pd.DataFrame({
            "imu": clone(imu_model).fit(X_imu.iloc[tr], y[tr]).predict_proba(X_imu.iloc[te])[:, 1],
            "questionnaire": clone(q_model).fit(Q.iloc[tr], y[tr]).predict_proba(Q.iloc[te])[:, 1],
        }, index=s_te)
        for name, e in extras.items():
            te_probs[name] = e.loc[s_te].values
        test_probs.loc[s_te] = te_probs
        fz = late_fusion(te_probs, w)
        fused.loc[s_te] = fz
        r = {"fold": k}
        for col in te_probs.columns:
            r.update({f"{col}_{m}": v for m, v in binary_metrics(y[te], te_probs[col].values).items()
                      if m in ("auc", "balanced_accuracy")})
        r.update({f"fused_{m}": v for m, v in binary_metrics(y[te], fz.values).items()
                  if m in ("auc", "balanced_accuracy", "sensitivity", "specificity")})
        rows.append(r)

    print("\nPer-modality vs fused (subject-level, mean ± std over folds):\n" + summarise(rows).to_string())
    print("\nLearned fusion weights per fold:\n" + pd.DataFrame(weights_log).round(2).to_string(index=False))
    pd.DataFrame(rows).to_csv(out / "cv_metrics.csv", index=False)
    pd.DataFrame(weights_log).to_csv(out / "fusion_weights.csv", index=False)

    w_mean = pd.DataFrame(weights_log).drop(columns="fold").mean().to_dict()
    contrib = modality_contributions(test_probs.astype(float), w_mean)
    contrib.insert(0, "y", y); contrib.insert(1, "fused_prob", fused.values)
    contrib.round(3).to_csv(out / "modality_contributions.csv")

    # stacked bars for a few subjects: how each modality pushed the decision
    show = pd.concat([contrib[contrib.y == 1].head(6), contrib[contrib.y == 0].head(6)])
    parts = show.drop(columns=["y", "fused_prob"])
    ax = parts.plot.bar(stacked=True, figsize=(10, 3.5), width=0.8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticklabels([f"{s}\n{'PD' if t else 'ctrl'}" for s, t in zip(show.index, show.y)], rotation=0, fontsize=7)
    ax.set_ylabel("push towards PD (+) / control (-)")
    ax.set_title("Modality-level explanation of fused decisions")
    plt.tight_layout(); plt.savefig(out / "modality_contributions.png", dpi=150); plt.close()
    print(f"\noutputs in {out}/")


if __name__ == "__main__":
    main()
