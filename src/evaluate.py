"""Model factory + metrics. Same conventions as the speech project:
preprocessing inside the Pipeline, subject-level splits, mean ± std over folds."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model(name: str = "rf", seed: int = 0):
    if name == "xgb":
        import xgboost as xgb
        return make_pipeline(SimpleImputer(strategy="median"), xgb.XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, random_state=seed, n_jobs=-1))
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", random_state=seed, n_jobs=-1))
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=300, class_weight="balanced", random_state=seed))
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    raise ValueError(name)


def binary_metrics(y_true, prob, thr: float = 0.5) -> dict:
    y_true = np.asarray(y_true); prob = np.asarray(prob)
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"auc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else np.nan,
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "accuracy": accuracy_score(y_true, pred),
            "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
            "specificity": tn / (tn + fp) if tn + fp else np.nan,
            "f1": f1_score(y_true, pred, zero_division=0)}


def summarise(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(rows).drop(columns=["fold"], errors="ignore")
    return pd.DataFrame({"mean": df.mean(), "std": df.std()}).round(3)
