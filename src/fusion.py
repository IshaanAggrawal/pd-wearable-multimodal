"""
fusion.py - combine the predictions of several modalities (late fusion).

Each modality (IMU model, questionnaire model, later speech and PPG) gives its
own probability of PD. Late fusion takes a weighted average of them.

Why late fusion?
  * In real life a modality is often missing (watch not worn, PPG too noisy,
    questionnaire skipped). Late fusion just averages whatever is there;
    early fusion would need to invent (impute) the missing values.
  * Each modality keeps its own explanation (SHAP, Integrated Gradients), and
    fusion adds one more, very readable one:
    "movement pushed toward PD by +0.21, the questionnaire by +0.08".
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss


def late_fusion(probs: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Weighted average of the modalities each person actually has.

    probs: one row per person, one column per modality, value = P(PD) or NaN if missing.
    """
    w = pd.Series(weights).reindex(probs.columns).fillna(0.0)
    present = probs.notna()

    weighted_sum = (probs.fillna(0.0) * w).sum(axis=1)
    weight_of_present = (present * w).sum(axis=1)       # only count modalities that exist
    fused = weighted_sum / weight_of_present.replace(0, np.nan)
    return fused.rename("fused")


def modality_contributions(probs: pd.DataFrame, weights: dict[str, float]) -> pd.DataFrame:
    """How far each modality pushed the result away from 0.5 (undecided).

    For each person the contributions add up to (fused probability - 0.5).
    Positive = pushed toward PD, negative = pushed toward control.
    """
    w = pd.Series(weights).reindex(probs.columns).fillna(0.0)
    present = probs.notna()
    weight_of_present = (present * w).sum(axis=1).replace(0, np.nan)
    return (probs - 0.5).mul(w, axis=1).div(weight_of_present, axis=0)


def fit_weights(probs: pd.DataFrame, y: np.ndarray, step: float = 0.05) -> dict[str, float]:
    """Try every weight combination (steps of 0.05, adding up to 1) and keep the one
    with the lowest log-loss.

    IMPORTANT: call this only on out-of-fold predictions from the TRAINING fold,
    never on the test fold, otherwise the weights have seen the test labels.
    """
    modalities = list(probs.columns)
    grid = np.arange(0, 1 + 1e-9, step)
    best_loss, best_weights = np.inf, None

    # choose weights for all but the last modality; the last one gets "the rest"
    for combo in itertools.product(grid, repeat=len(modalities) - 1):
        last = 1 - sum(combo)
        if last < -1e-9:
            continue   # weights would add up to more than 1
        weights = dict(zip(modalities, list(combo) + [max(last, 0.0)]))

        fused = late_fusion(probs, weights).clip(1e-6, 1 - 1e-6)
        has_value = fused.notna().values
        loss = log_loss(y[has_value], fused.values[has_value], labels=[0, 1])
        if loss < best_loss:
            best_loss, best_weights = loss, weights
    return best_weights
