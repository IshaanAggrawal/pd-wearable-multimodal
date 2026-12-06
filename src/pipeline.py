"""Shared steps used by several scripts (with on-disk caching, because
computing features for ~10k PADS recordings takes a few minutes)."""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .imu_data import load_series, scan_pads, task_group
from .imu_features import record_features, subject_matrix

META = ["subject", "task", "task_group", "wrist", "path", "condition", "group", "age", "gender"]


def build_record_features(root: str, cache: str | None = None,
                          recompute: bool = False) -> pd.DataFrame:
    # one cache per dataset folder, so demo and real data never mix
    cache_p = Path(cache or f"data/cache_{Path(root).resolve().name}_record_features.csv")
    if cache_p.exists() and not recompute:
        rec = pd.read_csv(cache_p, dtype={"subject": str})
        # re-derive the task group, in case the mapping changed after the cache was made
        rec["task_group"] = rec["task"].map(task_group)
        return rec
    recs = scan_pads(root)
    print(f"{len(recs)} recordings from {recs.subject.nunique()} subjects "
          f"({recs.groupby('subject').group.first().value_counts().to_dict()})")
    rows, t0 = [], time.time()
    for i, r in enumerate(recs.itertuples(index=False)):
        try:
            feats = record_features(load_series(r.path))
        except Exception as e:
            print(f"  ! skipped {r.path}: {e}")
            continue
        rows.append({**r._asdict(), **feats})
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(recs)} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_p, index=False)
    return df


def build_subject_matrix(root: str, by: str = "task_group", recompute: bool = False):
    """Returns (X: subjects x features, groups: Series subject -> PD/HC/DD)."""
    rec = build_record_features(root, recompute=recompute)
    X = subject_matrix(rec, by=by)
    groups = rec.groupby("subject")["group"].first().reindex(X.index)
    return X, groups
