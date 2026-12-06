"""
Step 3 - PPG pipeline validated against ECG-derived reference HR (PPG-DaLiA).

Ablation: plain spectral peak -> + tracking -> + accelerometer motion suppression.
Also: HRV features on quiet (sitting) segments and a skewness signal-quality index.

  python scripts/03_ppg_hr_hrv.py --dalia-root data/PPG_FieldStudy
  python scripts/03_ppg_hr_hrv.py --demo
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

from src.ppg import FS_PPG, detect_beats, estimate_hr, hrv_features, load_dalia, sqi_skewness
from src.synthetic import make_synthetic_dalia

# PPG-DaLiA activity ids (check against the dataset readme)
ACTIVITY = {0: "transient", 1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling",
            5: "driving", 6: "lunch", 7: "walking", 8: "working"}
CONFIGS = {"spectral": dict(use_acc=False, track=False),
           "+tracking": dict(use_acc=False, track=True),
           "+acc+tracking": dict(use_acc=True, track=True)}


def runs(mask: np.ndarray, min_len: int):
    """Start/end indices of True-runs at least min_len long."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    starts, ends = np.where(edges == 1)[0], np.where(edges == -1)[0]
    return [(s, e) for s, e in zip(starts, ends) if e - s >= min_len]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dalia-root"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--out", default="results/ppg")
    a = ap.parse_args()
    if a.demo:
        a.dalia_root = make_synthetic_dalia("data/synthetic_dalia")
    pkls = sorted(Path(a.dalia_root).rglob("S*.pkl"), key=lambda p: int(p.stem[1:]))
    if not pkls:
        ap.error(f"no S*.pkl under {a.dalia_root}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    mae_rows, act_rows, hrv_rows = [], [], []
    for pk in pkls:
        d = load_dalia(str(pk))
        ref = d["hr_ref"]
        ests = {}
        row = {"subject": pk.stem}
        for name, cfg in CONFIGS.items():
            hr = estimate_hr(d["bvp"], d["acc"], **cfg)
            n = min(len(hr), len(ref))
            ests[name] = hr[:n]
            row[name] = float(np.nanmean(np.abs(hr[:n] - ref[:n])))
        mae_rows.append(row)
        print(f"{pk.stem}: " + "  ".join(f"{k} MAE={v:.2f}" for k, v in row.items() if k != "subject"))

        # per-activity error of the full method
        best, n = ests["+acc+tracking"], len(ests["+acc+tracking"])
        if len(d["activity"]):
            centre_idx = np.clip(((np.arange(n) * 2 + 4) * 4).astype(int), 0, len(d["activity"]) - 1)
            acts = d["activity"][centre_idx].astype(int)
            for act in np.unique(acts):
                m = acts == act
                act_rows.append({"subject": pk.stem, "activity": ACTIVITY.get(act, str(act)),
                                 "mae": float(np.mean(np.abs(best[m] - ref[:n][m]))), "n_windows": int(m.sum())})

            # HRV only on quiet sitting stretches >= 60 s (motion destroys beat timing)
            act_ppg = np.repeat(d["activity"], FS_PPG // 4)[: len(d["bvp"])]
            for s, e in runs(act_ppg == 1, 60 * FS_PPG):
                # trim 10 s at both ends: physiology lags the activity label
                # (HR is still settling / already rising at transitions)
                s, e = s + 10 * FS_PPG, e - 10 * FS_PPG
                seg = d["bvp"][s:e]
                sqi = np.mean([sqi_skewness(seg[i:i + 8 * FS_PPG]) for i in range(0, len(seg) - 8 * FS_PPG, 8 * FS_PPG)])
                hrv_rows.append({"subject": pk.stem, "start_s": s / FS_PPG, "dur_s": (e - s) / FS_PPG,
                                 "sqi_skew": sqi, **hrv_features(detect_beats(seg))})
            walk = act_ppg == 7
            if walk.any():
                seg = d["bvp"][walk][: 120 * FS_PPG]
                if len(seg) > 8 * FS_PPG:
                    hrv_rows.append({"subject": pk.stem, "start_s": np.nan, "dur_s": len(seg) / FS_PPG,
                                     "sqi_skew": sqi_skewness(seg), "note": "walking (for SQI comparison)"})

        if pk == pkls[0]:
            t = np.arange(n) * 2 + 4
            plt.figure(figsize=(10, 3.5))
            plt.plot(t, ref[:n], "k", lw=2, label="reference (ECG)")
            plt.plot(t, ests["spectral"], alpha=0.6, label="spectral")
            plt.plot(t, best, label="+acc+tracking")
            plt.xlabel("time (s)"); plt.ylabel("HR (bpm)"); plt.legend(); plt.tight_layout()
            plt.savefig(out / f"hr_trace_{pk.stem}.png", dpi=150); plt.close()

    mae = pd.DataFrame(mae_rows).set_index("subject")
    mae.loc["MEAN"] = mae.mean()
    mae.round(2).to_csv(out / "hr_mae_ablation.csv")
    print("\nHR MAE (bpm) ablation:\n" + mae.round(2).to_string())
    if act_rows:
        act = pd.DataFrame(act_rows).groupby("activity")["mae"].mean().sort_values()
        act.round(2).to_csv(out / "hr_mae_by_activity.csv")
        print("\nMAE by activity (+acc+tracking):\n" + act.round(2).to_string())
    if hrv_rows:
        pd.DataFrame(hrv_rows).round(3).to_csv(out / "hrv_sitting_segments.csv", index=False)
        print(f"\nHRV table -> {out}/hrv_sitting_segments.csv")


if __name__ == "__main__":
    main()
