"""
Step 2 - 1D-CNN on raw IMU windows (subject-wise CV) + Integrated Gradients.

  python scripts/02_imu_cnn_ig.py --pads-root data/pads --label-mode pd_vs_hc
  python scripts/02_imu_cnn_ig.py --demo --epochs 5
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
import torch
from scipy import signal
from sklearn.model_selection import StratifiedGroupKFold

from src.evaluate import binary_metrics, summarise
from src.imu_data import CHANNELS, FS, LABEL_MODES, apply_label_mode, load_series, make_windows, scan_pads
from src.models_dl import integrated_gradients, predict_windows, subject_probs, train_imu
from src.synthetic import make_synthetic_pads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pads-root"); ap.add_argument("--demo", action="store_true")
    ap.add_argument("--label-mode", default="pd_vs_hc", choices=list(LABEL_MODES))
    ap.add_argument("--win", type=int, default=256); ap.add_argument("--stride", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/imu_cnn")
    a = ap.parse_args()
    if a.demo:
        a.pads_root = "data/synthetic_pads" if Path("data/synthetic_pads").exists() \
            else make_synthetic_pads("data/synthetic_pads")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out) / a.label_mode; out.mkdir(parents=True, exist_ok=True)

    recs = apply_label_mode(scan_pads(a.pads_root), a.label_mode)
    tasks = sorted(recs.task.unique()); task_idx = {t: i for i, t in enumerate(tasks)}
    Xs, T, Y, S, G = [], [], [], [], []
    for r in recs.itertuples(index=False):
        w = make_windows(load_series(r.path), a.win, a.stride).transpose(0, 2, 1)   # (n, 6, win)
        Xs.append(w); n = len(w)
        T += [task_idx[r.task]] * n; Y += [r.label] * n; S += [r.subject] * n; G += [r.task_group] * n
    X = np.concatenate(Xs).astype(np.float32)
    T, Y, S, G = np.array(T), np.array(Y), np.array(S), np.array(G)
    print(f"{len(X)} windows from {len(set(S))} subjects on {device}")

    outer = StratifiedGroupKFold(a.folds, shuffle=True, random_state=a.seed)
    rows, oof_subj = [], []
    for k, (tr, te) in enumerate(outer.split(X, Y, S)):
        inner = StratifiedGroupKFold(4, shuffle=True, random_state=a.seed)
        itr, iva = next(inner.split(tr, Y[tr], S[tr]))
        tr_i, va_i = tr[itr], tr[iva]
        mu = X[tr_i].mean(axis=(0, 2), keepdims=True)                 # train-only statistics
        sd = X[tr_i].std(axis=(0, 2), keepdims=True) + 1e-6
        norm = lambda idx: ((X[idx] - mu) / sd).astype(np.float32)
        print(f"fold {k + 1}: {len(set(S[tr_i]))} train / {len(set(S[va_i]))} val / {len(set(S[te]))} test subjects")
        model, best = train_imu(norm(tr_i), T[tr_i], Y[tr_i], S[tr_i], norm(va_i), T[va_i], Y[va_i], S[va_i],
                                n_tasks=len(tasks), device=device, epochs=a.epochs, seed=a.seed, verbose=False)
        Xte = norm(te)
        sp = subject_probs(predict_windows(model, Xte, T[te], device), S[te])
        ys = pd.Series(Y[te]).groupby(S[te]).first().loc[sp.index]
        rows.append({"fold": k, **binary_metrics(ys.values, sp.values)})
        oof_subj.append(pd.DataFrame({"subject": sp.index, "y": ys.values, "prob": sp.values}))
        print(f"   val AUC {best:.3f} | test subject AUC {rows[-1]['auc']:.3f}")
    print("\nSubject-level CV:\n" + summarise(rows).to_string())
    pd.DataFrame(rows).to_csv(out / "cv_metrics.csv", index=False)
    pd.concat(oof_subj).to_csv(out / "oof_subject.csv", index=False)       # -> usable in 04_fusion

    # ---------------- Integrated Gradients on last fold's test windows ----------------
    p_te = predict_windows(model, Xte, T[te], device)
    pick = np.where((Y[te] == 1) & (p_te > 0.5))[0]                          # correctly-flagged PD windows
    if len(pick) == 0:
        pick = np.where(Y[te] == 1)[0]
    pick = pick[:300]
    attrs, gaps = [], []
    for b in range(0, len(pick), 50):
        idx = pick[b:b + 50]
        at, gap = integrated_gradients(model, torch.from_numpy(Xte[idx]).to(device),
                                       torch.from_numpy(T[te][idx]).long().to(device))
        attrs.append(at.cpu().numpy()); gaps.append(gap.cpu().numpy())
    A = np.concatenate(attrs); gaps = np.concatenate(gaps)
    print(f"IG completeness gap: median {np.median(gaps):.4f} (should be close to 0)")

    # (1) channel x task-group importance
    grp = G[te][pick]
    heat = pd.DataFrame({g: np.abs(A[grp == g]).mean(axis=(0, 2)) for g in sorted(set(grp))}, index=CHANNELS).T
    heat.round(5).to_csv(out / "ig_channel_by_taskgroup.csv")
    plt.figure(figsize=(6, 2.8)); plt.imshow(heat.values, aspect="auto", cmap="viridis")
    plt.xticks(range(6), CHANNELS, rotation=30); plt.yticks(range(len(heat)), heat.index)
    plt.colorbar(label="mean |IG|"); plt.title("Which sensor channels / tasks drive 'PD'?")
    plt.tight_layout(); plt.savefig(out / "ig_channel_by_taskgroup.png", dpi=150); plt.close()

    # (2) frequency content of the attributions: does the model look at the tremor band?
    f, p_attr = signal.welch(A[:, 3:, :], fs=FS, nperseg=min(128, a.win), axis=-1)
    _, p_in = signal.welch(Xte[pick][:, 3:, :], fs=FS, nperseg=min(128, a.win), axis=-1)
    pa, pi = p_attr.mean(axis=(0, 1)), p_in.mean(axis=(0, 1))
    plt.figure(figsize=(6, 3))
    plt.semilogy(f, pa / pa.sum(), label="IG attribution"); plt.semilogy(f, pi / pi.sum(), label="input signal", alpha=0.6)
    plt.axvspan(3.5, 7.5, color="orange", alpha=0.15, label="PD rest-tremor band")
    plt.xlim(0, 20); plt.xlabel("Hz"); plt.ylabel("normalised power"); plt.legend()
    plt.title("Spectrum of gyroscope attributions"); plt.tight_layout()
    plt.savefig(out / "ig_attribution_spectrum.png", dpi=150); plt.close()

    # (3) two example windows with attribution overlay
    for j, i in enumerate(pick[:2]):
        fig, ax = plt.subplots(2, 1, figsize=(9, 4), sharex=True)
        t = np.arange(a.win) / FS
        for c in range(3, 6):
            ax[0].plot(t, Xte[i, c], lw=0.8, label=CHANNELS[c])
        ax[0].legend(fontsize=7); ax[0].set_title(f"subject {S[te][pick][j]} | task {tasks[T[te][i]]}")
        ax[1].plot(t, A[j, 3:].sum(0), color="crimson"); ax[1].set_ylabel("IG (gyro sum)"); ax[1].set_xlabel("s")
        plt.tight_layout(); plt.savefig(out / f"ig_example_{j}.png", dpi=130); plt.close()
    torch.save(model.state_dict(), out / "imu_cnn_last_fold.pt")
    print(f"outputs in {out}/")


if __name__ == "__main__":
    main()
