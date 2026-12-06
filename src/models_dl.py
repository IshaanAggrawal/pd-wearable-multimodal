"""
1D-CNN on raw IMU windows + Integrated Gradients explanations.

Requires: torch.  Captum is optional -- IG is implemented here from the
definition (Sundararajan et al., 2017) so you can explain every line:

    IG_i(x) = (x_i - x'_i) * integral_0^1  dF(x' + a(x - x')) / dx_i  da

Completeness property (a good sanity check to show in the interview):
    sum_i IG_i(x) == F(x) - F(x')       (up to the integration error)
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset


class IMUWindows(Dataset):
    """X: (N, 6, T) normalised windows, task: (N,) int, y: (N,) int.
    Training augmentation:
      * random 3-D rotation applied jointly to acc and gyro -> the watch sits
        differently on every wrist; the model should not depend on it
      * small amplitude scaling and sensor noise"""

    def __init__(self, X, task, y, train: bool, seed: int = 0, max_angle_deg: float = 30):
        self.X, self.task, self.y, self.train = X, task, y, train
        self.rng = np.random.default_rng(seed)
        self.max_angle = max_angle_deg

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i].copy()
        if self.train:
            # small rotation: blend identity with a random rotation via axis-angle
            axis = self.rng.standard_normal(3); axis /= np.linalg.norm(axis)
            ang = np.deg2rad(self.rng.uniform(-self.max_angle, self.max_angle))
            K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            R = (np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K).astype(np.float32)
            x[:3] = R @ x[:3]
            x[3:] = R @ x[3:]
            x *= self.rng.uniform(0.9, 1.1)
            x += 0.02 * self.rng.standard_normal(x.shape).astype(np.float32)
        # labels and task ids must be int64 ('Long') for CrossEntropyLoss / Embedding.
        # On Windows numpy's default int is 32-bit, which crashes the loss on CUDA.
        return (torch.from_numpy(x),
                torch.tensor(int(self.task[i]), dtype=torch.long),
                torch.tensor(int(self.y[i]), dtype=torch.long))


def _block(cin, cout, k=7):
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
        nn.Conv1d(cout, cout, k, padding=k // 2, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True),
        nn.MaxPool1d(2))


class IMUNet(nn.Module):
    """3 conv blocks (receptive field ~0.5 s, enough for several tremor cycles)
    + a learned embedding of WHICH task the window comes from, because the same
    movement means different things at rest vs. while drinking from a glass."""

    def __init__(self, n_tasks: int, n_classes: int = 2, emb_dim: int = 8, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(_block(6, 32), _block(32, 64), _block(64, 128),
                                      nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.task_emb = nn.Embedding(n_tasks, emb_dim)
        self.head = nn.Sequential(nn.Linear(128 + emb_dim, 64), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(64, n_classes))

    def forward(self, x, task):
        return self.head(torch.cat([self.features(x), self.task_emb(task)], dim=1))


@torch.no_grad()
def predict_windows(model, X, task, device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for a in range(0, len(X), batch):
        xb = torch.from_numpy(X[a:a + batch]).to(device)
        tb = torch.from_numpy(task[a:a + batch]).long().to(device)
        out.append(torch.softmax(model(xb, tb), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def subject_probs(win_prob: np.ndarray, subjects: np.ndarray) -> pd.Series:
    return pd.Series(win_prob).groupby(subjects).mean()


def train_imu(Xtr, ttr, ytr, str_, Xva, tva, yva, sva, n_tasks, device="cpu", epochs=30,
              lr=1e-3, batch=128, patience=6, seed=0, verbose=True):
    """Early stopping on SUBJECT-level validation AUC (the metric we report)."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = IMUNet(n_tasks).to(device)
    counts = np.bincount(ytr, minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = DataLoader(IMUWindows(Xtr, ttr, ytr, train=True, seed=seed), batch_size=batch,
                    shuffle=True, drop_last=True)
    yva_subj = pd.Series(yva).groupby(sva).first()
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        model.train()
        for xb, tb, yb in dl:
            xb, tb, yb = xb.to(device), tb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb, tb), yb).backward()
            opt.step()
        sched.step()
        sp = subject_probs(predict_windows(model, Xva, tva, device), sva)
        auc = roc_auc_score(yva_subj.loc[sp.index], sp.values)
        if verbose:
            print(f"   epoch {ep + 1:2d}  val subject AUC {auc:.3f}")
        if auc > best + 1e-4:
            best, best_state, bad = auc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


def integrated_gradients(model, x: torch.Tensor, task: torch.Tensor, target: int = 1,
                         steps: int = 64, baseline: torch.Tensor | None = None):
    """x: (B, 6, T). Baseline = zeros = the per-channel MEAN signal (inputs are
    z-normalised), i.e. 'no movement information'. Returns attributions (B, 6, T)
    and the completeness gap per sample."""
    model.eval()
    baseline = torch.zeros_like(x) if baseline is None else baseline
    alphas = torch.linspace(0, 1, steps + 1, device=x.device)
    grads = []
    for a in alphas:
        xi = (baseline + a * (x - baseline)).requires_grad_(True)
        out = torch.softmax(model(xi, task), dim=1)[:, target]
        g, = torch.autograd.grad(out.sum(), xi)
        grads.append(g)
    grads = torch.stack(grads)                                    # (steps+1, B, 6, T)
    avg = ((grads[:-1] + grads[1:]) / 2).mean(0)                  # trapezoid rule
    attr = (x - baseline) * avg
    with torch.no_grad():
        f_x = torch.softmax(model(x, task), 1)[:, target]
        f_b = torch.softmax(model(baseline, task), 1)[:, target]
    gap = (attr.sum(dim=(1, 2)) - (f_x - f_b)).abs()
    return attr.detach(), gap.detach()
