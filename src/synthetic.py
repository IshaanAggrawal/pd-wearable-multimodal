"""
Synthetic stand-ins for PADS and PPG-DaLiA, written in the SAME file formats so
the real loaders are exercised. For smoke tests only -- never report these numbers.

Planted effects (so you can check the explanations recover them):
  PD : 4-6 Hz rest tremor, stronger on one side (asymmetry), smaller/slower
       voluntary movements (bradykinesia); ~40% of PD have no visible tremor
  DD : 5.5-9 Hz postural tremor, symmetric (essential-tremor-like)
  HC : tiny physiological tremor only
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np

TASKS = ["Relaxed1", "Relaxed2", "RelaxedTask1", "RelaxedTask2", "StretchHold", "HoldWeight",
         "DrinkGlas", "CrossArms", "TouchNose", "Entrainment1", "Entrainment2"]
FS = 100


def _tremor(rng, n, freq, amp):
    t = np.arange(n) / FS
    f_inst = freq + 0.3 * np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 6))
    phase = 2 * np.pi * np.cumsum(f_inst) / FS
    env = amp * (0.7 + 0.3 * np.sin(2 * np.pi * 0.15 * t + rng.uniform(0, 6)))
    direction = rng.standard_normal(3); direction /= np.linalg.norm(direction)
    return (env * np.sin(phase))[:, None] * direction[None, :]


def _record(rng, group, task, side_gain, brady=1.0, n=1024):
    t = np.arange(n) / FS
    g = rng.standard_normal(3); g /= np.linalg.norm(g)
    acc = np.tile(g, (n, 1)) + 0.01 * rng.standard_normal((n, 3))
    gyr = 0.02 * rng.standard_normal((n, 3))
    kinetic = task.startswith(("DrinkGlas", "CrossArms", "TouchNose", "Entrainment"))
    if kinetic:                                            # voluntary movement
        amp = rng.uniform(0.12, 0.3) * brady                            # bradykinesia
        f = rng.uniform(0.6, 1.2) * (0.85 + 0.15 * brady)
        d = rng.standard_normal(3); d /= np.linalg.norm(d)
        mv = amp * np.sin(2 * np.pi * f * t)[:, None] * d
        acc += mv; gyr += 3 * mv
    rest = task.startswith("Relaxed")
    postural = task.startswith(("StretchHold", "HoldWeight"))
    if group == "PD" and side_gain > 0 and (rest or postural):
        a = side_gain * (1.0 if rest else 0.4)
        tr = _tremor(rng, n, rng.uniform(4.0, 6.0), 0.08 * a)
        acc += tr; gyr += 6 * tr
    if group == "DD" and (postural or kinetic):
        tr = _tremor(rng, n, rng.uniform(5.5, 9.0), 0.05 * side_gain)
        acc += tr; gyr += 6 * tr
    phys = _tremor(rng, n, rng.uniform(8, 12), 0.004)
    acc += phys; gyr += 6 * phys
    return np.column_stack([t, acc, gyr])                  # leading time column on purpose


def make_synthetic_pads(root: str, n_pd=40, n_hc=30, n_dd=20, seed=0) -> str:
    rng = np.random.default_rng(seed)
    root_p = Path(root)
    ts = root_p / "movement" / "timeseries"; ts.mkdir(parents=True, exist_ok=True)
    (root_p / "patients").mkdir(exist_ok=True)
    (root_p / "questionnaire").mkdir(exist_ok=True)
    groups = ["PD"] * n_pd + ["HC"] * n_hc + ["DD"] * n_dd
    rng.shuffle(groups)
    dd_names = ["Essential Tremor", "Atypical Parkinsonism", "Multiple Sclerosis"]
    for i, grp in enumerate(groups, start=1):
        sid = f"{i:03d}"
        cond = {"PD": "Parkinson's", "HC": "Healthy", "DD": dd_names[i % 3]}[grp]
        (root_p / "patients" / f"patient_{sid}.json").write_text(json.dumps(
            {"resource_type": "patient", "id": sid, "condition": cond,
             "age": int(rng.integers(45, 85)), "gender": str(rng.choice(["male", "female"]))}))
        p_yes = {"PD": 0.35, "HC": 0.15, "DD": 0.30}[grp]
        (root_p / "questionnaire" / f"questionnaire_response_{sid}.json").write_text(json.dumps(
            {"subject_id": sid, "item": [{"link_id": f"{q:02d}", "text": f"Q{q}",
                                          "answer": bool(rng.random() < p_yes)} for q in range(1, 31)]}))
        if grp == "PD":
            has_tremor = rng.random() > 0.4
            strong = rng.uniform(0.6, 1.2) if has_tremor else 0.0
            gains = {"Left": strong, "Right": strong * rng.uniform(0.1, 0.5)}
            if rng.random() < 0.5:
                gains = {"Left": gains["Right"], "Right": gains["Left"]}
        elif grp == "DD":
            s = rng.uniform(0.5, 1.2); gains = {"Left": s, "Right": s * rng.uniform(0.8, 1.0)}
        else:
            gains = {"Left": 0.0, "Right": 0.0}
        brady = rng.uniform(0.6, 1.0) if grp == "PD" else rng.uniform(0.85, 1.05)
        for task in TASKS:
            for wrist in ("Left", "Right"):
                rec = _record(rng, grp, task, gains[wrist], brady)
                np.savetxt(ts / f"{sid}_{task}_{wrist}Wrist.txt", rec, delimiter=",", fmt="%.6f")
    return str(root_p)


def make_synthetic_dalia(root: str, n_subjects=3, minutes=8, seed=0) -> str:
    """S1/S1.pkl ... with the PPG-DaLiA dictionary layout."""
    rng = np.random.default_rng(seed)
    fs_p, fs_a = 64, 32
    for s in range(1, n_subjects + 1):
        dur = minutes * 60
        t4 = np.arange(dur * 4) / 4
        walking = ((t4 // 90) % 2 == 1)                     # alternate 90 s sit / 90 s walk
        hr_4 = 65 + rng.uniform(-5, 5) + 70 * np.convolve(walking, np.ones(60) / 60, "same")
        tp = np.arange(dur * fs_p) / fs_p
        hr_p = np.interp(tp, t4, hr_4)
        # beat times by integrating instantaneous HR (+ respiratory sinus arrhythmia)
        hr_p = hr_p * (1 + 0.03 * np.sin(2 * np.pi * 0.25 * tp))
        phase = np.cumsum(hr_p / 60) / fs_p
        beats = np.searchsorted(phase, np.arange(1, int(phase[-1])))
        ppg = np.zeros_like(tp)
        for b in beats:                                      # systolic + diastolic wave
            lo, hi = b, min(len(tp), b + int(0.8 * fs_p))
            tt = (np.arange(lo, hi) - b) / fs_p
            ppg[lo:hi] += np.exp(-((tt - 0.15) / 0.06) ** 2) + 0.4 * np.exp(-((tt - 0.4) / 0.08) ** 2)
        cad = rng.uniform(1.7, 1.9)
        walk_p = np.interp(tp, t4, walking.astype(float))
        ppg += walk_p * 1.5 * np.sin(2 * np.pi * cad * tp) + 0.1 * rng.standard_normal(len(tp))
        ta = np.arange(dur * fs_a) / fs_a
        walk_a = np.interp(ta, t4, walking.astype(float))
        acc = np.column_stack([64 * (0.2 + walk_a * 0.5 * np.sin(2 * np.pi * cad * ta + k))
                               + rng.standard_normal(len(ta)) for k in range(3)])
        n_lab = int((dur - 8) // 2) + 1
        labels = np.array([hr_p[i * 2 * fs_p:(i * 2 + 8) * fs_p].mean() for i in range(n_lab)])
        d = {"signal": {"wrist": {"BVP": ppg[:, None], "ACC": acc},
                        "chest": {}},
             "label": labels, "activity": np.where(walking, 7, 1)[:, None].astype(float),
             "subject": f"S{s}"}
        out = Path(root) / f"S{s}"; out.mkdir(parents=True, exist_ok=True)
        with open(out / f"S{s}.pkl", "wb") as f:
            pickle.dump(d, f)
    return root
