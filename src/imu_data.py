"""
Loader for the PADS (Parkinson's Disease Smartwatch) dataset, PhysioNet v1.0.0.

  https://physionet.org/content/parkinsons-disease-smartwatch/1.0.0/

Expected layout (after downloading the PhysioNet folder):
  <root>/
    movement/timeseries/001_CrossArms_LeftWrist.txt   <- 100 Hz, comma-separated
    patients/patient_001.json                          <- "condition": diagnosis
    questionnaire/questionnaire_response_001.json      <- 30 non-motor yes/no items
Each wrist file holds 6 channels: accelerometer x,y,z (g) and gyroscope x,y,z (rad/s).
Some files have an extra leading time column -- we detect and drop it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FS = 100
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
FNAME_RE = re.compile(r"^(\d+)_([A-Za-z0-9]+)_(LeftWrist|RightWrist)\.txt$")

# Clinically meaningful grouping of the 11 assessment steps.
#   rest      -> rest tremor (typical of PD, 4-6 Hz)
#   postural  -> postural tremor (typical of essential tremor, 6-12 Hz)
#   kinetic   -> goal-directed movement: bradykinesia, intention tremor
#   entrainment -> rhythmic movement
def task_group(task: str) -> str:
    t = task.lower()
    if t.startswith("relaxed"):
        return "rest"
    if t.startswith(("stretchhold", "holdweight", "lifthold", "pointfinger")):
        return "postural"     # arm held still against gravity
    if t.startswith(("drinkglas", "crossarms", "touchnose", "touchindex")):
        return "kinetic"      # goal-directed movement
    if t.startswith("entrainment"):
        return "entrainment"
    return "other"


def condition_to_group(condition: str) -> str:
    c = (condition or "").lower()
    if "healthy" in c:
        return "HC"
    if "parkinson" in c and "atypical" not in c:
        return "PD"
    return "DD"           # differential diagnoses: ET, atypical parkinsonism, MS, ...


LABEL_MODES = {
    "pd_vs_hc": {"PD": 1, "HC": 0},
    "pd_vs_dd": {"PD": 1, "DD": 0},
    "pd_vs_rest": {"PD": 1, "HC": 0, "DD": 0},
}


def _find(root: Path, name: str) -> Path:
    direct = root / name
    if direct.exists():
        return direct
    hits = [p for p in root.rglob(name) if p.is_dir()]
    if not hits:
        raise FileNotFoundError(f"'{name}' folder not found under {root}")
    # The PhysioNet zip also has a 'preprocessed' copy of some folders.
    # We want the raw recordings, so skip anything inside 'preprocessed'.
    raw_hits = [p for p in hits if "preprocessed" not in [part.lower() for part in p.parts]]
    return (raw_hits or hits)[0]


def scan_pads(root: str) -> pd.DataFrame:
    """One row per (subject, task, wrist) recording, with diagnosis attached."""
    root_p = Path(root)
    ts_dir = _find(root_p, "timeseries")
    pat_dir = _find(root_p, "patients")
    patients = {}
    rows = []
    for f in sorted(ts_dir.glob("*.txt")):
        m = FNAME_RE.match(f.name)
        if not m:
            continue
        sid, task, wrist = m.groups()
        if sid not in patients:
            pj = pat_dir / f"patient_{sid}.json"
            info = json.loads(pj.read_text()) if pj.exists() else {}
            patients[sid] = info
        info = patients[sid]
        rows.append({"subject": sid, "task": task, "task_group": task_group(task),
                     "wrist": "Left" if wrist.startswith("Left") else "Right",
                     "path": str(f), "condition": info.get("condition", ""),
                     "group": condition_to_group(info.get("condition", "")),
                     "age": info.get("age"), "gender": info.get("gender")})
    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No timeseries files matched under {ts_dir}")
    return df


def apply_label_mode(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    mapping = LABEL_MODES[mode]
    out = df[df["group"].isin(mapping)].copy()
    out["label"] = out["group"].map(mapping).astype(int)
    return out


def load_series(path: str) -> np.ndarray:
    """(n_samples, 6) float32. Drops a leading time column if present."""
    arr = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] == 7:
        arr = arr[:, 1:]
    elif arr.shape[1] > 7:
        arr = arr[:, -6:]
    if arr.shape[1] != 6:
        raise ValueError(f"{path}: expected 6 channels, got {arr.shape[1]}")
    return arr.astype(np.float32)


def make_windows(x: np.ndarray, win: int = 256, stride: int = 128) -> np.ndarray:
    """(n_windows, win, 6). 256 samples = 2.56 s = ~10 cycles of a 4 Hz tremor."""
    if len(x) < win:
        x = np.pad(x, ((0, win - len(x)), (0, 0)), mode="edge")
    starts = range(0, len(x) - win + 1, stride)
    return np.stack([x[s:s + win] for s in starts])


def load_questionnaire(root: str, subjects: list[str]) -> pd.DataFrame:
    """Non-motor symptom questionnaire -> one row per subject, columns q01..q30 (0/1).

    The JSON schema is parsed defensively: we collect every item that has an
    'answer' field, in order. Open one file yourself and check the result.
    """
    q_dir = _find(Path(root), "questionnaire")

    def answers(obj, acc):
        if isinstance(obj, dict):
            if "answer" in obj and isinstance(obj["answer"], (bool, int, str)):
                v = obj["answer"]
                acc.append(1 if v in (True, 1, "true", "True", "yes", "Yes") else 0)
            for v in obj.values():
                if isinstance(v, (dict, list)):
                    answers(v, acc)
        elif isinstance(obj, list):
            for v in obj:
                answers(v, acc)
        return acc

    rows = {}
    for sid in subjects:
        f = q_dir / f"questionnaire_response_{sid}.json"
        if f.exists():
            a = answers(json.loads(f.read_text()), [])
            rows[sid] = {f"q{i + 1:02d}": v for i, v in enumerate(a)}
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()
