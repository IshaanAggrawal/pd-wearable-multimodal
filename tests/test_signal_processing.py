"""Run: python -m pytest tests/  (or python tests/test_signal_processing.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.fusion import late_fusion, modality_contributions
from src.imu_features import window_features
from src.ppg import detect_beats, hrv_features

FS = 100


def _tremor_window(freq, amp=0.1):
    t = np.arange(256) / FS
    d = np.array([0.3, 0.8, 0.5]); d /= np.linalg.norm(d)
    acc = np.tile([0, 0, 1.0], (256, 1)) + amp * np.sin(2 * np.pi * freq * t)[:, None] * d
    gyr = 6 * amp * np.sin(2 * np.pi * freq * t)[:, None] * d
    return np.column_stack([acc, gyr])


def test_tremor_frequency_preserved_by_pc1():
    """PC1 keeps a 5 Hz tremor at 5 Hz (magnitude would move it to 10 Hz)."""
    f = window_features(_tremor_window(5.0))
    assert abs(f["gyro_dom_freq"] - 5.0) < 0.5
    assert f["gyro_rest_tremor_ratio"] > 0.8


def test_et_band_for_fast_tremor():
    f = window_features(_tremor_window(9.0))
    assert f["gyro_et_tremor_ratio"] > 0.8


def test_hrv_on_known_rhythm():
    fs, hr = 64, 75
    t = np.arange(120 * fs) / fs
    ppg = np.zeros_like(t)
    for b in np.arange(0.5, 119, 60 / hr):
        ppg += np.exp(-((t - b) / 0.06) ** 2)
    out = hrv_features(detect_beats(ppg, fs), fs)
    assert abs(out["mean_hr"] - hr) < 1 and out["sdnn_ms"] < 20


def test_fusion_handles_missing_modality():
    probs = pd.DataFrame({"imu": [0.9, 0.2], "quest": [0.7, np.nan]}, index=["a", "b"])
    fused = late_fusion(probs, {"imu": 0.5, "quest": 0.5})
    assert abs(fused["a"] - 0.8) < 1e-9 and abs(fused["b"] - 0.2) < 1e-9
    c = modality_contributions(probs, {"imu": 0.5, "quest": 0.5})
    assert abs(c.loc["a"].sum() - (fused["a"] - 0.5)) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
