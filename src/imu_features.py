"""
imu_features.py - turns smartwatch motion into numbers a doctor would recognise.

What a neurologist looks for, and how I measure it:

    sign                                   measured as
    -------------------------------------  ---------------------------------------------
    rest tremor 4-6 Hz (typical of PD)     share of power in 3.5-7.5 Hz during REST tasks
    postural tremor 6-12 Hz (essential     share of power in 7.5-12 Hz during POSTURAL tasks
      tremor, the main look-alike)
    bradykinesia (slow, small movements)   lower RMS / range / jerk during KINETIC tasks
    starts on one side                     asymmetry |L - R| / (|L| + |R|)

Two details worth explaining in the interview:
  1. Spectra use the FIRST PRINCIPAL COMPONENT (PC1) of the 3 axes, not the
     vector magnitude. The magnitude of a 5 Hz oscillation repeats every half
     cycle, so it shows up at 10 Hz - right inside the essential-tremor band.
  2. The accelerometer is high-passed at 0.5 Hz to remove gravity. Otherwise
     gravity (1 g, split across the axes depending on wrist angle) dominates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import signal

FS = 100   # PADS watches record at 100 samples per second

# frequency bands in Hz
BANDS = {"low": (0.5, 3.5), "rest_tremor": (3.5, 7.5), "et_tremor": (7.5, 12.0)}
TOTAL = (0.5, 15.0)

# 2nd-order Butterworth high-pass at 0.5 Hz (removes gravity), stored as SOS for stability
_SOS_HP = signal.butter(2, 0.5, btype="high", fs=FS, output="sos")


def _pc1(x3: np.ndarray) -> np.ndarray:
    """Project 3-axis data onto its main direction of movement (first principal component).

    Works whatever way the watch is turned, and keeps the true tremor frequency.
    """
    centred = x3 - x3.mean(axis=0)
    _, _, directions = np.linalg.svd(centred, full_matrices=False)
    main_direction = directions[0]
    return centred @ main_direction


def _spectral(sig: np.ndarray, prefix: str) -> dict:
    """Spectrum features of one 1-D signal (Welch power spectrum)."""
    freqs, power = signal.welch(sig, fs=FS, nperseg=min(256, len(sig)))

    in_total_band = (freqs >= TOTAL[0]) & (freqs <= TOTAL[1])
    total_power = power[in_total_band].sum() + 1e-12

    features = {f"{prefix}_log_power": float(np.log10(total_power))}

    # share of the power in each band (e.g. how much is rest-tremor frequency)
    for band_name, (low, high) in BANDS.items():
        in_band = (freqs >= low) & (freqs < high)
        features[f"{prefix}_{band_name}_ratio"] = float(power[in_band].sum() / total_power)

    power_share = power[in_total_band] / total_power
    peak_index = int(np.argmax(power[in_total_band]))

    features[f"{prefix}_dom_freq"] = float(freqs[in_total_band][peak_index])   # strongest frequency
    features[f"{prefix}_peakiness"] = float(power_share[peak_index])           # 1 = pure oscillation
    # spectral entropy: low = power in one place (tremor), high = spread out (normal movement)
    entropy = -(power_share * np.log(power_share + 1e-12)).sum() / np.log(len(power_share))
    features[f"{prefix}_spec_entropy"] = float(entropy)
    return features


def window_features(w: np.ndarray) -> dict:
    """Features for one window. w has shape (time, 6): acc x,y,z (g) and gyro x,y,z (rad/s)."""
    acc = signal.sosfiltfilt(_SOS_HP, w[:, :3], axis=0)   # remove gravity
    gyro = w[:, 3:]                                        # gyroscope does not see gravity

    features = {}
    for name, xyz in (("acc", acc), ("gyro", gyro)):
        magnitude = np.linalg.norm(xyz, axis=1)
        main_axis = _pc1(xyz)

        # how much movement overall
        features[f"{name}_rms"] = float(np.sqrt(np.mean(magnitude ** 2)))
        # size of the movement (5th to 95th percentile, robust to spikes)
        features[f"{name}_range"] = float(np.percentile(main_axis, 95) - np.percentile(main_axis, 5))
        # jerk = rate of change (how fast / smooth the movement is)
        jerk = np.diff(main_axis) * FS
        features[f"{name}_jerk_rms"] = float(np.sqrt(np.mean(jerk ** 2)))
        # tremor bands etc.
        features.update(_spectral(main_axis, name))
    return features


def record_features(x: np.ndarray, win: int = 256, stride: int = 128) -> dict:
    """Features for one whole recording = median over its 2.56 s windows.

    Median, not mean, so one bad window (a bump) doesn't change the result much.
    """
    from .imu_data import make_windows
    rows = [window_features(w) for w in make_windows(x, win, stride)]
    return pd.DataFrame(rows).median().to_dict()


def subject_matrix(rec: pd.DataFrame, by: str = "task_group") -> pd.DataFrame:
    """Turn recordings into ONE ROW PER PERSON.

    `rec` has one row per (subject, task, wrist) with feature columns.
    For each task group and feature I keep side-free summaries:
        more = max(left, right)    -> the more-affected side
        less = min(left, right)
        asym = |L - R| / (|L| + |R|)
    I use max/min instead of left/right on purpose: which side is affected
    differs between patients, so "left-wrist tremor" is not a consistent feature.
    Column names look like  "rest|more|gyro_rest_tremor_ratio".
    """
    info_columns = ("subject", "task", "task_group", "wrist", "path", "condition",
                    "group", "label", "age", "gender")
    feature_columns = [c for c in rec.columns if c not in info_columns]

    # average over tasks inside a group, separately for each wrist
    averaged = rec.groupby(["subject", by, "wrist"])[feature_columns].mean()
    left = averaged.xs("Left", level="wrist")
    right = averaged.xs("Right", level="wrist")
    left, right = left.align(right, join="outer")

    summaries = {
        "more": np.fmax(left, right),
        "less": np.fmin(left, right),
        "asym": (left - right).abs() / (left.abs() + right.abs() + 1e-9),
    }

    wide_tables = []
    for kind, table in summaries.items():
        wide = table.unstack(by)   # one column per (feature, task group)
        wide.columns = [f"{task}|{kind}|{feature}" for feature, task in wide.columns]
        wide_tables.append(wide)
    result = pd.concat(wide_tables, axis=1)

    # asymmetry of the dominant frequency doesn't mean anything -> drop it
    keep = [c for c in result.columns if not (c.split("|")[1] == "asym" and "dom_freq" in c)]
    return result[keep].sort_index(axis=1)
