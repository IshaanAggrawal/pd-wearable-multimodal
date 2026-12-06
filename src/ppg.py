"""
ppg.py - heart rate, heart-rate variability (HRV) and signal quality from wrist PPG.

Why PPG for Parkinson's? PD affects the autonomic nervous system, often early:
lower heart-rate variability, blood-pressure drops on standing. A wrist PPG
sensor (the green light on a smartwatch) is the cheapest way to watch this
all day.

No public PD dataset has wrist PPG with a reference, so this module is built
and CHECKED on PPG-DaLiA: 15 people in daily life, wrist PPG + accelerometer,
and an ECG-derived reference heart rate. The same functions can then run on
PD patients' PPG once the project collects it.

PPG-DaLiA layout: PPG_FieldStudy/S1/S1.pkl ... S15/S15.pkl  (pickle, encoding='latin1')
    data['signal']['wrist']['BVP']   PPG at 64 Hz
    data['signal']['wrist']['ACC']   accelerometer at 32 Hz, units of 1/64 g
    data['label']                    reference HR (bpm), one per 8 s window, every 2 s
    data['activity']                 activity id at 4 Hz (1 = sitting, 7 = walking, ...)
"""
from __future__ import annotations

import pickle

import numpy as np
from scipy import signal, stats

FS_PPG, FS_ACC = 64, 32
HR_BAND = (0.5, 3.5)   # Hz, = 30 to 210 beats per minute


def load_dalia(pkl_path: str) -> dict:
    """Read one PPG-DaLiA subject file."""
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    wrist = data["signal"]["wrist"]
    return {"bvp": np.asarray(wrist["BVP"], float).ravel(),
            "acc": np.asarray(wrist["ACC"], float),
            "hr_ref": np.asarray(data["label"], float).ravel(),
            "activity": np.asarray(data.get("activity", []), float).ravel()}


def bandpass(x: np.ndarray, fs: float, lo: float = 0.5, hi: float = 4.0, order: int = 3, axis=0):
    """Keep only frequencies between lo and hi (zero-phase, so peaks don't move)."""
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, x, axis=axis)


def _spectrum(x, fs, n_fft):
    """Power spectrum with a Hann window. Returns (frequencies, power)."""
    x = (x - x.mean()) * np.hanning(len(x))
    power = np.abs(np.fft.rfft(x, n_fft)) ** 2
    return np.fft.rfftfreq(n_fft, 1 / fs), power


# =============================================================================
# Beats and HRV
# =============================================================================

def detect_beats(ppg: np.ndarray, fs: float = FS_PPG) -> np.ndarray:
    """Find the main (systolic) peak of every heartbeat. Returns sample indices.

    The minimum distance between peaks adapts to the person's heart rate
    (60% of a typical beat). A fixed distance would let the smaller second
    wave of each pulse count as an extra beat.
    """
    filtered = bandpass(ppg, fs, 0.5, 8.0)

    # dominant heart-rate frequency of this segment
    n_fft = 1 << int(np.ceil(np.log2(len(filtered) * 4)))
    freqs, power = _spectrum(bandpass(ppg, fs, *HR_BAND), fs, n_fft)
    in_band = (freqs >= HR_BAND[0]) & (freqs <= HR_BAND[1])
    dominant_freq = freqs[in_band][np.argmax(power[in_band])]

    min_distance = int(max(0.33, 0.6 / dominant_freq) * fs)
    peaks, _ = signal.find_peaks(filtered, distance=min_distance, prominence=0.5 * np.std(filtered))
    return peaks


def clean_ibi_mask(ibi: np.ndarray) -> np.ndarray:
    """Which inter-beat intervals (seconds) look real?

    Keep intervals between 0.33 s and 1.5 s (40-180 bpm) that are within 20% of the
    running median. This removes missed or extra beats caused by movement.
    """
    plausible = (ibi > 0.33) & (ibi < 1.5)
    if plausible.sum() < 5:
        return plausible
    running_median = signal.medfilt(ibi, 5)
    return plausible & (np.abs(ibi - running_median) < 0.2 * running_median)


def hrv_features(peaks: np.ndarray, fs: float = FS_PPG) -> dict:
    """Heart-rate variability from beat positions.

    SDNN  = standard deviation of beat intervals (overall variability)
    RMSSD = root mean square of successive differences (beat-to-beat, vagal)
    pNN50 = share of successive differences above 50 ms
    LF/HF = low-frequency / high-frequency power of the interval series
    """
    result = dict.fromkeys(["n_beats", "mean_hr", "sdnn_ms", "rmssd_ms", "pnn50", "lf_hf"], np.nan)
    if len(peaks) < 10:
        return result

    beat_times = peaks / fs
    intervals = np.diff(beat_times)
    good = clean_ibi_mask(intervals)
    ibi = intervals[good]
    ibi_times = beat_times[1:][good]
    if len(ibi) < 8:
        return result

    successive_diff = np.diff(ibi)
    result["n_beats"] = len(ibi)
    result["mean_hr"] = 60 / ibi.mean()
    result["sdnn_ms"] = ibi.std(ddof=1) * 1000
    result["rmssd_ms"] = np.sqrt(np.mean(successive_diff ** 2)) * 1000
    result["pnn50"] = np.mean(np.abs(successive_diff) > 0.05)

    if len(ibi) >= 30:
        # Beats are not evenly spaced in time, so use the Lomb-Scargle periodogram
        # (works on uneven samples) instead of a normal FFT.
        freqs = np.linspace(0.04, 0.4, 200)
        # remove slow trends first (e.g. HR settling after activity); otherwise they
        # leak into the LF band and make LF/HF too big
        trend = np.polyval(np.polyfit(ibi_times, ibi, 2), ibi_times)
        power = signal.lombscargle(ibi_times, ibi - trend, 2 * np.pi * freqs)
        lf = power[(freqs >= 0.04) & (freqs < 0.15)].sum()
        hf = power[(freqs >= 0.15) & (freqs <= 0.4)].sum()
        result["lf_hf"] = lf / hf if hf > 0 else np.nan
    return result


def sqi_skewness(ppg_window: np.ndarray, fs: float = FS_PPG) -> float:
    """Signal quality index based on skewness (Elgendi 2016).

    A clean pulse is lopsided (fast rise, slow fall), so its skewness is far from 0.
    Noise and motion push the skewness toward 0.

    I return the SIZE of the skewness. Elgendi expects positive skew, but some
    devices store the pulse upside down: on PPG-DaLiA (Empatica E4) clean sitting
    segments have skew around -0.5 to -0.9. Using the absolute value makes the
    index work whichever way up the device stores the signal.
    """
    return float(abs(stats.skew(bandpass(ppg_window, fs, 0.5, 8.0))))


# =============================================================================
# Heart rate over time, with motion-artifact suppression
# =============================================================================

def estimate_hr(bvp: np.ndarray, acc: np.ndarray | None = None, fs_ppg: int = FS_PPG,
                fs_acc: int = FS_ACC, win_s: int = 8, step_s: int = 2,
                use_acc: bool = True, track: bool = True, alpha: float = 1.0,
                search_bpm: float = 15.0, acc_scale: float | None = None,
                motion_threshold_g: float = 0.05) -> np.ndarray:
    """Heart rate (bpm) for every 8 s window, moving 2 s each time (same as the DaLiA labels).

    For each window:
      1. band-pass the PPG to 0.5-3.5 Hz and take its spectrum
      2. if use_acc and the wrist is moving: the arm-swing artifact in the PPG
         spectrum looks like the accelerometer spectrum, so scale the accelerometer
         spectrum to fit (least squares), subtract it, and damp what is left.
         Only done when the wrist really moves (> 0.05 g), because masking a still
         accelerometer's random noise would remove good PPG peaks.
         The accelerometer unit (g or 1/64 g) is detected automatically.
      3. if track: look for the peak near the previous estimate
         (heart rate can't jump 40 bpm in 2 s)
    """
    n_fft = 2048                     # 64 Hz / 2048 = 0.031 Hz = 1.9 bpm per bin
    n_windows = int((len(bvp) / fs_ppg - win_s) // step_s) + 1

    ppg_filtered = bandpass(bvp, fs_ppg, *HR_BAND)
    if use_acc and acc is not None:
        acc_filtered = bandpass(acc, fs_acc, *HR_BAND, axis=0)
    else:
        acc_filtered = None

    # Units check. The motion gate needs the accelerometer in g.
    # A watch at rest reads about 1 g in total. The PPG-DaLiA pickle files are already
    # in g; raw Empatica E4 files are in 1/64 g (rest reads about 64). So look at the
    # median magnitude and pick the scale. (An earlier version always assumed 1/64 g,
    # which made the gate think the wrist never moved, so suppression never ran.)
    if acc_scale is None and acc is not None:
        median_magnitude = np.median(np.linalg.norm(acc, axis=1))
        acc_scale = 1 / 64 if median_magnitude > 8 else 1.0

    hr = np.full(n_windows, np.nan)
    previous_hr = None

    for i in range(n_windows):
        # ---- step 1: PPG spectrum of this window ----
        start, end = i * step_s * fs_ppg, (i * step_s + win_s) * fs_ppg
        freqs, power = _spectrum(ppg_filtered[start:end], fs_ppg, n_fft)
        in_band = (freqs >= HR_BAND[0]) & (freqs <= HR_BAND[1])
        power = power / (power[in_band].max() + 1e-12)

        # ---- step 2: remove the motion artifact (only if the wrist moves) ----
        if acc_filtered is not None:
            a_start, a_end = i * step_s * fs_acc, (i * step_s + win_s) * fs_acc
            acc_window = acc_filtered[a_start:a_end]
            full_window = len(acc_window) == win_s * fs_acc
            motion_rms_g = np.sqrt(np.mean(np.sum((acc_window * acc_scale) ** 2, axis=1)))
            if full_window and motion_rms_g > motion_threshold_g:
                # accelerometer spectrum (sum of the 3 axes), put on the same frequency grid
                acc_n_fft = n_fft * fs_acc // fs_ppg
                acc_power = sum(_spectrum(acc_window[:, k], fs_acc, acc_n_fft)[1] for k in range(3))
                acc_power = np.interp(freqs, np.fft.rfftfreq(acc_n_fft, 1 / fs_acc), acc_power)
                acc_power = acc_power / (acc_power[in_band].max() + 1e-12)

                # least-squares scale c so that c * acc_power best matches the PPG spectrum
                scale = float(power[in_band] @ acc_power[in_band]) / (float(acc_power[in_band] @ acc_power[in_band]) + 1e-12)
                cleaned = np.clip(power - scale * acc_power, 0, None)      # subtract
                cleaned = cleaned * np.clip(1 - acc_power, 0, 1) ** alpha  # damp what's left
                if cleaned[in_band].max() > 1e-6:
                    power = cleaned / cleaned[in_band].max()

        # ---- step 3: pick the peak (near the previous value if tracking) ----
        search = in_band.copy()
        if track and previous_hr is not None:
            near_previous = in_band & (np.abs(freqs * 60 - previous_hr) <= search_bpm)
            if near_previous.any() and power[near_previous].max() >= 0.2 * power[in_band].max():
                search = near_previous

        candidates = np.where(search)[0]
        best = candidates[np.argmax(power[candidates])]
        hr[i] = freqs[best] * 60
        previous_hr = hr[i]

    return hr
