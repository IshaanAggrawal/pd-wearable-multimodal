# Explainable multimodal wearable sensing for Parkinson's disease (IMU + PPG + fusion)

Can a smartwatch help tell Parkinson's disease (PD) apart from healthy people **and from diseases that look
like PD** (essential tremor, atypical parkinsonism)? This project answers that with interpretable motion
features, a pulse (PPG) pipeline validated against ECG, and a late-fusion layer that explains, per person,
how much each signal contributed.

It is an experiment on public data, **not a medical tool**.

**Quick start:** open `notebooks/02_wearable_walkthrough.ipynb`. It runs the whole project on the real data
and is saved with all outputs.

---

## 1. Data

| Dataset | What is in it | Used for |
|---|---|---|
| **PADS** (Varghese et al., npj Parkinson's Disease 2024, PhysioNet) | 469 people: 276 PD, 114 differential diagnoses (DD), 79 healthy (HC). Apple Watch on **both wrists**, accelerometer + gyroscope at 100 Hz, 11 neurologist-designed tasks; 30-item non-motor symptom questionnaire | Motion features, classification, fusion |
| **PPG-DaLiA** (Reiss et al., Sensors 2019, UCI) | 15 healthy people in daily life; wrist PPG (64 Hz) + accelerometer (32 Hz); ECG-derived reference heart rate every 2 s | Validating heart rate, HRV and signal quality |

DD in PADS: other movement disorders 60, essential tremor 28, atypical parkinsonism 15, multiple
sclerosis 11. Mean age: PD 65.4, HC 62.9, DD 62.4.

Getting the data: `get_pads_fast.ps1` (PADS from PhysioNet's public S3 copy) or `download_data.ps1`.
PPG-DaLiA's original files are 1.4 GB each because they include chest sensors; `scripts/00_shrink_dalia.py`
keeps only the wrist signals (15 files, 82 MB total) in the same format.

## 2. From clinical signs to features

| Clinical sign | Typical of | Measured as (`src/imu_features.py`) |
|---|---|---|
| Rest tremor, 4 to 6 Hz | PD | share of movement power in 3.5 to 7.5 Hz |
| Postural tremor, 6 to 12 Hz | Essential tremor | share of power in 7.5 to 12 Hz |
| Bradykinesia (slow, small movement) | PD | RMS, range and jerk |
| Starts on one side | PD | asymmetry = abs(L − R) / (abs(L) + abs(R)) |
| Autonomic dysfunction | PD, often early | heart rate and HRV from PPG (`src/ppg.py`) |
| Non-motor symptoms (smell, sleep, constipation...) | PD prodrome | 30-item questionnaire |

Tasks are grouped by what they reveal: **rest** (Relaxed, RelaxedTask), **postural** (StretchHold,
HoldWeight, LiftHold, PointFinger), **kinetic** (DrinkGlas, CrossArms, TouchNose, TouchIndex),
**entrainment** (rhythmic tapping).

## 3. Method

```
watch recording (100 Hz, 6 channels)
  -> 2.56 s windows -> remove gravity (0.5 Hz high-pass) -> project 3 axes onto PC1
  -> band-power ratios, dominant frequency, peakiness, spectral entropy, RMS, range, jerk
  -> median over windows = one row per recording
  -> per person: for each task group, more = max(L,R), less = min(L,R), asym  -> 232 features
  -> Random Forest / HGB / Logistic Regression, 5-fold CV x 3 seeds (one row per person = subject-wise)
  -> permutation importance (SHAP if installed), summed by task group and by side

questionnaire (30 yes/no) -> Logistic Regression
IMU probability + questionnaire probability -> late fusion, weights learned inside each training fold
```

Design choices and why:

1. **PD vs DD, not only PD vs healthy.** Telling PD from look-alike diseases is the clinically useful task.
2. **PC1 instead of vector magnitude.** The magnitude of a 5 Hz tremor peaks at 10 Hz (it repeats every
   half cycle), which would move PD tremor into the essential-tremor band. PC1 keeps the true frequency and
   does not depend on how the watch is worn. A unit test proves it.
3. **Side-free features (more / less / asym).** Which side is affected differs between people.
4. **Baselines.** An age-only model, and the PADS paper's published numbers.
5. **Nested late fusion.** Weights are learned on out-of-fold predictions inside each training fold, never
   on the test fold. Late fusion also works when a modality is missing.
6. **PPG validated where ground truth exists**, with an ablation, before it is ever used on patients.

## 4. Results (real data)

All numbers come from the final run of `notebooks/02_wearable_walkthrough.ipynb` (6 Dec 2026, Windows,
RTX 4050 GPU for the CNN; saved in `results/notebook/summary_for_interview.csv`). Person-level 5-fold CV,
mean ± SD over folds × 3 seeds. **AUC is the main metric**: it does not depend on a decision threshold.

### Motion only (232 IMU features)

| Task | Model | AUC | Balanced accuracy (threshold 0.5) | Sensitivity | Specificity |
|---|---|---|---|---|---|
| PD vs HC (355 people) | **1D-CNN on raw signals (GPU)** | **0.903** | 0.779 | 0.798 | 0.760 |
| | Random Forest (features) | 0.878 ± 0.053 | 0.649 ± 0.044 | 0.973 | 0.324 |
| | XGBoost (features) | 0.868 ± 0.048 | 0.696 ± 0.045 | 0.966 | 0.427 |
| | HistGradientBoosting | 0.860 ± 0.056 | 0.723 ± 0.062 | 0.913 | 0.532 |
| | Logistic Regression | 0.845 ± 0.047 | 0.756 ± 0.060 | 0.823 | 0.688 |
| | Age only (baseline) | 0.562 ± 0.073 | 0.566 | | |
| PD vs DD (390 people) | **1D-CNN on raw signals (GPU)** | **0.744** | 0.645 | 0.841 | 0.448 |
| | Random Forest (features) | 0.726 ± 0.046 | 0.605 ± 0.039 | 0.945 | 0.266 |
| | XGBoost (features) | 0.696 ± 0.042 | 0.607 ± 0.049 | 0.899 | 0.316 |
| | Logistic Regression | 0.672 ± 0.049 | 0.609 ± 0.039 | 0.717 | 0.500 |
| | Age only (baseline) | 0.577 ± 0.069 | 0.570 | | |

(1D-CNN: one 5-fold run, mean over folds.)

PADS paper, smartwatch only (balanced accuracy): 0.790 PD vs HC, 0.692 PD vs DD.

**The threshold lesson.** With 276 PD vs 79 HC, tree models push most probabilities above 0.5, so at a
fixed 0.5 cut-off Random Forest calls almost everyone PD (specificity 0.32) even though its ranking (AUC
0.878) is good. On a different scikit-learn version the same RF gave balanced accuracy 0.751 with the same
AUC. Balanced accuracy at a fixed threshold is fragile; AUC is stable. The fix is choosing the threshold on
validation data (or calibrating probabilities), which is the next step.

### What the motion model uses

| Task | Top features | Most important task group | Clinical meaning |
|---|---|---|---|
| PD vs HC | rest-tremor band (3.5 to 7.5 Hz) power **during postural tasks**, rest-task spectral entropy | postural (38%), then rest (26%) | Matches PD's "re-emergent tremor": rest tremor that returns after the arm is held up |
| PD vs DD | essential-tremor band (7.5 to 12 Hz) power during postural tasks, spectral entropy, peakiness | postural (35%) | Exactly how clinicians separate essential tremor from PD |

Method: mean |SHAP| (TreeExplainer). Asymmetry carries about 22% of the importance. Caveat: with 232
correlated features, the rank of individual features moves between folds (Spearman 0.33 for the top 30),
although the top feature is first in almost every fold. Group-level shares (task, side) are more
trustworthy than any single feature's rank.

### What the 1D-CNN uses (Integrated Gradients)

Integrated Gradients on raw gyroscope windows (`results/imu_cnn/<task>/ig_attribution_spectrum.png`):
for PD vs HC the attribution spectrum is concentrated between about 4 and 10 Hz with its peak near 7 Hz,
while the raw input's power is mostly below 2 Hz (voluntary movement). So the network attends to the
tremor range, not to the large slow movements. For PD vs DD attributions are spread more evenly over
2 to 8 Hz. By task group, kinetic tasks carry the largest attributions, then postural.

### Fusion: motion + questionnaire

| Task | Motion only | Questionnaire only | **Fused** | Learned weights (motion / questionnaire) | PADS paper (stacked) |
|---|---|---|---|---|---|
| PD vs HC, balanced accuracy | 0.670 | 0.890 | **0.896** (AUC 0.964) | 0.28 / 0.72 | 0.912 |
| PD vs DD, balanced accuracy | 0.616 | 0.690 | **0.691** (AUC 0.795) | 0.60 / 0.40 | 0.724 |

Fusion matches or beats both single modalities on both tasks (AUC 0.964 vs 0.943 questionnaire-only for
PD vs HC; 0.795 vs 0.752 for PD vs DD). The learned weights are informative on their own: for PD vs
healthy the questionnaire dominates, but for PD vs look-alike diseases motion gets the larger weight,
because non-motor symptoms are shared across those diseases while tremor frequency and context differ.
The notebook also plots, for each person, how much each modality pushed their result.

### PPG heart rate vs ECG reference (PPG-DaLiA, 15 people)

| Method | Mean absolute error |
|---|---|
| Spectral peak only | 17.58 bpm |
| + tracking (HR can't jump 40 bpm in 2 s) | 16.34 bpm |
| + accelerometer motion-artifact suppression | **14.42 bpm** |

For reference, the dataset authors report 15.56 bpm (SpaMa), 11.06 bpm (SpaMaPlus) and 7.65 bpm (CNN
ensemble). By activity: sitting 2.8, working 6.6, driving 10.4, walking 23.4, stairs 34.4 bpm. Heart rate
from detected beats matches the ECG within 1.5 bpm while sitting. Signal-quality index (|skewness|):
0.60 sitting vs 0.36 walking.

**Two bugs found by testing on real data (both fixed):**
1. The PPG-DaLiA accelerometer is stored in g, but the code assumed raw 1/64 g units, so the motion gate
   never opened and "+ accelerometer" equalled "+ tracking". The unit is now detected automatically.
2. The Empatica sensor stores the pulse upside down, so clean pulses had negative skewness. The quality
   index now uses the size of the skewness.

HRV caveat: PPG-derived RMSSD (median ~125 ms sitting) is higher than ECG-based values would be, because
64 Hz PPG times beats less precisely and pulse arrival time varies.

## 5. Limitations

- PADS is single-centre and cross-sectional: no external validation and no severity labels.
- Motion and questionnaire are fused; speech + IMU + PPG fusion needs a cohort that has all three, which is
  what the I-DAPT project collects.
- PPG is validated on 15 healthy people, not PD patients; tremor will corrupt PPG further.
- The 1D-CNN was run once (5 folds); repeated seeds would give a fairer comparison with the feature models.

**Next steps:** tune the decision threshold for balanced sensitivity/specificity; repeat the CNN over
several seeds and add it to the fusion; replace spectral
HR with a learned model (deep PPG); add speech once paired data exists.

## 6. How to run

```bash
pip install -r requirements.txt jupyter
jupyter notebook notebooks/02_wearable_walkthrough.ipynb       # everything, explained

# or step by step
python scripts/01_imu_features_baseline.py --pads-root data/pads --label-mode pd_vs_hc --model rf
python scripts/01_imu_features_baseline.py --pads-root data/pads --label-mode pd_vs_dd --model rf
python scripts/02_imu_cnn_ig.py --pads-root data/pads --label-mode pd_vs_hc     # needs torch
python scripts/03_ppg_hr_hrv.py --dalia-root data/dalia/PPG_FieldStudy
python scripts/04_fusion.py --pads-root data/pads
python tests/test_signal_processing.py
```

## 7. Files

```
notebooks/02_wearable_walkthrough.ipynb   whole project on real data, with explanations and outputs
src/imu_data.py      PADS loader, task groups, label modes, windows, questionnaire
src/imu_features.py  window features (PC1 spectra, tremor bands, jerk), person-level matrix
src/models_dl.py     1D-CNN, rotation augmentation, Integrated Gradients from scratch
src/ppg.py           heart rate with motion suppression, beats, HRV, signal quality
src/fusion.py        late fusion, weight fitting, per-person modality contributions
src/pipeline.py      cached feature building
src/evaluate.py, src/explain.py   models, metrics, importance by task and side
scripts/00-04        data shrinking and command-line versions of each step
tests/               PC1 keeps tremor frequency, ET band, HRV on a known rhythm, fusion with missing data
```

## 8. References

- Varghese J. et al. (2024). Machine learning in the Parkinson's disease smartwatch (PADS) dataset.
  npj Parkinson's Disease.
- Reiss A. et al. (2019). Deep PPG: large-scale heart rate estimation with convolutional neural networks.
  Sensors 19(14):3079.
- Zhang Z. et al. (2015). TROIKA: spectral motion-artifact removal for wrist PPG.
- Elgendi M. (2016). Optimal signal quality index for photoplethysmogram signals.
- Sundararajan M. et al. (2017). Axiomatic attribution for deep networks (Integrated Gradients).
- Lundberg S. & Lee S.-I. (2017). A unified approach to interpreting model predictions (SHAP).
