# PROJECT MEMORY — FoG-STAR Hybrid 1D-CNN + CFS + Weighted SVM-RBF

Last updated: 2026-12-11
Repository: `https://github.com/ntribap21/FOG_Signal_Analysis.git`
Current preparation version: `fogstar-hybrid-prep-0.5.0`
Current dataset audit version: `fogstar-dataset-audit-0.2.0`
Current feature extractor version: `fogstar-feature-extractor-0.3.0`
Current flatline audit version: `sensor-flatline-audit-0.2.0`
Current sensor mask builder version: `sensor-valid-mask-0.2.1`
Current temporal QA version: `sensor-temporal-qa-0.1.2`
Current frozen dataset version: `fogstar-sensor-quality-dataset-v1.0.2`
Current trainer version: `fogstar-hybrid-trainer-0.1.2`

---

## 1. Repository Layout & Synchronization Status

- **Directory Structure (3-tier clean layout):**
  - `root/`: Shared signal processing & UI modules (`signal_processing.py`, `feature_registry.py`, `cwt_features.py`, `data_prepare.py`, `main.py`, `app_compare.py`, `pytest.ini`, `.gitignore`).
  - `daphnet/`: Legacy Daphnet pipeline (`train_fog.py`, `shap_fog.py`, `test_cwt.py`, `test_features.py`).
  - `fogstar_hybrid/`: Active FoG-STAR Hybrid pipeline (`fogstar_hybrid.py`, `prepare_fogstar_batch.py`, `fogstar_feature_extractor.py`, `audit_fogstar_dataset.py`, `audit_sensor_flatline.py`, `audit_back_sensor.py`, `sensor_valid_mask.py`, `audit_sensor_temporal_overlap.py`, `freeze_sensor_quality_dataset.py`, `preflight_fog_hybrid_loso.py`, `train_fog_hybrid.py`, and full `test_*.py` suite).
- **Local Runtime Artifacts (git-ignored):**
  - `data/`: `fogstar_sensor_quality_dataset_v1_0_2.npz` (`SHA-256: 0635ac587226ec90f73aa9c996796231d8b6fd299e40a0ac686dd24c4f415020`).
  - `reports/`: Experiment outputs (`train_fog_hybrid_loso_v0_1_1`, `train_fog_hybrid_loso_v0_1_2`, `ablation_E4_*`, `ablation_E6_*`, `ablation_E8_*`, `back_sensor_audit_v0_1_0`).
- **Workstation Environment:** Windows `.venv` with Python 3.12.10, PyTorch `2.6.0+cu124` (NVIDIA GeForce RTX 4080 Laptop GPU), `scikit-learn 1.9.1`, `PyWavelets 1.8.0`, `pytest 9.2.0`.
- **Unit Test Coverage:** All unit tests passing, including numerical DWT/CWT quadrature & Parseval validation at 60 Hz & 64 Hz (`test_wavelet_numerical_validation.py`, `test_cwt.py`), flatline audit separation (`test_audit_sensor_flatline.py`), back sensor audit (`test_audit_back_sensor.py`), and 3-position 18-channel trainer loader support.

---

## 2. Completed Pipeline Stages & Verified Artifacts

### Stage 1 — Data Cleaning, Feature Extraction & Frozen Dataset (`v1.0.2`)
- **Raw Dataset:** 31 CSV recordings across 22 subjects (`S01`–`S22`), 106 recording groups, `329,027` samples at 60 Hz (`64,327` FOG; `264,700` Non-FOG).
- **Unit Normalization & Filtering:** `_mg` columns scaled by `0.001` (`g` for Acc, `deg/s` for Gyro). Gaps `<= 0.10s` linearly interpolated; gaps `> 0.10s` split into independent segments. Zero-phase 4th-order Butterworth SOS filters (`X_activity`: low-pass `<= 20 Hz`; `X_fog`: band-pass `0.5–20 Hz`).
- **Windowing & Labels:** 2.0s windows (120 samples), 50% overlap (1.0s step) -> `5,326` windows (`1,159` FOG at `FOG_Ratio >= 0.25`, `4,167` Non-FOG, `101` sample-level GT FOG episodes). `Activity = 0` preserved as Unknown (`5,241` primary supervised `>= 0.80`, `6` partial `0.50–0.80`, `6` low, `73` unknown).
- **Handcrafted Features (`944` columns):** `816` per-axis (`68` features $\times$ `12` channels; D5 excluded at `N=120/db4`) + `128` window-level. Schema CSV DWT unit notes corrected (`g^2`, `(deg/s)^2`, `dimensionless`, `bits`).
- **Sensor Quality Mask (`v1.0.2`):** `5,026` sensor-valid windows (`4,853 A0_NORMAL` + `173 A1_PHYSIOLOGICAL_STILLNESS`; `1,132` FOG / `3,894` Non-FOG), `299 A2_SENSOR_FAILURE` (`27` FOG / `272` Non-FOG), `1 A3_UNCERTAIN` (`S06`, Non-FOG). Event-level breakdown: `95` clean episodes, `6` fully-A2 unassessable episodes (`IDs: 38, 39, 68, 69, 70, 71`).
- **Back Sensor Audit (`v0.1.0`):** Audited all 31 raw CSVs for 6 `back_*` channels (`8 PASS_BASIC_SCHEMA`, `23 REVIEW_SIGNAL_QUALITY` with `23 TIMESTAMP_GAPS` and `35 LONG_EXACT_CONSTANT_RUN_REVIEW`). `train_fog_hybrid.py` unlocked to accept both 12-channel (`944` features) and 18-channel (`1,434` features, including `ATER` and `APA`) frozen datasets.

### Stage 2–6 — Nested 22-Fold LOSO Training & Evaluation Results (`v0.1.1` & `v0.1.2`)

| Run / Configuration | Eval Windows | Pooled Sens (%) | Pooled Spec (%) | Pooled GM (%) | Pooled F1 | Macro AUC (16 BN) | Episode Sens (%) *(95 clean)* | Episode Prec (%) | False Ep/h |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Old Pipeline Benchmark** (`fog_star_ankle_cfs55_exact.zip`, `FOG_Ratio>=50%`, `Med5`) | 5,326 | 85.55 | 78.02 | 81.70 | 0.6242 | 0.8588 | N/A | N/A | N/A |
| **Hybrid Baseline `v0.1.1`** (`CFS 35–55`, `Thr=0.0`, no median filter) | 5,026 | 78.53 | 76.68 | 77.60 | 0.6070 | 0.8419 | **94.74** (`90/95`) | 20.32 | 252.85 |
| **Hybrid `v0.1.2` (Default Grid)** (`C: 0.001..100`, norm-margin `Thr`, `Med 1,3,5`) | 5,026 | **82.42** | 74.42 | **78.32** | 0.6096 | 0.8329 | 74.74 (`71/95`) | **31.84** | **108.87** |
| **Ablation `E4 v0.1.1`** (Handcrafted-only, `alpha=0`, `Thr=0.0`) | 5,026 | 79.33 | 76.94 | 78.12 | 0.6134 | 0.8381 | 94.74 (`90/95`) | 20.93 | 243.53 |
| **Ablation `E6 v0.1.1`** (No CFS `k=944` + `P_activity`, `Thr=0.0`) | 5,026 | 78.18 | 80.30 | **79.23** | **0.6358** | **0.8672** | 90.53 (`86/95`) | 22.93 | 207.00 |
| **Ablation `E8 v0.1.1`** (Unweighted SVM `class_weight=none`, `Thr=0.0`) | 5,026 | 40.55 | 92.17 | 61.13 | 0.4842 | 0.7775 | 82.11 (`78/95`) | 22.61 | 191.25 |

---

## 3. Remaining Pipeline Items & Next Commands

### Remaining Research Deliverables
1. **Matched-Benchmark `v0.1.2` Runs (`CFS-55 + Med5` with fine normalized threshold grid):** Compare `Hybrid` vs `E4 (alpha=0)` directly under identical hyperparameters to `fog_star_ankle_cfs55_exact.zip`.
2. **Remaining Ablations (`E1–E3`, `E5`, `E11–E13`):**
   - `E1–E3`: Single-ankle (`AnkleL`, `AnkleR`) and bilateral Gyroscope baselines.
   - `E5`: Standalone 1D-CNN Activity/FOG baseline.
   - `E11–E13`: `FOG_Ratio` (`50%`, `75%`), `Activity_Coverage` (`Partial >= 0.50`), `Gap = 0.25s`, and `Linear Detrend`.
3. **Evaluation & Deployment Extensions:**
   - Add subject-wise 95% Confidence Intervals and `Unknown Activity` stratum reporting in Stage 6.
   - Implement Stage 5B causal real-time filtering, hysteresis, consecutive-positive confirmation, and latency benchmarking.
   - Optionally freeze 3-position (`AnkleL + AnkleR + Back`, 18 channels, 1,434 features) dataset `v2.0.0` to evaluate trunk-sensor gain (`ATER` + `APA`).

### Exact Execution Commands (PowerShell on GPU Workstation)
```powershell
# 1. Run Matched-Benchmark Hybrid v0.1.2 (CFS-55 + Med5 + fine threshold grid)
python .\fogstar_hybrid\train_fog_hybrid.py `
  --dataset ".\data\fogstar_sensor_quality_dataset_v1_0_2.npz" `
  --output ".\reports\train_fog_hybrid_matched_bench_v0_1_2" `
  --k-grid "55" `
  --alpha-grid "0,0.5,1" `
  --c-grid "0.05,0.1,0.3,1,10,100" `
  --gamma-grid "scale,0.005,0.01,0.03,0.1" `
  --class-weight-grid "balanced" `
  --threshold-grid="-0.6,-0.5,-0.45,-0.4,-0.35,-0.3,-0.25,-0.2,-0.15,-0.1,-0.05,0,0.05,0.1,0.2" `
  --median-filter-grid "5" `
  --device cuda

# 2. Run Matched-Benchmark E4 v0.1.2 (Handcrafted-only alpha=0)
python .\fogstar_hybrid\train_fog_hybrid.py `
  --dataset ".\data\fogstar_sensor_quality_dataset_v1_0_2.npz" `
  --output ".\reports\ablation_E4_matched_bench_v0_1_2" `
  --k-grid "55" `
  --alpha-grid "0" `
  --c-grid "0.05,0.1,0.3,1,10,100" `
  --gamma-grid "scale,0.005,0.01,0.03,0.1" `
  --class-weight-grid "balanced" `
  --threshold-grid="-0.6,-0.5,-0.45,-0.4,-0.35,-0.3,-0.25,-0.2,-0.15,-0.1,-0.05,0,0.05,0.1,0.2" `
  --median-filter-grid "5" `
  --device cuda