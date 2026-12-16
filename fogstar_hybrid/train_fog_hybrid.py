#!/usr/bin/env python3
"""Nested subject-wise LOSO trainer for the FoG-STAR Hybrid CNN + CFS + SVM-RBF.

Input: immutable frozen dataset produced by freeze_sensor_quality_dataset.py.

Protocol implemented in v0.1.1:
- Outer evaluation: leave one subject out (LOSO).
- Inner tuning: StratifiedGroupKFold by subject.
- Activity branch: 1D-CNN trained only on sensor-valid windows with primary
  Activity supervision. Soft seven-class targets and activity_loss_weight are
  used; output is seven predicted class probabilities.
- Stacking: subject-wise cross-fitted Activity probabilities for every outer-
  training window. Inner validation probabilities come from a CNN trained on
  the complete inner-training subjects. Outer-test probabilities come from a
  CNN trained on all outer-training subjects.
- FOG branch: fold-local median imputation, StandardScaler and CFS selection.
- Fusion: [CFS(handcrafted features), alpha * P(Activity)].
- Classifier: weighted SVM-RBF. C, gamma, normalized decision threshold and
  segment-wise median-filter size are selected inside inner subject-wise CV.
- Decision scores are normalized by a training-only robust scale before applying
  a threshold; this is score normalization, not probability calibration.
- Median filtering is applied independently inside each continuous
  subject/recording/segment sequence and never bridges a time gap.
- A2/A3 are retained in predictions/availability reports but never used to fit
  CNN, imputer, scaler, CFS or SVM.

This is an offline research trainer. The zero-phase signal preparation used by
fogstar_hybrid.py is not causal and this script does not claim real-time
performance. See TRAIN_FOG_HYBRID_v0_1_2.md for protocol, assumptions and limits.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import joblib
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
import sklearn
import torch
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter as scipy_median_filter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

TRAINER_VERSION = "fogstar-hybrid-trainer-0.1.3"
SUPPORTED_DATASET_VERSION = "fogstar-sensor-quality-dataset-v1.0.2"
SUPPORTED_DATASET_VERSION_3POS = "fogstar-sensor-quality-dataset-3pos-v2.1.0"
SUPPORTED_DATASET_VERSIONS_3POS = (
    "fogstar-sensor-quality-dataset-3pos-v2.0.0",
    "fogstar-sensor-quality-dataset-3pos-v2.1.0",
)
CANONICAL_FROZEN_SHA256 = "0635ac587226ec90f73aa9c996796231d8b6fd299e40a0ac686dd24c4f415020"

try:
    from fogstar_sensor_schema import get_channels as _get_schema_channels
    CHANNELS_2POS = _get_schema_channels("2pos")
    CHANNELS_3POS = _get_schema_channels("3pos")
except ImportError:
    CHANNELS_2POS = (
        "ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z",
        "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z",
        "ankleR_acc_x", "ankleR_acc_y", "ankleR_acc_z",
        "ankleR_gyro_x", "ankleR_gyro_y", "ankleR_gyro_z",
    )
    CHANNELS_3POS = CHANNELS_2POS + (
        "back_acc_x", "back_acc_y", "back_acc_z",
        "back_gyro_x", "back_gyro_y", "back_gyro_z",
    )

ACTIVITY_NAMES = [
    "Walking", "Sit", "Stand", "Sit-to-Stand", "Stand-to-Sit", "Turn Right", "Turn Left"
]
ACTIVITY_GROUPS = {
    "Walking": (1,),
    "Static": (2, 3),
    "Transitions": (4, 5),
    "Turning": (6, 7),
}


@dataclass(frozen=True)
class CNNConfig:
    epochs: int = 25
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.25
    seed: int = 42
    device: str = "auto"
    subject_balanced_loss: bool = True


@dataclass(frozen=True)
class TrainerConfig:
    inner_folds: int = 3
    oof_cnn_folds: int = 3
    seed: int = 42
    c_grid: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    gamma_grid: tuple[str | float, ...] = ("scale", "auto", 0.001, 0.01, 0.1)
    class_weight_grid: tuple[str, ...] = ("balanced", "none", "custom")
    alpha_grid: tuple[float, ...] = (0.0, 0.5, 1.0)
    k_grid: tuple[int, ...] = (35, 45, 55)
    margin_threshold_grid: tuple[float, ...] = (-0.5, -0.25, -0.15, 0.0, 0.15, 0.25, 0.5)
    prob_threshold_grid: tuple[float, ...] = (0.3, 0.4, 0.5, 0.6, 0.7)
    threshold_grid: tuple[float, ...] | None = None
    median_filter_grid: tuple[int, ...] = (1, 3, 5, 7)
    custom_fog_weight_ratio: float = 2.0
    svm_cache_size_mb: float = 1024.0
    step_fallback_sec: float = 1.0
    event_iou_thresholds: tuple[float, ...] = (0.1, 0.25, 0.5)
    normalize_fusion_blocks: bool = True
    calibration_mode: str = "auto"
    oof_calibration_folds: int = 3
    causal_smooth_window: int = 3
    hysteresis_margin: float = 0.15
    causal_confirm_windows: int = 2


class ActivityCNN(nn.Module):
    """Compact 1D-CNN for seven-way soft Activity targets."""

    def __init__(self, in_channels: int = 12, n_classes: int = 7, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scalar_string(value: np.ndarray | Any) -> str:
    arr = np.asarray(value)
    if arr.size == 0:
        return ""
    return str(arr.reshape(-1)[0])


def load_frozen_dataset(
    path: str | Path, *, expected_dataset_version: str = SUPPORTED_DATASET_VERSION,
    expected_sha256: str | None = None, require_canonical_shape: bool = False,
) -> dict[str, Any]:
    """Load and fail-closed validate the frozen NPZ. No arrays are modified."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Frozen dataset not found: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = [
            "X_activity", "X_features", "feature_names", "y", "activity_target",
            "activity_supervision_mask", "activity_loss_weight", "sensor_valid_mask",
            "sensor_quality_class", "subject_id", "recording_id", "segment_id",
            "window_start_s", "window_end_s_exclusive", "window_available_time_s",
            "window_index", "channel_names", "frozen_manifest_json", "sample_subject_id", "sample_recording_id",
            "sample_segment_id", "sample_time_s", "sample_fog_label", "sample_activity_label", "sample_fog_severity",
        ]
        missing = [key for key in required if key not in z.files]
        if missing:
            raise ValueError(f"Frozen NPZ thiếu các mảng bắt buộc: {missing}")
        data = {key: np.asarray(z[key]) for key in z.files}

    manifest_text = _scalar_string(data["frozen_manifest_json"])
    try:
        frozen_manifest = json.loads(manifest_text)
    except json.JSONDecodeError as exc:
        raise ValueError("frozen_manifest_json không phải JSON hợp lệ.") from exc

    dataset_version = _scalar_string(data.get("dataset_version", np.asarray("")))
    manifest_version = str(frozen_manifest.get("dataset_version", ""))
    if manifest_version and manifest_version != dataset_version:
        raise ValueError("dataset_version trong NPZ không khớp frozen_manifest_json.")
    alignment = frozen_manifest.get("alignment_verification", {})
    if alignment.get("status") != "PASS":
        raise ValueError("Frozen manifest không có alignment_verification.status == PASS.")
    integrity = frozen_manifest.get("dimensions_and_integrity", {})
    episode_audit = frozen_manifest.get("ground_truth_episode_audit")
    if not isinstance(episode_audit, dict):
        raise ValueError(
            "Frozen v1.0.2 manifest thiếu ground_truth_episode_audit; "
            "không thể bật đánh giá Event-level an toàn. Hãy freeze lại với --ground-truth-events-csv."
        )
    if integrity.get("imputer_scaler_cfs_fitted") is not False:
        raise ValueError("Frozen manifest phải xác nhận imputer_scaler_cfs_fitted=false.")
    if expected_dataset_version:
        if expected_dataset_version == SUPPORTED_DATASET_VERSION:
            allowed_versions = {SUPPORTED_DATASET_VERSION, "fogstar-sensor-quality-dataset-2pos-matched-v2.1.0", *SUPPORTED_DATASET_VERSIONS_3POS}
            if dataset_version not in allowed_versions:
                raise ValueError(
                    f"Dataset version không khớp: cần một trong {sorted(allowed_versions)}, nhận {dataset_version!r}."
                )
        elif expected_dataset_version in SUPPORTED_DATASET_VERSIONS_3POS:
            if dataset_version not in SUPPORTED_DATASET_VERSIONS_3POS:
                raise ValueError(
                    f"Dataset version không khớp: cần một trong {list(SUPPORTED_DATASET_VERSIONS_3POS)}, nhận {dataset_version!r}."
                )
        elif dataset_version != expected_dataset_version:
            raise ValueError(
                f"Dataset version không khớp: cần {expected_dataset_version!r}, nhận {dataset_version!r}."
            )

    X_activity = np.asarray(data["X_activity"], dtype=np.float32)
    X_features = np.asarray(data["X_features"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int8).reshape(-1)
    activity_target = np.asarray(data["activity_target"], dtype=np.float32)
    sensor_valid = np.asarray(data["sensor_valid_mask"], dtype=bool).reshape(-1)
    activity_supervision = np.asarray(data["activity_supervision_mask"], dtype=bool).reshape(-1)
    activity_weight = np.asarray(data["activity_loss_weight"], dtype=np.float32).reshape(-1)
    subjects = np.asarray(data["subject_id"], dtype=str).reshape(-1)
    n = len(y)

    is_3pos = (dataset_version in SUPPORTED_DATASET_VERSIONS_3POS) or (
        X_activity.ndim == 3 and X_activity.shape[2] == 18
    )
    expected_n_channels = 18 if is_3pos else 12
    expected_n_features = 1434 if is_3pos else 944
    expected_channels = np.asarray(CHANNELS_3POS if is_3pos else CHANNELS_2POS, dtype=str)

    is_canonical_2pos = ((dataset_version == SUPPORTED_DATASET_VERSION)) and (dataset_version != "fogstar-sensor-quality-dataset-2pos-matched-v2.1.0")
    if require_canonical_shape and is_canonical_2pos:
        expected_subjects = {f"S{i:02d}" for i in range(1, 23)}
        actual_subjects = set(subjects.tolist())
        if (
            n != 5326
            or X_features.shape != (5326, expected_n_features)
            or X_activity.shape != (5326, 120, expected_n_channels)
            or activity_target.shape != (5326, 7)
        ):
            raise ValueError(
                f"Canonical {dataset_version} phải có X_activity (5326,120,{expected_n_channels}), "
                f"X_features (5326,{expected_n_features}), activity_target (5326,7) và 5.326 windows."
            )
        if actual_subjects != expected_subjects:
            raise ValueError(
                f"Canonical {dataset_version} phải có đủ S01-S22; nhận {sorted(actual_subjects)}."
            )
        expected_zero_fog = {"S06", "S07", "S08", "S10", "S14", "S18"}
        actual_zero_fog = {sid for sid in expected_subjects if int(y[subjects == sid].sum()) == 0}
        if actual_zero_fog != expected_zero_fog:
            raise ValueError(
                f"Danh sách zero-FOG subjects không khớp canonical {dataset_version}: "
                f"{sorted(actual_zero_fog)}."
            )

    if X_activity.ndim != 3 or X_activity.shape[0] != n or X_activity.shape[1:] != (120, expected_n_channels):
        raise ValueError(f"X_activity phải có shape (N,120,{expected_n_channels}), nhận {X_activity.shape}.")
    if X_features.ndim != 2 or X_features.shape[0] != n:
        raise ValueError(f"X_features phải có shape (N,F), nhận {X_features.shape}.")
    feature_names = np.asarray(data["feature_names"], dtype=str).reshape(-1)
    if len(feature_names) != X_features.shape[1] or len(set(feature_names.tolist())) != len(feature_names):
        raise ValueError("feature_names không khớp số cột hoặc có tên trùng.")
    
    loaded_channels = np.asarray(data["channel_names"], dtype=str).reshape(-1)
    if not np.array_equal(loaded_channels, expected_channels):
        raise ValueError(
            f"channel_names/order không khớp {expected_n_channels} kênh canonical được CNN sử dụng: "
            f"{loaded_channels.tolist()}"
        )
    
    if activity_target.shape != (n, 7):
        raise ValueError(f"activity_target phải có shape (N,7), nhận {activity_target.shape}.")
    for name, arr in {
        "sensor_valid_mask": sensor_valid,
        "activity_supervision_mask": activity_supervision,
        "activity_loss_weight": activity_weight,
        "subject_id": subjects,
    }.items():
        if arr.shape != (n,):
            raise ValueError(f"{name} phải có shape ({n},), nhận {arr.shape}.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y chỉ được chứa 0/1.")
    if not np.isfinite(X_activity).all():
        raise ValueError("X_activity có NaN/Inf.")
    if np.isinf(X_features).any():
        raise ValueError("X_features có Inf; chỉ NaN được phép và sẽ impute fold-locally.")
    if not np.isfinite(activity_target).all() or (activity_target < -1e-6).any():
        raise ValueError("activity_target chứa giá trị không hợp lệ.")
    if not np.isfinite(activity_weight).all() or (activity_weight < 0).any():
        raise ValueError("activity_loss_weight chứa giá trị không hợp lệ.")

    qclass = np.asarray(data["sensor_quality_class"], dtype=str).reshape(-1)
    if qclass.shape != (n,):
        raise ValueError("sensor_quality_class không khớp số windows.")
    expected_valid = np.isin(qclass, ["A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS"])
    if not np.array_equal(sensor_valid, expected_valid):
        raise ValueError("sensor_valid_mask không nhất quán với sensor_quality_class.")
    if is_3pos and "full_3pos_valid_mask" in data:
        full_3pos_mask = np.asarray(data["full_3pos_valid_mask"], dtype=bool).reshape(-1)
        if not np.array_equal(sensor_valid, full_3pos_mask):
            raise ValueError("sensor_valid_mask trong 3pos NPZ không khớp full_3pos_valid_mask.")
    if (activity_supervision & (activity_target.sum(axis=1) <= 0)).any():
        raise ValueError("Có activity_supervision_mask=True nhưng activity_target là zero.")
    # Partial and low-coverage windows may also have normalized soft targets;
    # they are retained as metadata but excluded from the primary CNN loss.
    nonzero_targets = activity_target.sum(axis=1) > 0
    if nonzero_targets.any() and not np.allclose(
        activity_target[nonzero_targets].sum(axis=1), 1.0, atol=1e-4, rtol=0
    ):
        raise ValueError("Các hàng activity_target có nhãn phải được chuẩn hóa về tổng 1.")
    if "activity_partial_mask" in data and np.asarray(data["activity_partial_mask"]).reshape(-1).shape != (n,):
        raise ValueError("activity_partial_mask không khớp số windows.")
    supervised_rows = activity_supervision & sensor_valid
    if not sensor_valid.any():
        raise ValueError("Không có sensor-valid windows để huấn luyện.")
    if len(np.unique(subjects)) < 3:
        raise ValueError("Cần tối thiểu 3 subjects để nested Group CV.")

    # Metadata arrays used later must be one-dimensional and aligned.
    aligned_fields = [
        "recording_id", "segment_id", "window_index", "window_start_s",
        "window_end_s_exclusive", "window_available_time_s",
    ]
    for key in aligned_fields:
        arr = np.asarray(data[key]).reshape(-1)
        if arr.shape != (n,):
            raise ValueError(f"{key} không khớp N={n}.")
        data[key] = arr
    if len(np.unique(data["window_index"])) != n:
        raise ValueError("window_index có giá trị trùng trong frozen NPZ.")
    if not np.isfinite(data["window_start_s"].astype(float)).all() or not np.isfinite(data["window_end_s_exclusive"].astype(float)).all() or not np.isfinite(data["window_available_time_s"].astype(float)).all():
        raise ValueError("Window timestamps chứa NaN/Inf.")
    if (data["window_end_s_exclusive"].astype(float) <= data["window_start_s"].astype(float)).any():
        raise ValueError("Có window_end_s_exclusive <= window_start_s.")
    if (subjects == "").any() or (np.asarray(data["recording_id"]).astype(str) == "").any():
        raise ValueError("subject_id/recording_id có giá trị rỗng.")
    for key in ["session_id", "task_id", "window_id", "fog_ratio", "activity_coverage"]:
        if key in data and np.asarray(data[key]).shape[0] != n:
            raise ValueError(f"{key} không khớp N={n}.")

    # Sample-level annotations are needed for episode evaluation.
    sample_lengths = [len(np.asarray(data[k]).reshape(-1)) for k in (
        "sample_subject_id", "sample_recording_id", "sample_segment_id", "sample_time_s",
        "sample_fog_label", "sample_activity_label", "sample_fog_severity"
    )]
    if len(set(sample_lengths)) != 1:
        raise ValueError("Các mảng sample_* không cùng độ dài.")
    if not np.isfinite(np.asarray(data["sample_time_s"], dtype=float)).all():
        raise ValueError("sample_time_s chứa giá trị không hữu hạn.")

    dataset_sha256 = sha256_file(path)
    if expected_sha256 and dataset_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            f"Frozen NPZ SHA-256 không khớp bản đã chốt: expected={expected_sha256}, actual={dataset_sha256}. "
            "Không thay input; xác minh đúng artifact trước khi training."
        )

    # Cross-check key manifest counts/shapes against loaded arrays.
    manifest_dims = frozen_manifest.get("dimensions_and_integrity", {})
    expected_shape = manifest_dims.get("X_activity_shape")
    if expected_shape and list(X_activity.shape) != list(expected_shape):
        raise ValueError("X_activity shape không khớp dimensions_and_integrity trong manifest.")
    expected_feat_shape = manifest_dims.get("X_features_shape")
    if expected_feat_shape and list(X_features.shape) != list(expected_feat_shape):
        raise ValueError("X_features shape không khớp dimensions_and_integrity trong manifest.")
    nan_masks = {
        "feature_nan_total": np.ones(n, dtype=bool),
        "feature_nan_in_sensor_valid_windows": sensor_valid,
        "feature_nan_in_a2_windows": qclass == "A2_SENSOR_FAILURE",
        "feature_nan_in_a3_windows": qclass == "A3_UNCERTAIN",
        "feature_nan_in_sensor_invalid_windows": ~sensor_valid,
    }
    for key, row_mask in nan_masks.items():
        if key in manifest_dims:
            actual_nan = int(np.isnan(X_features[row_mask]).sum())
            if int(manifest_dims[key]) != actual_nan:
                raise ValueError(
                    f"{key} trong manifest không khớp X_features/mask: "
                    f"manifest={manifest_dims[key]}, actual={actual_nan}."
                )
    sensor_summary = frozen_manifest.get("sensor_quality_summary", {})
    if not sensor_summary:
        raise ValueError("Frozen manifest thiếu sensor_quality_summary.")
    if sensor_summary:
        if int(sensor_summary.get("n_windows_total", n)) != n:
            raise ValueError("n_windows_total trong manifest không khớp NPZ.")
        if int(sensor_summary.get("n_sensor_valid_windows", int(sensor_valid.sum()))) != int(sensor_valid.sum()):
            raise ValueError("n_sensor_valid_windows trong manifest không khớp sensor_valid_mask.")
        actual_a2 = int(np.sum(qclass == "A2_SENSOR_FAILURE"))
        actual_a3 = int(np.sum(qclass == "A3_UNCERTAIN"))
        if int(sensor_summary.get("n_a2_sensor_failure_windows", actual_a2)) != actual_a2:
            raise ValueError("n_a2_sensor_failure_windows trong manifest không khớp quality class.")
        if int(sensor_summary.get("n_a3_uncertain_windows", actual_a3)) != actual_a3:
            raise ValueError("n_a3_uncertain_windows trong manifest không khớp quality class.")
        
        is_canonical_2pos = (require_canonical_shape and (dataset_version == SUPPORTED_DATASET_VERSION)) and (dataset_version != "fogstar-sensor-quality-dataset-2pos-matched-v2.1.0")
        if dataset_version == "fogstar-sensor-quality-dataset-2pos-matched-v2.1.0":
            if (int(sensor_valid.sum())) != 4775 or (actual_a2) != 551 or (actual_a3) != 0:
                raise ValueError(
                    "Sensor quality counts không khớp 2pos-matched-v2.1.0: "
                    f"valid={int(sensor_valid.sum())}, A2={actual_a2}, A3={actual_a3}."
                )
        elif is_canonical_2pos and (int(sensor_valid.sum()), actual_a2, actual_a3) != (5026, 299, 1):
            raise ValueError(
                "Sensor quality counts không khớp frozen v1.0.2 đã chốt: "
                f"valid={int(sensor_valid.sum())}, A2={actual_a2}, A3={actual_a3}."
            )
        if is_canonical_2pos:
            expected_quality_counts = {
                "fog_windows_total": 1159,
                "nonfog_windows_total": 4167,
                "fog_windows_sensor_valid": 1132,
                "nonfog_windows_sensor_valid": 3894,
                "fog_windows_a2": 27,
                "nonfog_windows_a2": 272,
                "fog_windows_a3": 0,
                "nonfog_windows_a3": 1,
                "activity_supervised_and_sensor_valid": 4943,
            }
            for key, expected in expected_quality_counts.items():
                if int(sensor_summary.get(key, -1)) != expected:
                    raise ValueError(
                        f"Canonical sensor_quality_summary.{key} expected={expected}, "
                        f"actual={sensor_summary.get(key)}."
                    )
            if int(manifest_dims.get("feature_nan_total", -1)) != 77051:
                raise ValueError("Canonical v1.0.2 feature_nan_total không bằng 77.051.")
            if int(manifest_dims.get("feature_nan_in_sensor_valid_windows", -1)) != 3528:
                raise ValueError("Canonical v1.0.2 valid feature NaN không bằng 3.528.")
            if int(manifest_dims.get("feature_nan_in_a2_windows", -1)) != 73523:
                raise ValueError("Canonical v1.0.2 A2 feature NaN không bằng 73.523.")
            if int(manifest_dims.get("feature_nan_in_a3_windows", -1)) != 0:
                raise ValueError("Canonical v1.0.2 A3 feature NaN phải bằng 0.")
            if int(manifest_dims.get("feature_inf_total", -1)) != 0:
                raise ValueError("Canonical v1.0.2 feature_inf_total phải bằng 0.")

    data.update({
        "X_activity": X_activity,
        "X_features": X_features,
        "feature_names": feature_names,
        "y": y,
        "activity_target": activity_target,
        "sensor_valid_mask": sensor_valid,
        "activity_supervision_mask": activity_supervision,
        "activity_loss_weight": activity_weight,
        "sensor_quality_class": qclass,
        "subject_id": subjects,
        "frozen_manifest": frozen_manifest,
        "dataset_sha256": dataset_sha256,
        "dataset_path": str(path.resolve()),
    })

    # Independently reproduce the sample-derived episode count and sensor coverage
    # audit embedded by the freezer before allowing Event-level evaluation.
    derived_events = derive_ground_truth_events(data, fs=60.0)
    if len(derived_events) != int(episode_audit.get("n_ground_truth_episodes", len(derived_events))):
        raise ValueError(
            "Ground-truth episodes reconstructed from sample_* do not match "
            "ground_truth_episode_audit.n_ground_truth_episodes."
        )
    episode_counts = {
        "episodes_with_window_overlap": 0,
        "episodes_with_no_window_overlap": 0,
        "episodes_fully_in_a2": 0,
        "episodes_partially_in_a2": 0,
        "episodes_fully_sensor_invalid": 0,
        "episodes_partially_sensor_invalid": 0,
        "episodes_with_a3_uncertain": 0,
        "episodes_clean_sensor": 0,
    }
    for event in derived_events.to_dict(orient="records"):
        same = (
            (data["subject_id"] == event["subject_id"])
            & (data["recording_id"].astype(str) == event["recording_id"])
            & (data["segment_id"].astype(int) == int(event["segment_id"]))
        )
        overlap = same & (data["window_start_s"] < float(event["end_s"])) & (
            data["window_end_s_exclusive"] > float(event["start_s"])
        )
        idx = np.flatnonzero(overlap)
        if len(idx) == 0:
            episode_counts["episodes_with_no_window_overlap"] += 1
            continue
        episode_counts["episodes_with_window_overlap"] += 1
        a2 = qclass[idx] == "A2_SENSOR_FAILURE"
        a3 = qclass[idx] == "A3_UNCERTAIN"
        invalid = ~sensor_valid[idx]
        if a2.all():
            episode_counts["episodes_fully_in_a2"] += 1
        elif a2.any():
            episode_counts["episodes_partially_in_a2"] += 1
        if invalid.all():
            episode_counts["episodes_fully_sensor_invalid"] += 1
        elif invalid.any():
            episode_counts["episodes_partially_sensor_invalid"] += 1
        if a3.any():
            episode_counts["episodes_with_a3_uncertain"] += 1
        if sensor_valid[idx].all():
            episode_counts["episodes_clean_sensor"] += 1
    for key, actual in episode_counts.items():
        if key in episode_audit and int(episode_audit[key]) != int(actual):
            raise ValueError(
                f"Episode sensor-availability mismatch for {key}: "
                f"manifest={episode_audit[key]}, reconstructed={actual}."
            )
    if require_canonical_shape and (dataset_version == SUPPORTED_DATASET_VERSION) and len(derived_events) != 101:
        raise ValueError(f"Canonical dataset phải có 101 ground-truth episodes, nhận {len(derived_events)}.")
    if require_canonical_shape and (dataset_version == SUPPORTED_DATASET_VERSION):
        expected_episode_counts = {
            "n_ground_truth_episodes": 101,
            "episodes_with_window_overlap": 101,
            "episodes_with_no_window_overlap": 0,
            "episodes_fully_in_a2": 6,
            "episodes_partially_in_a2": 0,
            "episodes_fully_sensor_invalid": 6,
            "episodes_partially_sensor_invalid": 0,
            "episodes_with_a3_uncertain": 0,
            "episodes_clean_sensor": 95,
        }
        for key, expected in expected_episode_counts.items():
            actual = len(derived_events) if key == "n_ground_truth_episodes" else episode_counts[key]
            if int(actual) != expected:
                raise ValueError(
                    f"Canonical episode audit mismatch for {key}: expected={expected}, actual={actual}."
                )
        expected_affected_event_ids = {"38", "39", "68", "69", "70", "71"}
        affected = episode_audit.get("affected_episodes", [])
        actual_affected_event_ids = {str(item.get("event_id")) for item in affected}
        if actual_affected_event_ids != expected_affected_event_ids:
            raise ValueError(
                "Canonical affected episode IDs không khớp frozen audit: "
                f"{sorted(actual_affected_event_ids)}."
            )

    data["ground_truth_events"] = derived_events
    data["episode_sensor_availability_audit"] = episode_counts
    return data


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã chọn CUDA nhưng torch.cuda.is_available() là False.")
    return resolved


def fit_activity_cnn(
    X_activity: np.ndarray,
    activity_target: np.ndarray,
    activity_supervision_mask: np.ndarray,
    activity_loss_weight: np.ndarray,
    subject_ids: np.ndarray,
    train_indices: np.ndarray,
    *,
    config: CNNConfig,
    device: torch.device,
) -> tuple[ActivityCNN, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fit only on primary-supervised rows in train_indices; return model and channel norm."""
    train_indices = np.asarray(train_indices, dtype=int)
    local_supervised = activity_supervision_mask[train_indices]
    fit_indices = train_indices[local_supervised]
    if len(fit_indices) < 2:
        raise ValueError("Không đủ Activity-supervised & sensor-valid windows để fit CNN.")

    # Channel moments are learned only from supervised, sensor-valid windows of this fit partition.
    x_fit = X_activity[fit_indices].astype(np.float64, copy=False)
    mean = x_fit.mean(axis=(0, 1)).astype(np.float32)
    std = x_fit.std(axis=(0, 1)).astype(np.float32)
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0

    x_train = ((X_activity[fit_indices] - mean[None, None, :]) / std[None, None, :]).transpose(0, 2, 1)
    y_train = activity_target[fit_indices].astype(np.float32)
    base_weight = activity_loss_weight[fit_indices].astype(np.float32)
    if base_weight.sum() <= 0:
        base_weight = np.ones_like(base_weight)
    subject_weight_map: dict[str, float] = {}
    if bool(getattr(config, "subject_balanced_loss", True)):
        fit_subj = subject_ids[fit_indices]
        uniq_s, counts_s = np.unique(fit_subj, return_counts=True)
        inv_counts = {str(s): 1.0 / max(int(c), 1) for s, c in zip(uniq_s, counts_s)}
        subj_scale = np.asarray([inv_counts[str(s)] for s in fit_subj], dtype=np.float32)
        combined = base_weight * subj_scale
        mean_w = float(combined.mean()) if combined.size else 1.0
        sample_weight = (combined / mean_w).astype(np.float32) if mean_w > 0 else base_weight
        for s in uniq_s:
            s_str = str(s)
            subject_weight_map[s_str] = float(np.mean(sample_weight[fit_subj == s]))
    else:
        sample_weight = base_weight

    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
        torch.from_numpy(y_train),
        torch.from_numpy(sample_weight),
    )
    generator = torch.Generator()
    generator.manual_seed(int(config.seed))
    loader = DataLoader(
        dataset,
        batch_size=max(2, int(config.batch_size)),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=generator,
        pin_memory=(device.type == "cuda"),
    )

    seed_everything(config.seed)
    model = ActivityCNN(in_channels=int(X_activity.shape[2]), dropout=config.dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    losses: list[float] = []
    model.train()
    for epoch in range(int(config.epochs)):
        weighted_loss = 0.0
        weight_total = 0.0
        for xb, yb, wb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            wb = wb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            per_row = -(yb * torch.log_softmax(logits, dim=1)).sum(dim=1)
            loss = (per_row * wb).sum() / torch.clamp(wb.sum(), min=1e-8)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            weighted_loss += float((per_row.detach() * wb).sum().cpu())
            weight_total += float(wb.sum().cpu())
        losses.append(weighted_loss / max(weight_total, 1e-8))

    metadata = {
        "n_fit_windows": int(len(fit_indices)),
        "n_fit_subjects": int(len(np.unique(subject_ids[fit_indices]))),
        "subject_balanced_loss": bool(getattr(config, "subject_balanced_loss", True)),
        "subject_effective_mean_weights": subject_weight_map,
        "epochs": int(config.epochs),
        "final_training_loss": float(losses[-1]),
        "training_loss_history": losses,
        "channel_mean": mean.tolist(),
        "channel_std": std.tolist(),
    }
    return model, mean, std, metadata


def predict_activity_cnn(
    model: ActivityCNN,
    X_activity: np.ndarray,
    indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    indices = np.asarray(indices, dtype=int)
    if len(indices) == 0:
        return np.empty((0, 7), dtype=np.float32)
    x = ((X_activity[indices] - mean[None, None, :]) / std[None, None, :]).transpose(0, 2, 1)
    tensor = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    loader = DataLoader(TensorDataset(tensor), batch_size=batch_size, shuffle=False, num_workers=0)
    probabilities: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb.to(device))
            probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probabilities, axis=0).astype(np.float32)


def make_group_splits(
    indices: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    *,
    n_splits: int,
    seed: int,
    require_both_classes: bool = True,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return absolute-index subject-disjoint splits, stratified at window level."""
    indices = np.asarray(indices, dtype=int)
    groups = subject_ids[indices]
    n_groups = len(np.unique(groups))
    folds = min(int(n_splits), n_groups)
    if folds < 2:
        raise ValueError("Group CV cần ít nhất 2 subjects trong training partition.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        iterator = splitter.split(np.zeros(len(indices)), y[indices], groups=groups)
        for tr_rel, va_rel in iterator:
            tr_abs = indices[np.asarray(tr_rel, dtype=int)]
            va_abs = indices[np.asarray(va_rel, dtype=int)]
            if set(subject_ids[tr_abs]).intersection(set(subject_ids[va_abs])):
                raise RuntimeError("Subject leakage detected in Group CV split.")
            if require_both_classes and len(np.unique(y[tr_abs])) < 2:
                raise ValueError("Một inner-training partition chỉ có một lớp FOG.")
            splits.append((tr_abs, va_abs))
    except ValueError as exc:
        raise ValueError(f"Không tạo được StratifiedGroupKFold theo subject: {exc}") from exc
    if len(splits) != folds:
        raise RuntimeError(f"Tạo {len(splits)} folds, kỳ vọng {folds}.")
    return splits


def crossfit_activity_probabilities(
    data: dict[str, Any],
    indices: np.ndarray,
    *,
    n_splits: int,
    seed: int,
    cnn_config: CNNConfig,
    device: torch.device,
    log_prefix: str = "",
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Generate OOF Activity probabilities; no row is predicted by a CNN trained on its subject."""
    y = data["y"]
    subjects = data["subject_id"]
    splits = make_group_splits(indices, y, subjects, n_splits=n_splits, seed=seed, require_both_classes=False)
    output = np.full((len(indices), 7), np.nan, dtype=np.float32)
    global_to_local = {int(idx): pos for pos, idx in enumerate(indices.tolist())}
    fold_meta: list[dict[str, Any]] = []
    for fold_no, (fit_idx, pred_idx) in enumerate(splits, start=1):
        cfg = CNNConfig(**{**asdict(cnn_config), "seed": int(seed + fold_no * 101)})
        model, mean, std, fit_meta = fit_activity_cnn(
            data["X_activity"], data["activity_target"], data["activity_supervision_mask"],
            data["activity_loss_weight"], subjects, fit_idx, config=cfg, device=device,
        )
        probs = predict_activity_cnn(model, data["X_activity"], pred_idx, mean, std, device=device)
        local_positions = np.asarray([global_to_local[int(i)] for i in pred_idx], dtype=int)
        output[local_positions] = probs
        fold_meta.append({
            "fold": fold_no,
            "fit_subjects": sorted(np.unique(subjects[fit_idx]).tolist()),
            "oof_subjects": sorted(np.unique(subjects[pred_idx]).tolist()),
            **fit_meta,
        })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(
            f"{log_prefix}Activity OOF {fold_no}/{len(splits)}: "
            f"fit_subjects={len(np.unique(subjects[fit_idx]))}, "
            f"predict_subjects={len(np.unique(subjects[pred_idx]))}, "
            f"supervised_windows={fit_meta['n_fit_windows']}",
            flush=True,
        )
    if not np.isfinite(output).all():
        raise RuntimeError("OOF Activity probability còn NaN; có window chưa được predict đúng một lần.")
    if not np.allclose(output.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("OOF Activity probabilities không sum về 1.")
    return output, fold_meta


def fit_feature_transform(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    k_values: Sequence[int],
) -> tuple[SimpleImputer, StandardScaler, np.ndarray, dict[str, Any]]:
    imputer = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)
    x_imp = imputer.fit_transform(X_train)
    if not np.isfinite(x_imp).all():
        raise ValueError("Median imputer còn NaN/Inf; kiểm tra feature missingness trong fold.")
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_imp)
    max_k = max(int(k) for k in k_values)
    order = cfs_selection_order(x_scaled, y_train, max_features=max_k)
    if len(order) < min(int(k) for k in k_values):
        raise ValueError(
            f"CFS chỉ tìm được {len(order)} feature hợp lệ; nhỏ hơn k nhỏ nhất {min(k_values)}."
        )
    meta = {
        "n_input_features": int(X_train.shape[1]),
        "n_cfs_ordered_features": int(len(order)),
        "imputer_statistics": np.asarray(imputer.statistics_, dtype=float).tolist(),
        "scaler_mean": np.asarray(scaler.mean_, dtype=float).tolist(),
        "scaler_scale": np.asarray(scaler.scale_, dtype=float).tolist(),
    }
    return imputer, scaler, order, meta


def cfs_selection_order(X: np.ndarray, y: np.ndarray, *, max_features: int) -> np.ndarray:
    """Greedy CFS best-first order following the project's existing CFSSelector formula."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or len(y) != X.shape[0] or X.shape[1] == 0:
        raise ValueError("Invalid CFS X/y shape.")
    if not np.isfinite(X).all():
        raise ValueError("CFS input must be finite; fit the imputer first.")
    if len(np.unique(y)) != 2:
        raise ValueError("CFS fitting labels must contain both FOG and Non-FOG.")

    centered = X - X.mean(axis=0)
    norms = np.sqrt(np.sum(centered ** 2, axis=0))
    valid = norms > 1e-12
    if not valid.any():
        raise ValueError("No non-constant features remain for CFS.")
    x_norm = np.zeros_like(centered)
    x_norm[:, valid] = centered[:, valid] / norms[valid]
    y_centered = y - y.mean()
    y_norm = y_centered / max(np.sqrt(np.sum(y_centered ** 2)), 1e-12)
    r_cf = np.abs(x_norm.T @ y_norm)
    r_cf[~valid] = 0.0
    r_ff = np.abs(x_norm.T @ x_norm)
    np.fill_diagonal(r_ff, 0.0)

    limit = min(int(max_features), int(valid.sum()))
    remaining = set(np.flatnonzero(valid).tolist())
    selected: list[int] = []
    sum_rcf = 0.0
    sum_rff = 0.0
    for _ in range(limit):
        k = len(selected) + 1
        best_candidate = None
        best_merit = -1.0
        best_rff_sum = 0.0
        for candidate in remaining:
            cand_rcf = sum_rcf + r_cf[candidate]
            cand_rff = sum_rff + (float(np.sum(r_ff[candidate, selected])) if selected else 0.0)
            denom = math.sqrt(k + 2.0 * cand_rff)
            merit = cand_rcf / denom if denom > 1e-12 else 0.0
            if merit > best_merit:
                best_candidate = candidate
                best_merit = merit
                best_rff_sum = cand_rff
        if best_candidate is None:
            break
        selected.append(int(best_candidate))
        remaining.remove(best_candidate)
        sum_rcf += float(r_cf[best_candidate])
        sum_rff = best_rff_sum
    return np.asarray(selected, dtype=int)


def parse_float_grid(text: str, *, name: str) -> tuple[float, ...]:
    try:
        values = tuple(float(x.strip()) for x in text.split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} phải là các số phân tách bằng dấu phẩy.") from exc
    if not values or not all(np.isfinite(values) for values in values):
        raise argparse.ArgumentTypeError(f"{name} rỗng hoặc có giá trị không hữu hạn.")
    return values


def parse_gamma_grid(text: str) -> tuple[str | float, ...]:
    values: list[str | float] = []
    for raw in text.split(","):
        item = raw.strip()
        if not item:
            continue
        if item in {"scale", "auto"}:
            values.append(item)
        else:
            try:
                v = float(item)
            except ValueError as exc:
                raise argparse.ArgumentTypeError(f"gamma không hợp lệ: {item}") from exc
            if not np.isfinite(v) or v <= 0:
                raise argparse.ArgumentTypeError("gamma số phải >0 và hữu hạn.")
            values.append(v)
    if not values:
        raise argparse.ArgumentTypeError("gamma-grid không được rỗng.")
    return tuple(values)


def parse_class_weight_grid(text: str) -> tuple[str, ...]:
    values = tuple(x.strip().lower() for x in text.split(",") if x.strip())
    allowed = {"none", "balanced", "custom"}
    if not values or not set(values).issubset(allowed):
        raise argparse.ArgumentTypeError("class-weight-grid chỉ nhận none,balanced,custom.")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("class-weight-grid có lựa chọn trùng.")
    return values


def resolve_class_weight(name: str, custom_ratio: float) -> dict[int, float] | str | None:
    if name == "none":
        return None
    if name == "balanced":
        return "balanced"
    if name == "custom":
        if not np.isfinite(custom_ratio) or custom_ratio <= 0:
            raise ValueError("custom_fog_weight_ratio phải >0.")
        return {0: 1.0, 1: float(custom_ratio)}
    raise ValueError(f"Unknown class weight: {name}")


def robust_decision_score_scale(train_scores: np.ndarray) -> float:
    """Training-only robust scale for SVC margins; this is not calibration."""
    values = np.asarray(train_scores, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("Kh?ng th? scale SVM decision scores: training scores r?ng/kh?ng h?u h?n.")
    scale = float(np.median(np.abs(values)))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.median(np.abs(values - np.median(values))))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = float(np.std(values))
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return scale


def compute_fusion_block_scales(
    x_cfs_train: np.ndarray,
    p_act_train: np.ndarray,
    *,
    enabled: bool = True,
) -> tuple[float, float]:
    """Compute training-only RMS L2 block norms so X_CFS and P_activity contribute comparably."""
    if not enabled:
        return 1.0, 1.0
    x_c = np.asarray(x_cfs_train, dtype=np.float64)
    p_a = np.asarray(p_act_train, dtype=np.float64)
    cfs_rms = float(np.sqrt(np.mean(np.sum(x_c ** 2, axis=1)))) if x_c.size else 1.0
    act_rms = float(np.sqrt(np.mean(np.sum(p_a ** 2, axis=1)))) if p_a.size else 1.0
    if not np.isfinite(cfs_rms) or cfs_rms < 1e-8:
        cfs_rms = 1.0
    if not np.isfinite(act_rms) or act_rms < 1e-8:
        act_rms = 1.0
    return cfs_rms, act_rms


def build_fusion_matrix(
    x_cfs: np.ndarray,
    p_activity: np.ndarray,
    *,
    alpha: float,
    cfs_scale: float,
    activity_scale: float,
) -> np.ndarray:
    """Construct [X_CFS / cfs_scale, alpha * (P_activity / activity_scale)]."""
    x_norm = np.asarray(x_cfs, dtype=np.float64) / float(cfs_scale)
    if float(alpha) == 0.0:
        p_block = np.zeros_like(p_activity, dtype=np.float64)
    else:
        p_block = float(alpha) * (np.asarray(p_activity, dtype=np.float64) / float(activity_scale))
    return np.concatenate([x_norm, p_block], axis=1)


def crossfit_svm_oof_normalized_scores(
    data: dict[str, Any],
    train_indices: np.ndarray,
    p_activity_train: np.ndarray,
    *,
    k: int,
    alpha: float,
    c_val: float,
    gamma: str | float,
    class_weight_name: str,
    custom_fog_weight_ratio: float,
    svm_cache_size_mb: float,
    normalize_blocks: bool,
    n_splits: int,
    seed: int,
) -> np.ndarray | None:
    """Generate Group-aware OOF normalized SVM decision margins without in-sample leakage."""
    train_indices = np.asarray(train_indices, dtype=int)
    y_all = data["y"]
    subjects = data["subject_id"]
    splits = make_group_splits(
        train_indices, y_all, subjects, n_splits=n_splits, seed=seed, require_both_classes=False
    )
    oof_norm_scores = np.full(len(train_indices), np.nan, dtype=np.float64)
    global_to_local = {int(idx): pos for pos, idx in enumerate(train_indices.tolist())}

    for sub_tr_abs, sub_va_abs in splits:
        if len(np.unique(y_all[sub_tr_abs])) < 2:
            return None
        tr_local = np.asarray([global_to_local[int(i)] for i in sub_tr_abs], dtype=int)
        va_local = np.asarray([global_to_local[int(i)] for i in sub_va_abs], dtype=int)

        imp, scl, order, _ = fit_feature_transform(
            data["X_features"][sub_tr_abs], y_all[sub_tr_abs], k_values=(int(k),)
        )
        x_tr_imp = imp.transform(data["X_features"][sub_tr_abs])
        x_va_imp = imp.transform(data["X_features"][sub_va_abs])
        if not np.isfinite(x_tr_imp).all() or not np.isfinite(x_va_imp).all():
            raise ValueError("NaN/Inf sau median imputation trong OOF SVM calibration.")
        x_tr_s = scl.transform(x_tr_imp)
        x_va_s = scl.transform(x_va_imp)
        sel = np.sort(order[: int(k)])
        cfs_sc, act_sc = compute_fusion_block_scales(
            x_tr_s[:, sel], p_activity_train[tr_local], enabled=normalize_blocks
        )
        x_tr_fus = build_fusion_matrix(
            x_tr_s[:, sel], p_activity_train[tr_local], alpha=alpha, cfs_scale=cfs_sc, activity_scale=act_sc
        )
        x_va_fus = build_fusion_matrix(
            x_va_s[:, sel], p_activity_train[va_local], alpha=alpha, cfs_scale=cfs_sc, activity_scale=act_sc
        )
        sub_svm = SVC(
            kernel="rbf",
            C=float(c_val),
            gamma=gamma,
            class_weight=resolve_class_weight(class_weight_name, custom_fog_weight_ratio),
            cache_size=svm_cache_size_mb,
        )
        sub_svm.fit(x_tr_fus, y_all[sub_tr_abs])
        sub_scale = robust_decision_score_scale(sub_svm.decision_function(x_tr_fus))
        oof_norm_scores[va_local] = sub_svm.decision_function(x_va_fus).astype(float) / sub_scale

    if not np.isfinite(oof_norm_scores).all():
        return None
    return oof_norm_scores


def fit_group_oof_platt_calibrator(
    oof_norm_train_scores: np.ndarray | None,
    y_train: np.ndarray,
    norm_eval_scores: np.ndarray,
    y_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit 1D logistic calibrator strictly on Group-aware OOF SVM margins; fall back if unstable."""
    if oof_norm_train_scores is None:
        return {"stable": False, "reason": "insufficient_oof_calibration_splits", "calibrator": None, "coef": None, "intercept": None, "eval_probs": None}
    s_oof = np.asarray(oof_norm_train_scores, dtype=float).reshape(-1)
    y_tr = np.asarray(y_train, dtype=np.int8).reshape(-1)
    s_ev = np.asarray(norm_eval_scores, dtype=float).reshape(-1)
    if len(np.unique(y_tr)) < 2 or not np.isfinite(s_oof).all() or np.std(s_oof) < 1e-8:
        return {"stable": False, "reason": "degenerate_oof_scores_or_single_class", "calibrator": None, "coef": None, "intercept": None, "eval_probs": None}
    cal = LogisticRegression(solver="lbfgs", class_weight="balanced")
    cal.fit(s_oof.reshape(-1, 1), y_tr)
    slope = float(cal.coef_[0, 0])
    intercept = float(cal.intercept_[0])
    probs_oof = cal.predict_proba(s_oof.reshape(-1, 1))[:, 1]
    probs_ev = cal.predict_proba(s_ev.reshape(-1, 1))[:, 1] if len(s_ev) else np.empty(0, dtype=float)
    if not np.isfinite(slope) or slope <= 0.05 or float(np.ptp(probs_oof)) < 0.15:
        return {"stable": False, "reason": f"non_monotonic_or_flat_slope(coef={slope:.4f}, ptp={float(np.ptp(probs_oof)):.4f})", "calibrator": None, "coef": slope, "intercept": intercept, "eval_probs": None}
    if y_eval is not None and len(y_eval) > 0 and len(np.unique(y_eval)) == 2:
        from sklearn.metrics import log_loss as sk_log_loss
        prior = np.full(len(y_eval), float(np.mean(y_tr)), dtype=float)
        val_ll = float(sk_log_loss(y_eval, np.clip(probs_ev, 1e-6, 1.0 - 1e-6)))
        prior_ll = float(sk_log_loss(y_eval, np.clip(prior, 1e-6, 1.0 - 1e-6)))
        if val_ll > prior_ll * 1.05:
            return {"stable": False, "reason": f"val_logloss_worse_than_prior({val_ll:.4f}>{prior_ll:.4f})", "calibrator": None, "coef": slope, "intercept": intercept, "eval_probs": None}
    return {"stable": True, "reason": "stable_group_oof_platt", "calibrator": cal, "coef": slope, "intercept": intercept, "eval_probs": probs_ev}


def apply_segment_median_filter(
    predictions: np.ndarray,
    indices: np.ndarray,
    data: dict[str, Any],
    size: int,
    expected_step_sec: float = 1.0,
) -> np.ndarray:
    """Median-filter binary predictions within continuous subject/recording/segment runs.

    `indices` maps predictions to the frozen dataset rows. Sequences are sorted
    by window start and split at time gaps, so filtering never crosses subjects,
    recordings, segments, or missing/invalid-window gaps.
    """
    pred = np.asarray(predictions, dtype=np.int8).reshape(-1)
    idx = np.asarray(indices, dtype=int).reshape(-1)
    if pred.size != idx.size:
        raise ValueError("predictions và indices phải có cùng chiều dài.")
    if size < 1 or size % 2 == 0:
        raise ValueError("median_filter_size phải là số nguyên dương lẻ.")
    if size == 1 or pred.size <= 1:
        return pred.copy()

    rows = pd.DataFrame({
        "position": np.arange(len(idx), dtype=int),
        "subject": np.asarray(data["subject_id"])[idx].astype(str),
        "recording": np.asarray(data["recording_id"])[idx].astype(str),
        "segment": np.asarray(data["segment_id"])[idx].astype(int),
        "start": np.asarray(data["window_start_s"])[idx].astype(float),
    })
    out = pred.copy()
    for _, group in rows.groupby(["subject", "recording", "segment"], sort=False):
        group = group.sort_values("start", kind="stable")
        positions = group["position"].to_numpy(dtype=int)
        starts = group["start"].to_numpy(dtype=float)
        if len(positions) <= 1:
            continue
        deltas = np.diff(starts)
        positive = deltas[deltas > 1e-8]
        if positive.size == 0:
            continue
        # The smallest observed positive stride represents adjacent windows;
        # larger jumps indicate missing/invalid windows and split the sequence.
        observed_step = float(np.min(positive))
        nominal_step = min(observed_step, float(expected_step_sec)) if expected_step_sec > 0 else observed_step
        split_points = (np.flatnonzero(deltas > nominal_step * 1.5 + 1e-6) + 1).tolist()
        boundaries = [0, *split_points, len(positions)]
        for left, right in zip(boundaries[:-1], boundaries[1:]):
            run_pos = positions[left:right]
            if len(run_pos) <= 1:
                continue
            run = pred[run_pos]
            out[run_pos] = scipy_median_filter(run, size=size, mode="nearest").astype(np.int8)
    return out




def compute_offline_lookahead_delay_sec(median_filter_size: int, step_sec: float = 1.0) -> float:
    """Algorithmic look-ahead delay ((k - 1) // 2 * step_sec) for symmetric non-causal median filter."""
    k = int(median_filter_size)
    if k <= 1:
        return 0.0
    return float(((k - 1) // 2) * float(step_sec))


def apply_causal_realtime_postprocessing(
    decision_signal: np.ndarray,
    indices: np.ndarray,
    data: dict[str, Any],
    *,
    high_threshold: float,
    hysteresis_margin: float = 0.15,
    causal_smooth_window: int = 3,
    confirm_consecutive: int = 2,
    expected_step_sec: float = 1.0,
) -> np.ndarray:
    """Strictly causal real-time post-processing within continuous subject/recording/segment runs."""
    sig = np.asarray(decision_signal, dtype=float).reshape(-1)
    idx = np.asarray(indices, dtype=int).reshape(-1)
    if sig.size != idx.size:
        raise ValueError("decision_signal v? indices ph?i c? c?ng chi?u d?i.")
    out = np.zeros(sig.size, dtype=np.int8)
    if sig.size == 0:
        return out

    low_threshold = float(high_threshold) - max(0.0, float(hysteresis_margin))
    smooth_w = max(1, int(causal_smooth_window))
    req_consec = max(1, int(confirm_consecutive))

    rows = pd.DataFrame({
        "position": np.arange(len(idx), dtype=int),
        "subject": np.asarray(data["subject_id"])[idx].astype(str),
        "recording": np.asarray(data["recording_id"])[idx].astype(str),
        "segment": np.asarray(data["segment_id"])[idx].astype(int),
        "start": np.asarray(data["window_start_s"])[idx].astype(float),
    })

    for _, group in rows.groupby(["subject", "recording", "segment"], sort=False):
        group = group.sort_values("start", kind="stable")
        positions = group["position"].to_numpy(dtype=int)
        starts = group["start"].to_numpy(dtype=float)
        if len(positions) == 0:
            continue
        if len(positions) == 1:
            boundaries = [0, 1]
        else:
            deltas = np.diff(starts)
            positive = deltas[deltas > 1e-8]
            observed_step = float(np.min(positive)) if positive.size else float(expected_step_sec)
            nominal_step = min(observed_step, float(expected_step_sec)) if expected_step_sec > 0 else observed_step
            split_points = (np.flatnonzero(deltas > nominal_step * 1.5 + 1e-6) + 1).tolist()
            boundaries = [0, *split_points, len(positions)]

        for left, right in zip(boundaries[:-1], boundaries[1:]):
            run_pos = positions[left:right]
            run_sig = sig[run_pos]
            hyst_state = 0
            consec_count = 0
            for t in range(len(run_pos)):
                w_start = max(0, t - smooth_w + 1)
                causal_val = float(np.median(run_sig[w_start : t + 1]))
                if hyst_state == 0:
                    if causal_val > float(high_threshold):
                        hyst_state = 1
                else:
                    if causal_val <= low_threshold:
                        hyst_state = 0
                if hyst_state == 1:
                    consec_count += 1
                else:
                    consec_count = 0
                out[run_pos[t]] = 1 if consec_count >= req_consec else 0
    return out


def measure_realtime_inference_latency(
    final_cnn: ActivityCNN,
    X_activity_test: np.ndarray,
    X_features_test: np.ndarray,
    channel_mean: np.ndarray,
    channel_std: np.ndarray,
    imputer: SimpleImputer,
    scaler: StandardScaler,
    selected_idx: np.ndarray,
    cfs_scale: float,
    act_scale: float,
    alpha: float,
    svm: SVC,
    score_scale: float,
    *,
    device: torch.device,
    max_samples: int = 64,
) -> dict[str, float | None]:
    """Measure single-window end-to-end inference latency (ms/window) on outer test windows."""
    n_avail = int(len(X_activity_test))
    if n_avail == 0:
        return {"n_benchmarked_windows": 0, "mean_ms": None, "p95_ms": None, "max_ms": None}
    n_eval = min(n_avail, max(1, int(max_samples)))
    latencies_ms: list[float] = []
    final_cnn.eval()
    with torch.no_grad():
        for i in range(n_eval):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            x_act = ((X_activity_test[i : i + 1] - channel_mean[None, None, :]) / channel_std[None, None, :]).transpose(0, 2, 1)
            xb = torch.from_numpy(np.ascontiguousarray(x_act, dtype=np.float32)).to(device)
            p_act = torch.softmax(final_cnn(xb), dim=1).cpu().numpy()
            x_feat = scaler.transform(imputer.transform(X_features_test[i : i + 1]))[:, selected_idx]
            x_fus = np.concatenate([x_feat / cfs_scale, alpha * (p_act / act_scale)], axis=1)
            _ = float(svm.decision_function(x_fus)[0]) / score_scale
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "n_benchmarked_windows": int(n_eval),
        "mean_ms": float(np.mean(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(np.max(arr)),
    }


def parse_odd_int_grid(text: str, *, name: str) -> tuple[int, ...]:
    try:
        values = tuple(int(x.strip()) for x in text.split(",") if x.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} phải là số nguyên phân tách bằng dấu phẩy.") from exc
    if not values or any(v < 1 or v % 2 == 0 for v in values):
        raise argparse.ArgumentTypeError(f"{name} chỉ nhận số nguyên dương lẻ (ví dụ 1,3,5).")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError(f"{name} có giá trị trùng.")
    return values


def get_effective_threshold_grids(config: TrainerConfig) -> tuple[tuple[float, ...], tuple[float, ...]]:
    margin_grid = config.threshold_grid if config.threshold_grid is not None else config.margin_threshold_grid
    prob_grid = config.prob_threshold_grid
    if not margin_grid or not all(np.isfinite(x) for x in margin_grid):
        raise ValueError("margin_threshold_grid ph?i kh?ng r?ng v? h?u h?n.")
    if not prob_grid or not all(np.isfinite(x) and 0.0 < float(x) < 1.0 for x in prob_grid):
        raise ValueError("prob_threshold_grid ph?i n?m nghi?m ng?t trong (0, 1).")
    return tuple(float(x) for x in margin_grid), tuple(float(x) for x in prob_grid)


def make_param_grid(config: TrainerConfig, n_features: int) -> list[dict[str, Any]]:
    k_values = tuple(int(k) for k in config.k_grid)
    if any(k <= 0 for k in k_values):
        raise ValueError("M?i k trong CFS grid ph?i >0.")
    if any(k > n_features for k in k_values):
        raise ValueError(f"CFS k-grid {k_values} v??t s? feature th?c t? {n_features}.")
    margin_grid, prob_grid = get_effective_threshold_grids(config)
    if not config.median_filter_grid or any(k < 1 or k % 2 == 0 for k in config.median_filter_grid):
        raise ValueError("median_filter_grid ch? nh?n s? nguy?n d??ng l?.")
    cal_mode = str(getattr(config, "calibration_mode", "auto")).lower()
    if cal_mode not in {"norm_margin", "auto", "platt"}:
        raise ValueError("calibration_mode ch? nh?n norm_margin, auto ho?c platt.")
    if not np.isfinite(config.custom_fog_weight_ratio) or config.custom_fog_weight_ratio <= 0:
        raise ValueError("custom_fog_weight_ratio ph?i >0 v? h?u h?n.")

    signal_specs: list[tuple[str, tuple[float, ...]]] = []
    if cal_mode in {"norm_margin", "auto"}:
        signal_specs.append(("normalized_margin", margin_grid))
    if cal_mode in {"auto", "platt"}:
        signal_specs.append(("calibrated_probability", prob_grid))

    candidates = []
    for k, alpha, c, gamma, cw, median_size in itertools.product(
        k_values, config.alpha_grid, config.c_grid, config.gamma_grid,
        config.class_weight_grid, config.median_filter_grid
    ):
        if alpha < 0 or c <= 0:
            raise ValueError("alpha ph?i >=0 v? C ph?i >0.")
        for signal_type, thr_grid in signal_specs:
            for threshold in thr_grid:
                candidates.append({
                    "k": int(k),
                    "alpha": float(alpha),
                    "C": float(c),
                    "gamma": gamma,
                    "class_weight": cw,
                    "signal_type": signal_type,
                    "threshold": float(threshold),
                    "median_filter_size": int(median_size),
                })
    return candidates


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=np.int8).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.int8).reshape(-1)
    if len(y_true) == 0:
        return {
            "n": 0, "tp": 0, "tn": 0, "fp": 0, "fn": 0,
            "sensitivity": None, "specificity": None, "geometric_mean": None,
            "f1": None, "precision_ppv": None, "npv": None, "accuracy": None,
            "confusion_matrix": [[0, 0], [0, 0]],
            "roc_auc": None, "average_precision": None,
        }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    gm = math.sqrt(sensitivity * specificity) if sensitivity is not None and specificity is not None else None
    result: dict[str, Any] = {
        "n": int(len(y_true)), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "geometric_mean": gm,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision_ppv": float(precision_score(y_true, y_pred, zero_division=0)),
        "npv": (tn / (tn + fn)) if tn + fn else None,
        "accuracy": float((tp + tn) / len(y_true)),
        "confusion_matrix": cm.tolist(),
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        scores = np.asarray(scores, dtype=float)
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
        result["average_precision"] = float(average_precision_score(y_true, scores))
    else:
        result["roc_auc"] = None
        result["average_precision"] = None
    return result


def pooled_metrics_from_counts(tp: int, tn: int, fp: int, fn: int) -> dict[str, Any]:
    sens = tp / (tp + fn) if tp + fn else None
    spec = tn / (tn + fp) if tn + fp else None
    return {
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "sensitivity": sens, "specificity": spec,
        "geometric_mean": math.sqrt(sens * spec) if sens is not None and spec is not None else None,
        "f1": (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0,
        "precision_ppv": tp / (tp + fp) if tp + fp else 0.0,
        "npv": tn / (tn + fn) if tn + fn else None,
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
    }


def monitored_hours(indices: np.ndarray, data: dict[str, Any], fallback_step: float = 1.0) -> float:
    """Approximate sensor-available decision time using one stride per valid window."""
    if len(indices) == 0:
        return 0.0
    frame = pd.DataFrame({
        "recording": data["recording_id"][indices].astype(str),
        "segment": data["segment_id"][indices].astype(str),
        "start": data["window_start_s"][indices].astype(float),
    })
    n_steps = 0
    for _, group in frame.groupby(["recording", "segment"], sort=False):
        starts = np.sort(group["start"].unique())
        if len(starts) <= 1:
            n_steps += len(starts)
        else:
            diffs = np.diff(starts)
            positive = diffs[diffs > 1e-8]
            stride = float(np.median(positive)) if len(positive) else fallback_step
            # Count one nominal decision interval for each valid window.
            n_steps += len(starts)
    return float(n_steps * fallback_step / 3600.0)


def derive_ground_truth_events(data: dict[str, Any], fs: float = 60.0) -> pd.DataFrame:
    sample = pd.DataFrame({
        "subject": np.asarray(data["sample_subject_id"], dtype=str),
        "recording": np.asarray(data["sample_recording_id"], dtype=str),
        "segment": np.asarray(data["sample_segment_id"], dtype=np.int64),
        "time": np.asarray(data["sample_time_s"], dtype=float),
        "fog": np.asarray(data["sample_fog_label"], dtype=float),
    })
    records: list[dict[str, Any]] = []
    event_id = 0
    max_step = 1.5 / float(fs) + 1e-8
    for keys, group in sample.groupby(["subject", "recording", "segment"], sort=False):
        group = group.sort_values("time", kind="stable")
        times = group["time"].to_numpy(float)
        fog = group["fog"].to_numpy(float)
        positive = np.isfinite(fog) & (fog == 1)
        start: int | None = None
        for i in range(len(fog)):
            contiguous = i > 0 and positive[i] and positive[i - 1] and (times[i] - times[i - 1]) <= max_step
            if positive[i] and start is None:
                start = i
            elif positive[i] and start is not None and not contiguous:
                records.append({
                    "event_id": event_id, "subject_id": str(keys[0]), "recording_id": str(keys[1]),
                    "segment_id": int(keys[2]), "start_s": float(times[start]),
                    "end_s": float(times[i - 1] + 1.0 / fs),
                })
                event_id += 1
                start = i
            elif not positive[i] and start is not None:
                records.append({
                    "event_id": event_id, "subject_id": str(keys[0]), "recording_id": str(keys[1]),
                    "segment_id": int(keys[2]), "start_s": float(times[start]),
                    "end_s": float(times[i - 1] + 1.0 / fs),
                })
                event_id += 1
                start = None
        if start is not None:
            records.append({
                "event_id": event_id, "subject_id": str(keys[0]), "recording_id": str(keys[1]),
                "segment_id": int(keys[2]), "start_s": float(times[start]),
                "end_s": float(times[-1] + 1.0 / fs),
            })
            event_id += 1
    return pd.DataFrame(records, columns=["event_id", "subject_id", "recording_id", "segment_id", "start_s", "end_s"])


def classify_episode_sensor_availability(event: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    same = (
        (data["subject_id"] == event["subject_id"])
        & (data["recording_id"].astype(str) == event["recording_id"])
        & (data["segment_id"].astype(int) == int(event["segment_id"]))
    )
    overlap = same & (data["window_start_s"] < float(event["end_s"])) & (data["window_end_s_exclusive"] > float(event["start_s"]))
    idx = np.flatnonzero(overlap)
    if len(idx) == 0:
        status = "NO_WINDOW_OVERLAP"
        n_a2 = n_a3 = 0
    else:
        valid = np.asarray(data["sensor_valid_mask"], dtype=bool)[idx]
        if "sensor_quality_class" in data:
            qclass = np.asarray(data["sensor_quality_class"], dtype=str)[idx]
            n_a2 = int(np.sum(qclass == "A2_SENSOR_FAILURE"))
            n_a3 = int(np.sum(qclass == "A3_UNCERTAIN"))
        else:
            n_a2 = int((~valid).sum())
            n_a3 = 0
        if valid.all():
            status = "CLEAN_SENSOR"
        elif (~valid).all():
            status = "FULLY_SENSOR_INVALID"
        else:
            status = "PARTIALLY_SENSOR_INVALID"
    return {
        **event,
        "overlapping_windows": int(len(idx)),
        "overlapping_a2_windows": int(n_a2),
        "overlapping_a3_windows": int(n_a3),
        "overlapping_invalid_windows": int(n_a2 + n_a3),
        "has_a3_uncertainty": bool(n_a3 > 0),
        "sensor_status": status,
    }


def build_predicted_events(
    indices: np.ndarray,
    predictions: np.ndarray,
    data: dict[str, Any],
    *,
    fallback_step_sec: float,
) -> list[dict[str, Any]]:
    rows = pd.DataFrame({
        "index": indices,
        "subject": data["subject_id"][indices].astype(str),
        "recording": data["recording_id"][indices].astype(str),
        "segment": data["segment_id"][indices].astype(int),
        "start": data["window_start_s"][indices].astype(float),
        "end": data["window_end_s_exclusive"][indices].astype(float),
        "available": data["window_available_time_s"][indices].astype(float),
        "pred": np.asarray(predictions, dtype=np.int8),
    })
    events: list[dict[str, Any]] = []
    for keys, group in rows.groupby(["subject", "recording", "segment"], sort=False):
        group = group.sort_values("start", kind="stable").reset_index(drop=True)
        starts = np.sort(group["start"].unique())
        diffs = np.diff(starts)
        positive_diffs = diffs[diffs > 1e-8]
        stride = float(np.median(positive_diffs)) if len(positive_diffs) else fallback_step_sec
        merge_gap = max(fallback_step_sec, stride) * 1.5 + 1e-6
        active: list[pd.Series] = []
        last_start: float | None = None
        def emit() -> None:
            if not active:
                return
            events.append({
                "pred_event_id": len(events),
                "subject_id": str(keys[0]), "recording_id": str(keys[1]), "segment_id": int(keys[2]),
                "start_s": float(min(row["start"] for row in active)),
                "end_s": float(max(row["end"] for row in active)),
                "alert_time_s": float(min(row["available"] for row in active)),
                "source_window_indices": [int(row["index"]) for row in active],
            })
        for _, row in group.iterrows():
            if int(row["pred"]) == 0:
                emit()
                active = []
                last_start = None
                continue
            if active and last_start is not None and float(row["start"]) - last_start > merge_gap:
                emit()
                active = []
            active.append(row)
            last_start = float(row["start"])
        emit()
    return events


def match_events_one_to_one(
    ground_truth: Sequence[dict[str, Any]],
    predicted: Sequence[dict[str, Any]],
    *,
    iou_threshold: float = 0.0,
) -> list[tuple[int, int, float]]:
    if not ground_truth or not predicted:
        return []
    reward = np.full((len(ground_truth), len(predicted)), -1e6, dtype=float)
    ious = np.zeros_like(reward)
    for i, gt in enumerate(ground_truth):
        for j, pred in enumerate(predicted):
            if (gt["subject_id"], gt["recording_id"], int(gt["segment_id"])) != (
                pred["subject_id"], pred["recording_id"], int(pred["segment_id"])
            ):
                continue
            intersection = max(0.0, min(float(gt["end_s"]), float(pred["end_s"])) - max(float(gt["start_s"]), float(pred["start_s"])))
            if intersection <= 0:
                continue
            union = max(float(gt["end_s"]), float(pred["end_s"])) - min(float(gt["start_s"]), float(pred["start_s"]))
            iou = intersection / union if union > 0 else 0.0
            ious[i, j] = iou
            if iou >= iou_threshold:
                # The 1000 term maximizes number of matches before total IoU.
                reward[i, j] = 1000.0 + iou
    row_ind, col_ind = linear_sum_assignment(-reward)
    matches = []
    for i, j in zip(row_ind.tolist(), col_ind.tolist()):
        if reward[i, j] > 0:
            matches.append((i, j, float(ious[i, j])))
    return matches


def evaluate_events_for_subject(
    subject: str,
    data: dict[str, Any],
    test_indices_all: np.ndarray,
    test_indices_valid: np.ndarray,
    predictions_valid: np.ndarray,
    *,
    step_fallback_sec: float,
    iou_thresholds: Sequence[float],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    all_gt = data.get("ground_truth_events")
    if not isinstance(all_gt, pd.DataFrame):
        all_gt = derive_ground_truth_events(data)
    gt_subject = all_gt[all_gt["subject_id"] == subject].to_dict(orient="records")
    availability = [classify_episode_sensor_availability(event, data) for event in gt_subject]
    clean_gt = [e for e in availability if e["sensor_status"] == "CLEAN_SENSOR"]
    fully_invalid = [e for e in availability if e["sensor_status"] == "FULLY_SENSOR_INVALID"]
    partially_invalid = [e for e in availability if e["sensor_status"] == "PARTIALLY_SENSOR_INVALID"]
    no_overlap = [e for e in availability if e["sensor_status"] == "NO_WINDOW_OVERLAP"]

    pred_events = build_predicted_events(
        test_indices_valid, predictions_valid, data, fallback_step_sec=step_fallback_sec
    )
    # Predictions overlapping unassessable GT episodes are not counted as false events.
    unassessable = fully_invalid + partially_invalid + no_overlap
    excluded_pred_ids: set[int] = set()
    for pred in pred_events:
        for gt in unassessable:
            if (pred["recording_id"], pred["segment_id"]) != (gt["recording_id"], gt["segment_id"]):
                continue
            if min(pred["end_s"], gt["end_s"]) > max(pred["start_s"], gt["start_s"]):
                excluded_pred_ids.add(int(pred["pred_event_id"]))
                break
    assessable_predictions = [p for p in pred_events if int(p["pred_event_id"]) not in excluded_pred_ids]
    matches = match_events_one_to_one(clean_gt, assessable_predictions, iou_threshold=0.0)
    matched_gt = {i for i, _, _ in matches}
    matched_pred = {j for _, j, _ in matches}
    matched_pred_ids = {int(assessable_predictions[j]["pred_event_id"]) for j in matched_pred}
    matched_gt_by_pred_id = {
        int(assessable_predictions[j]["pred_event_id"]): clean_gt[i]
        for i, j, _ in matches
    }
    delays = []
    for i, j, _ in matches:
        delays.append(float(assessable_predictions[j]["alert_time_s"] - clean_gt[i]["start_s"]))

    strict = {}
    for threshold in iou_thresholds:
        m = match_events_one_to_one(clean_gt, assessable_predictions, iou_threshold=float(threshold))
        strict[f"episode_sensitivity_iou_ge_{threshold:g}"] = len(m) / len(clean_gt) if clean_gt else None
        strict[f"episode_matches_iou_ge_{threshold:g}"] = len(m)

    hours = monitored_hours(test_indices_valid, data, fallback_step=step_fallback_sec)
    false_events = len(assessable_predictions) - len(matched_pred)
    matched_count = len(matches)
    summary = {
        "subject_id": subject,
        "n_ground_truth_episodes": len(gt_subject),
        "episodes_clean_sensor": len(clean_gt),
        "episodes_fully_sensor_invalid": len(fully_invalid),
        "episodes_partially_sensor_invalid": len(partially_invalid),
        "episodes_no_window_overlap": len(no_overlap),
        "episodes_with_a3_uncertainty": int(sum(bool(e.get("has_a3_uncertainty", False)) for e in availability)),
        "n_predicted_events_total": len(pred_events),
        "n_predicted_events_excluded_near_unassessable_gt": len(excluded_pred_ids),
        "n_predicted_events_assessable": len(assessable_predictions),
        "matched_episodes_overlap_gt_0": matched_count,
        "episode_sensitivity_overlap_gt_0": matched_count / len(clean_gt) if clean_gt else None,
        "episode_precision_overlap_gt_0": matched_count / len(assessable_predictions) if assessable_predictions else None,
        "episode_f1_overlap_gt_0": (
            2 * matched_count / (len(clean_gt) + len(assessable_predictions))
            if len(clean_gt) + len(assessable_predictions) else None
        ),
        "false_predicted_episodes": false_events,
        "sensor_valid_monitoring_hours": hours,
        "false_episodes_per_hour": false_events / hours if hours > 0 else None,
        "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
        "median_detection_delay_s": float(np.median(delays)) if delays else None,
        **strict,
    }
    event_rows = []
    for i, gt in enumerate(availability):
        event_rows.append({
            **gt,
            "held_out_subject": subject,
            "is_clean_for_event_evaluation": gt["sensor_status"] == "CLEAN_SENSOR",
        })
    prediction_rows = []
    for j, pred in enumerate(pred_events):
        pred_id = int(pred["pred_event_id"])
        matched = pred_id in matched_pred_ids
        match_gt = matched_gt_by_pred_id.get(pred_id)
        prediction_rows.append({
            **{k: v for k, v in pred.items() if k != "source_window_indices"},
            "held_out_subject": subject,
            "matched_clean_gt_episode": matched,
            "matched_gt_event_id": (match_gt.get("event_id") if match_gt else None),
            "excluded_near_unassessable_gt": int(pred["pred_event_id"]) in excluded_pred_ids,
        })
    return summary, event_rows, prediction_rows


def make_candidates_table(results: dict[str, dict[str, Any]], fold_count: int) -> pd.DataFrame:
    rows = []
    for key, entry in results.items():
        metrics = pooled_metrics_from_counts(entry["tp"], entry["tn"], entry["fp"], entry["fn"])
        fold_gm = [x for x in entry["fold_gm"] if x is not None]
        rows.append({
            **entry["params"],
            "inner_folds": fold_count,
            "inner_validation_windows": entry["n"],
            "tp": entry["tp"], "tn": entry["tn"], "fp": entry["fp"], "fn": entry["fn"],
            "inner_oof_gm_from_counts": metrics["geometric_mean"],
            "mean_inner_fold_gm": float(np.mean(fold_gm)) if fold_gm else None,
            "inner_oof_sensitivity": metrics["sensitivity"],
            "inner_oof_specificity": metrics["specificity"],
            "inner_oof_f1": metrics["f1"],
            "mean_fold_roc_auc": float(np.mean(entry["fold_auc"])) if entry["fold_auc"] else None,
        })
    table = pd.DataFrame(rows)
    table["_prefer_margin"] = (table["signal_type"] != "normalized_margin").astype(int)
    table["_neutral_dist"] = np.where(
        table["signal_type"] == "calibrated_probability",
        (table["threshold"] - 0.5).abs(),
        table["threshold"].abs(),
    )
    table = table.sort_values(
        ["inner_oof_gm_from_counts", "inner_oof_f1", "inner_oof_sensitivity",
         "inner_oof_specificity", "_prefer_margin", "median_filter_size", "_neutral_dist"],
        ascending=[False, False, False, False, True, True, True],
        na_position="last",
        kind="stable",
    ).drop(columns=["_prefer_margin", "_neutral_dist"])
    return table.reset_index(drop=True)


def tune_inner_cv(
    data: dict[str, Any],
    outer_train_idx: np.ndarray,
    candidates: Sequence[dict[str, Any]],
    *,
    trainer_config: TrainerConfig,
    cnn_config: CNNConfig,
    device: torch.device,
    outer_fold_number: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    splits = make_group_splits(
        outer_train_idx, data["y"], data["subject_id"],
        n_splits=trainer_config.inner_folds, seed=trainer_config.seed + outer_fold_number,
    )
    post_keys = {"signal_type", "threshold", "median_filter_size"}
    base_to_candidates: dict[str, list[dict[str, Any]]] = {}
    accum: dict[str, dict[str, Any]] = {}
    for params in candidates:
        key = json.dumps(params, sort_keys=True)
        base = {k: v for k, v in params.items() if k not in post_keys}
        base_key = json.dumps(base, sort_keys=True)
        base_to_candidates.setdefault(base_key, []).append(params)
        accum[key] = {
            "params": params, "tp": 0, "tn": 0, "fp": 0, "fn": 0,
            "fold_gm": [], "fold_auc": [], "n": 0, "cal_stable_folds": 0,
        }

    cal_mode = str(getattr(trainer_config, "calibration_mode", "auto")).lower()
    use_calibration = cal_mode in {"auto", "platt"}
    normalize_blocks = bool(getattr(trainer_config, "normalize_fusion_blocks", True))

    for inner_no, (inner_train_idx, inner_val_idx) in enumerate(splits, start=1):
        prefix = f"[Outer {outer_fold_number:02d} | Inner {inner_no:02d}/{len(splits)}] "
        print(
            f"{prefix}fit subjects={len(np.unique(data['subject_id'][inner_train_idx]))}, "
            f"validation subjects={len(np.unique(data['subject_id'][inner_val_idx]))}", flush=True,
        )
        p_train, _ = crossfit_activity_probabilities(
            data, inner_train_idx,
            n_splits=trainer_config.oof_cnn_folds,
            seed=trainer_config.seed + outer_fold_number * 1000 + inner_no * 37,
            cnn_config=cnn_config,
            device=device,
            log_prefix=prefix,
        )
        full_cnn_cfg = CNNConfig(**{**asdict(cnn_config), "seed": trainer_config.seed + outer_fold_number * 1000 + inner_no * 41})
        cnn_model, channel_mean, channel_std, cnn_meta = fit_activity_cnn(
            data["X_activity"], data["activity_target"], data["activity_supervision_mask"],
            data["activity_loss_weight"], data["subject_id"], inner_train_idx,
            config=full_cnn_cfg, device=device,
        )
        p_val = predict_activity_cnn(
            cnn_model, data["X_activity"], inner_val_idx, channel_mean, channel_std, device=device
        )
        del cnn_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        imputer, scaler, cfs_order, _ = fit_feature_transform(
            data["X_features"][inner_train_idx], data["y"][inner_train_idx],
            k_values=trainer_config.k_grid,
        )
        x_train_imp = imputer.transform(data["X_features"][inner_train_idx])
        x_val_imp = imputer.transform(data["X_features"][inner_val_idx])
        if not np.isfinite(x_train_imp).all() or not np.isfinite(x_val_imp).all():
            raise ValueError(f"{prefix}Ph?t hi?n NaN/Inf sau median imputation.")
        x_train_scaled = scaler.transform(x_train_imp)
        x_val_scaled = scaler.transform(x_val_imp)

        for base_key, variants in base_to_candidates.items():
            base = {k: v for k, v in variants[0].items() if k not in post_keys}
            k = int(base["k"])
            selected = np.sort(cfs_order[:k])
            x_train_cfs = x_train_scaled[:, selected]
            x_val_cfs = x_val_scaled[:, selected]
            alpha = float(base["alpha"])
            cfs_scale, act_scale = compute_fusion_block_scales(
                x_train_cfs, p_train, enabled=normalize_blocks
            )
            x_train_fusion = build_fusion_matrix(
                x_train_cfs, p_train, alpha=alpha, cfs_scale=cfs_scale, activity_scale=act_scale
            )
            x_val_fusion = build_fusion_matrix(
                x_val_cfs, p_val, alpha=alpha, cfs_scale=cfs_scale, activity_scale=act_scale
            )
            model = SVC(
                kernel="rbf", C=float(base["C"]), gamma=base["gamma"],
                class_weight=resolve_class_weight(str(base["class_weight"]), trainer_config.custom_fog_weight_ratio),
                cache_size=trainer_config.svm_cache_size_mb,
            )
            model.fit(x_train_fusion, data["y"][inner_train_idx])
            train_scores = model.decision_function(x_train_fusion)
            score_scale = robust_decision_score_scale(train_scores)
            val_scores = model.decision_function(x_val_fusion).astype(float)
            normalized_val_scores = val_scores / score_scale
            y_val = np.asarray(data["y"][inner_val_idx], dtype=np.int8)

            cal_result = {"stable": False, "eval_probs": None}
            if use_calibration and any(v["signal_type"] == "calibrated_probability" for v in variants):
                oof_svm_scores = crossfit_svm_oof_normalized_scores(
                    data, inner_train_idx, p_train,
                    k=k, alpha=alpha, c_val=float(base["C"]), gamma=base["gamma"],
                    class_weight_name=str(base["class_weight"]),
                    custom_fog_weight_ratio=trainer_config.custom_fog_weight_ratio,
                    svm_cache_size_mb=trainer_config.svm_cache_size_mb,
                    normalize_blocks=normalize_blocks,
                    n_splits=int(getattr(trainer_config, "oof_calibration_folds", 3)),
                    seed=trainer_config.seed + outer_fold_number * 500 + inner_no * 19,
                )
                cal_result = fit_group_oof_platt_calibrator(
                    oof_svm_scores, data["y"][inner_train_idx], normalized_val_scores, y_val
                )

            val_auc = (
                float(roc_auc_score(y_val, normalized_val_scores))
                if len(np.unique(y_val)) == 2 else None
            )

            for params in variants:
                key = json.dumps(params, sort_keys=True)
                acc = accum[key]
                sig_type = str(params["signal_type"])
                threshold = float(params["threshold"])
                median_size = int(params["median_filter_size"])
                if sig_type == "calibrated_probability":
                    if cal_result["stable"] and cal_result["eval_probs"] is not None:
                        raw_pred = (cal_result["eval_probs"] > threshold).astype(np.int8)
                        acc["cal_stable_folds"] += 1
                    else:
                        raw_pred = (normalized_val_scores > 0.0).astype(np.int8)
                else:
                    raw_pred = (normalized_val_scores > threshold).astype(np.int8)

                pred = apply_segment_median_filter(
                    raw_pred, inner_val_idx, data, median_size,
                    expected_step_sec=trainer_config.step_fallback_sec,
                )
                tp = int(np.sum((y_val == 1) & (pred == 1)))
                tn = int(np.sum((y_val == 0) & (pred == 0)))
                fp = int(np.sum((y_val == 0) & (pred == 1)))
                fn = int(np.sum((y_val == 1) & (pred == 0)))
                m = pooled_metrics_from_counts(tp, tn, fp, fn)
                acc["tp"] += tp
                acc["tn"] += tn
                acc["fp"] += fp
                acc["fn"] += fn
                acc["n"] += int(len(y_val))
                acc["fold_gm"].append(m["geometric_mean"])
                if val_auc is not None:
                    acc["fold_auc"].append(val_auc)
            del model
        print(f"{prefix}inner fold complete | val windows={len(inner_val_idx)} | CNN loss={cnn_meta['final_training_loss']:.4f}", flush=True)

    table = make_candidates_table(accum, len(splits))
    if table.empty or table["inner_oof_gm_from_counts"].isna().all():
        raise RuntimeError("Kh?ng c? candidate SVM/CFS/threshold/median h?p l? sau Inner CV.")
    best_row = table.iloc[0].to_dict()
    best = {
        "k": int(best_row["k"]),
        "alpha": float(best_row["alpha"]),
        "C": float(best_row["C"]),
        "gamma": best_row["gamma"],
        "class_weight": str(best_row["class_weight"]),
        "signal_type": str(best_row["signal_type"]),
        "threshold": float(best_row["threshold"]),
        "median_filter_size": int(best_row["median_filter_size"]),
    }
    return best, table


def fit_outer_model(
    data: dict[str, Any],
    outer_train_idx: np.ndarray,
    outer_test_valid_idx: np.ndarray,
    params: dict[str, Any],
    *,
    trainer_config: TrainerConfig,
    cnn_config: CNNConfig,
    device: torch.device,
    outer_fold_number: int,
    output_dir: Path,
    subject_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    prefix = f"[Outer {outer_fold_number:02d} | {subject_name}] "
    print(prefix + "Generate outer-training OOF Activity probabilities", flush=True)
    p_train, oof_meta = crossfit_activity_probabilities(
        data, outer_train_idx,
        n_splits=trainer_config.oof_cnn_folds,
        seed=trainer_config.seed + outer_fold_number * 10007,
        cnn_config=cnn_config,
        device=device,
        log_prefix=prefix,
    )
    print(prefix + "Fit final Activity CNN on all outer-training subjects", flush=True)
    final_cnn_config = CNNConfig(**{**asdict(cnn_config), "seed": trainer_config.seed + outer_fold_number * 1013})
    final_cnn, channel_mean, channel_std, final_cnn_meta = fit_activity_cnn(
        data["X_activity"], data["activity_target"], data["activity_supervision_mask"],
        data["activity_loss_weight"], data["subject_id"], outer_train_idx,
        config=final_cnn_config, device=device,
    )
    p_test = predict_activity_cnn(
        final_cnn, data["X_activity"], outer_test_valid_idx,
        channel_mean, channel_std, device=device,
    )
    imputer, scaler, cfs_order, transform_meta = fit_feature_transform(
        data["X_features"][outer_train_idx], data["y"][outer_train_idx],
        k_values=(int(params["k"]),),
    )
    x_train_imp = imputer.transform(data["X_features"][outer_train_idx])
    if not np.isfinite(x_train_imp).all():
        raise ValueError(f"{prefix}NaN/Inf sau median imputation ? outer-train.")
    x_train_scaled = scaler.transform(x_train_imp)
    if len(outer_test_valid_idx):
        x_test_imp = imputer.transform(data["X_features"][outer_test_valid_idx])
        if not np.isfinite(x_test_imp).all():
            raise ValueError(f"{prefix}NaN/Inf sau median imputation ? outer-test.")
        x_test_scaled = scaler.transform(x_test_imp)
    else:
        x_test_scaled = np.empty((0, x_train_scaled.shape[1]), dtype=np.float64)

    selected = np.sort(cfs_order[: int(params["k"])])
    alpha = float(params["alpha"])
    normalize_blocks = bool(getattr(trainer_config, "normalize_fusion_blocks", True))
    cfs_scale, act_scale = compute_fusion_block_scales(
        x_train_scaled[:, selected], p_train, enabled=normalize_blocks
    )
    x_train = build_fusion_matrix(
        x_train_scaled[:, selected], p_train, alpha=alpha, cfs_scale=cfs_scale, activity_scale=act_scale
    )
    x_test = build_fusion_matrix(
        x_test_scaled[:, selected], p_test, alpha=alpha, cfs_scale=cfs_scale, activity_scale=act_scale
    )
    svm = SVC(
        kernel="rbf", C=float(params["C"]), gamma=params["gamma"],
        class_weight=resolve_class_weight(str(params["class_weight"]), trainer_config.custom_fog_weight_ratio),
        cache_size=trainer_config.svm_cache_size_mb,
    )
    svm.fit(x_train, data["y"][outer_train_idx])
    train_scores = svm.decision_function(x_train)
    score_scale = robust_decision_score_scale(train_scores)

    requested_sig_type = str(params.get("signal_type", "normalized_margin"))
    applied_sig_type = "normalized_margin"
    applied_threshold = float(params["threshold"])
    calibrator_obj = None
    calibration_meta: dict[str, Any] = {
        "calibration_mode": str(getattr(trainer_config, "calibration_mode", "auto")),
        "requested_signal_type": requested_sig_type,
        "applied_signal_type": "normalized_margin",
        "calibrated": False,
        "fallback_triggered": False,
        "fallback_reason": None,
        "platt_coef": None,
        "platt_intercept": None,
        "oof_folds": int(getattr(trainer_config, "oof_calibration_folds", 3)),
    }

    if len(outer_test_valid_idx):
        scores = svm.decision_function(x_test).astype(float)
        normalized_scores = scores / score_scale
        decision_signal_test = normalized_scores

        if requested_sig_type == "calibrated_probability":
            oof_outer_scores = crossfit_svm_oof_normalized_scores(
                data, outer_train_idx, p_train,
                k=int(params["k"]), alpha=alpha, c_val=float(params["C"]), gamma=params["gamma"],
                class_weight_name=str(params["class_weight"]),
                custom_fog_weight_ratio=trainer_config.custom_fog_weight_ratio,
                svm_cache_size_mb=trainer_config.svm_cache_size_mb,
                normalize_blocks=normalize_blocks,
                n_splits=int(getattr(trainer_config, "oof_calibration_folds", 3)),
                seed=trainer_config.seed + outer_fold_number * 709,
            )
            cal_out = fit_group_oof_platt_calibrator(
                oof_outer_scores, data["y"][outer_train_idx], normalized_scores
            )
            calibration_meta["platt_coef"] = cal_out["coef"]
            calibration_meta["platt_intercept"] = cal_out["intercept"]
            if cal_out["stable"] and cal_out["eval_probs"] is not None:
                applied_sig_type = "calibrated_probability"
                decision_signal_test = cal_out["eval_probs"]
                calibrator_obj = cal_out["calibrator"]
                calibration_meta["applied_signal_type"] = "calibrated_probability"
                calibration_meta["calibrated"] = True
            else:
                applied_sig_type = "normalized_margin"
                applied_threshold = 0.0
                decision_signal_test = normalized_scores
                calibration_meta["fallback_triggered"] = True
                calibration_meta["fallback_reason"] = cal_out["reason"]

        raw_predictions = (decision_signal_test > applied_threshold).astype(np.int8)
        predictions = apply_segment_median_filter(
            raw_predictions, outer_test_valid_idx, data, int(params["median_filter_size"]),
            expected_step_sec=trainer_config.step_fallback_sec,
        )
        causal_predictions = apply_causal_realtime_postprocessing(
            decision_signal_test,
            outer_test_valid_idx,
            data,
            high_threshold=applied_threshold,
            hysteresis_margin=float(getattr(trainer_config, "hysteresis_margin", 0.15)),
            causal_smooth_window=int(getattr(trainer_config, "causal_smooth_window", 3)),
            confirm_consecutive=int(getattr(trainer_config, "causal_confirm_windows", 2)),
            expected_step_sec=trainer_config.step_fallback_sec,
        )
    else:
        scores = np.empty(0, dtype=float)
        normalized_scores = np.empty(0, dtype=float)
        decision_signal_test = np.empty(0, dtype=float)
        raw_predictions = np.empty(0, dtype=np.int8)
        predictions = np.empty(0, dtype=np.int8)
        causal_predictions = np.empty(0, dtype=np.int8)

    lookahead_delay_s = compute_offline_lookahead_delay_sec(
        int(params["median_filter_size"]), step_sec=trainer_config.step_fallback_sec
    )
    latency_stats = measure_realtime_inference_latency(
        final_cnn,
        data["X_activity"][outer_test_valid_idx],
        data["X_features"][outer_test_valid_idx],
        channel_mean,
        channel_std,
        imputer,
        scaler,
        selected,
        cfs_scale,
        act_scale,
        alpha,
        svm,
        score_scale,
        device=device,
    )

    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    safe_subject = subject_name.replace("/", "_").replace("\\", "_")
    model_prefix = model_dir / f"outer_{outer_fold_number:02d}_{safe_subject}"
    all_feat_names = data["feature_names"].tolist()
    joblib.dump({
        "trainer_version": TRAINER_VERSION,
        "dataset_sha256": data["dataset_sha256"],
        "held_out_subject": subject_name,
        "all_feature_names": all_feat_names,
        "selected_feature_indices": selected,
        "selected_feature_names": data["feature_names"][selected].tolist(),
        "imputer": imputer,
        "scaler": scaler,
        "svm": svm,
        "fusion_alpha": alpha,
        "fusion_cfs_block_scale": float(cfs_scale),
        "fusion_activity_block_scale": float(act_scale),
        "svm_params": params,
        "applied_signal_type": applied_sig_type,
        "applied_decision_threshold": float(applied_threshold),
        "decision_threshold_normalized_margin": float(applied_threshold),
        "decision_score_scale_training_median_abs": float(score_scale),
        "platt_calibrator": calibrator_obj,
        "calibration_metadata": calibration_meta,
        "median_filter_size": int(params["median_filter_size"]),
        "activity_channel_mean": channel_mean,
        "activity_channel_std": channel_std,
        "activity_cnn_config": asdict(final_cnn_config),
        "activity_cnn_architecture": f"Conv1D(32,64,96)-GroupNorm-GELU-GlobalAvgPool-FC(64)-7 (in={int(data['X_activity'].shape[2])})",
        "activity_oof_folds": trainer_config.oof_cnn_folds,
    }, model_prefix.with_suffix(".joblib"))
    cnn_checkpoint_path = Path(str(model_prefix) + "_activity_cnn.pt")
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in final_cnn.state_dict().items()},
        "input_mean": channel_mean,
        "input_std": channel_std,
        "architecture": f"ActivityCNN_{int(data['X_activity'].shape[2])}x120_to_7",
        "config": asdict(final_cnn_config),
    }, cnn_checkpoint_path)
    metadata = {
        "held_out_subject": subject_name,
        "outer_train_subjects": sorted(np.unique(data["subject_id"][outer_train_idx]).tolist()),
        "params": params,
        "applied_signal_type": applied_sig_type,
        "applied_decision_threshold": float(applied_threshold),
        "decision_score_scale_training_median_abs": float(score_scale),
        "fusion_cfs_block_scale": float(cfs_scale),
        "fusion_activity_block_scale": float(act_scale),
        "calibration_metadata": calibration_meta,
        "decision_signal_test": decision_signal_test,
        "selected_feature_indices": selected.tolist(),
        "selected_feature_names": data["feature_names"][selected].tolist(),
        "feature_transform": transform_meta,
        "activity_final_fit": final_cnn_meta,
        "activity_oof_fits": oof_meta,
        "model_joblib": str(model_prefix.with_suffix(".joblib")),
        "offline_lookahead_delay_s": float(lookahead_delay_s),
        "causal_predictions": causal_predictions,
        "realtime_inference_latency_ms": latency_stats,
        "model_activity_cnn": str(cnn_checkpoint_path),
    }
    del final_cnn
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions, raw_predictions, scores, normalized_scores, p_test, metadata


def activity_branch_metrics(
    test_indices_valid: np.ndarray,
    activity_probabilities: np.ndarray,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Activity branch only where primary Activity ground truth is available."""
    mask = data["activity_supervision_mask"][test_indices_valid]
    if not mask.any():
        return {"n_activity_eval_windows": 0, "top1_accuracy": None, "macro_f1": None, "balanced_accuracy": None, "soft_target_cross_entropy": None}
    target = data["activity_target"][test_indices_valid][mask]
    prob = np.asarray(activity_probabilities, dtype=float)[mask]
    y_true = np.argmax(target, axis=1) + 1
    y_pred = np.argmax(prob, axis=1) + 1
    eps = 1e-8
    soft_ce = -np.sum(target * np.log(np.clip(prob, eps, 1.0)), axis=1)
    return {
        "n_activity_eval_windows": int(mask.sum()),
        "top1_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=np.arange(1, 8), average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "soft_target_cross_entropy": float(np.mean(soft_ce)),
    }


def activity_stratum_metrics(
    test_indices_valid: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
    data: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    supervision = data["activity_supervision_mask"][test_indices_valid]
    targets = data["activity_target"][test_indices_valid]
    if not supervision.any():
        return rows
    dominant = np.argmax(targets, axis=1) + 1
    categories = {
        "Walking": np.isin(dominant, ACTIVITY_GROUPS["Walking"]),
        "Static": np.isin(dominant, ACTIVITY_GROUPS["Static"]),
        "Transitions": np.isin(dominant, ACTIVITY_GROUPS["Transitions"]),
        "Turning": np.isin(dominant, ACTIVITY_GROUPS["Turning"]),
    }
    for name, group_mask in categories.items():
        mask = supervision & group_mask
        if mask.any():
            metrics = binary_metrics(data["y"][test_indices_valid][mask], predictions[mask], scores[mask])
            rows.append({"activity_context": name, **metrics})
    return rows


def run_training(
    data: dict[str, Any],
    output_dir: str | Path,
    *,
    trainer_config: TrainerConfig,
    cnn_config: CNNConfig,
    device: torch.device,
    outer_subjects: Sequence[str] | None = None,
    dry_run: bool = False,
    n_jobs: int = 1,
) -> dict[str, Any]:
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Output directory không rỗng: {output}. Chọn output mới để không ghi đè kết quả training cũ."
        )
    output.mkdir(parents=True, exist_ok=True)
    subjects = np.unique(data["subject_id"])
    if outer_subjects is None and len(subjects) != 22:
        raise ValueError(
            f"Full canonical LOSO cần đúng 22 subjects, nhưng frozen dataset có {len(subjects)}. "
            "Dùng --outer-subjects cho development run hoặc kiểm tra dataset."
        )
    selected_subjects = sorted(subjects.tolist()) if outer_subjects is None else [str(x) for x in outer_subjects]
    unknown = sorted(set(selected_subjects) - set(subjects.tolist()))
    if unknown:
        raise ValueError(f"Unknown outer subjects: {unknown}")
    if len(selected_subjects) < 1:
        raise ValueError("No outer subjects selected.")

    valid = data["sensor_valid_mask"]
    all_valid_indices = np.flatnonzero(valid)
    candidates = make_param_grid(trainer_config, data["X_features"].shape[1])
    fold_previews = []
    for subject in selected_subjects:
        test_all = np.flatnonzero(data["subject_id"] == subject)
        train_idx = all_valid_indices[data["subject_id"][all_valid_indices] != subject]
        test_valid = test_all[valid[test_all]]
        if len(np.unique(data["y"][train_idx])) < 2:
            raise ValueError(f"Outer fold {subject}: outer-training valid windows chỉ có một class.")
        if len(np.unique(data["subject_id"][train_idx])) < 3:
            raise ValueError(f"Outer fold {subject}: cần ít nhất 3 training subjects cho inner/OOF Group CV.")
        fold_previews.append({
            "held_out_subject": subject,
            "n_train_sensor_valid": int(len(train_idx)),
            "n_test_all": int(len(test_all)),
            "n_test_sensor_valid": int(len(test_valid)),
            "n_test_a2": int(np.sum(data["sensor_quality_class"][test_all] == "A2_SENSOR_FAILURE")),
            "n_test_a3": int(np.sum(data["sensor_quality_class"][test_all] == "A3_UNCERTAIN")),
            "train_subject_count": int(len(np.unique(data["subject_id"][train_idx]))),
        })
    post_keys = {"threshold", "median_filter_size"}
    n_base_svm_candidates = len({
        tuple(sorted((key, value) for key, value in candidate.items() if key not in post_keys))
        for candidate in candidates
    })
    print(
        f"Dataset validated: N={len(data['y'])}, subjects={len(subjects)}, "
        f"sensor-valid={int(valid.sum())}, features={data['X_features'].shape[1]}, "
        f"CNN device={device}, post-processing combinations={len(candidates)}, "
        f"base SVM parameter sets/inner fold={n_base_svm_candidates}",
        flush=True,
    )
    if dry_run:
        preview = {
            "status": "DRY_RUN_VALIDATION_PASS",
            "trainer_version": TRAINER_VERSION,
            "dataset_path": data["dataset_path"],
            "dataset_sha256": data["dataset_sha256"],
            "dataset_version": _scalar_string(data.get("dataset_version", "")),
            "n_windows": int(len(data["y"])),
            "n_subjects": int(len(subjects)),
            "n_sensor_valid": int(valid.sum()),
            "n_sensor_invalid": int((~valid).sum()),
            "n_features": int(data["X_features"].shape[1]),
            "n_inner_candidates": len(candidates),
            "n_base_svm_parameter_sets_per_inner_fold": n_base_svm_candidates,
            "n_threshold_median_variants_per_base_svm": int(len(candidates) // max(1, n_base_svm_candidates)),
            "cnn_config": asdict(cnn_config),
            "trainer_config": asdict(trainer_config),
            "fold_previews": fold_previews,
            "notes": ["No model was fitted in dry-run mode.", "A subset of outer subjects is development-only, not the final 22-fold LOSO result."],
        }
        (output / "dry_run_validation.json").write_text(json.dumps(preview, indent=2, ensure_ascii=False), encoding="utf-8")
        return preview

    all_prediction_rows: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    tune_tables: list[pd.DataFrame] = []
    event_summaries: list[dict[str, Any]] = []
    event_rows_all: list[dict[str, Any]] = []
    predicted_event_rows_all: list[dict[str, Any]] = []
    activity_rows_all: list[dict[str, Any]] = []
    activity_rows_branch_all: list[dict[str, Any]] = []
    pooled_counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    per_subject_roc_auc: list[float] = []
    started = time.time()
    effective_n_jobs = max(1, min(int(n_jobs), len(selected_subjects)))

    def _execute_outer_fold(fold_no: int, subject: str) -> dict[str, Any]:
        if effective_n_jobs > 1:
            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            torch.set_num_threads(1)

        fold_start = time.time()
        test_all_idx = np.flatnonzero(data["subject_id"] == subject)
        test_valid_idx = test_all_idx[data["sensor_valid_mask"][test_all_idx]]
        test_invalid_idx = test_all_idx[~data["sensor_valid_mask"][test_all_idx]]
        outer_train_idx = all_valid_indices[data["subject_id"][all_valid_indices] != subject]
        print(
            f"\n========== OUTER LOSO {fold_no}/{len(selected_subjects)} | TEST={subject} =========="
            f"\ntrain valid={len(outer_train_idx)}, test valid={len(test_valid_idx)}, "
            f"test invalid={len(test_invalid_idx)}",
            flush=True,
        )

        best_params, tuning_table = tune_inner_cv(
            data, outer_train_idx, candidates,
            trainer_config=trainer_config, cnn_config=cnn_config,
            device=device, outer_fold_number=fold_no,
        )
        tuning_table.insert(0, "held_out_subject", subject)
        tuning_table.insert(1, "outer_fold", fold_no)
        best_params_path = output / f"outer_{fold_no:02d}_{subject}_inner_tuning.csv"
        tuning_table.to_csv(best_params_path, index=False, encoding="utf-8-sig")
        print(f"[Outer {fold_no:02d}] selected parameters: {best_params}", flush=True)

        predictions, raw_predictions, scores, normalized_scores, p_activity_test, model_meta = fit_outer_model(
            data, outer_train_idx, test_valid_idx, best_params,
            trainer_config=trainer_config, cnn_config=cnn_config, device=device,
            outer_fold_number=fold_no, output_dir=output, subject_name=subject,
        )
        y_test = data["y"][test_valid_idx]
        metrics = binary_metrics(y_test, predictions, scores)
        hours = monitored_hours(test_valid_idx, data, fallback_step=trainer_config.step_fallback_sec)
        metrics["false_positives_per_hour"] = metrics["fp"] / hours if hours > 0 else None
        causal_pred = np.asarray(model_meta.get("causal_predictions", predictions), dtype=np.int8)
        causal_m = binary_metrics(y_test, causal_pred, scores)
        lat_info = model_meta.get("realtime_inference_latency_ms") or {}
        metrics.update({
            "offline_lookahead_delay_s": float(model_meta.get("offline_lookahead_delay_s", 0.0)),
            "causal_sensitivity": causal_m["sensitivity"],
            "causal_specificity": causal_m["specificity"],
            "causal_geometric_mean": causal_m["geometric_mean"],
            "causal_f1": causal_m["f1"],
            "causal_tp": causal_m["tp"],
            "causal_tn": causal_m["tn"],
            "causal_fp": causal_m["fp"],
            "causal_fn": causal_m["fn"],
            "realtime_latency_mean_ms": lat_info.get("mean_ms"),
            "realtime_latency_p95_ms": lat_info.get("p95_ms"),
            "outer_fold": fold_no,
            "held_out_subject": subject,
            "n_test_all_windows": int(len(test_all_idx)),
            "n_test_sensor_valid_windows": int(len(test_valid_idx)),
            "n_test_sensor_invalid_windows": int(len(test_invalid_idx)),
            "n_test_a2": int(np.sum(data["sensor_quality_class"][test_all_idx] == "A2_SENSOR_FAILURE")),
            "n_test_a3": int(np.sum(data["sensor_quality_class"][test_all_idx] == "A3_UNCERTAIN")),
            "n_test_fog_a2": int(np.sum((data["y"][test_all_idx] == 1) & (data["sensor_quality_class"][test_all_idx] == "A2_SENSOR_FAILURE"))),
            "n_test_fog_a3": int(np.sum((data["y"][test_all_idx] == 1) & (data["sensor_quality_class"][test_all_idx] == "A3_UNCERTAIN"))),
            "sensor_availability": float(len(test_valid_idx) / len(test_all_idx)) if len(test_all_idx) else None,
            "sensor_valid_monitoring_hours": hours,
            "best_params": best_params,
            "applied_signal_type": model_meta.get("applied_signal_type"),
            "applied_decision_threshold": model_meta.get("applied_decision_threshold"),
            "calibration_metadata": model_meta.get("calibration_metadata"),
            "fusion_cfs_block_scale": model_meta.get("fusion_cfs_block_scale"),
            "fusion_activity_block_scale": model_meta.get("fusion_activity_block_scale"),
            "model_metadata": {k: v for k, v in model_meta.items() if k not in {"decision_signal_test", "causal_predictions"}},
            "inner_tuning_csv": str(best_params_path),
            "elapsed_seconds": float(time.time() - fold_start),
        })

        activity_metrics = activity_branch_metrics(test_valid_idx, p_activity_test, data)
        activity_metrics.update({"outer_fold": fold_no, "held_out_subject": subject})

        row_frame = pd.DataFrame({
            "window_index": data["window_index"][test_all_idx],
            "subject_id": data["subject_id"][test_all_idx],
            "recording_id": data["recording_id"][test_all_idx],
            "segment_id": data["segment_id"][test_all_idx],
            "window_start_s": data["window_start_s"][test_all_idx],
            "window_end_s_exclusive": data["window_end_s_exclusive"][test_all_idx],
            "window_available_time_s": data["window_available_time_s"][test_all_idx],
            "y_true": data["y"][test_all_idx],
            "sensor_valid_mask": data["sensor_valid_mask"][test_all_idx],
            "sensor_quality_class": data["sensor_quality_class"][test_all_idx],
            "prediction_available": data["sensor_valid_mask"][test_all_idx],
            "decision_score": np.nan,
            "normalized_decision_score": np.nan,
            "decision_signal": np.nan,
            "decision_signal_type": str(model_meta.get("applied_signal_type", "normalized_margin")),
            "decision_score_scale": np.nan,
            "decision_threshold": float(model_meta.get("applied_decision_threshold", best_params["threshold"])),
            "median_filter_size": int(best_params["median_filter_size"]),
            "y_pred_raw": -1,
            "y_pred": -1,
            "y_pred_causal": -1,
            "offline_lookahead_delay_s": np.nan,
            "offline_effective_alert_time_s": np.nan,
            "activity_eval_mask": data["activity_supervision_mask"][test_all_idx] & data["sensor_valid_mask"][test_all_idx],
            "activity_true_code": np.where(
                data["activity_supervision_mask"][test_all_idx] & data["sensor_valid_mask"][test_all_idx],
                np.argmax(data["activity_target"][test_all_idx], axis=1) + 1,
                -1,
            ),
            "activity_pred_code": -1,
        })
        for class_idx in range(7):
            row_frame[f"activity_prob_{class_idx + 1}"] = np.nan
        local_valid_mask = data["sensor_valid_mask"][test_all_idx]
        local_positions = np.flatnonzero(local_valid_mask)
        if len(local_positions) != len(predictions):
            raise RuntimeError("Held-out prediction count does not match sensor-valid test windows.")
        row_frame.loc[local_positions, "decision_score"] = scores
        row_frame.loc[local_positions, "normalized_decision_score"] = normalized_scores
        row_frame.loc[local_positions, "decision_signal"] = model_meta.get("decision_signal_test", normalized_scores)
        row_frame.loc[local_positions, "decision_score_scale"] = model_meta["decision_score_scale_training_median_abs"]
        row_frame.loc[local_positions, "y_pred_raw"] = raw_predictions
        row_frame.loc[local_positions, "y_pred"] = predictions
        row_frame.loc[local_positions, "y_pred_causal"] = causal_pred
        delay_s = float(model_meta.get("offline_lookahead_delay_s", 0.0))
        row_frame.loc[local_positions, "offline_lookahead_delay_s"] = delay_s
        row_frame.loc[local_positions, "offline_effective_alert_time_s"] = (
            row_frame.loc[local_positions, "window_available_time_s"].to_numpy(dtype=float) + delay_s
        )
        row_frame.loc[local_positions, "activity_pred_code"] = np.argmax(p_activity_test, axis=1) + 1
        for class_idx in range(7):
            row_frame.loc[local_positions, f"activity_prob_{class_idx + 1}"] = p_activity_test[:, class_idx]
        row_frame["outer_fold"] = fold_no

        activity_rows = activity_stratum_metrics(test_valid_idx, predictions, scores, data)
        for r in activity_rows:
            r.update({"outer_fold": fold_no, "held_out_subject": subject})

        event_summary, event_rows, predicted_event_rows = evaluate_events_for_subject(
            subject, data, test_all_idx, test_valid_idx, predictions,
            step_fallback_sec=trainer_config.step_fallback_sec,
            iou_thresholds=trainer_config.event_iou_thresholds,
        )
        event_summary["outer_fold"] = fold_no

        print(
            f"[Outer {fold_no:02d}] GM={metrics['geometric_mean']} | "
            f"Sens={metrics['sensitivity']} | Spec={metrics['specificity']} | "
            f"AUC={metrics['roc_auc']} | episodes clean={event_summary['episodes_clean_sensor']} "
            f"unassessable={event_summary['episodes_fully_sensor_invalid'] + event_summary['episodes_partially_sensor_invalid']}",
            flush=True,
        )
        return {
            "metrics": metrics,
            "tuning_table": tuning_table,
            "row_frame": row_frame,
            "activity_metrics": activity_metrics,
            "activity_rows": activity_rows,
            "event_summary": event_summary,
            "event_rows": event_rows,
            "predicted_event_rows": predicted_event_rows,
        }

    if effective_n_jobs == 1:
        fold_outputs = [
            _execute_outer_fold(fold_no, subject)
            for fold_no, subject in enumerate(selected_subjects, start=1)
        ]
    else:
        print(f"Running {len(selected_subjects)} outer LOSO folds in parallel with joblib (n_jobs={effective_n_jobs})...", flush=True)
        fold_outputs = Parallel(n_jobs=effective_n_jobs, backend="loky")(
            delayed(_execute_outer_fold)(fold_no, subject)
            for fold_no, subject in enumerate(selected_subjects, start=1)
        )

    for out_item in fold_outputs:
        m = out_item["metrics"]
        fold_metrics.append(m)
        tune_tables.append(out_item["tuning_table"])
        all_prediction_rows.append(out_item["row_frame"])
        activity_rows_branch_all.append(out_item["activity_metrics"])
        activity_rows_all.extend(out_item["activity_rows"])
        event_summaries.append(out_item["event_summary"])
        event_rows_all.extend(out_item["event_rows"])
        predicted_event_rows_all.extend(out_item["predicted_event_rows"])
        for key in pooled_counts:
            pooled_counts[key] += int(m[key])
        if m["roc_auc"] is not None:
            per_subject_roc_auc.append(float(m["roc_auc"]))

    (output / "fold_metrics_partial.json").write_text(
        json.dumps(fold_metrics, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8"
    )

    predictions_df = pd.concat(all_prediction_rows, ignore_index=True) if all_prediction_rows else pd.DataFrame()
    fold_df = pd.DataFrame([{k: v for k, v in item.items() if k != "model_metadata"} for item in fold_metrics])
    tuning_df = pd.concat(tune_tables, ignore_index=True) if tune_tables else pd.DataFrame()
    event_df = pd.DataFrame(event_summaries)
    subject_metric_df = fold_df.copy()
    activity_df = pd.DataFrame(activity_rows_all)
    activity_branch_df = pd.DataFrame(activity_rows_branch_all)
    expected_pred_rows = int(sum(np.sum(data["subject_id"] == s) for s in selected_subjects))
    if len(predictions_df) != expected_pred_rows:
        raise RuntimeError(f"S? d?ng outer_loso_predictions ({len(predictions_df)}) kh?ng kh?p ({expected_pred_rows}).")
    if int(predictions_df["sensor_valid_mask"].sum()) != int(sum(x["n_test_sensor_valid_windows"] for x in fold_metrics)):
        raise RuntimeError("S? c?a s? sensor-valid trong predictions kh?ng kh?p fold metrics.")
    predictions_df.to_csv(output / "outer_loso_predictions.csv", index=False, encoding="utf-8-sig")
    fold_df.to_csv(output / "outer_loso_fold_metrics.csv", index=False, encoding="utf-8-sig")
    tuning_df.to_csv(output / "nested_inner_tuning_all_folds.csv", index=False, encoding="utf-8-sig")
    event_df.to_csv(output / "outer_loso_event_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(event_rows_all).to_csv(output / "outer_loso_ground_truth_events.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(predicted_event_rows_all).to_csv(output / "outer_loso_predicted_events.csv", index=False, encoding="utf-8-sig")
    subject_metric_df.to_csv(output / "outer_loso_subject_metrics.csv", index=False, encoding="utf-8-sig")
    activity_df.to_csv(output / "outer_loso_activity_strata_metrics.csv", index=False, encoding="utf-8-sig")
    activity_branch_df.to_csv(output / "outer_loso_activity_metrics.csv", index=False, encoding="utf-8-sig")

    pooled = pooled_metrics_from_counts(**pooled_counts)
    total_valid = int(np.sum(data["sensor_valid_mask"]))
    total_invalid = int(len(data["y"]) - total_valid)
    macro_sens_values = [x["sensitivity"] for x in fold_metrics if x["sensitivity"] is not None]
    macro_spec_values = [x["specificity"] for x in fold_metrics if x["specificity"] is not None]
    macro_gm_values = [x["geometric_mean"] for x in fold_metrics if x["geometric_mean"] is not None]
    event_clean_total = int(event_df["episodes_clean_sensor"].sum()) if len(event_df) else 0
    event_unassessable_total = int(
        event_df["episodes_fully_sensor_invalid"].sum() + event_df["episodes_partially_sensor_invalid"].sum()
    ) if len(event_df) else 0
    event_no_overlap_total = int(event_df["episodes_no_window_overlap"].sum()) if len(event_df) else 0
    event_a3_total = int(event_df["episodes_with_a3_uncertainty"].sum()) if len(event_df) else 0
    event_matched_total = int(event_df["matched_episodes_overlap_gt_0"].sum()) if len(event_df) else 0
    event_pred_assessable_total = int(event_df["n_predicted_events_assessable"].sum()) if len(event_df) else 0
    event_false_total = int(event_df["false_predicted_episodes"].sum()) if len(event_df) else 0
    event_hours_total = float(event_df["sensor_valid_monitoring_hours"].sum()) if len(event_df) else 0.0
    event_metrics_summary = {
        "ground_truth_episodes_total_evaluated_subjects": int(event_df["n_ground_truth_episodes"].sum()) if len(event_df) else 0,
        "episodes_clean_sensor": event_clean_total,
        "episodes_unassessable_sensor_invalid": event_unassessable_total,
        "episodes_no_window_overlap": event_no_overlap_total,
        "episodes_with_a3_uncertainty": event_a3_total,
        "matched_clean_episodes_overlap_gt_0": event_matched_total,
        "assessable_predicted_episodes": event_pred_assessable_total,
        "episode_sensitivity_overlap_gt_0": event_matched_total / event_clean_total if event_clean_total else None,
        "episode_precision_overlap_gt_0": event_matched_total / event_pred_assessable_total if event_pred_assessable_total else None,
        "episode_f1_overlap_gt_0": (
            2 * event_matched_total / (event_clean_total + event_pred_assessable_total)
            if event_clean_total + event_pred_assessable_total else None
        ),
        "false_predicted_episodes": event_false_total,
        "sensor_valid_monitoring_hours": event_hours_total,
        "false_episodes_per_hour": event_false_total / event_hours_total if event_hours_total > 0 else None,
        "note": "Only clean-sensor episodes enter primary Episode Sensitivity/Precision; A2/A3 or no-overlap episodes are reported separately. One-to-one overlap>0 matching is primary; IoU thresholds are sensitivity analyses.",
    }
    for threshold in trainer_config.event_iou_thresholds:
        matches_col = f"episode_matches_iou_ge_{threshold:g}"
        matched_iou = int(event_df[matches_col].sum()) if len(event_df) and matches_col in event_df else 0
        event_metrics_summary[matches_col] = matched_iou
        event_metrics_summary[f"episode_sensitivity_iou_ge_{threshold:g}"] = (
            matched_iou / event_clean_total if event_clean_total else None
        )
    summary = {
        "status": "completed",
        "trainer_version": TRAINER_VERSION,
        "dataset_version": _scalar_string(data.get("dataset_version", "")),
        "dataset_path": data["dataset_path"],
        "dataset_sha256": data["dataset_sha256"],
        "n_windows_total": int(len(data["y"])),
        "n_subjects_total": int(len(subjects)),
        "n_outer_subjects_evaluated": int(len(selected_subjects)),
        "outer_subjects_evaluated": selected_subjects,
        "is_full_22_fold_loso": bool(len(selected_subjects) == len(subjects) == 22),
        "n_features": int(data["X_features"].shape[1]),
        "n_inner_hyperparameter_combinations_per_outer_fold": int(len(candidates)),
        "n_base_svm_parameter_sets_per_inner_fold": int(n_base_svm_candidates),
        "n_sensor_valid_windows_total": total_valid,
        "n_sensor_invalid_windows_total": total_invalid,
        "n_activity_supervised_sensor_valid": int(np.sum(data["activity_supervision_mask"] & data["sensor_valid_mask"])),
        "outer_window_metrics_pooled_confusion": pooled,
        "outer_window_metrics_macro_subject": {
            "mean_sensitivity_defined_subjects": float(np.mean(macro_sens_values)) if macro_sens_values else None,
            "mean_specificity_defined_subjects": float(np.mean(macro_spec_values)) if macro_spec_values else None,
            "mean_geometric_mean_defined_subjects": float(np.mean(macro_gm_values)) if macro_gm_values else None,
            "mean_subject_roc_auc_both_classes_only": float(np.mean(per_subject_roc_auc)) if per_subject_roc_auc else None,
            "n_subjects_with_defined_roc_auc": len(per_subject_roc_auc),
            "n_subjects_with_no_fog_test_windows": int(sum(x["tp"] + x["fn"] == 0 for x in fold_metrics)),
        },
        "activity_branch_macro_subject": {
            "mean_top1_accuracy": float(activity_branch_df["top1_accuracy"].mean()) if len(activity_branch_df) else None,
            "mean_macro_f1": float(activity_branch_df["macro_f1"].mean()) if len(activity_branch_df) else None,
            "mean_balanced_accuracy": float(activity_branch_df["balanced_accuracy"].mean()) if len(activity_branch_df) else None,
            "mean_soft_target_cross_entropy": float(activity_branch_df["soft_target_cross_entropy"].mean()) if len(activity_branch_df) else None,
            "n_subjects_with_activity_eval": int(activity_branch_df["top1_accuracy"].notna().sum()) if len(activity_branch_df) else 0,
        },
        "event_metrics": event_metrics_summary,
        "offline_postprocessing_summary": {
            "median_filter_grid": list(trainer_config.median_filter_grid),
            "mean_offline_lookahead_delay_s": float(np.mean([x["offline_lookahead_delay_s"] for x in fold_metrics])) if fold_metrics else 0.0,
        },
        "causal_realtime_summary": {
            "causal_smooth_window": int(getattr(trainer_config, "causal_smooth_window", 3)),
            "hysteresis_margin": float(getattr(trainer_config, "hysteresis_margin", 0.15)),
            "causal_confirm_windows": int(getattr(trainer_config, "causal_confirm_windows", 2)),
            "pooled_window_metrics": pooled_metrics_from_counts(
                tp=sum(int(x["causal_tp"]) for x in fold_metrics),
                tn=sum(int(x["causal_tn"]) for x in fold_metrics),
                fp=sum(int(x["causal_fp"]) for x in fold_metrics),
                fn=sum(int(x["causal_fn"]) for x in fold_metrics),
            ),
            "mean_inference_latency_ms_per_window": (
                float(np.mean([x["realtime_latency_mean_ms"] for x in fold_metrics if x["realtime_latency_mean_ms"] is not None]))
                if any(x["realtime_latency_mean_ms"] is not None for x in fold_metrics) else None
            ),
            "p95_inference_latency_ms_per_window": (
                float(np.mean([x["realtime_latency_p95_ms"] for x in fold_metrics if x["realtime_latency_p95_ms"] is not None]))
                if any(x["realtime_latency_p95_ms"] is not None for x in fold_metrics) else None
            ),
        },
        "cnn_config": asdict(cnn_config),
        "trainer_config": asdict(trainer_config),
        "threshold_policy": "Per-outer-fold threshold selected only from inner subject-wise CV, applied to SVC margins normalized by the median absolute training decision score; this is not probability calibration.",
        "median_filter_policy": "Per-outer-fold median size selected only from inner subject-wise CV; filtering is isolated within continuous subject/recording/segment runs and split across time gaps.",
        "fit_scope_policy": "All learned quantities are fit within the relevant training subject partition; OOF Activity probabilities are generated by subject-disjoint CNN cross-fitting.",
        "outer_test_policy": "All held-out windows are exported; predictions/primary metrics are generated only for sensor_valid_mask=True. A2/A3 remain unpredicted and are counted as sensor-unavailable.",
        "activity_ground_truth_policy": "Activity targets are used only for CNN training and descriptive test stratification; SVM receives predicted Activity probabilities only.",
        "notes": [
            "Outer-fold raw SVM scores are not pooled for ROC-AUC/AP; ROC-AUC and AP are calculated per subject only when both FOG classes occur.",
            "Pooled sensitivity/specificity/GM/F1 are computed from held-out predictions using each outer fold's inner-CV-selected normalized-margin threshold and median-filter size.",
            "Decision-score normalization uses only the fitted SVM's training decision scores; it is a scale normalization and must not be described as probability calibration.",
            "CNN epoch count and architecture are fixed in advance in this trainer version; no held-out subject is used for early stopping.",
            "CFS uses the same correlation-based merit formula as the existing train_fog.py CFSSelector; only fold-training rows are used in fit.",
            "Median imputation uses add_indicator=False; missingness-indicator ablation is not part of this baseline version.",
            "Activity strata use ground-truth activity only for post-hoc evaluation, never as model input.",
            "False episodes/hour uses nominal sensor-valid decision time = number of valid windows x configured fallback stride (default 1.0 s).",
            "Offline low-pass preparation is zero-phase; online causal deployment requires a separate signal-processing evaluation.",
        ],
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "device": str(device),
        },
        "elapsed_seconds": float(time.time() - started),
    }
    summary["fold_metrics_file"] = str((output / "outer_loso_fold_metrics.csv").resolve())
    summary["predictions_file"] = str((output / "outer_loso_predictions.csv").resolve())
    summary["event_metrics_file"] = str((output / "outer_loso_event_metrics.csv").resolve())
    summary["activity_metrics_file"] = str((output / "outer_loso_activity_metrics.csv").resolve())
    summary["models_directory"] = str((output / "models").resolve())
    (output / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")
    write_markdown_report(summary, fold_df, event_df, output / "training_report.md")
    print(f"\nTraining completed: {output.resolve()}", flush=True)
    print(json.dumps({k: summary[k] for k in ["status", "is_full_22_fold_loso", "outer_window_metrics_pooled_confusion", "outer_window_metrics_macro_subject", "event_metrics"]}, indent=2, ensure_ascii=False, default=_json_default), flush=True)
    return summary


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_markdown_report(summary: dict[str, Any], folds: pd.DataFrame, events: pd.DataFrame, path: Path) -> None:
    pooled = summary["outer_window_metrics_pooled_confusion"]
    macro = summary["outer_window_metrics_macro_subject"]
    lines = [
        "# FoG-STAR Hybrid CNN + CFS + SVM-RBF Training Report",
        "",
        f"- Trainer: `{summary['trainer_version']}`",
        f"- Frozen dataset: `{summary['dataset_version']}`",
        f"- Dataset SHA-256: `{summary['dataset_sha256']}`",
        f"- Full 22-fold LOSO: `{summary['is_full_22_fold_loso']}`",
        f"- Subjects evaluated: {summary['n_outer_subjects_evaluated']} / {summary['n_subjects_total']}",
        "",
        "## 1. Data availability",
        "",
        f"- Total windows: {summary['n_windows_total']}",
        f"- Sensor-valid windows: {summary['n_sensor_valid_windows_total']}",
        f"- Sensor-invalid A2/A3 windows: {summary['n_sensor_invalid_windows_total']}",
        f"- Activity-supervised and sensor-valid windows: {summary['n_activity_supervised_sensor_valid']}",
        "",
        "## 2. Window-level held-out metrics",
        "",
        "Pooled values below use summed outer-test confusion counts after inner-CV-selected normalized-margin thresholding and segment-wise median filtering. Raw decision scores are not pooled for AUC/AP.",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, label in [
        ("sensitivity", "Pooled sensitivity"), ("specificity", "Pooled specificity"),
        ("geometric_mean", "Pooled GM"), ("f1", "Pooled F1"),
        ("precision_ppv", "Pooled PPV"), ("npv", "Pooled NPV"), ("accuracy", "Pooled accuracy"),
    ]:
        value = pooled.get(key)
        lines.append(f"| {label} | {value:.4f} |" if value is not None else f"| {label} | N/A |")
    lines.extend([
        "",
        f"- Macro subject sensitivity (defined subjects): {macro['mean_sensitivity_defined_subjects']}",
        f"- Macro subject specificity: {macro['mean_specificity_defined_subjects']}",
        f"- Macro subject GM (defined subjects): {macro['mean_geometric_mean_defined_subjects']}",
        f"- Mean per-subject ROC-AUC (both classes only): {macro['mean_subject_roc_auc_both_classes_only']}",
        f"- Subjects with no FOG test windows: {macro['n_subjects_with_no_fog_test_windows']}",
        "",
        "## 3. Activity CNN branch (primary-supervised test windows)",
        "",
        f"- Mean subject top-1 accuracy: {summary['activity_branch_macro_subject']['mean_top1_accuracy']}",
        f"- Mean subject macro-F1: {summary['activity_branch_macro_subject']['mean_macro_f1']}",
        f"- Mean subject balanced accuracy: {summary['activity_branch_macro_subject']['mean_balanced_accuracy']}",
        f"- Mean soft-target cross-entropy: {summary['activity_branch_macro_subject']['mean_soft_target_cross_entropy']}",
        "",
        "## 4. Event-level sensor availability",
        "",
        f"- Ground-truth episodes in evaluated subjects: {summary['event_metrics']['ground_truth_episodes_total_evaluated_subjects']}",
        f"- Clean-sensor episodes: {summary['event_metrics']['episodes_clean_sensor']}",
        f"- Unassessable due to sensor invalidity: {summary['event_metrics']['episodes_unassessable_sensor_invalid']}",
        f"- Episode sensitivity (one-to-one overlap>0): {summary['event_metrics']['episode_sensitivity_overlap_gt_0']}",
        f"- Episode precision (one-to-one overlap>0): {summary['event_metrics']['episode_precision_overlap_gt_0']}",
        f"- False predicted episodes/hour: {summary['event_metrics']['false_episodes_per_hour']}",
        "",
        "## 5. Per-subject outer folds",
        "",
        "| Subject | N valid | Sensitivity | Specificity | GM | ROC-AUC | FP/hour |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for _, row in folds.iterrows():
        def fmt(v: Any) -> str:
            return "N/A" if pd.isna(v) else f"{float(v):.4f}"
        lines.append(
            f"| {row.get('held_out_subject')} | {int(row.get('n_test_sensor_valid_windows', 0))} | "
            f"{fmt(row.get('sensitivity'))} | {fmt(row.get('specificity'))} | "
            f"{fmt(row.get('geometric_mean'))} | {fmt(row.get('roc_auc'))} | {fmt(row.get('false_positives_per_hour'))} |"
        )
    lines.extend([
        "",
        "## 6. Event metrics by held-out subject",
        "",
        "| Subject | Clean GT episodes | Fully invalid | Partial invalid | Episode sensitivity (overlap>0) | Episode precision | False episodes/hour | Median delay (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, row in events.iterrows():
        def fmt2(v: Any) -> str:
            return "N/A" if pd.isna(v) else f"{float(v):.4f}"
        lines.append(
            f"| {row.get('subject_id')} | {int(row.get('episodes_clean_sensor', 0))} | "
            f"{int(row.get('episodes_fully_sensor_invalid', 0))} | {int(row.get('episodes_partially_sensor_invalid', 0))} | "
            f"{fmt2(row.get('episode_sensitivity_overlap_gt_0'))} | {fmt2(row.get('episode_precision_overlap_gt_0'))} | "
            f"{fmt2(row.get('false_episodes_per_hour'))} | {fmt2(row.get('median_detection_delay_s'))} |"
        )
    lines.extend([
        "",
        "## 7. Leakage controls and interpretation",
        "",
        "- Outer-test subjects are excluded from all feature/model fitting.",
        "- CNN OOF probabilities for SVM meta-training are created with subject-disjoint cross-fitting.",
        "- CNN loss uses only `activity_supervision_mask & sensor_valid_mask` windows.",
        "- Median imputer, scaler and CFS are refit in each inner-training fold and the outer-training fold only.",
        "- Ground-truth Activity is not supplied to SVM; it is used only for CNN labels and post-hoc stratification.",
        "- A2/A3 windows are preserved in output but receive no model prediction and do not enter fitting.",
        "- Threshold and median-filter size are selected using inner validation only; median filtering is reset at subject/recording/segment and temporal gaps.",
        "- This is an offline evaluation; real-time causal filtering/latency requires separate validation.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Nested subject-wise LOSO trainer: 1D-CNN Activity + 944 handcrafted features + CFS + Weighted SVM-RBF."
    )
    parser.add_argument("--dataset", required=True, help="Frozen NPZ (v1.0.2 12-ch or 3pos-v2.1.0 18-ch)")
    parser.add_argument(
        "--sensor-mode",
        choices=["auto", "2pos", "3pos"],
        default="auto",
        help="Chế độ cảm biến: 2pos (12 kênh ankleL+ankleR), 3pos (18 kênh ankleL+ankleR+back), hoặc auto",
    )
    parser.add_argument("--expected-sha256", default=CANONICAL_FROZEN_SHA256, help="Expected SHA-256 of the frozen artifact; tự động bỏ qua hash v1.0.2 khi --sensor-mode 3pos")
    parser.add_argument("--output", default="reports/train_fog_hybrid_v0_1_3", help="Output directory")
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--oof-cnn-folds", type=int, default=3)
    parser.add_argument("--cnn-epochs", type=int, default=25)
    parser.add_argument("--cnn-batch-size", type=int, default=128)
    parser.add_argument("--cnn-learning-rate", type=float, default=1e-3)
    parser.add_argument("--cnn-weight-decay", type=float, default=1e-4)
    parser.add_argument("--cnn-dropout", type=float, default=0.25)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
    parser.add_argument("--n-jobs", type=int, default=1, help="Số worker song song bằng joblib cho các outer LOSO folds (ví dụ 6 hoặc 8)")
    parser.add_argument("--seed", type=int, default=42) 
    parser.add_argument("--c-grid", default="0.001,0.01,0.1,1,10,100", help="Expanded C grid; tune only inside inner CV")
    parser.add_argument("--gamma-grid", default="scale,auto,0.001,0.01,0.1", help="RBF gamma grid; accepts scale, auto and positive numbers")
    parser.add_argument("--class-weight-grid", default="balanced,none,custom", help="SVM class weights to compare in inner CV: balanced, none, custom")
    parser.add_argument("--alpha-grid", default="0,0.5,1")
    parser.add_argument("--k-grid", default="35,45,55")
    parser.add_argument("--margin-threshold-grid", default="-0.5,-0.25,-0.15,0,0.15,0.25,0.5", help="Threshold grid on normalized SVC margins (negative, 0, positive)")
    parser.add_argument("--prob-threshold-grid", default="0.3,0.4,0.5,0.6,0.7", help="Threshold grid on Group-aware OOF Platt-calibrated probabilities (0..1)")
    parser.add_argument("--threshold-grid", default=None, help="Deprecated alias overriding margin-threshold-grid")
    parser.add_argument("--calibration-mode", choices=["norm_margin", "auto", "platt"], default="auto", help="Group-aware OOF Platt calibration with automatic fallback (auto), forced (platt), or margin only (norm_margin)")
    parser.add_argument("--oof-calibration-folds", type=int, default=3, help="Group CV folds for leakage-free OOF SVM calibration scores")
    parser.add_argument("--no-subject-balanced-cnn", action="store_true", help="Disable inverse subject-count weighting in CNN Activity loss")
    parser.add_argument("--no-block-norm", action="store_true", help="Disable training-only L2 block normalization between X_CFS and P_activity")
    parser.add_argument("--median-filter-grid", default="1,3,5,7", help="Odd median-filter window sizes (1,3,5,7); 1 disables filtering")
    parser.add_argument("--causal-smooth-window", type=int, default=3, help="Trailing causal median window for Stage 5B real-time evaluation")
    parser.add_argument("--hysteresis-margin", type=float, default=0.15, help="Hysteresis exit margin below high threshold for Stage 5B")
    parser.add_argument("--causal-confirm-windows", type=int, default=2, help="Consecutive positive windows required to trigger Stage 5B alarm")
    parser.add_argument("--custom-fog-weight-ratio", type=float, default=2.0, help="Positive class (FOG) weight ratio when class-weight=custom")
    parser.add_argument("--svm-cache-size-mb", type=float, default=1024.0)
    parser.add_argument("--step-fallback-sec", type=float, default=1.0)
    parser.add_argument("--outer-subjects", default=None, help="Comma-separated subjects for DEVELOPMENT runs only; omit for full LOSO")
    parser.add_argument("--dry-run", action="store_true", help="Validate frozen NPZ and outer splits without fitting models")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.inner_folds < 2 or args.oof_cnn_folds < 2:
        raise SystemExit("--inner-folds v? --oof-cnn-folds ph?i >=2.")
    if args.cnn_epochs < 1 or args.cnn_batch_size < 2 or args.cnn_learning_rate <= 0:
        raise SystemExit("CNN epochs/batch-size/learning-rate kh?ng h?p l?.")
    if args.svm_cache_size_mb <= 0 or args.step_fallback_sec <= 0:
        raise SystemExit("SVM cache v? step fallback ph?i >0.")

    if args.sensor_mode == "3pos":
        expected_ver = SUPPORTED_DATASET_VERSION_3POS
        expected_sha = None if args.expected_sha256 == CANONICAL_FROZEN_SHA256 else (args.expected_sha256 or None)
        require_canonical = False
    elif args.sensor_mode == "2pos":
        expected_ver = SUPPORTED_DATASET_VERSION
        expected_sha = args.expected_sha256 or None
        require_canonical = True
    else:  # auto
        expected_ver = SUPPORTED_DATASET_VERSION
        expected_sha = None if args.expected_sha256 == "" else (args.expected_sha256 or None)
        require_canonical = (expected_sha == CANONICAL_FROZEN_SHA256)

    data = load_frozen_dataset(
        args.dataset,
        expected_dataset_version=expected_ver,
        expected_sha256=expected_sha,
        require_canonical_shape=require_canonical,
    )
    trainer_cfg = TrainerConfig(
        inner_folds=args.inner_folds,
        oof_cnn_folds=args.oof_cnn_folds,
        seed=args.seed,
        c_grid=parse_float_grid(args.c_grid, name="c-grid"),
        gamma_grid=parse_gamma_grid(args.gamma_grid),
        class_weight_grid=parse_class_weight_grid(args.class_weight_grid),
        alpha_grid=parse_float_grid(args.alpha_grid, name="alpha-grid"),
        k_grid=tuple(int(float(x.strip())) for x in args.k_grid.split(",") if x.strip()),
        margin_threshold_grid=parse_float_grid(args.margin_threshold_grid, name="margin-threshold-grid"),
        prob_threshold_grid=parse_float_grid(args.prob_threshold_grid, name="prob-threshold-grid"),
        threshold_grid=(parse_float_grid(args.threshold_grid, name="threshold-grid") if args.threshold_grid is not None else None),
        median_filter_grid=parse_odd_int_grid(args.median_filter_grid, name="median-filter-grid"),
        custom_fog_weight_ratio=args.custom_fog_weight_ratio,
        svm_cache_size_mb=args.svm_cache_size_mb,
        step_fallback_sec=args.step_fallback_sec,
        causal_smooth_window=args.causal_smooth_window,
        hysteresis_margin=args.hysteresis_margin,
        causal_confirm_windows=args.causal_confirm_windows,
        normalize_fusion_blocks=not args.no_block_norm,
        calibration_mode=args.calibration_mode,
        oof_calibration_folds=args.oof_calibration_folds,
    )
    cnn_cfg = CNNConfig(
        epochs=args.cnn_epochs,
        batch_size=args.cnn_batch_size,
        learning_rate=args.cnn_learning_rate,
        weight_decay=args.cnn_weight_decay,
        dropout=args.cnn_dropout,
        seed=args.seed,
        device=args.device,
        subject_balanced_loss=not args.no_subject_balanced_cnn,
    )
    if args.n_jobs < 1:
        raise SystemExit("--n-jobs phải >= 1.")
    device = resolve_device(args.device)
    if args.n_jobs > 1 and device.type == "cuda":
        raise SystemExit("Chỉ dùng --n-jobs > 1 khi chạy với --device cpu.")
    outer_subjects = [x.strip() for x in args.outer_subjects.split(",") if x.strip()] if args.outer_subjects else None
    result = run_training(
        data, args.output,
        trainer_config=trainer_cfg,
        cnn_config=cnn_cfg,
        device=device,
        outer_subjects=outer_subjects,
        dry_run=args.dry_run,
        n_jobs=args.n_jobs,
    )
    print(json.dumps(result if args.dry_run else {
        "status": result["status"],
        "is_full_22_fold_loso": result["is_full_22_fold_loso"],
        "summary": str((Path(args.output) / "training_summary.json").resolve()),
        "report": str((Path(args.output) / "training_report.md").resolve()),
    }, indent=2, ensure_ascii=False, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
