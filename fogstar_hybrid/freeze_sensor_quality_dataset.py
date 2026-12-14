#!/usr/bin/env python3
"""Freeze FoG-STAR Sensor Quality Dataset v1.0.2.

Merges:
  1. Dual-branch preprocessed NPZ (`fogstar_hybrid_all.npz` from fogstar_hybrid.py v0.5.0)
  2. Extracted 944-feature NPZ (`features_944_full.npz` from fogstar_feature_extractor.py v0.3.0)
  3. Verified Temporal QA windows CSV (`temporal_qa_v012_windows.csv` from audit_sensor_temporal_overlap.py v0.1.2)

Performs fail-closed composite metadata alignment across all 5,326 windows,
preserves both original (v0.2.1) and revised (Temporal QA v0.1.2) sensor masks,
never alters feature values or deletes windows, computes SHA-256 digests, and
emits a reproducible frozen NPZ + manifest + subject summary + Markdown report.

Usage:
  python freeze_sensor_quality_dataset.py \
    --prep-npz "data/fogstar_hybrid_all.npz" \
    --feature-npz "data/features_944_full.npz" \
    --temporal-qa-windows-csv "reports/temporal_qa_v011_windows.csv" \
    --out-npz "data/fogstar_sensor_quality_dataset_v1.npz" \
    --out-report "reports/fogstar_sensor_quality_dataset_v1"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FROZEN_DATASET_VERSION = "fogstar-sensor-quality-dataset-v1.0.2"
FROZEN_DATASET_VERSION_3POS = "fogstar-sensor-quality-dataset-3pos-v2.1.0"
FREEZER_IMPLEMENTATION_VERSION = "freeze-sensor-quality-builder-2.1.0"

CANONICAL_N_WINDOWS = 5326
CANONICAL_N_FEATURES = 944
CANONICAL_N_FEATURES_3POS = 1434
CANONICAL_N_SUBJECTS = 22
CANONICAL_WINDOW_SAMPLES = 120
CANONICAL_N_CHANNELS = 12
CANONICAL_N_CHANNELS_3POS = 18
CANONICAL_N_ACTIVITIES = 7

DEFAULT_CHANNEL_NAMES = [
    "ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z",
    "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z",
    "ankleR_acc_x", "ankleR_acc_y", "ankleR_acc_z",
    "ankleR_gyro_x", "ankleR_gyro_y", "ankleR_gyro_z",
]
DEFAULT_CHANNEL_NAMES_3POS = DEFAULT_CHANNEL_NAMES + [
    "back_acc_x", "back_acc_y", "back_acc_z",
    "back_gyro_x", "back_gyro_y", "back_gyro_z",
]
DEFAULT_ACTIVITY_NAMES = [
    "Walking",
    "Sit",
    "Stand",
    "Sit-to-Stand",
    "Stand-to-Sit",
    "Turn Right",
    "Turn Left",
]

REQUIRED_QA_BASE_COLUMNS = {
    "window_index",
    "subject_id",
    "recording_id",
    "session_id",
    "task_id",
    "y_fog",
    "left_simultaneous_channels",
    "right_simultaneous_channels",
    "left_overlap_samples",
    "right_overlap_samples",
    "left_temporal_status",
    "right_temporal_status",
    "temporal_qa_status",
    "original_sensor_valid_mask",
    "revised_sensor_valid_mask",
}

QA_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "window_start": ("window_start", "window_start_s"),
    "window_end": ("window_end", "window_end_s_exclusive"),
    "revised_ankleL_valid": ("revised_ankleL_valid", "revised_ankleL_valid_mask"),
    "revised_ankleR_valid": ("revised_ankleR_valid", "revised_ankleR_valid_mask"),
    "original_quality_class": ("original_quality_class", "original_sensor_quality_class"),
    "revised_quality_class": ("revised_quality_class", "revised_sensor_quality_class"),
}

OPTIONAL_3POS_QA_ALIASES: dict[str, tuple[str, ...]] = {
    "revised_back_valid": ("revised_back_valid", "revised_back_valid_mask"),
    "revised_back_quality_class": ("revised_back_quality_class", "back_quality_class"),
    "back_temporal_status": ("back_temporal_status",),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_qa_column(df: pd.DataFrame, canonical: str) -> pd.Series:
    if canonical in df.columns:
        return df[canonical]
    for alias in QA_COLUMN_ALIASES.get(canonical, ()):
        if alias in df.columns:
            return df[alias]
    raise ValueError(f"Temporal QA windows CSV missing required column '{canonical}' (aliases: {QA_COLUMN_ALIASES.get(canonical, ())})")


def _as_bool_series(series: pd.Series, col_name: str) -> np.ndarray:
    out = np.zeros(len(series), dtype=bool)
    for i, val in enumerate(series.tolist()):
        if isinstance(val, (bool, np.bool_)):
            out[i] = bool(val)
        elif pd.isna(val):
            raise ValueError(f"Missing boolean value in {col_name} at row {i}")
        elif isinstance(val, (int, np.integer, float, np.floating)) and val in (0, 1):
            out[i] = bool(int(val))
        else:
            txt = str(val).strip().lower()
            if txt in {"true", "1", "yes", "y"}:
                out[i] = True
            elif txt in {"false", "0", "no", "n"}:
                out[i] = False
            else:
                raise ValueError(f"Invalid boolean value {val!r} in {col_name} at row {i}")
    return out


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _get_npz_array(npz: Any, candidates: tuple[str, ...], required: bool = True) -> np.ndarray | None:
    for key in candidates:
        if key in npz.files:
            return np.asarray(npz[key])
    if required:
        raise KeyError(f"NPZ missing required key (tried {candidates}). Available: {sorted(npz.files)}")
    return None


def _compare_string_arrays(a: np.ndarray, b: np.ndarray, label: str, case_insensitive: bool = False) -> None:
    sa = np.array([str(x).strip() for x in a], dtype=str)
    sb = np.array([str(x).strip() for x in b], dtype=str)
    if case_insensitive:
        sa = np.char.upper(sa)
        sb = np.char.upper(sb)
    if not np.array_equal(sa, sb):
        mismatch_idx = np.flatnonzero(sa != sb)[:5]
        examples = [(int(i), str(sa[i]), str(sb[i])) for i in mismatch_idx]
        raise ValueError(f"Metadata alignment mismatch on '{label}' (first mismatches: {examples})")


def _compare_numeric_arrays(a: np.ndarray, b: np.ndarray, label: str, atol: float = 1e-5) -> None:
    fa = np.asarray(a, dtype=np.float64)
    fb = np.asarray(b, dtype=np.float64)
    if not np.allclose(fa, fb, rtol=0.0, atol=atol, equal_nan=True):
        diff_idx = np.flatnonzero(~np.isclose(fa, fb, rtol=0.0, atol=atol, equal_nan=True))[:5]
        examples = [(int(i), float(fa[i]), float(fb[i])) for i in diff_idx]
        raise ValueError(f"Numeric alignment mismatch on '{label}' (first mismatches: {examples})")


def freeze_dataset(
    prep_path: Path,
    feat_path: Path,
    qa_win_path: Path,
    out_npz_path: Path,
    out_prefix: Path,
    *,
    qa_summary_path: Path | None = None,
    mask_summary_path: Path | None = None,
    events_csv_path: Path | None = None,
    include_x_fog: bool = False,
    allow_subset: bool = False,
    expected_windows: int = CANONICAL_N_WINDOWS,
    expected_features: int = CANONICAL_N_FEATURES,
    sensor_mode: str = "2pos",
) -> dict[str, Any]:
    if sensor_mode not in {"2pos", "3pos"}:
        raise ValueError(f"Unsupported sensor_mode: {sensor_mode!r}; expected '2pos' or '3pos'.")
    is_3pos = (sensor_mode == "3pos")
    dataset_version = FROZEN_DATASET_VERSION_3POS if is_3pos else FROZEN_DATASET_VERSION
    expected_channels = CANONICAL_N_CHANNELS_3POS if is_3pos else CANONICAL_N_CHANNELS
    default_ch_names = DEFAULT_CHANNEL_NAMES_3POS if is_3pos else DEFAULT_CHANNEL_NAMES
    
    for p, desc in [(prep_path, "prep-npz"), (feat_path, "feature-npz"), (qa_win_path, "temporal-qa-windows-csv")]:
        if not p.is_file():
            raise FileNotFoundError(f"Missing required {desc}: {p}")

    df_qa = pd.read_csv(qa_win_path)
    missing_qa_cols = sorted(REQUIRED_QA_BASE_COLUMNS - set(df_qa.columns))
    if missing_qa_cols:
        raise ValueError(f"Temporal QA windows CSV missing required columns: {missing_qa_cols}")
    for alias_key in QA_COLUMN_ALIASES:
        _resolve_qa_column(df_qa, alias_key)

    if df_qa["window_index"].duplicated().any():
        dups = df_qa.loc[df_qa["window_index"].duplicated(), "window_index"].tolist()[:10]
        raise ValueError(f"Duplicate window_index values in Temporal QA CSV: {dups}")

    df_qa = df_qa.sort_values("window_index", ascending=True).reset_index(drop=True)
    n_qa = len(df_qa)
    expected_indices = np.arange(n_qa, dtype=np.int64)
    if not np.array_equal(df_qa["window_index"].to_numpy(dtype=np.int64), expected_indices):
        raise ValueError("Temporal QA CSV window_index must form a contiguous 0..N-1 sequence.")

    with np.load(prep_path, allow_pickle=False) as prep, np.load(feat_path, allow_pickle=False) as feat:
        X_feat = np.asarray(_get_npz_array(feat, ("X_features", "X")), dtype=np.float32)
        X_act_prep = np.asarray(_get_npz_array(prep, ("X_activity",)), dtype=np.float32)
        X_act_feat = _get_npz_array(feat, ("X_activity",), required=False)

        actual_expected_features = CANONICAL_N_FEATURES_3POS if is_3pos else expected_features
        if X_feat.ndim != 2 or X_feat.shape[1] != actual_expected_features:
            raise ValueError(
                f"Expected X_features shape (N, {actual_expected_features}) for {sensor_mode}, got {X_feat.shape}"
            )
        n = int(X_feat.shape[0])

        if X_act_prep.ndim != 3 or X_act_prep.shape != (n, CANONICAL_WINDOW_SAMPLES, expected_channels):
            raise ValueError(
                f"Expected X_activity shape ({n}, {CANONICAL_WINDOW_SAMPLES}, {expected_channels}), "
                f"got {X_act_prep.shape}"
            )
        if n_qa != n:
            raise ValueError(f"Row count mismatch: NPZ N={n} vs Temporal QA CSV N={n_qa}")

        if not allow_subset and n != expected_windows:
            raise ValueError(f"Expected canonical N={expected_windows} windows, got {n}")

        # Numerical integrity checks (preserve NaNs in X_features, forbid Inf everywhere)
        if np.isinf(X_feat).any():
            raise ValueError("X_features contains Inf/-Inf values; cannot freeze.")
        if not np.isfinite(X_act_prep).all():
            raise ValueError("X_activity contains NaN/Inf values; cannot freeze.")
        if X_act_feat is not None:
            if X_act_feat.shape != X_act_prep.shape or not np.allclose(X_act_feat, X_act_prep, rtol=0.0, atol=1e-5):
                raise ValueError("X_activity mismatch between prep-npz and feature-npz.")

        feature_names = np.asarray(_get_npz_array(feat, ("feature_names",)), dtype=str).reshape(-1)
        if len(feature_names) != actual_expected_features or len(set(feature_names.tolist())) != actual_expected_features:
            raise ValueError(f"feature_names must contain {actual_expected_features} unique names.")

        # Extract & cross-check composite metadata across prep_npz, feature_npz, and df_qa
        window_id_prep = np.asarray(_get_npz_array(prep, ("window_id",)), dtype=np.int64)
        if window_id_prep.shape != (n,):
            raise ValueError(f"window_id in prep-npz must have shape ({n},), got {window_id_prep.shape}")
        if len(np.unique(window_id_prep)) != n:
            raise ValueError("window_id in prep-npz contains duplicates.")
        window_id_feat = _get_npz_array(feat, ("window_id",), required=False)
        if window_id_feat is not None:
            _compare_numeric_arrays(window_id_prep, window_id_feat, "window_id (prep vs feat)", atol=0.0)

        subj_prep = np.asarray(_get_npz_array(prep, ("subject_id",)), dtype=str)
        subj_feat = np.asarray(_get_npz_array(feat, ("subject_id",)), dtype=str)
        subj_qa = df_qa["subject_id"].astype(str).to_numpy()
        _compare_string_arrays(subj_prep, subj_feat, "subject_id (prep vs feat)")
        _compare_string_arrays(subj_feat, subj_qa, "subject_id (feat vs qa)")

        n_subjects = len(set(subj_feat.tolist()))
        if not allow_subset and n_subjects != CANONICAL_N_SUBJECTS:
            raise ValueError(f"Expected {CANONICAL_N_SUBJECTS} unique subjects, got {n_subjects}")

        rec_prep = np.asarray(_get_npz_array(prep, ("recording_id",)), dtype=str)
        rec_feat = np.asarray(_get_npz_array(feat, ("recording_id",)), dtype=str)
        rec_qa = df_qa["recording_id"].astype(str).to_numpy()
        _compare_string_arrays(rec_prep, rec_feat, "recording_id (prep vs feat)", case_insensitive=True)
        _compare_string_arrays(rec_feat, rec_qa, "recording_id (feat vs qa)", case_insensitive=True)

        # Verify subject_id matches Sxx prefix of recording_id
        for i, (s_val, r_val) in enumerate(zip(subj_feat, rec_feat)):
            m = re.match(r"^(S\d+)", str(r_val).strip().upper())
            if not m or m.group(1) != str(s_val).strip().upper():
                raise ValueError(f"Row {i}: subject_id {s_val!r} inconsistent with recording_id {r_val!r}")

        sess_prep = np.asarray(_get_npz_array(prep, ("session_id",)), dtype=np.int32)
        sess_feat = np.asarray(_get_npz_array(feat, ("session_id",)), dtype=np.int32)
        sess_qa = df_qa["session_id"].to_numpy(dtype=np.int32)
        _compare_numeric_arrays(sess_prep, sess_feat, "session_id (prep vs feat)", atol=0.0)
        _compare_numeric_arrays(sess_feat, sess_qa, "session_id (feat vs qa)", atol=0.0)

        task_prep = np.asarray(_get_npz_array(prep, ("task_id",)), dtype=np.int32)
        task_feat = np.asarray(_get_npz_array(feat, ("task_id",)), dtype=np.int32)
        task_qa = df_qa["task_id"].to_numpy(dtype=np.int32)
        _compare_numeric_arrays(task_prep, task_feat, "task_id (prep vs feat)", atol=0.0)
        _compare_numeric_arrays(task_feat, task_qa, "task_id (feat vs qa)", atol=0.0)

        seg_prep = np.asarray(_get_npz_array(prep, ("segment_id",)), dtype=np.int32)
        seg_feat = np.asarray(_get_npz_array(feat, ("segment_id",)), dtype=np.int32)
        _compare_numeric_arrays(seg_prep, seg_feat, "segment_id (prep vs feat)", atol=0.0)
        keys_verified = [
            "window_index",
            "subject_id",
            "recording_id",
            "session_id",
            "task_id",
            "segment_id (prep vs feat)",
            "window_id (prep vs feat)" if window_id_feat is not None else "window_id (prep only; unique)",
            "window_start_s",
            "window_end_s_exclusive",
            "y",
            "X_activity",
        ]
        if "segment_id" in df_qa.columns and df_qa["segment_id"].notna().all():
            seg_qa = df_qa["segment_id"].to_numpy(dtype=np.int32)
            _compare_numeric_arrays(seg_feat, seg_qa, "segment_id (feat vs qa)", atol=0.0)
            keys_verified.append("segment_id (feat vs qa)")

        wstart_prep = np.asarray(_get_npz_array(prep, ("window_start_s",)), dtype=np.float64)
        wstart_feat = np.asarray(_get_npz_array(feat, ("window_start_s",)), dtype=np.float64)
        wstart_qa = _resolve_qa_column(df_qa, "window_start").to_numpy(dtype=np.float64)
        _compare_numeric_arrays(wstart_prep, wstart_feat, "window_start_s (prep vs feat)", atol=1e-5)
        _compare_numeric_arrays(wstart_feat, wstart_qa, "window_start_s (feat vs qa)", atol=1e-5)

        wend_prep = np.asarray(_get_npz_array(prep, ("window_end_s_exclusive",)), dtype=np.float64)
        wend_feat_raw = _get_npz_array(feat, ("window_end_s_exclusive",), required=False)
        wend_qa = _resolve_qa_column(df_qa, "window_end").to_numpy(dtype=np.float64)
        if wend_feat_raw is not None:
            _compare_numeric_arrays(wend_prep, wend_feat_raw, "window_end_s_exclusive (prep vs feat)", atol=1e-5)
        _compare_numeric_arrays(wend_prep, wend_qa, "window_end_s_exclusive (prep vs qa)", atol=1e-5)

        y_prep = np.asarray(_get_npz_array(prep, ("y",)), dtype=np.int8)
        y_feat = np.asarray(_get_npz_array(feat, ("y",)), dtype=np.int8)
        y_qa = df_qa["y_fog"].to_numpy(dtype=np.int8)
        if not np.isin(y_feat, [0, 1]).all():
            raise ValueError("Binary FOG target y must only contain 0 or 1.")
        _compare_numeric_arrays(y_prep, y_feat, "y (prep vs feat)", atol=0.0)
        _compare_numeric_arrays(y_feat, y_qa, "y (feat vs qa)", atol=0.0)

        # Activity targets & supervision masks
        act_target = np.asarray(_get_npz_array(prep, ("activity_target",)), dtype=np.float32)
        if act_target.shape != (n, CANONICAL_N_ACTIVITIES) or not np.isfinite(act_target).all():
            raise ValueError(f"Invalid activity_target shape or non-finite entries: {act_target.shape}")
        act_cov = np.asarray(_get_npz_array(prep, ("activity_coverage",)), dtype=np.float32)
        act_sup_mask = np.asarray(_get_npz_array(prep, ("activity_supervision_mask",)), dtype=bool)
        act_part_mask = np.asarray(_get_npz_array(prep, ("activity_partial_mask",)), dtype=bool)
        act_weight = np.asarray(_get_npz_array(prep, ("activity_loss_weight",)), dtype=np.float32)
        act_zero_cnt = np.asarray(_get_npz_array(prep, ("activity_zero_count",)), dtype=np.int16)
        act_miss_cnt = np.asarray(_get_npz_array(prep, ("activity_missing_count",)), dtype=np.int16)
        act_unk_cnt = np.asarray(_get_npz_array(prep, ("activity_unknown_count",)), dtype=np.int16)
        one_dimensional_activity_fields = {
            "activity_coverage": act_cov,
            "activity_supervision_mask": act_sup_mask,
            "activity_partial_mask": act_part_mask,
            "activity_loss_weight": act_weight,
            "activity_zero_count": act_zero_cnt,
            "activity_missing_count": act_miss_cnt,
            "activity_unknown_count": act_unk_cnt,
        }
        for field_name, values in one_dimensional_activity_fields.items():
            if values.shape != (n,):
                raise ValueError(f"{field_name} must have shape ({n},), got {values.shape}")

        # The feature extractor copies these per-window fields. Verify them
        # whenever present so a same-sized but reordered/mismatched NPZ fails closed.
        copied_activity_fields = {
            "activity_target": act_target,
            "activity_coverage": act_cov,
            "activity_supervision_mask": act_sup_mask,
            "activity_partial_mask": act_part_mask,
            "activity_loss_weight": act_weight,
            "activity_zero_count": act_zero_cnt,
            "activity_missing_count": act_miss_cnt,
            "activity_unknown_count": act_unk_cnt,
        }
        for field_name, prep_values in copied_activity_fields.items():
            feat_values = _get_npz_array(feat, (field_name,), required=False)
            if feat_values is not None:
                if np.asarray(feat_values).shape != prep_values.shape:
                    raise ValueError(f"{field_name} shape mismatch between prep-npz and feature-npz.")
                _compare_numeric_arrays(prep_values, feat_values, f"{field_name} (prep vs feat)", atol=1e-6)

        if act_sup_mask.any():
            row_sums = act_target[act_sup_mask].sum(axis=1)
            if not np.allclose(row_sums, 1.0, rtol=0.0, atol=1e-4):
                raise ValueError("Supervised activity_target rows do not sum to 1.0.")
        zero_cov = act_cov == 0.0
        if zero_cov.any() and not np.allclose(act_target[zero_cov], 0.0, rtol=0.0, atol=1e-6):
            raise ValueError("Windows with activity_coverage == 0 must have all-zero activity_target.")

        # Sensor quality masks & Temporal QA columns
        orig_valid_mask = _as_bool_series(df_qa["original_sensor_valid_mask"], "original_sensor_valid_mask")
        rev_valid_mask = _as_bool_series(df_qa["revised_sensor_valid_mask"], "revised_sensor_valid_mask")
        rev_ankleL_valid = _as_bool_series(_resolve_qa_column(df_qa, "revised_ankleL_valid"), "revised_ankleL_valid")
        rev_ankleR_valid = _as_bool_series(_resolve_qa_column(df_qa, "revised_ankleR_valid"), "revised_ankleR_valid")
        at_least_one_valid = rev_ankleL_valid | rev_ankleR_valid
        ankle_pair_valid_mask = rev_ankleL_valid & rev_ankleR_valid
        allowed_q = {"A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS", "A2_SENSOR_FAILURE", "A3_UNCERTAIN"}

        if is_3pos:
            for opt_key in OPTIONAL_3POS_QA_ALIASES:
                # Bắt buộc có đủ các cột Back từ Temporal QA khi chạy 3pos
                if opt_key not in df_qa.columns and not any(a in df_qa.columns for a in OPTIONAL_3POS_QA_ALIASES[opt_key]):
                    raise ValueError(
                        f"3pos freeze requires column '{opt_key}' (aliases: {OPTIONAL_3POS_QA_ALIASES[opt_key]}) in Temporal QA CSV."
                    )
            rev_back_valid = _as_bool_series(
                next(df_qa[c] for c in OPTIONAL_3POS_QA_ALIASES["revised_back_valid"] if c in df_qa.columns),
                "revised_back_valid",
            )
            rev_back_qclass = (
                next(df_qa[c] for c in OPTIONAL_3POS_QA_ALIASES["revised_back_quality_class"] if c in df_qa.columns)
                .astype(str).str.strip().to_numpy()
            )
            back_tstatus = (
                next(df_qa[c] for c in OPTIONAL_3POS_QA_ALIASES["back_temporal_status"] if c in df_qa.columns)
                .astype(str).str.strip().to_numpy()
            )
            unexpected_back_q = set(rev_back_qclass.tolist()) - allowed_q
            if unexpected_back_q:
                raise ValueError(f"Unexpected revised_back_quality_class values: {unexpected_back_q}")
            expected_back_valid = np.isin(rev_back_qclass, ["A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS"])
            if not np.array_equal(rev_back_valid, expected_back_valid):
                raise ValueError("revised_back_valid conflicts with revised_back_quality_class.")
            full_3pos_valid_mask = ankle_pair_valid_mask & rev_back_valid
        else:
            rev_back_valid = np.zeros(n, dtype=bool)
            rev_back_qclass = np.full(n, "NOT_APPLICABLE", dtype="U32")
            back_tstatus = np.full(n, "NOT_APPLICABLE", dtype="U32")
            full_3pos_valid_mask = np.zeros(n, dtype=bool)

        back_a2_mask = rev_back_qclass == "A2_SENSOR_FAILURE"
        back_a3_mask = rev_back_qclass == "A3_UNCERTAIN"

        orig_qclass = _resolve_qa_column(df_qa, "original_quality_class").astype(str).str.strip().to_numpy()
        rev_qclass = _resolve_qa_column(df_qa, "revised_quality_class").astype(str).str.strip().to_numpy()
        
        unexpected_rev_q = set(rev_qclass.tolist()) - allowed_q
        unexpected_orig_q = set(orig_qclass.tolist()) - allowed_q
        if unexpected_rev_q:
            raise ValueError(f"Unexpected revised_quality_class values: {unexpected_rev_q}")
        if unexpected_orig_q:
            raise ValueError(f"Unexpected original_quality_class values: {unexpected_orig_q}")

        # A2 and A3 are both excluded from model fitting, but they are
        # different QA outcomes and must never be conflated in the reports.
        a2_mask = rev_qclass == "A2_SENSOR_FAILURE"
        a3_mask = rev_qclass == "A3_UNCERTAIN"
        orig_a2_mask = orig_qclass == "A2_SENSOR_FAILURE"
        orig_a3_mask = orig_qclass == "A3_UNCERTAIN"
        expected_rev_valid = np.isin(rev_qclass, ["A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS"])
        expected_orig_valid = np.isin(orig_qclass, ["A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS"])
        if not np.array_equal(rev_valid_mask, expected_rev_valid):
            raise ValueError("revised_sensor_valid_mask conflicts with revised_quality_class.")
        if not np.array_equal(orig_valid_mask, expected_orig_valid):
            raise ValueError("original_sensor_valid_mask conflicts with original_quality_class.")
        expected_primary_mask = full_3pos_valid_mask if is_3pos else ankle_pair_valid_mask
        if not np.array_equal(rev_valid_mask, expected_primary_mask):
            raise ValueError(
                f"revised_sensor_valid_mask does not match {'full_3pos_valid_mask' if is_3pos else 'ankle_pair_valid_mask'}."
            )

        rev_ankleL_qclass = np.where(
            ~rev_ankleL_valid, "A2_SENSOR_FAILURE",
            np.where(rev_qclass == "A1_PHYSIOLOGICAL_STILLNESS", "A1_PHYSIOLOGICAL_STILLNESS", "A0_NORMAL"),
        )
        rev_ankleR_qclass = np.where(
            ~rev_ankleR_valid, "A2_SENSOR_FAILURE",
            np.where(rev_qclass == "A1_PHYSIOLOGICAL_STILLNESS", "A1_PHYSIOLOGICAL_STILLNESS", "A0_NORMAL"),
        )

        tqa_status = df_qa["temporal_qa_status"].astype(str).str.strip().to_numpy()
        # Enforce the v0.1.2 Temporal QA decision: an original A2 window
        # with insufficient simultaneous evidence must remain excluded as A3.
        a2_insufficient = orig_a2_mask & (tqa_status == "INSUFFICIENT_OVERLAP")
        invalid_a2_insufficient = a2_insufficient & (
            (rev_qclass != "A3_UNCERTAIN") | rev_valid_mask
        )
        if invalid_a2_insufficient.any():
            bad_idx = np.flatnonzero(invalid_a2_insufficient)[:10].tolist()
            raise ValueError(
                "Temporal QA policy violation: original A2 + INSUFFICIENT_OVERLAP "
                "must be revised to A3_UNCERTAIN with sensor_valid_mask=False; "
                f"violating window_index values: {bad_idx}"
            )
        l_tstatus = df_qa["left_temporal_status"].astype(str).str.strip().to_numpy()
        r_tstatus = df_qa["right_temporal_status"].astype(str).str.strip().to_numpy()
        l_sim_ch = df_qa["left_simultaneous_channels"].to_numpy(dtype=np.int16)
        r_sim_ch = df_qa["right_simultaneous_channels"].to_numpy(dtype=np.int16)
        l_ov_samp = df_qa["left_overlap_samples"].to_numpy(dtype=np.int16)
        r_ov_samp = df_qa["right_overlap_samples"].to_numpy(dtype=np.int16)

        nan_per_win = np.isnan(X_feat).sum(axis=1).astype(np.int16)
        fog_subjects = {s for s in np.unique(subj_feat) if int(y_feat[subj_feat == s].sum()) > 0}
        has_fog_subj_arr = np.array([s in fog_subjects for s in subj_feat], dtype=bool)

        if "channel_names" in prep.files:
            channel_names = np.asarray(prep["channel_names"], dtype=str).reshape(-1)
            if channel_names.tolist() != list(default_ch_names):
                raise ValueError(
                    f"channel_names order/schema mismatch for {sensor_mode}: "
                    f"expected {list(default_ch_names)}, got {channel_names.tolist()}"
                )
        else:
            channel_names = np.asarray(default_ch_names, dtype=str)

        prep_config_dict = (
            json.loads(str(np.asarray(prep["config_json"]).item()))
            if "config_json" in prep.files else {}
        )
        feature_config_dict = (
            json.loads(str(np.asarray(feat["config_json"]).item()))
            if "config_json" in feat.files else {}
        )
        feature_schema_version = str(
            feature_config_dict.get(
                "feature_schema",
                "FoG-STAR 3-pos ankle-back 1434 v2.1" if is_3pos else "FoG-STAR bilateral ankle 944 v1",
            )
        )
        feature_schema_sha256 = hashlib.sha256(
            json.dumps(feature_names.tolist(), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        sensor_schema_sha256 = hashlib.sha256(
            json.dumps(
                {"sensor_mode": sensor_mode, "channels": channel_names.tolist()},
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        activity_names = (
            np.asarray(prep["activity_names"], dtype=str)
            if "activity_names" in prep.files
            else np.asarray(DEFAULT_ACTIVITY_NAMES, dtype=str)
        )
        activity_codes = (
            np.asarray(prep["activity_codes"], dtype=np.int8)
            if "activity_codes" in prep.files
            else np.arange(1, 8, dtype=np.int8)
        )

        # Build frozen NPZ payload
        payload: dict[str, Any] = {
            "X_activity": X_act_prep,
            "X_features": X_feat,
            "feature_names": feature_names,
            "channel_names": channel_names,
            "y": y_feat,
            "activity_target": act_target,
            "activity_codes": activity_codes,
            "activity_names": activity_names,
            "activity_coverage": act_cov,
            "activity_supervision_mask": act_sup_mask,
            "activity_partial_mask": act_part_mask,
            "activity_loss_weight": act_weight,
            "activity_zero_count": act_zero_cnt,
            "activity_missing_count": act_miss_cnt,
            "activity_unknown_count": act_unk_cnt,
            "window_index": np.arange(n, dtype=np.int32),
            "window_id": window_id_prep,
            "subject_id": subj_feat,
            "recording_id": rec_feat,
            "session_id": sess_feat,
            "task_id": task_feat,
            "segment_id": seg_feat,
            "window_start_s": wstart_prep,
            "window_end_s_exclusive": wend_prep,
            "window_available_time_s": np.asarray(_get_npz_array(prep, ("window_available_time_s",)), dtype=np.float64),
            "fog_ratio": np.asarray(_get_npz_array(prep, ("fog_ratio",)), dtype=np.float32),
            "fog_coverage": np.asarray(_get_npz_array(prep, ("fog_coverage",)), dtype=np.float32),
            # Frozen sensor quality masks & Temporal QA fields
            "sensor_valid_mask": rev_valid_mask,
            "original_sensor_valid_mask": orig_valid_mask,
            "ankleL_valid_mask": rev_ankleL_valid,
            "ankleR_valid_mask": rev_ankleR_valid,
            "at_least_one_ankle_valid_mask": at_least_one_valid,
            "back_valid_mask": rev_back_valid,
            "ankle_pair_valid_mask": ankle_pair_valid_mask,
            "full_3pos_valid_mask": full_3pos_valid_mask,
            "ankleL_quality_class": rev_ankleL_qclass.astype("U32"),
            "ankleR_quality_class": rev_ankleR_qclass.astype("U32"),
            "back_quality_class": rev_back_qclass.astype("U32"),
            "back_temporal_status": back_tstatus.astype("U32"),
            "sensor_mode": np.asarray(sensor_mode),
            "feature_schema_version": np.asarray(feature_schema_version),
            "feature_schema_sha256": np.asarray(feature_schema_sha256),
            "sensor_schema_sha256": np.asarray(sensor_schema_sha256),
            "sensor_quality_class": rev_qclass.astype("U32"),
            "original_sensor_quality_class": orig_qclass.astype("U32"),
            "temporal_qa_status": tqa_status.astype("U32"),
            "left_temporal_status": l_tstatus.astype("U32"),
            "right_temporal_status": r_tstatus.astype("U32"),
            "left_simultaneous_channels": l_sim_ch,
            "right_simultaneous_channels": r_sim_ch,
            "left_overlap_samples": l_ov_samp,
            "right_overlap_samples": r_ov_samp,
            "feature_nan_count": nan_per_win,
            "has_fog_subject": has_fog_subj_arr,
            "dataset_version": np.asarray(dataset_version),
        }

        if include_x_fog:
            X_fog_prep = np.asarray(_get_npz_array(prep, ("X_fog",)), dtype=np.float32)
            if X_fog_prep.shape != X_act_prep.shape or not np.isfinite(X_fog_prep).all():
                raise ValueError("Invalid X_fog array in prep-npz.")
            payload["X_fog"] = X_fog_prep

        # Preserve sample-level annotations for Event-level evaluation
        sample_keys = (
            "sample_subject_id",
            "sample_recording_id",
            "sample_segment_id",
            "sample_time_s",
            "sample_fog_label",
            "sample_activity_label",
            "sample_fog_severity",
        )
        preserved_sample_keys: list[str] = []
        for sk in sample_keys:
            if sk in prep.files:
                payload[sk] = np.asarray(prep[sk])
                preserved_sample_keys.append(sk)

        # Preserve upstream config strings if present
        if "config_json" in prep.files:
            payload["prep_config_json"] = np.asarray(str(prep["config_json"]))
        if "config_json" in feat.files:
            payload["feature_config_json"] = np.asarray(str(feat["config_json"]))

        # Optional Ground-Truth FOG episode overlap analysis.
        # The FoG-STAR prep module emits Onset_Time_S / Offset_Time_S_Exclusive;
        # accept those canonical names and fail clearly if a supplied CSV has an
        # unsupported schema. Match subject + recording + segment + time so an
        # event cannot be attached to another subject/segment by time alone.
        episode_audit: dict[str, Any] | None = None
        if events_csv_path is not None:
            if not events_csv_path.is_file():
                raise FileNotFoundError(f"Ground-truth events CSV not found: {events_csv_path}")
            df_ev = pd.read_csv(events_csv_path)
            event_aliases = {
                "subject": ("Subject_ID", "subject_id"),
                "recording": ("Recording_ID", "recording_id"),
                "segment": ("Segment_ID", "segment_id"),
                "start": ("Onset_Time_S", "Onset_s", "Start_s", "start_s", "onset_s"),
                "end": (
                    "Offset_Time_S_Exclusive", "End_Time_S_Exclusive", "End_s_exclusive",
                    "Offset_s", "End_s", "end_s", "offset_s",
                ),
            }
            event_cols = {
                key: next((name for name in candidates if name in df_ev.columns), None)
                for key, candidates in event_aliases.items()
            }
            missing_event_fields = [key for key in ("subject", "recording", "start", "end") if event_cols[key] is None]
            if missing_event_fields:
                raise ValueError(
                    "Ground-truth events CSV schema is not recognized. Missing fields: "
                    f"{missing_event_fields}. Accepted columns: "
                    f"{event_aliases}. Available columns: {list(df_ev.columns)}"
                )

            ep_rows: list[dict[str, Any]] = []
            subj_upper = np.char.upper(np.char.strip(subj_feat.astype(str)))
            rec_upper = np.char.upper(np.char.strip(rec_feat.astype(str)))
            for ep_idx, erow in df_ev.iterrows():
                esubj = str(erow[event_cols["subject"]]).strip().upper()
                erec = str(erow[event_cols["recording"]]).strip().upper()
                if not esubj or esubj == "NAN" or not erec or erec == "NAN":
                    raise ValueError(f"Ground-truth event row {ep_idx} has empty Subject_ID or Recording_ID")
                try:
                    estart = float(erow[event_cols["start"]])
                    eend = float(erow[event_cols["end"]])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Ground-truth event row {ep_idx} has non-numeric start/end time") from exc
                if not (math.isfinite(estart) and math.isfinite(eend) and eend > estart):
                    raise ValueError(
                        f"Ground-truth event row {ep_idx} has invalid interval: start={estart}, end={eend}"
                    )

                ov_mask = (
                    (subj_upper == esubj)
                    & (rec_upper == erec)
                    & (wstart_prep < eend)
                    & (wend_prep > estart)
                )
                event_segment = None
                if event_cols["segment"] is not None:
                    if pd.isna(erow[event_cols["segment"]]):
                        raise ValueError(f"Ground-truth event row {ep_idx} has missing Segment_ID")
                    try:
                        event_segment = int(erow[event_cols["segment"]])
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Ground-truth event row {ep_idx} has invalid Segment_ID") from exc
                    ov_mask &= seg_feat == event_segment

                n_ov = int(ov_mask.sum())
                n_ov_a2 = int((ov_mask & a2_mask).sum())
                n_ov_a3 = int((ov_mask & a3_mask).sum())
                n_ov_invalid = n_ov_a2 + n_ov_a3
                ep_rows.append({
                    "episode_index": int(ep_idx),
                    "event_id": str(erow["Event_ID"]) if "Event_ID" in df_ev.columns else str(ep_idx),
                    "subject_id": esubj,
                    "recording_id": erec,
                    "segment_id": event_segment,
                    "start_s": estart,
                    "end_s_exclusive": eend,
                    "overlapping_windows": n_ov,
                    "overlapping_a2_windows": n_ov_a2,
                    "overlapping_a3_windows": n_ov_a3,
                    "overlapping_sensor_invalid_windows": n_ov_invalid,
                    "fully_in_a2": bool(n_ov > 0 and n_ov == n_ov_a2),
                    "partially_in_a2": bool(0 < n_ov_a2 < n_ov),
                    "fully_sensor_invalid": bool(n_ov > 0 and n_ov == n_ov_invalid),
                    "partially_sensor_invalid": bool(0 < n_ov_invalid < n_ov),
                    "has_a3_uncertainty": bool(n_ov_a3 > 0),
                    "no_window_overlap": bool(n_ov == 0),
                })
            df_ep = pd.DataFrame(ep_rows)
            episode_audit = {
                "schema_columns_used": {key: col for key, col in event_cols.items() if col is not None},
                "segment_filter_applied": event_cols["segment"] is not None,
                "overlap_match_keys": ["subject_id", "recording_id", "segment_id (when present)", "time_interval"],
                "n_ground_truth_episodes": int(len(df_ep)),
                "episodes_with_window_overlap": int((~df_ep["no_window_overlap"]).sum()),
                "episodes_with_no_window_overlap": int(df_ep["no_window_overlap"].sum()),
                "episodes_fully_in_a2": int(df_ep["fully_in_a2"].sum()),
                "episodes_partially_in_a2": int(df_ep["partially_in_a2"].sum()),
                "episodes_fully_sensor_invalid": int(df_ep["fully_sensor_invalid"].sum()),
                "episodes_partially_sensor_invalid": int(df_ep["partially_sensor_invalid"].sum()),
                "episodes_with_a3_uncertain": int(df_ep["has_a3_uncertainty"].sum()),
                "episodes_clean_sensor": int((~df_ep["no_window_overlap"] & (df_ep["overlapping_sensor_invalid_windows"] == 0)).sum()),
                "affected_episodes": df_ep[df_ep["overlapping_sensor_invalid_windows"] > 0].to_dict(orient="records"),
                "episodes_without_window_overlap": df_ep[df_ep["no_window_overlap"]].to_dict(orient="records"),
            }

        # Subject-level summary table
        subj_rows: list[dict[str, Any]] = []
        for sid in sorted(set(subj_feat.tolist())):
            m = subj_feat == sid
            n_w = int(m.sum())
            n_val = int((m & rev_valid_mask).sum())
            n_a2 = int((m & a2_mask).sum())
            n_a0 = int((m & (rev_qclass == "A0_NORMAL")).sum())
            n_a1 = int((m & (rev_qclass == "A1_PHYSIOLOGICAL_STILLNESS")).sum())
            n_a3 = int((m & a3_mask).sum())
            n_fog = int((m & (y_feat == 1)).sum())
            n_nonfog = int((m & (y_feat == 0)).sum())
            n_val_fog = int((m & rev_valid_mask & (y_feat == 1)).sum())
            n_a2_fog = int((m & a2_mask & (y_feat == 1)).sum())
            n_a2_nonfog = int((m & a2_mask & (y_feat == 0)).sum())
            n_a3_fog = int((m & a3_mask & (y_feat == 1)).sum())
            n_a3_nonfog = int((m & a3_mask & (y_feat == 0)).sum())
            n_act_sup = int((m & act_sup_mask).sum())
            n_act_sup_valid = int((m & act_sup_mask & rev_valid_mask).sum())
            subj_rows.append({
                "subject_id": sid,
                "has_fog": bool(n_fog > 0),
                "n_windows": n_w,
                "n_fog_windows": n_fog,
                "n_nonfog_windows": n_nonfog,
                "n_sensor_valid": n_val,
                "sensor_availability_pct": round(100.0 * n_val / max(n_w, 1), 2),
                "n_a0_normal": n_a0,
                "n_a1_stillness": n_a1,
                "n_a2_failure": n_a2,
                "n_a3_uncertain": n_a3,
                "n_valid_fog_windows": n_val_fog,
                "n_a2_fog_windows": n_a2_fog,
                "n_a2_nonfog_windows": n_a2_nonfog,
                "n_a3_fog_windows": n_a3_fog,
                "n_a3_nonfog_windows": n_a3_nonfog,
                "n_activity_supervised": n_act_sup,
                "n_activity_supervised_sensor_valid": n_act_sup_valid,
                "n_ankle_pair_valid": int((m & ankle_pair_valid_mask).sum()),
                "n_back_valid": int((m & rev_back_valid).sum()),
                "n_back_a2_failure": int((m & back_a2_mask).sum()),
                "n_back_a3_uncertain": int((m & back_a3_mask).sum()),
                "n_full_3pos_valid": int((m & full_3pos_valid_mask).sum()),
            })
        df_subj = pd.DataFrame(subj_rows)

        manifest: dict[str, Any] = {
            "dataset_name": (
                "FoG-STAR Sensor Quality Dataset 3-Pos v2.1.0"
                if is_3pos
                else "FoG-STAR Sensor Quality Dataset v1.0.2"
            ),
            "dataset_version": dataset_version,
            "freeze_builder_version": FREEZER_IMPLEMENTATION_VERSION,
            "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inputs": {
                "prep_npz": str(prep_path.resolve()),
                "prep_npz_sha256": sha256_file(prep_path),
                "feature_npz": str(feat_path.resolve()),
                "feature_npz_sha256": sha256_file(feat_path),
                "temporal_qa_windows_csv": str(qa_win_path.resolve()),
                "temporal_qa_windows_csv_sha256": sha256_file(qa_win_path),
                "temporal_qa_summary_json": str(qa_summary_path.resolve()) if qa_summary_path and qa_summary_path.is_file() else None,
                "temporal_qa_summary_json_sha256": sha256_file(qa_summary_path) if qa_summary_path and qa_summary_path.is_file() else None,
                "sensor_mask_summary_json": str(mask_summary_path.resolve()) if mask_summary_path and mask_summary_path.is_file() else None,
                "sensor_mask_summary_json_sha256": sha256_file(mask_summary_path) if mask_summary_path and mask_summary_path.is_file() else None,
                "ground_truth_events_csv": str(events_csv_path.resolve()) if events_csv_path and events_csv_path.is_file() else None,
                "ground_truth_events_csv_sha256": sha256_file(events_csv_path) if events_csv_path and events_csv_path.is_file() else None,
            },
            "upstream_configs": {
                "prep_config": prep_config_dict,
                "feature_config": feature_config_dict,
            },
            "alignment_verification": {
                "status": "PASS",
                "keys_verified": keys_verified,
                "n_windows_aligned": n,
                "n_subjects": n_subjects,
                "fog_subjects_count": int(df_subj["has_fog"].sum()),
                "zero_fog_subjects": sorted(df_subj.loc[~df_subj["has_fog"], "subject_id"].tolist()),
            },
            "dimensions_and_integrity": {
                "X_activity_shape": list(X_act_prep.shape),
                "X_features_shape": list(X_feat.shape),
                "activity_target_shape": list(act_target.shape),
                "include_x_fog": bool(include_x_fog),
                "preserved_sample_arrays": preserved_sample_keys,
                "feature_nan_total": int(np.isnan(X_feat).sum()),
                "feature_nan_in_sensor_valid_windows": int(np.isnan(X_feat[rev_valid_mask]).sum()),
                "feature_nan_in_a2_windows": int(np.isnan(X_feat[a2_mask]).sum()),
                "feature_nan_in_a3_windows": int(np.isnan(X_feat[a3_mask]).sum()),
                "feature_nan_in_sensor_invalid_windows": int(np.isnan(X_feat[~rev_valid_mask]).sum()),
                "feature_inf_total": 0,
                "imputer_scaler_cfs_fitted": False,
                "sensor_mode": sensor_mode,
                "feature_schema_version": feature_schema_version,
                "feature_schema_sha256": feature_schema_sha256,
                "sensor_schema_sha256": sensor_schema_sha256,
            },
            "sensor_quality_summary": {
                "n_windows_total": n,
                "n_sensor_valid_windows": int(rev_valid_mask.sum()),
                "n_a2_sensor_failure_windows": int(a2_mask.sum()),
                "n_a3_uncertain_windows": int(a3_mask.sum()),
                "n_sensor_invalid_windows": int((~rev_valid_mask).sum()),
                "original_v021_a2_windows": int(orig_a2_mask.sum()),
                "original_v021_a3_uncertain_windows": int(orig_a3_mask.sum()),
                "reclassified_a2_to_a3_uncertain_windows": int(
                    (orig_a2_mask & a3_mask & (tqa_status == "INSUFFICIENT_OVERLAP")).sum()
                ),
                "reclassified_by_temporal_qa": int((orig_valid_mask != rev_valid_mask).sum()),
                "quality_class_changed_windows": int((orig_qclass != rev_qclass).sum()),
                "original_quality_class_counts": {str(k): int(v) for k, v in pd.Series(orig_qclass).value_counts().items()},
                "quality_class_counts": {str(k): int(v) for k, v in pd.Series(rev_qclass).value_counts().items()},
                "temporal_qa_status_counts": {str(k): int(v) for k, v in pd.Series(tqa_status).value_counts().items()},
                "fog_windows_total": int((y_feat == 1).sum()),
                "nonfog_windows_total": int((y_feat == 0).sum()),
                "fog_windows_sensor_valid": int(((y_feat == 1) & rev_valid_mask).sum()),
                "nonfog_windows_sensor_valid": int(((y_feat == 0) & rev_valid_mask).sum()),
                "fog_windows_a2": int(((y_feat == 1) & a2_mask).sum()),
                "nonfog_windows_a2": int(((y_feat == 0) & a2_mask).sum()),
                "fog_windows_a3": int(((y_feat == 1) & a3_mask).sum()),
                "nonfog_windows_a3": int(((y_feat == 0) & a3_mask).sum()),
                "ankleL_only_a2": int((a2_mask & (~rev_ankleL_valid) & rev_ankleR_valid).sum()),
                "ankleR_only_a2": int((a2_mask & rev_ankleL_valid & (~rev_ankleR_valid)).sum()),
                "bilateral_a2": int((a2_mask & (~rev_ankleL_valid) & (~rev_ankleR_valid)).sum()),
                "activity_supervised_total": int(act_sup_mask.sum()),
                "activity_supervised_and_sensor_valid": int((act_sup_mask & rev_valid_mask).sum()),
                "activity_partial_total": int(act_part_mask.sum()),
                "activity_partial_and_sensor_valid": int((act_part_mask & rev_valid_mask).sum()),
                "n_ankle_pair_valid_windows": int(ankle_pair_valid_mask.sum()),
                "n_back_valid_windows": int(rev_back_valid.sum()),
                "n_back_a2_windows": int(back_a2_mask.sum()),
                "n_back_a3_windows": int(back_a3_mask.sum()),
                "n_full_3pos_valid_windows": int(full_3pos_valid_mask.sum()),
                "back_quality_class_counts": {str(k): int(v) for k, v in pd.Series(rev_back_qclass).value_counts().items()},
                "back_temporal_status_counts": {str(k): int(v) for k, v in pd.Series(back_tstatus).value_counts().items()},
            },
            "ground_truth_episode_audit": episode_audit,
            "temporal_qa_policy": {
                "version": "sensor-temporal-qa-0.1.2",
                "original_a2_with_insufficient_overlap": "reclassify as A3_UNCERTAIN; sensor_valid_mask=False; exclude from all model fitting",
                "original_a2_without_insufficient_or_confirmed_failure": "retain the established downgrade-to-valid rule (A0_NORMAL or A1_PHYSIOLOGICAL_STILLNESS)",
                "confirmed_temporal_failure": "retain A2_SENSOR_FAILURE",
            },
            "training_and_evaluation_policy": {
                "primary_train_mask": "sensor_valid_mask == True (excludes A2_SENSOR_FAILURE and A3_UNCERTAIN from fitting Imputer, Scaler, CFS, SVM-RBF, and CNN loss)",
                "cnn_supervision_mask": "activity_supervision_mask & sensor_valid_mask",
                "outer_test_policy": "Preserve all 5,326 windows and all 22 subjects in LOSO; report primary metrics on sensor-valid windows alongside sensor availability and unassessable A2/A3 FOG windows or episodes.",
                "immutability_rule": "Do not modify this frozen NPZ once Nested 22-fold LOSO experiments begin.",
            },
            "subject_breakdown": subj_rows,
        }

        payload["frozen_manifest_json"] = np.asarray(json.dumps(_json_safe(manifest), ensure_ascii=False))

        out_npz_path.parent.mkdir(parents=True, exist_ok=True)
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz_path, **payload)

    manifest_path = Path(f"{out_prefix}_manifest.json")
    subj_csv_path = Path(f"{out_prefix}_subject_summary.csv")
    md_path = Path(f"{out_prefix}_report.md")

    manifest["outputs"] = {
        "frozen_npz": str(out_npz_path.resolve()),
        "frozen_npz_sha256": sha256_file(out_npz_path),
        "manifest_json": str(manifest_path.resolve()),
        "subject_summary_csv": str(subj_csv_path.resolve()),
        "report_md": str(md_path.resolve()),
    }

    manifest_path.write_text(json.dumps(_json_safe(manifest), ensure_ascii=False, indent=2), encoding="utf-8")
    df_subj.to_csv(subj_csv_path, index=False, encoding="utf-8-sig")

    sq = manifest["sensor_quality_summary"]
    md_lines = [
        f"# {manifest['dataset_name']} — Freeze Certificate",
        "",
        f"- **Dataset version:** `{dataset_version}`",
        f"- **Frozen NPZ:** `{out_npz_path.resolve()}`",
        f"- **Frozen NPZ SHA-256:** `{manifest['outputs']['frozen_npz_sha256']}`",
        f"- **Alignment verification:** `PASS` ({n} windows, {n_subjects} subjects)",
        "",
        "## 1. Summary Counts",
        "",
        "| Metric | Count |",
        "|---|---:|",
        f"| Total windows | {sq['n_windows_total']:,} |",
        f"| Sensor-valid windows (`sensor_valid_mask=True`) | {sq['n_sensor_valid_windows']:,} |",
        f"| Confirmed `A2_SENSOR_FAILURE` | {sq['n_a2_sensor_failure_windows']:,} |",
        f"| `A3_UNCERTAIN` (excluded from model fitting) | {sq['n_a3_uncertain_windows']:,} |",
        f"| All sensor-invalid windows (A2 + A3) | {sq['n_sensor_invalid_windows']:,} |",
        f"| Sensor-validity changes by Temporal QA (`v0.2.1` -> `v0.1.2`) | {sq['reclassified_by_temporal_qa']:,} |",
        f"| Quality-class label changes by Temporal QA | {sq['quality_class_changed_windows']:,} |",
        f"| Total FOG / Non-FOG windows | {sq['fog_windows_total']:,} / {sq['nonfog_windows_total']:,} |",
        f"| Sensor-valid FOG / Non-FOG windows | {sq['fog_windows_sensor_valid']:,} / {sq['nonfog_windows_sensor_valid']:,} |",
        f"| A2 FOG / Non-FOG windows | {sq['fog_windows_a2']:,} / {sq['nonfog_windows_a2']:,} |",
        f"| A3 FOG / Non-FOG windows | {sq['fog_windows_a3']:,} / {sq['nonfog_windows_a3']:,} |",
        f"| CNN Primary Supervised & Sensor-valid | {sq['activity_supervised_and_sensor_valid']:,} / {sq['activity_supervised_total']:,} |",
        f"| Ankle-pair valid windows (`ankle_pair_valid_mask=True`) | {sq['n_ankle_pair_valid_windows']:,} |",
        f"| Back valid windows (`back_valid_mask=True`) | {sq['n_back_valid_windows']:,} |",
        f"| Full 3-position valid windows (`full_3pos_valid_mask=True`) | {sq['n_full_3pos_valid_windows']:,} |",
        "",
        "## 2. Ground-Truth FOG Episode Audit",
        "",
        *(
            [
                f"- Ground-truth episodes: {episode_audit['n_ground_truth_episodes']}",
                f"- Episodes with window overlap: {episode_audit['episodes_with_window_overlap']}",
                f"- Episodes with no window overlap: {episode_audit['episodes_with_no_window_overlap']}",
                f"- Episodes with any A2/A3 overlap: {len(episode_audit['affected_episodes'])}",
                f"- Episodes overlapping A3: {episode_audit['episodes_with_a3_uncertain']}",
                f"- Episodes with clean sensor overlap: {episode_audit['episodes_clean_sensor']}",
            ] if episode_audit is not None else ["- Not run (no --ground-truth-events-csv supplied)."]
        ),
        "",
        "## 3. Affected Subjects (`A2 > 0`, `A3 > 0`, or Zero-FOG)",
        "",
        "| Subject | Has FOG | Total | Valid | Avail % | A2 | A3 | Valid FOG | A2 FOG | A3 FOG |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in subj_rows:
        if r["n_a2_failure"] > 0 or r["n_a3_uncertain"] > 0 or not r["has_fog"]:
            md_lines.append(
                f"| {r['subject_id']} | {'Yes' if r['has_fog'] else 'No'} | {r['n_windows']} | "
                f"{r['n_sensor_valid']} | {r['sensor_availability_pct']:.1f}% | {r['n_a2_failure']} | "
                f"{r['n_a3_uncertain']} | {r['n_valid_fog_windows']} | {r['n_a2_fog_windows']} | "
                f"{r['n_a3_fog_windows']} |"
            )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prep-npz", required=True, help="Path to data/fogstar_hybrid_all.npz")
    p.add_argument("--feature-npz", required=True, help="Path to data/features_944_full.npz")
    p.add_argument("--temporal-qa-windows-csv", required=True, help="Path to reports/temporal_qa_v012_windows.csv")
    p.add_argument("--temporal-qa-summary-json", default=None, help="Optional Temporal QA summary JSON for provenance")
    p.add_argument("--sensor-mask-summary-json", default=None, help="Optional v0.2.1 mask summary JSON for provenance")
    p.add_argument("--ground-truth-events-csv", default=None, help="Optional ground_truth_events.csv for episode overlap audit")
    p.add_argument("--out-npz", required=True, help="Output frozen dataset NPZ path")
    p.add_argument("--out-report", required=True, help="Output prefix for manifest JSON, subject CSV, and Markdown report")
    p.add_argument("--include-x-fog", action="store_true", help="Also embed X_fog (5326, 120, 12) in the frozen NPZ")
    p.add_argument("--allow-subset", action="store_true", help="Allow N != 5326 / subjects != 22 (for synthetic tests only)")
    p.add_argument("--sensor-mode", choices=["2pos", "3pos"], default="2pos", help="2pos (12 kênh v1.0.2) hoặc 3pos (18 kênh 3pos-v2.1.0)",)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_prefix = Path(args.out_report)
    if out_prefix.suffix.lower() in {".json", ".csv", ".md"}:
        out_prefix = out_prefix.with_suffix("")

    manifest = freeze_dataset(
        prep_path=Path(args.prep_npz),
        feat_path=Path(args.feature_npz),
        qa_win_path=Path(args.temporal_qa_windows_csv),
        out_npz_path=Path(args.out_npz),
        out_prefix=out_prefix,
        qa_summary_path=Path(args.temporal_qa_summary_json) if args.temporal_qa_summary_json else None,
        mask_summary_path=Path(args.sensor_mask_summary_json) if args.sensor_mask_summary_json else None,
        events_csv_path=Path(args.ground_truth_events_csv) if args.ground_truth_events_csv else None,
        include_x_fog=args.include_x_fog,
        allow_subset=args.allow_subset,
        sensor_mode=args.sensor_mode,
    )

    print(json.dumps({
        "dataset_version": manifest["dataset_version"],
        "alignment_verification": manifest["alignment_verification"],
        "sensor_quality_summary": manifest["sensor_quality_summary"],
        "ground_truth_episode_audit": manifest["ground_truth_episode_audit"],
        "outputs": manifest["outputs"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
