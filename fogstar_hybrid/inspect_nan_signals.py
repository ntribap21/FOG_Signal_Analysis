#!/usr/bin/env python3
"""Inspect prepared signal windows corresponding to feature rows with many NaNs.

This is a read-only diagnostic. It does NOT modify NPZ files or decide that a
low-variance signal is definitely a sensor flatline.

Example (focus on the four subjects under investigation):
  python inspect_high_nan_signals.py \
    --prep-npz data/fogstar_hybrid_all.npz \
    --feat-npz data/features_944_full.npz \
    --subjects S17 S16 S18 S09 \
    --nan-threshold 200 \
    --output reports/high_nan_signal_check
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

META_KEYS = (
    "subject_id", "recording_id", "segment_id", "session_id", "task_id",
    "window_id", "window_start_s", "window_end_s_exclusive", "y",
)
DEFAULT_CHANNEL_NAMES = [
    "AnkleL_Acc_Forward", "AnkleL_Acc_Vertical", "AnkleL_Acc_Lateral",
    "AnkleL_Gyro_Forward", "AnkleL_Gyro_Vertical", "AnkleL_Gyro_Lateral",
    "AnkleR_Acc_Forward", "AnkleR_Acc_Vertical", "AnkleR_Acc_Lateral",
    "AnkleR_Gyro_Forward", "AnkleR_Gyro_Vertical", "AnkleR_Gyro_Lateral",
]


def _decode(v: Any) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return str(v)


def _load_array(npz: Any, key: str, required: bool = True) -> np.ndarray | None:
    if key not in npz.files:
        if required:
            raise KeyError(f"NPZ thiếu key bắt buộc: {key}. Keys hiện có: {npz.files}")
        return None
    return np.asarray(npz[key])


def _safe_stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per (window, channel) finite count, mean, std, ptp, RMS."""
    m, t, c = x.shape
    count = np.zeros((m, c), dtype=np.int32)
    mean = np.full((m, c), np.nan, dtype=np.float64)
    std = np.full((m, c), np.nan, dtype=np.float64)
    ptp = np.full((m, c), np.nan, dtype=np.float64)
    rms = np.full((m, c), np.nan, dtype=np.float64)
    for i in range(m):
        for j in range(c):
            v = x[i, :, j].astype(np.float64, copy=False)
            v = v[np.isfinite(v)]
            count[i, j] = len(v)
            if len(v):
                mean[i, j] = float(np.mean(v))
                std[i, j] = float(np.std(v))
                ptp[i, j] = float(np.max(v) - np.min(v))
                rms[i, j] = float(np.sqrt(np.mean(v * v)))
    return count, mean, std, ptp, rms


def _modality(name: str) -> str:
    n = name.lower()
    return "Gyro" if "gyro" in n else "Acc" if "acc" in n else "Unknown"


def _check_alignment(prep: Any, feat: Any, n: int) -> list[str]:
    checked: list[str] = []
    for key in META_KEYS:
        if key in prep.files and key in feat.files:
            a = np.asarray(prep[key])
            b = np.asarray(feat[key])
            if a.ndim == 1 and b.ndim == 1 and len(a) == n and len(b) == n:
                if a.dtype.kind in "USO" or b.dtype.kind in "USO":
                    same = np.array_equal(a.astype(str), b.astype(str))
                else:
                    same = np.array_equal(a, b, equal_nan=True)
                if not same:
                    raise ValueError(
                        f"Metadata '{key}' không khớp giữa prep NPZ và feature NPZ. "
                        "Không thể so sánh theo row index một cách an toàn."
                    )
                checked.append(key)
    return checked


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prep-npz", required=True, help="fogstar_hybrid_all.npz")
    parser.add_argument("--feat-npz", required=True, help="features_944_full.npz")
    parser.add_argument("--output", required=True, help="Output prefix, no extension")
    parser.add_argument("--nan-threshold", type=int, default=200,
                        help="Select windows with NaN count strictly greater than this value")
    parser.add_argument("--subjects", nargs="+", default=["S17", "S16", "S18", "S09"],
                        help="Subjects to inspect; defaults to S17 S16 S18 S09")
    parser.add_argument("--all-subjects", action="store_true",
                        help="Inspect all subjects instead of the default/selected subject list")
    parser.add_argument("--near-flat-std", type=float, default=1e-4,
                        help="Diagnostic std threshold only; not proof of sensor failure")
    args = parser.parse_args()

    prep_path = Path(args.prep_npz)
    feat_path = Path(args.feat_npz)
    if not prep_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy preparation NPZ: {prep_path}")
    if not feat_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy feature NPZ: {feat_path}")
    if args.nan_threshold < 0:
        raise ValueError("--nan-threshold phải >= 0")
    if args.near_flat_std < 0:
        raise ValueError("--near-flat-std phải >= 0")

    prefix = Path(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    with np.load(prep_path, allow_pickle=False) as prep, np.load(feat_path, allow_pickle=False) as feat:
        X_fog = _load_array(prep, "X_fog")
        X_act = _load_array(prep, "X_activity")
        X_feat = _load_array(feat, "X_features")
        subj = _load_array(feat, "subject_id").astype(str)
        rec = _load_array(feat, "recording_id").astype(str)
        task = _load_array(feat, "task_id")
        y = _load_array(feat, "y")

        if X_fog.ndim != 3 or X_act.ndim != 3:
            raise ValueError(f"X_fog/X_activity phải 3D; hiện tại {X_fog.shape}, {X_act.shape}")
        if X_feat.ndim != 2:
            raise ValueError(f"X_features phải 2D; hiện tại {X_feat.shape}")
        n = X_feat.shape[0]
        if X_fog.shape[0] != n or X_act.shape[0] != n:
            raise ValueError(f"Số window không khớp: X_fog={len(X_fog)}, X_activity={len(X_act)}, X_features={n}")
        if X_fog.shape[1:] != X_act.shape[1:]:
            raise ValueError(f"Shape thời gian/kênh không khớp: X_fog={X_fog.shape}, X_activity={X_act.shape}")
        if X_fog.shape[1] != 120:
            print(f"WARNING: số mẫu/window là {X_fog.shape[1]}, không phải 120.")
        if X_fog.shape[2] != 12:
            print(f"WARNING: số kênh là {X_fog.shape[2]}, không phải 12.")
        for key, arr in {"subject_id": subj, "recording_id": rec, "task_id": task, "y": y}.items():
            if arr.ndim != 1 or len(arr) != n:
                raise ValueError(f"Metadata {key} không đồng bộ với N={n}: shape={arr.shape}")

        aligned_keys = _check_alignment(prep, feat, n)
        if "subject_id" not in aligned_keys or "y" not in aligned_keys:
            print("WARNING: NPZ prep/feature không có đủ cặp metadata để kiểm chứng row alignment.")

        ch_raw = _load_array(prep, "channel_names", required=False)
        if ch_raw is None or len(ch_raw) != X_fog.shape[2]:
            channel_names = DEFAULT_CHANNEL_NAMES if X_fog.shape[2] == 12 else [f"ch_{i}" for i in range(X_fog.shape[2])]
        else:
            channel_names = [_decode(v) for v in ch_raw.reshape(-1)]

        nan_per_win = np.isnan(X_feat).sum(axis=1)
        target_subjects = set(args.subjects)
        subject_mask = np.ones(n, dtype=bool) if args.all_subjects else np.isin(subj, list(target_subjects))
        select_mask = (nan_per_win > args.nan_threshold) & subject_mask
        high_idx = np.flatnonzero(select_mask)

        print("=== HIGH-NaN SIGNAL INSPECTION ===")
        print(f"Feature matrix: {X_feat.shape}; NaN total={int(np.isnan(X_feat).sum()):,}")
        print(f"Windows > {args.nan_threshold} NaNs before subject filter: {int((nan_per_win > args.nan_threshold).sum())}")
        print(f"Subjects selected: {'ALL' if args.all_subjects else ', '.join(args.subjects)}")
        print(f"Selected windows: {len(high_idx)}")
        print(f"Prep/feature row-alignment keys checked: {', '.join(aligned_keys) if aligned_keys else 'none'}")

        if len(high_idx) == 0:
            print("Không có window thỏa điều kiện. Không tạo báo cáo tín hiệu.")
            return 0

        fog_count, fog_mean, fog_std, fog_ptp, fog_rms = _safe_stats(X_fog[high_idx])
        act_count, act_mean, act_std, act_ptp, act_rms = _safe_stats(X_act[high_idx])

        # Threshold flags are intentionally called low-variation, not sensor-fault flags.
        fog_low = np.isfinite(fog_std) & (fog_std < args.near_flat_std)
        act_low = np.isfinite(act_std) & (act_std < args.near_flat_std)
        fog_exact = np.isfinite(fog_ptp) & (fog_ptp <= 1e-12)
        act_exact = np.isfinite(act_ptp) & (act_ptp <= 1e-12)

        def meta_optional(key: str) -> np.ndarray | None:
            return _load_array(feat, key, required=False)

        seg = meta_optional("segment_id")
        sess = meta_optional("session_id")
        win = meta_optional("window_id")
        start = meta_optional("window_start_s")
        end = meta_optional("window_end_s_exclusive")

        rows = []
        for local_i, global_i in enumerate(high_idx):
            row = {
                "window_index": int(global_i),
                "subject_id": subj[global_i],
                "recording_id": rec[global_i],
                "task_id": task[global_i].item() if hasattr(task[global_i], "item") else task[global_i],
                "y_fog": int(y[global_i]),
                "feature_nan_count": int(nan_per_win[global_i]),
                "fog_exact_constant_channels": int(fog_exact[local_i].sum()),
                "fog_low_variation_channels": int(fog_low[local_i].sum()),
                "activity_exact_constant_channels": int(act_exact[local_i].sum()),
                "activity_low_variation_channels": int(act_low[local_i].sum()),
                "fog_min_channel_std": float(np.nanmin(fog_std[local_i])),
                "fog_median_channel_std": float(np.nanmedian(fog_std[local_i])),
                "fog_max_channel_std": float(np.nanmax(fog_std[local_i])),
                "activity_min_channel_std": float(np.nanmin(act_std[local_i])),
                "activity_median_channel_std": float(np.nanmedian(act_std[local_i])),
                "activity_max_channel_std": float(np.nanmax(act_std[local_i])),
            }
            if seg is not None: row["segment_id"] = seg[global_i]
            if sess is not None: row["session_id"] = sess[global_i]
            if win is not None: row["window_id"] = win[global_i]
            if start is not None: row["window_start_s"] = start[global_i]
            if end is not None: row["window_end_s_exclusive"] = end[global_i]
            rows.append(row)
        window_df = pd.DataFrame(rows)

        # Long-form channel diagnostics: separate Acc and Gyro values are never conflated.
        channel_rows = []
        for local_i, global_i in enumerate(high_idx):
            for ch_i, ch_name in enumerate(channel_names):
                channel_rows.append({
                    "window_index": int(global_i),
                    "subject_id": subj[global_i],
                    "recording_id": rec[global_i],
                    "task_id": task[global_i],
                    "y_fog": int(y[global_i]),
                    "channel_index": ch_i,
                    "channel_name": ch_name,
                    "modality": _modality(ch_name),
                    "X_fog_finite_samples": int(fog_count[local_i, ch_i]),
                    "X_fog_mean": fog_mean[local_i, ch_i],
                    "X_fog_std": fog_std[local_i, ch_i],
                    "X_fog_ptp": fog_ptp[local_i, ch_i],
                    "X_fog_rms": fog_rms[local_i, ch_i],
                    "X_activity_finite_samples": int(act_count[local_i, ch_i]),
                    "X_activity_mean": act_mean[local_i, ch_i],
                    "X_activity_std": act_std[local_i, ch_i],
                    "X_activity_ptp": act_ptp[local_i, ch_i],
                    "X_activity_rms": act_rms[local_i, ch_i],
                    "X_fog_exact_constant": bool(fog_exact[local_i, ch_i]),
                    "X_activity_exact_constant": bool(act_exact[local_i, ch_i]),
                    "X_fog_low_variation": bool(fog_low[local_i, ch_i]),
                    "X_activity_low_variation": bool(act_low[local_i, ch_i]),
                })
        channel_df = pd.DataFrame(channel_rows)

        # NaN features among selected windows: identify whether missingness is concentrated.
        selected_feat = X_feat[high_idx]
        selected_nan = np.isnan(selected_feat)
        feat_names_raw = _load_array(feat, "feature_names", required=False)
        if feat_names_raw is not None and len(feat_names_raw) == X_feat.shape[1]:
            feature_names = [_decode(v) for v in feat_names_raw.reshape(-1)]
        else:
            feature_names = [f"feature_{i}" for i in range(X_feat.shape[1])]
        nan_feature_df = pd.DataFrame({
            "feature_index": np.arange(X_feat.shape[1]),
            "feature_name": feature_names,
            "nan_count_in_selected_windows": selected_nan.sum(axis=0),
            "nan_ratio_in_selected_windows": selected_nan.mean(axis=0),
        }).sort_values("nan_count_in_selected_windows", ascending=False)

        subject_df = window_df.groupby("subject_id").agg(
            n_selected_windows=("window_index", "count"),
            fog_windows=("y_fog", "sum"),
            median_feature_nan=("feature_nan_count", "median"),
            max_feature_nan=("feature_nan_count", "max"),
            median_fog_low_variation_channels=("fog_low_variation_channels", "median"),
            max_fog_low_variation_channels=("fog_low_variation_channels", "max"),
            median_activity_low_variation_channels=("activity_low_variation_channels", "median"),
            max_activity_low_variation_channels=("activity_low_variation_channels", "max"),
        ).reset_index()

        # Channel aggregation is useful for spotting one persistently problematic channel.
        channel_summary = channel_df.groupby(["channel_index", "channel_name", "modality"]).agg(
            n_windows=("window_index", "count"),
            fog_exact_constant_count=("X_fog_exact_constant", "sum"),
            activity_exact_constant_count=("X_activity_exact_constant", "sum"),
            fog_low_variation_count=("X_fog_low_variation", "sum"),
            activity_low_variation_count=("X_activity_low_variation", "sum"),
            median_fog_std=("X_fog_std", "median"),
            min_fog_std=("X_fog_std", "min"),
            median_activity_std=("X_activity_std", "median"),
            min_activity_std=("X_activity_std", "min"),
        ).reset_index()

        outputs = {
            "high_nan_windows": prefix.with_name(prefix.name + "_windows.csv"),
            "channel_stats": prefix.with_name(prefix.name + "_channel_stats.csv"),
            "subject_summary": prefix.with_name(prefix.name + "_subject_summary.csv"),
            "channel_summary": prefix.with_name(prefix.name + "_channel_summary.csv"),
            "nan_feature_summary": prefix.with_name(prefix.name + "_nan_feature_summary.csv"),
        }
        window_df.to_csv(outputs["high_nan_windows"], index=False, encoding="utf-8-sig")
        channel_df.to_csv(outputs["channel_stats"], index=False, encoding="utf-8-sig")
        subject_df.to_csv(outputs["subject_summary"], index=False, encoding="utf-8-sig")
        channel_summary.to_csv(outputs["channel_summary"], index=False, encoding="utf-8-sig")
        nan_feature_df.to_csv(outputs["nan_feature_summary"], index=False, encoding="utf-8-sig")

        summary = {
            "prep_npz": str(prep_path.resolve()),
            "feature_npz": str(feat_path.resolve()),
            "n_windows_total": int(n),
            "n_feature_columns": int(X_feat.shape[1]),
            "nan_threshold_strictly_greater_than": int(args.nan_threshold),
            "selected_subjects": "ALL" if args.all_subjects else list(args.subjects),
            "selected_window_count": int(len(high_idx)),
            "selected_fog_windows": int(np.sum(y[high_idx] == 1)),
            "selected_nonfog_windows": int(np.sum(y[high_idx] == 0)),
            "alignment_keys_checked": aligned_keys,
            "near_flat_std_threshold_diagnostic_only": float(args.near_flat_std),
            "warning": (
                "Low variation in filtered X_fog is not proof of sensor failure. "
                "X_activity is low-pass filtered, not raw sensor data. Confirm suspected flatline "
                "against original raw recording samples and consecutive windows/segments."
            ),
            "outputs": {k: str(v) for k, v in outputs.items()},
        }
        summary_path = prefix.with_name(prefix.name + "_summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        print("\n=== SUMMARY BY SUBJECT ===")
        print(subject_df.to_string(index=False))
        print("\n=== CHANNEL SUMMARY ===")
        print(channel_summary.to_string(index=False))
        print("\nSaved:")
        for p in outputs.values(): print(p)
        print(summary_path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
