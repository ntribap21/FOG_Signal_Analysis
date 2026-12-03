#!/usr/bin/env python3
"""Diagnose NaN/Inf patterns in a FoG-STAR feature NPZ without modifying it.

Usage:
  python inspect_feature_nan.py --input features_944_full.npz --output reports/features_944_nan

The script expects a 2-D feature matrix under one of the common keys
X_features, features, or X, and optionally reads feature_names and metadata.
It writes CSV/JSON diagnostics only; it never imputes or changes the source NPZ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MATRIX_KEYS = ("X_features", "features", "X")
META_KEYS = (
    "subject_id", "recording_id", "segment_id", "session_id", "task_id",
    "y", "activity_coverage", "activity_supervision_mask",
    "activity_partial_mask", "activity_unknown_count",
)


def _as_text(x: Any) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    return str(x)


def _feature_family(name: str) -> str:
    n = name.lower()
    rules = [
        ("Temporal", ("delta_", "trend", "temporal", "slope")),
        ("DWT", ("dwt", "wavelet", "_d1", "_d2", "_d3", "_d4")),
        ("CWT", ("cwt",)),
        ("Entropy", ("entropy",)),
        ("Autocorrelation", ("autocorr", "autocorrelation")),
        ("Correlation", ("corr", "correlation")),
        ("Magnitude", ("magnitude", "mag_")),
        ("Spectral", ("spectral", "freq_", "frequency", "peak_freq", "band_")),
        ("Rodriguez_Mazilu_Ahlrichs", ("rodriguez", "mazilu", "ahlrichs")),
        ("Basic_Statistical", ("mean", "std", "rms", "var", "skew", "kurt", "min", "max", "range")),
    ]
    for label, needles in rules:
        if any(s in n for s in needles):
            return label
    return "Other"


def _pick_matrix(data: Any) -> tuple[str, np.ndarray]:
    for key in MATRIX_KEYS:
        if key in data.files:
            arr = np.asarray(data[key])
            if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
                return key, arr.astype(np.float64, copy=False)
    available = {k: list(np.asarray(data[k]).shape) for k in data.files}
    raise ValueError(
        "Không tìm thấy feature matrix 2D dạng số. "
        f"Đã thử keys={MATRIX_KEYS}; các keys/shapes hiện có: {available}"
    )


def _get_meta(data: Any, key: str, n: int) -> np.ndarray | None:
    if key not in data.files:
        return None
    arr = np.asarray(data[key])
    if arr.ndim == 1 and len(arr) == n:
        return arr
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to feature NPZ")
    parser.add_argument("--output", required=True, help="Output prefix (without extension)")
    parser.add_argument("--top", type=int, default=50, help="Top features to print (default: 50)")
    args = parser.parse_args()

    src = Path(args.input)
    if not src.is_file():
        raise FileNotFoundError(f"Không tìm thấy NPZ: {src}")
    prefix = Path(args.output)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    with np.load(src, allow_pickle=False) as data:
        matrix_key, X = _pick_matrix(data)
        n_rows, n_cols = X.shape
        if "feature_names" in data.files:
            names = [_as_text(v) for v in np.asarray(data["feature_names"]).reshape(-1)]
            if len(names) != n_cols:
                raise ValueError(f"feature_names có {len(names)} tên nhưng matrix có {n_cols} cột")
        else:
            names = [f"feature_{i:04d}" for i in range(n_cols)]

        meta = {k: _get_meta(data, k, n_rows) for k in META_KEYS}
        nan_mask = np.isnan(X)
        inf_mask = np.isinf(X)
        finite_mask = np.isfinite(X)

        nan_count_col = nan_mask.sum(axis=0)
        inf_count_col = inf_mask.sum(axis=0)
        finite_count_col = finite_mask.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            means = np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0)
            stds = np.nanstd(np.where(np.isfinite(X), X, np.nan), axis=0)
            mins = np.nanmin(np.where(np.isfinite(X), X, np.nan), axis=0)
            maxs = np.nanmax(np.where(np.isfinite(X), X, np.nan), axis=0)
        # All-NaN columns produce runtime warnings and NaN stats; this is intentional.
        feature_df = pd.DataFrame({
            "feature_index": np.arange(n_cols),
            "feature_name": names,
            "feature_family": [_feature_family(x) for x in names],
            "nan_count": nan_count_col,
            "nan_ratio": nan_count_col / max(n_rows, 1),
            "inf_count": inf_count_col,
            "finite_count": finite_count_col,
            "finite_mean": means,
            "finite_std": stds,
            "finite_min": mins,
            "finite_max": maxs,
            "is_all_nan": finite_count_col == 0,
            "is_constant_or_near_constant": (finite_count_col > 0) & np.isfinite(stds) & (stds <= 1e-12),
        }).sort_values(["nan_count", "feature_name"], ascending=[False, True])

        nan_count_row = nan_mask.sum(axis=1)
        inf_count_row = inf_mask.sum(axis=1)
        row_df = pd.DataFrame({
            "window_index": np.arange(n_rows),
            "nan_count": nan_count_row,
            "nan_ratio": nan_count_row / max(n_cols, 1),
            "inf_count": inf_count_row,
        })
        for key, values in meta.items():
            if values is not None:
                row_df[key] = values

        family_df = feature_df.groupby("feature_family", dropna=False).agg(
            n_features=("feature_name", "count"),
            total_nan=("nan_count", "sum"),
            mean_nan_ratio=("nan_ratio", "mean"),
            max_nan_ratio=("nan_ratio", "max"),
            all_nan_features=("is_all_nan", "sum"),
            constant_features=("is_constant_or_near_constant", "sum"),
        ).reset_index().sort_values("total_nan", ascending=False)

        subject_df = None
        if meta.get("subject_id") is not None:
            rows = []
            sid = np.asarray(meta["subject_id"]).astype(str)
            for subject in np.unique(sid):
                ix = sid == subject
                vals = X[ix]
                row = {
                    "subject_id": subject,
                    "n_windows": int(ix.sum()),
                    "nan_count": int(np.isnan(vals).sum()),
                    "nan_ratio": float(np.isnan(vals).mean()) if vals.size else 0.0,
                    "inf_count": int(np.isinf(vals).sum()),
                }
                if meta.get("y") is not None:
                    y = np.asarray(meta["y"])[ix]
                    row["fog_windows"] = int(np.sum(y == 1))
                    row["nonfog_windows"] = int(np.sum(y == 0))
                if meta.get("activity_coverage") is not None:
                    cov = np.asarray(meta["activity_coverage"], dtype=float)[ix]
                    row["activity_unknown_windows"] = int(np.sum(cov == 0))
                    row["activity_low_coverage_windows"] = int(np.sum((cov > 0) & (cov < 0.8)))
                rows.append(row)
            subject_df = pd.DataFrame(rows).sort_values("subject_id")

        feature_path = prefix.with_name(prefix.name + "_nan_by_feature.csv")
        row_path = prefix.with_name(prefix.name + "_nan_by_window.csv")
        family_path = prefix.with_name(prefix.name + "_nan_by_family.csv")
        feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
        row_df.to_csv(row_path, index=False, encoding="utf-8-sig")
        family_df.to_csv(family_path, index=False, encoding="utf-8-sig")
        if subject_df is not None:
            subject_path = prefix.with_name(prefix.name + "_nan_by_subject.csv")
            subject_df.to_csv(subject_path, index=False, encoding="utf-8-sig")

        total_cells = int(X.size)
        summary = {
            "input_npz": str(src.resolve()),
            "matrix_key": matrix_key,
            "shape": [int(n_rows), int(n_cols)],
            "total_cells": total_cells,
            "nan_count": int(nan_mask.sum()),
            "nan_ratio": float(nan_mask.mean()) if X.size else 0.0,
            "inf_count": int(inf_mask.sum()),
            "all_nan_features": int(np.sum(finite_count_col == 0)),
            "features_nan_ratio_ge_50pct": int(np.sum((nan_count_col / max(n_rows, 1)) >= 0.5)),
            "near_constant_features": int(np.sum((finite_count_col > 0) & np.isfinite(stds) & (stds <= 1e-12))),
            "windows_with_any_nan": int(np.sum(nan_count_row > 0)),
            "windows_with_any_inf": int(np.sum(inf_count_row > 0)),
            "metadata_keys_found": [k for k, v in meta.items() if v is not None],
            "outputs": [str(feature_path), str(row_path), str(family_path)],
        }
        if subject_df is not None:
            summary["outputs"].append(str(prefix.with_name(prefix.name + "_nan_by_subject.csv")))
        summary_path = prefix.with_name(prefix.name + "_diagnostics.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

        print("=== FEATURE NAN DIAGNOSTICS ===")
        print(f"Matrix: {matrix_key} {X.shape}")
        print(f"NaN: {summary['nan_count']:,}/{total_cells:,} ({summary['nan_ratio']:.3%})")
        print(f"Inf: {summary['inf_count']:,}")
        print(f"Windows with NaN: {summary['windows_with_any_nan']:,}/{n_rows:,}")
        print(f"All-NaN features: {summary['all_nan_features']}")
        print(f"Features >=50% NaN: {summary['features_nan_ratio_ge_50pct']}")
        print(f"Near-constant features: {summary['near_constant_features']}")
        print("\nTop NaN features:")
        print(feature_df.head(max(args.top, 1)).to_string(index=False))
        print("\nNaN by feature family:")
        print(family_df.to_string(index=False))
        print("\nSaved:")
        for p in summary["outputs"] + [str(summary_path)]:
            print(p)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
