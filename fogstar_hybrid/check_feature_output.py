#!/usr/bin/env python3
"""Structural QA for the FoG-STAR 944-feature NPZ.

This tool is read-only. It checks matrix shape, feature-name integrity, labels,
Activity soft targets/masks, metadata alignment, NaN/Inf counts and per-subject
coverage. It does NOT impute, scale, select features, alter the NPZ or explain
the mathematical cause of NaNs (use inspect_feature_nan.py for that).

Usage:
  python check_feature_output.py --input data/features_944_full.npz
  python check_feature_output.py --input data/features_944_full.npz --output reports/features_944_qc
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REQUIRED = (
    "X_features", "feature_names", "y", "activity_target", "activity_coverage",
    "activity_supervision_mask", "activity_partial_mask", "activity_loss_weight",
    "activity_unknown_count", "subject_id",
)
OPTIONAL_METADATA = (
    "recording_id", "segment_id", "session_id", "task_id", "window_start_s",
    "window_end_s_exclusive", "window_available_time_s", "window_id", "fog_ratio",
    "fog_coverage", "activity_zero_count", "activity_missing_count",
)


def _arr(data: Any, key: str) -> np.ndarray:
    return np.asarray(data[key])


def _json_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def run_check(input_path: str | Path, output_prefix: str | Path | None = None,
              expected_features: int = 944, atol: float = 1e-5) -> dict[str, Any]:
    src = Path(input_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Không tìm thấy feature NPZ: {src}")

    checks: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    subject_rows: list[dict[str, Any]] = []

    with np.load(src, allow_pickle=False) as data:
        available = set(data.files)
        missing = [k for k in REQUIRED if k not in available]
        if missing:
            raise ValueError(
                "NPZ thiếu key bắt buộc: " + ", ".join(missing) +
                ". Hãy kiểm tra đúng file đầu ra của fogstar_feature_extractor.py."
            )

        X = np.asarray(data["X_features"])
        names = np.asarray(data["feature_names"]).reshape(-1).astype(str)
        if X.ndim != 2:
            errors.append(f"X_features phải là ma trận 2D, hiện tại shape={X.shape}")
            n = X.shape[0] if X.ndim >= 1 else 0
            p = X.shape[1] if X.ndim == 2 else 0
        else:
            n, p = X.shape

        checks.append({"check": "matrix_is_2d", "pass": X.ndim == 2, "detail": str(X.shape)})
        checks.append({"check": "feature_count", "pass": p == expected_features,
                       "detail": f"observed={p}; expected={expected_features}"})
        if p != expected_features:
            errors.append(f"Feature count={p}, expected={expected_features}")

        unique_names = len(set(names.tolist()))
        names_ok = len(names) == p and unique_names == p
        checks.append({"check": "feature_names_unique_and_aligned", "pass": names_ok,
                       "detail": f"names={len(names)}; unique={unique_names}; columns={p}"})
        if not names_ok:
            errors.append("feature_names không khớp số cột hoặc có tên trùng")

        if X.ndim == 2:
            numeric = np.asarray(X, dtype=np.float64)
            nan_mask = np.isnan(numeric)
            inf_mask = np.isinf(numeric)
            finite = np.isfinite(numeric)
            nan_count = int(nan_mask.sum())
            inf_count = int(inf_mask.sum())
            nan_rows = nan_mask.any(axis=1)
            nan_cols = nan_mask.sum(axis=0)
            finite_count_cols = finite.sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                std = np.nanstd(np.where(finite, numeric, np.nan), axis=0)
            all_nan_cols = finite_count_cols == 0
            near_const_cols = (finite_count_cols > 0) & np.isfinite(std) & (std <= 1e-12)
        else:
            numeric = np.empty((0, 0), dtype=float)
            nan_count = inf_count = 0
            nan_rows = np.zeros(n, dtype=bool)
            nan_cols = np.zeros(p, dtype=int)
            all_nan_cols = near_const_cols = np.zeros(p, dtype=bool)

        checks.append({"check": "no_inf", "pass": inf_count == 0, "detail": str(inf_count)})
        if inf_count:
            errors.append(f"X_features có {inf_count} giá trị Inf")
        if nan_count:
            warnings.append(
                f"Có {nan_count:,} NaN ({nan_count / max(n * p, 1):.3%}); "
                "đã được giữ nguyên để phân tích và fold-local imputation, chưa phải lỗi cấu trúc."
            )
        checks.append({"check": "no_all_nan_feature", "pass": not bool(all_nan_cols.sum()),
                       "detail": str(int(all_nan_cols.sum()))})
        if all_nan_cols.any():
            errors.append(f"Có {int(all_nan_cols.sum())} feature all-NaN")

        y = np.asarray(data["y"]).reshape(-1)
        coverage = np.asarray(data["activity_coverage"], dtype=float).reshape(-1)
        target = np.asarray(data["activity_target"], dtype=float)
        supervised = np.asarray(data["activity_supervision_mask"], dtype=bool).reshape(-1)
        partial = np.asarray(data["activity_partial_mask"], dtype=bool).reshape(-1)
        loss_weight = np.asarray(data["activity_loss_weight"], dtype=float).reshape(-1)
        unknown_count = np.asarray(data["activity_unknown_count"], dtype=float).reshape(-1)

        row_arrays = {
            "subject_id": np.asarray(data["subject_id"]).reshape(-1),
            "y": y, "activity_coverage": coverage, "activity_target": target,
            "activity_supervision_mask": supervised, "activity_partial_mask": partial,
            "activity_loss_weight": loss_weight, "activity_unknown_count": unknown_count,
        }
        for key in OPTIONAL_METADATA:
            if key in available:
                row_arrays[key] = np.asarray(data[key])

        alignment_ok = True
        for key, arr in row_arrays.items():
            if arr.ndim == 0 or arr.shape[0] != n:
                alignment_ok = False
                errors.append(f"{key} không căn chỉnh theo số windows: shape={arr.shape}; N={n}")
        checks.append({"check": "row_metadata_aligned", "pass": alignment_ok,
                       "detail": f"checked={len(row_arrays)} arrays against N={n}"})

        y_ok = np.isfinite(y.astype(float)).all() and set(np.unique(y).tolist()).issubset({0, 1})
        checks.append({"check": "binary_fog_labels", "pass": bool(y_ok),
                       "detail": f"classes={np.unique(y).tolist()}"})
        if not y_ok:
            errors.append("y không phải nhãn binary 0/1 hợp lệ")

        coverage_ok = (np.isfinite(coverage).all() and
                       bool(np.all(coverage >= -atol)) and
                       bool(np.all(coverage <= 1.0 + atol)))
        checks.append({"check": "activity_coverage_range", "pass": coverage_ok,
                       "detail": f"min={float(np.nanmin(coverage)):.6g}; max={float(np.nanmax(coverage)):.6g}"})
        if not coverage_ok:
            errors.append("activity_coverage phải hữu hạn và nằm trong [0,1]")

        target_shape_ok = target.ndim == 2 and target.shape == (n, 7)
        checks.append({"check": "activity_target_shape", "pass": target_shape_ok,
                       "detail": str(target.shape)})
        if not target_shape_ok:
            errors.append(f"activity_target phải có shape (N,7), hiện tại {target.shape}")
        else:
            target_finite = bool(np.isfinite(target).all())
            sums = target.sum(axis=1)
            labelled = coverage > atol
            unknown = ~labelled
            labelled_sum_ok = bool(np.allclose(sums[labelled], 1.0, atol=atol))
            unknown_zero_ok = bool(np.allclose(sums[unknown], 0.0, atol=atol))
            nonnegative_ok = bool(np.all(target >= -atol))
            checks.extend([
                {"check": "activity_target_finite", "pass": target_finite, "detail": "all values finite"},
                {"check": "soft_target_sum_one_when_labelled", "pass": labelled_sum_ok,
                 "detail": f"checked_windows={int(labelled.sum())}"},
                {"check": "unknown_target_is_zero_vector", "pass": unknown_zero_ok,
                 "detail": f"checked_windows={int(unknown.sum())}"},
                {"check": "soft_target_nonnegative", "pass": nonnegative_ok, "detail": "minimum=" + str(float(np.min(target)))},
            ])
            if not target_finite or not labelled_sum_ok or not unknown_zero_ok or not nonnegative_ok:
                errors.append("activity_target có giá trị không hợp lệ hoặc tổng xác suất không đúng")

        supervised_ok = bool(np.all(~supervised | (coverage >= 0.80 - atol)))
        partial_ok = bool(np.all(~partial | (coverage >= 0.50 - atol)))
        checks.extend([
            {"check": "supervision_mask_consistent", "pass": supervised_ok,
             "detail": f"supervised={int(supervised.sum())}"},
            {"check": "partial_mask_consistent", "pass": partial_ok,
             "detail": f"partial_inclusive={int(partial.sum())}; partial_only={int((partial & ~supervised).sum())}"},
        ])
        if not supervised_ok:
            errors.append("activity_supervision_mask chứa window có coverage < 0.80")
        if not partial_ok:
            errors.append("activity_partial_mask chứa window có coverage < 0.50")

        weight_ok = bool(np.isfinite(loss_weight).all() and np.all(loss_weight >= -atol) and np.all(loss_weight <= 1.0 + atol))
        checks.append({"check": "activity_loss_weight_range", "pass": weight_ok,
                       "detail": f"min={float(np.min(loss_weight)):.6g}; max={float(np.max(loss_weight)):.6g}"})
        if not weight_ok:
            errors.append("activity_loss_weight phải hữu hạn và nằm trong [0,1]")

        unknown_count_ok = bool(np.isfinite(unknown_count).all() and np.all(unknown_count >= 0))
        checks.append({"check": "activity_unknown_count_nonnegative", "pass": unknown_count_ok,
                       "detail": f"min={float(np.min(unknown_count)):.6g}; max={float(np.max(unknown_count)):.6g}"})
        if not unknown_count_ok:
            errors.append("activity_unknown_count chứa giá trị không hợp lệ")

        subjects = np.asarray(data["subject_id"]).reshape(-1).astype(str)
        for sid in np.unique(subjects):
            ix = subjects == sid
            Xi = numeric[ix]
            subject_rows.append({
                "subject_id": sid,
                "n_windows": int(ix.sum()),
                "fog_windows": int(np.sum(y[ix] == 1)),
                "nonfog_windows": int(np.sum(y[ix] == 0)),
                "activity_supervised": int(supervised[ix].sum()),
                "activity_partial_only": int((partial[ix] & ~supervised[ix]).sum()),
                "activity_low": int(((coverage[ix] > 0) & (coverage[ix] < 0.50)).sum()),
                "activity_unknown": int((coverage[ix] == 0).sum()),
                "windows_with_nan": int(np.isnan(Xi).any(axis=1).sum()),
                "nan_values": int(np.isnan(Xi).sum()),
            })

        n_nan_features = int((nan_cols > 0).sum()) if X.ndim == 2 else 0
        n_windows_nan = int(nan_rows.sum())
        n_subjects = int(len(np.unique(subjects)))
        summary = {
            "input_npz": str(src),
            "matrix_key": "X_features",
            "shape": [int(n), int(p)],
            "expected_features": int(expected_features),
            "n_subjects": n_subjects,
            "n_unique_feature_names": int(unique_names),
            "n_nan_values": int(nan_count),
            "nan_ratio": float(nan_count / max(n * p, 1)),
            "n_inf_values": int(inf_count),
            "n_windows_with_nan": n_windows_nan,
            "n_features_with_any_nan": n_nan_features,
            "n_all_nan_features": int(all_nan_cols.sum()) if X.ndim == 2 else None,
            "n_near_constant_features": int(near_const_cols.sum()) if X.ndim == 2 else None,
            "activity_supervised_windows": int(supervised.sum()),
            "activity_partial_only_windows": int((partial & ~supervised).sum()),
            "activity_low_windows": int(((coverage > 0) & (coverage < 0.50)).sum()),
            "activity_unknown_windows": int((coverage == 0).sum()),
            "windows_with_any_unknown_activity_samples": int((unknown_count > 0).sum()),
            "fog_windows": int(np.sum(y == 1)),
            "nonfog_windows": int(np.sum(y == 0)),
            "structural_errors": errors,
            "warnings": warnings,
            "checks": checks,
            "ready_for_modeling_structure_only": len(errors) == 0,
            "note": "Structural QA only. NaN causes require inspect_feature_nan.py; imputation must be fit inside each CV training fold.",
        }

    if output_prefix is None:
        prefix = src.with_name(src.stem + "_check")
    else:
        prefix = Path(output_prefix).expanduser().resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    summary_path = Path(str(prefix) + "_summary.json")
    subject_path = Path(str(prefix) + "_by_subject.csv")
    check_path = Path(str(prefix) + "_checks.csv")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(subject_rows).to_csv(subject_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(check_path, index=False, encoding="utf-8-sig")

    print("=== FEATURE OUTPUT STRUCTURAL QA ===")
    print(f"Matrix: {summary['shape']} | Subjects: {n_subjects} | Features: {p}")
    print(f"FOG/Non-FOG windows: {summary['fog_windows']}/{summary['nonfog_windows']}")
    print(f"Activity: supervised={summary['activity_supervised_windows']}, "
          f"partial-only={summary['activity_partial_only_windows']}, "
          f"low={summary['activity_low_windows']}, unknown={summary['activity_unknown_windows']}")
    print(f"NaN: {nan_count:,} ({summary['nan_ratio']:.3%}) in {n_windows_nan:,} windows; Inf={inf_count:,}")
    print(f"All-NaN features={summary['n_all_nan_features']}; "
          f"near-constant={summary['n_near_constant_features']}")
    print("\nChecks:")
    for item in checks:
        print(f"{'PASS' if item['pass'] else 'FAIL'}  {item['check']}: {item['detail']}")
    if errors:
        print("\nSTRUCTURAL QA: FAIL")
        for item in errors:
            print(" -", item)
    else:
        print("\nSTRUCTURAL QA: PASS")
    if warnings:
        for item in warnings:
            print("WARNING:", item)
    print("\nSaved:")
    print(summary_path)
    print(subject_path)
    print(check_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="features_944_full.npz")
    parser.add_argument("--output", default=None, help="Output prefix; default beside input")
    parser.add_argument("--expected-features", type=int, default=944)
    args = parser.parse_args()
    result = run_check(args.input, args.output, args.expected_features)
    return 0 if result["ready_for_modeling_structure_only"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
