#!/usr/bin/env python3
"""Preliminary audit of six Back/Trunk IMU channels in FoG-STAR raw recordings.

This utility does not modify recordings, resample signals, scale units, or decide
sensor validity. It reports channel presence, numeric integrity, timestamp rate/gaps,
and long exact-value runs for human review before adding Back to the model.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AUDIT_VERSION = "fogstar-back-sensor-audit-0.1.0"
DEFAULT_GAP_THRESHOLD_SEC = 0.10
DEFAULT_FLATLINE_RUN_SAMPLES = 60

AXIS_LABELS = {
    "x": ("Forward", "X"),
    "y": ("Vertical", "Y"),
    "z": ("Lateral", "Z"),
}
BACK_CHANNELS = {
    f"back_{modality.lower()}_{axis}": (modality, axis)
    for modality in ("Acc", "Gyro")
    for axis in AXIS_LABELS
}


def _norm(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _channel_candidates(position: str, modality: str, axis: str) -> tuple[str, ...]:
    axis_names = AXIS_LABELS[axis]
    names: list[str] = []
    for axis_name in axis_names:
        for suffix in ("_mg", "_dps", ""):
            names.append(f"{position}_{modality}_{axis_name}{suffix}")
            names.append(f"{position}{modality}{axis_name}{suffix}")
    canonical = f"{position.lower()}_{modality.lower()}_{axis}"
    names.extend([canonical, f"trunk_{modality.lower()}_{axis}", f"back_{modality.lower()}_{axis}"])
    return tuple(names)


def _resolve_column(columns: list[object], candidates: tuple[str, ...]) -> str | None:
    lookup = {_norm(column): str(column) for column in columns}
    for candidate in candidates:
        found = lookup.get(_norm(candidate))
        if found is not None:
            return found
    return None


def _find_time_column(columns: list[object]) -> str | None:
    candidates = (
        "Time_ms", "timestamp_ms", "time_ms", "Time_s", "timestamp_s",
        "time_s", "timestamp", "time",
    )
    return _resolve_column(columns, candidates)


def _longest_exact_run(values: np.ndarray) -> int:
    """Longest run of exactly equal finite samples; NaN/Inf break a run."""
    max_run = 0
    current_run = 0
    previous: float | None = None
    for value in np.asarray(values, dtype=float):
        if not np.isfinite(value):
            current_run = 0
            previous = None
            continue
        if previous is not None and value == previous:
            current_run += 1
        else:
            current_run = 1
        max_run = max(max_run, current_run)
        previous = float(value)
    return max_run


def _time_diagnostics(df: pd.DataFrame, time_col: str | None, gap_threshold_sec: float) -> dict[str, Any]:
    if time_col is None:
        return {
            "time_column": None, "estimated_fs_hz": None, "median_dt_sec": None,
            "n_duplicate_or_nonincreasing_timestamps": None, "n_gaps_over_threshold": None,
            "max_gap_sec": None,
        }
    raw = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=float)
    finite = raw[np.isfinite(raw)]
    if finite.size < 2:
        return {
            "time_column": time_col, "estimated_fs_hz": None, "median_dt_sec": None,
            "n_duplicate_or_nonincreasing_timestamps": None, "n_gaps_over_threshold": None,
            "max_gap_sec": None,
        }
    unit = _norm(time_col)
    seconds = raw / 1000.0 if "ms" in unit else raw
    diffs = np.diff(seconds)
    positive = diffs[diffs > 0]
    median_dt = float(np.median(positive)) if positive.size else None
    return {
        "time_column": time_col,
        "estimated_fs_hz": (1.0 / median_dt) if median_dt and median_dt > 0 else None,
        "median_dt_sec": median_dt,
        "n_duplicate_or_nonincreasing_timestamps": int(np.sum(diffs <= 0)),
        "n_gaps_over_threshold": int(np.sum(diffs > gap_threshold_sec)),
        "max_gap_sec": float(np.max(diffs[diffs > 0])) if np.any(diffs > 0) else None,
    }


def audit_recording(
    path: Path,
    *,
    root: Path,
    gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC,
    flatline_run_samples: int = DEFAULT_FLATLINE_RUN_SAMPLES,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    relative = str(path.relative_to(root))
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as exc:  # noqa: BLE001 - record per-file audit failure
        return ({
            "recording": relative, "status": "FAIL_READ", "n_rows": None,
            "n_back_channels_found": 0, "missing_back_channels": ",".join(BACK_CHANNELS),
            "time_column": None, "estimated_fs_hz": None, "median_dt_sec": None,
            "n_duplicate_or_nonincreasing_timestamps": None, "n_gaps_over_threshold": None,
            "max_gap_sec": None, "total_nonfinite_back_cells": None,
            "channels_with_long_flatline": None, "max_exact_constant_run": None,
            "error": repr(exc),
        }, [{"recording": relative, "issue": "FILE_READ_ERROR", "channel": "", "details": repr(exc)}])

    resolved: dict[str, str | None] = {}
    for canonical, (modality, axis) in BACK_CHANNELS.items():
        candidates = (
            *_channel_candidates("Back", modality, axis),
            *_channel_candidates("Trunk", modality, axis),
        )
        resolved[canonical] = _resolve_column(df.columns.tolist(), candidates)

    missing = [name for name, col in resolved.items() if col is None]
    found = len(resolved) - len(missing)
    if missing:
        errors.append({
            "recording": relative, "issue": "MISSING_BACK_CHANNELS", "channel": ";".join(missing),
            "details": f"Found {found}/6 Back/Trunk channels.",
        })

    total_nonfinite = 0
    channels_with_long_flatline: list[str] = []
    max_run_all = 0
    for canonical, actual in resolved.items():
        if actual is None:
            continue
        raw = df[actual]
        numeric = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=float)
        parse_failures = int(np.sum(raw.notna().to_numpy() & np.isnan(numeric)))
        nonfinite = int(np.sum(~np.isfinite(numeric)))
        total_nonfinite += nonfinite
        max_run = _longest_exact_run(numeric)
        max_run_all = max(max_run_all, max_run)
        if parse_failures:
            errors.append({
                "recording": relative, "issue": "NON_NUMERIC_BACK_VALUES", "channel": canonical,
                "details": f"{parse_failures} non-null values could not be parsed as numeric.",
            })
        if nonfinite:
            errors.append({
                "recording": relative, "issue": "NONFINITE_BACK_VALUES", "channel": canonical,
                "details": f"{nonfinite}/{len(numeric)} values are NaN or Inf.",
            })
        if max_run >= flatline_run_samples:
            channels_with_long_flatline.append(canonical)
            errors.append({
                "recording": relative, "issue": "LONG_EXACT_CONSTANT_RUN_REVIEW", "channel": canonical,
                "details": f"Longest exact-equal run={max_run} samples (review only; not automatic sensor failure).",
            })

    time_col = _find_time_column(df.columns.tolist())
    time_info = _time_diagnostics(df, time_col, gap_threshold_sec)
    if time_col is None:
        errors.append({"recording": relative, "issue": "TIME_COLUMN_MISSING", "channel": "", "details": "Cannot validate Back timestamp alignment or sampling rate."})
    else:
        if time_info["n_duplicate_or_nonincreasing_timestamps"]:
            errors.append({
                "recording": relative, "issue": "TIMESTAMP_NON_MONOTONIC", "channel": "",
                "details": f"{time_info['n_duplicate_or_nonincreasing_timestamps']} duplicate/non-increasing timestamp intervals.",
            })
        if time_info["n_gaps_over_threshold"]:
            errors.append({
                "recording": relative, "issue": "TIMESTAMP_GAPS", "channel": "",
                "details": f"{time_info['n_gaps_over_threshold']} gaps exceed {gap_threshold_sec:.3f} s.",
            })

    if missing:
        status = "FAIL_MISSING_CHANNELS"
    elif errors:
        status = "REVIEW_SIGNAL_QUALITY"
    else:
        status = "PASS_BASIC_SCHEMA"

    row: dict[str, Any] = {
        "recording": relative,
        "status": status,
        "n_rows": int(len(df)),
        "n_back_channels_found": found,
        "missing_back_channels": ";".join(missing),
        "resolved_back_columns": json.dumps(resolved, ensure_ascii=False),
        **time_info,
        "total_nonfinite_back_cells": total_nonfinite,
        "channels_with_long_flatline": ";".join(channels_with_long_flatline),
        "max_exact_constant_run": max_run_all,
        "error": "",
    }
    return row, errors


def audit_directory(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC,
    flatline_run_samples: int = DEFAULT_FLATLINE_RUN_SAMPLES,
) -> dict[str, Any]:
    root = Path(input_dir).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory không tồn tại: {root}")
    if gap_threshold_sec <= 0 or flatline_run_samples < 2:
        raise ValueError("gap threshold phải >0 và flatline samples phải >=2.")
    files = sorted(p for p in root.rglob("*.csv") if out not in p.parents)
    if not files:
        raise FileNotFoundError(f"Không tìm thấy CSV trong {root}")

    recording_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    for index, path in enumerate(files, start=1):
        row, errors = audit_recording(
            path, root=root,
            gap_threshold_sec=gap_threshold_sec,
            flatline_run_samples=flatline_run_samples,
        )
        recording_rows.append(row)
        error_rows.extend(errors)
        print(f"[{index}/{len(files)}] {row['status']} {row['recording']}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    recordings_csv = out / "back_sensor_recording_audit.csv"
    errors_csv = out / "back_sensor_audit_issues.csv"
    pd.DataFrame(recording_rows).to_csv(recordings_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(error_rows, columns=["recording", "issue", "channel", "details"]).to_csv(
        errors_csv, index=False, encoding="utf-8-sig"
    )
    status_counts = pd.Series([row["status"] for row in recording_rows]).value_counts().to_dict()
    summary = {
        "audit_version": AUDIT_VERSION,
        "input_dir": str(root),
        "n_csv_files": len(files),
        "status_counts": {str(k): int(v) for k, v in status_counts.items()},
        "n_issue_rows": len(error_rows),
        "gap_threshold_sec": gap_threshold_sec,
        "flatline_run_samples_review_threshold": flatline_run_samples,
        "required_channels": list(BACK_CHANNELS),
        "unit_policy": "No unit conversion is performed; source column names are preserved in the audit output.",
        "flatline_policy": "Long exact-equal runs are flagged for review only and are not automatically classified as hardware failure.",
        "outputs": {"recordings": str(recordings_csv), "issues": str(errors_csv)},
    }
    (out / "back_sensor_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Back/Trunk IMU channels before FoG-STAR Hybrid integration.")
    parser.add_argument("--input-dir", required=True, help="Raw FoG-STAR recording CSV root directory")
    parser.add_argument("--output-dir", required=True, help="Directory for audit CSV/JSON outputs")
    parser.add_argument("--gap-threshold-sec", type=float, default=DEFAULT_GAP_THRESHOLD_SEC)
    parser.add_argument("--flatline-run-samples", type=int, default=DEFAULT_FLATLINE_RUN_SAMPLES)
    args = parser.parse_args()
    audit_directory(
        args.input_dir, args.output_dir,
        gap_threshold_sec=args.gap_threshold_sec,
        flatline_run_samples=args.flatline_run_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
