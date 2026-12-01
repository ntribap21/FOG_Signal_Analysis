"""Read-only quality/unit audit for FoG-STAR CSV recordings.

This tool does not filter, interpolate, window, train, or modify input CSVs.
It reports schema, sampling cadence, gaps, labels, activity coverage, and
channel statistics after conversion to official FoG-STAR physical units.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from fogstar_hybrid import (
    CHANNELS,
    DEFAULT_FS,
    DEFAULT_GAP_THRESHOLD_SEC,
    _channel_scale_factor,
    _infer_identity_from_filename,
    _make_recording_id,
    _normalize_fog_labels,
    _resolve_column,
    _resolve_schema,
    _column_map,
    _timestamp_seconds,
)

AUDIT_VERSION = "fogstar-dataset-audit-0.2.0"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_csv_files(inputs: Iterable[str], recursive: bool = False) -> list[Path]:
    found: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_file():
            if path.suffix.lower() == ".csv":
                found.append(path.resolve())
        elif path.is_dir():
            pattern = "**/*.csv" if recursive else "*.csv"
            found.extend(p.resolve() for p in path.glob(pattern) if p.is_file())
        else:
            # Accept an explicit glob, useful in PowerShell with quoted paths.
            parent = path.parent if str(path.parent) else Path(".")
            if any(ch in path.name for ch in "*?[]") and parent.exists():
                found.extend(p.resolve() for p in parent.glob(path.name) if p.is_file() and p.suffix.lower() == ".csv")
            else:
                raise FileNotFoundError(f"Không tìm thấy input: {path}")
    unique: dict[str, Path] = {str(p).lower(): p for p in found}
    return sorted(unique.values(), key=lambda p: str(p).lower())


def _fmt_subject(value: object) -> str:
    try:
        return f"S{int(float(value)):02d}"
    except (TypeError, ValueError):
        return str(value)


def audit_one_file(path: Path, fs: float, gap_threshold: float) -> tuple[list[dict], list[dict], list[str], dict]:
    warnings: list[str] = []
    df = pd.read_csv(path, low_memory=False)
    cmap = _column_map(df.columns)

    # Recording-level exports sometimes omit subjectID; use only a strict SxxRxx filename fallback.
    subject_col = _resolve_column(cmap, ("subjectID", "subject_id", "Subject_ID"), required=False)
    identity = _infer_identity_from_filename(str(path))
    if subject_col is None:
        if identity is None:
            raise ValueError("Thiếu subjectID và filename không theo dạng S01R01.csv.")
        df["subjectID"] = int(identity["subject_num"])

    schema = _resolve_schema(df)
    fog_col = str(schema["fog"])
    severity_col = schema.get("severity")
    severity = (
        pd.to_numeric(df[str(severity_col)], errors="coerce").to_numpy(float)
        if severity_col else None
    )
    fog, label_encoding = _normalize_fog_labels(
        pd.to_numeric(df[fog_col], errors="coerce").to_numpy(float),
        fog_col,
        severity,
        path.name,
    )
    df["__audit_fog"] = fog

    time_col = schema["timestamp"]
    if time_col is None:
        times, _ = _timestamp_seconds(pd.Series(np.arange(len(df))), None, fs)
        timestamp_source = "generated_from_row_index"
    else:
        times, inferred = _timestamp_seconds(df[str(time_col)], str(time_col), fs)
        timestamp_source = f"{time_col} ({'inferred' if inferred else 'declared/cadence-resolved'})"

    subject_values = df[str(schema["subject"])].dropna().unique().tolist()
    subjects = sorted({_fmt_subject(v) for v in subject_values})
    if not subjects:
        subjects = [identity["subject_id"] if identity else "UNKNOWN"]

    session_col = schema.get("session")
    task_col = schema.get("task")
    recording_col = schema.get("recording_id")
    group_cols = [str(schema["subject"])]
    if recording_col:
        group_cols.append(str(recording_col))
    if session_col:
        group_cols.append(str(session_col))
    if task_col:
        group_cols.append(str(task_col))

    channel_rows: list[dict] = []
    for channel in CHANNELS:
        col = str(schema["signals"][channel])
        factor, unit, rule = _channel_scale_factor(channel, col)
        raw = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        physical = raw * factor
        valid = physical.dropna()
        channel_rows.append({
            "Source_File": path.name,
            "Subject_IDs": ";".join(subjects),
            "Channel": channel,
            "Source_Column": col,
            "Output_Unit": unit,
            "Scale_Factor": factor,
            "Conversion_Rule": rule,
            "N_Total": int(len(raw)),
            "N_Missing_or_Nonfinite": int(raw.isna().sum()),
            "Raw_Min": float(raw.min()) if raw.notna().any() else np.nan,
            "Raw_Max": float(raw.max()) if raw.notna().any() else np.nan,
            "Physical_Min": float(valid.min()) if len(valid) else np.nan,
            "Physical_Max": float(valid.max()) if len(valid) else np.nan,
            "Physical_Mean": float(valid.mean()) if len(valid) else np.nan,
            "Physical_Std": float(valid.std()) if len(valid) > 1 else np.nan,
            "Physical_P01": float(valid.quantile(0.01)) if len(valid) else np.nan,
            "Physical_P50": float(valid.quantile(0.50)) if len(valid) else np.nan,
            "Physical_P99": float(valid.quantile(0.99)) if len(valid) else np.nan,
        })

    records: list[dict] = []
    for key_values, group in df.groupby(group_cols, sort=False, dropna=False):
        if not isinstance(key_values, tuple):
            key_values = (key_values,)
        subject_value = key_values[0]
        subject_id = _fmt_subject(subject_value)
        cursor = 1
        if recording_col:
            recording_id = str(key_values[cursor]); cursor += 1
        elif identity:
            recording_id = str(identity["recording_id"])
        else:
            session_tmp = int(key_values[cursor]) if session_col and pd.notna(key_values[cursor]) else 1
            if session_col:
                cursor += 1
            task_tmp = int(key_values[cursor]) if task_col and pd.notna(key_values[cursor]) else 1
            recording_id = _make_recording_id(int(float(subject_value)), session_tmp, task_tmp)
        session_value = int(group[str(session_col)].iloc[0]) if session_col and pd.notna(group[str(session_col)].iloc[0]) else -1
        task_value = int(group[str(task_col)].iloc[0]) if task_col and pd.notna(group[str(task_col)].iloc[0]) else -1

        row_idx = group.index.to_numpy()
        group_times = times[row_idx]
        diffs = np.diff(group_times)
        positive_diffs = diffs[diffs > 0]
        median_dt = float(np.median(positive_diffs)) if positive_diffs.size else np.nan
        fs_est = float(1.0 / median_dt) if np.isfinite(median_dt) and median_dt > 0 else np.nan
        duplicate_or_reverse = int(np.sum(diffs <= 0))
        gap_count = int(np.sum(diffs > gap_threshold))
        gap_025 = int(np.sum(diffs > 0.25))
        gap_050 = int(np.sum(diffs > 0.50))

        local_fog = pd.to_numeric(group["__audit_fog"], errors="coerce")
        local_activity = pd.to_numeric(group[str(schema["activity"])], errors="coerce")
        local_fog_valid = local_fog.dropna()
        local_activity_valid = local_activity.dropna()
        # Activity=0 is an explicit Unknown/Unannotated marker, not an invalid
        # eighth class. It is counted separately and does not make the recording
        # WARN by itself. Only codes outside 0..7 are invalid.
        bad_activity = int((~local_activity_valid.isin(range(0, 8))).sum())
        activity_unknown_zero = int((local_activity_valid == 0).sum())
        activity_zero_mask = local_activity == 0
        activity_unknown_zero_fog = int((activity_zero_mask & (local_fog == 1)).sum())
        activity_unknown_zero_nonfog = int((activity_zero_mask & (local_fog == 0)).sum())
        activity_missing_mask = local_activity.isna()
        activity_missing_fog = int((activity_missing_mask & (local_fog == 1)).sum())
        activity_missing_nonfog = int((activity_missing_mask & (local_fog == 0)).sum())
        signal_missing = int(sum(
            pd.to_numeric(group[str(schema["signals"][ch])], errors="coerce").replace([np.inf, -np.inf], np.nan).isna().sum()
            for ch in CHANNELS
        ))
        label_missing = int(local_fog.isna().sum())
        activity_missing = int(local_activity.isna().sum())
        fog_n = int((local_fog_valid == 1).sum())
        nonfog_n = int((local_fog_valid == 0).sum())
        label_n = int(len(local_fog_valid))
        fog_ratio = float(fog_n / label_n) if label_n else np.nan
        activity_counts = local_activity_valid.value_counts().sort_index().to_dict()

        status_notes: list[str] = []
        if duplicate_or_reverse:
            status_notes.append(f"{duplicate_or_reverse} duplicate/non-increasing timestamp intervals")
        if gap_count:
            status_notes.append(f"{gap_count} gaps > {gap_threshold:.3f}s")
        if signal_missing:
            status_notes.append(f"{signal_missing} missing/nonfinite sensor cells across 12 channels")
        if label_missing or activity_missing:
            status_notes.append(f"missing labels: FOG={label_missing}, Activity={activity_missing}")
        if bad_activity:
            status_notes.append(f"{bad_activity} invalid Activity labels")
        if np.isfinite(fs_est) and abs(fs_est - fs) > 1.0:
            status_notes.append(f"estimated Fs={fs_est:.3f}Hz differs from expected {fs:.3f}Hz")
        status = "WARN" if status_notes else "PASS"
        records.append({
            "Source_File": path.name,
            "Subject_ID": subject_id,
            "Recording_ID": recording_id,
            "Session_ID": session_value,
            "Task_ID": task_value,
            "N_Samples": int(len(group)),
            "Duration_S": float(group_times[-1] - group_times[0]) if len(group_times) > 1 else 0.0,
            "Timestamp_Source": timestamp_source,
            "Median_Sample_Interval_S": median_dt,
            "Estimated_Fs_Hz": fs_est,
            "Duplicate_or_NonIncreasing_Intervals": duplicate_or_reverse,
            f"Gaps_GT_{gap_threshold:.2f}s": gap_count,
            "Gaps_GT_0.25s": gap_025,
            "Gaps_GT_0.50s": gap_050,
            "Estimated_Segments": gap_count + 1,
            "FOG_Samples": fog_n,
            "NonFOG_Samples": nonfog_n,
            "FOG_Ratio": fog_ratio,
            "FOG_Label_Missing": label_missing,
            "Activity_Label_Missing": activity_missing,
            "Activity_Unknown_Code0": activity_unknown_zero,
            "Activity_Unknown_Code0_FOG": activity_unknown_zero_fog,
            "Activity_Unknown_Code0_NonFOG": activity_unknown_zero_nonfog,
            "Activity_Missing_FOG": activity_missing_fog,
            "Activity_Missing_NonFOG": activity_missing_nonfog,
            "Invalid_Activity_Labels": bad_activity,
            "Activity_Sample_Counts_JSON": json.dumps({str(k): int(v) for k, v in activity_counts.items()}),
            "Sensor_Missing_Cells": signal_missing,
            "Label_Encoding": label_encoding,
            "Status": status,
            "Issues": "; ".join(status_notes),
        })

    # For standard binary fog columns, explicitly report severity consistency (if present).
    severity_mismatch = None
    if severity is not None:
        severity_num = pd.to_numeric(df[str(severity_col)], errors="coerce").to_numpy(float)
        valid = np.isfinite(fog) & np.isfinite(severity_num)
        severity_mismatch = int(np.sum((fog[valid] == 1) != (severity_num[valid] > 0)))
        if severity_mismatch:
            warnings.append(f"{path.name}: FOG/severity mismatch in {severity_mismatch} samples.")

    digest = _sha256(path)
    file_summary = {
        "file": str(path),
        "sha256": digest,
        "n_rows": int(len(df)),
        "columns": list(df.columns),
        "n_subjects": len(subjects),
        "subjects": subjects,
        "label_encoding": label_encoding,
        "severity_mismatch_samples": severity_mismatch,
        "channel_unit_conversions": {
            channel: {
                "source_column": str(schema["signals"][channel]),
                "scale_factor": _channel_scale_factor(channel, str(schema["signals"][channel]))[0],
                "output_unit": _channel_scale_factor(channel, str(schema["signals"][channel]))[1],
            }
            for channel in CHANNELS
        },
        "warnings": warnings,
        "activity_unknown_code0_samples": int((pd.to_numeric(df[str(schema["activity"])], errors="coerce") == 0).sum()),
        "activity_missing_samples": int(pd.to_numeric(df[str(schema["activity"])], errors="coerce").isna().sum()),
        "activity_unknown_code0_fog_samples": int(((pd.to_numeric(df[str(schema["activity"])], errors="coerce") == 0) & (pd.to_numeric(df["__audit_fog"], errors="coerce") == 1)).sum()),
        "activity_unknown_code0_nonfog_samples": int(((pd.to_numeric(df[str(schema["activity"])], errors="coerce") == 0) & (pd.to_numeric(df["__audit_fog"], errors="coerce") == 0)).sum()),
    }
    return records, channel_rows, warnings, file_summary


def build_subject_summary(recordings: pd.DataFrame) -> pd.DataFrame:
    if recordings.empty:
        return pd.DataFrame()
    gap_columns = [c for c in recordings.columns if c.startswith("Gaps_GT_")]
    agg = {
        "N_Recordings": ("Recording_ID", "nunique"),
        "N_Samples": ("N_Samples", "sum"),
        "Total_Duration_S": ("Duration_S", "sum"),
        "FOG_Samples": ("FOG_Samples", "sum"),
        "NonFOG_Samples": ("NonFOG_Samples", "sum"),
        "N_Warn_Recordings": ("Status", lambda x: int((x != "PASS").sum())),
    }
    optional_rollups = (
        "Activity_Unknown_Code0", "Activity_Unknown_Code0_FOG",
        "Activity_Unknown_Code0_NonFOG", "Activity_Missing_FOG",
        "Activity_Missing_NonFOG",
    )
    for column in optional_rollups:
        if column in recordings.columns:
            agg[column] = (column, "sum")
    if gap_columns:
        agg["N_Gaps_Over_Threshold"] = (gap_columns[0], "sum")
    result = recordings.groupby("Subject_ID", as_index=False).agg(**agg)
    result["FOG_Ratio"] = result["FOG_Samples"] / (
        result["FOG_Samples"] + result["NonFOG_Samples"]
    ).replace(0, np.nan)
    return result


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(no rows)"
    headers = [str(c) for c in frame.columns]
    rows = [[str(v) if pd.notna(v) else "" for v in row] for row in frame.itertuples(index=False, name=None)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        cells = [value.replace("|", "\\|").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_audit(inputs: Iterable[str], output_prefix: str, recursive: bool = False,
              fs: float = DEFAULT_FS, gap_threshold: float = DEFAULT_GAP_THRESHOLD_SEC) -> dict:
    files = discover_csv_files(inputs, recursive=recursive)
    if not files:
        raise ValueError("Không tìm thấy CSV nào trong input.")

    all_records: list[dict] = []
    all_channels: list[dict] = []
    errors: list[dict] = []
    warnings: list[str] = []
    file_summaries: list[dict] = []
    digest_to_path: dict[str, str] = {}

    skipped_non_sensor_files: list[str] = []
    for path in files:
        try:
            header = pd.read_csv(path, nrows=0).columns
            header_map = _column_map(header)
            has_any_ankle_channel = any(
                key in header_map
                for key in (
                    "anklelaccx", "anklelaccforwardmg",
                    "ankleraccx", "ankleraccforwardmg",
                )
            )
            if not has_any_ankle_channel:
                skipped_non_sensor_files.append(str(path))
                continue
            recs, chans, file_warnings, file_summary = audit_one_file(path, fs, gap_threshold)
            all_records.extend(recs)
            all_channels.extend(chans)
            warnings.extend(file_warnings)
            file_summaries.append(file_summary)
            digest = str(file_summary["sha256"])
            if digest in digest_to_path:
                warnings.append(f"Duplicate file content: {path} == {digest_to_path[digest]}")
            else:
                digest_to_path[digest] = str(path)
        except Exception as exc:  # Keep auditing remaining files, report each failed file.
            errors.append({"Source_File": str(path), "Error": f"{type(exc).__name__}: {exc}"})

    recordings = pd.DataFrame(all_records)
    channels = pd.DataFrame(all_channels)
    errors_df = pd.DataFrame(errors, columns=["Source_File", "Error"])
    subjects = build_subject_summary(recordings) if not recordings.empty else pd.DataFrame()

    prefix = Path(output_prefix).expanduser().resolve()
    if prefix.suffix.lower() in {".csv", ".json", ".md", ".py"}:
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)

    recordings_path = Path(str(prefix) + "_recording_audit.csv")
    channels_path = Path(str(prefix) + "_channel_audit.csv")
    subjects_path = Path(str(prefix) + "_subject_audit.csv")
    errors_path = Path(str(prefix) + "_errors.csv")
    summary_path = Path(str(prefix) + "_summary.json")
    report_path = Path(str(prefix) + "_report.md")

    recordings.to_csv(recordings_path, index=False)
    channels.to_csv(channels_path, index=False)
    subjects.to_csv(subjects_path, index=False)
    errors_df.to_csv(errors_path, index=False)

    summary = {
        "audit_version": AUDIT_VERSION,
        "expected_sampling_rate_hz": fs,
        "gap_threshold_sec": gap_threshold,
        "n_csv_files_found": len(files),
        "n_files_audited": len(file_summaries),
        "n_files_failed_or_skipped": len(errors) + len(skipped_non_sensor_files),
        "n_non_sensor_csvs_skipped": len(skipped_non_sensor_files),
        "skipped_non_sensor_files": skipped_non_sensor_files,
        "n_recording_groups": int(len(recordings)),
        "n_subjects": int(recordings["Subject_ID"].nunique()) if not recordings.empty else 0,
        "subjects": sorted(recordings["Subject_ID"].dropna().unique().tolist()) if not recordings.empty else [],
        "n_samples_total": int(recordings["N_Samples"].sum()) if not recordings.empty else 0,
        "n_fog_samples_total": int(recordings["FOG_Samples"].sum()) if not recordings.empty else 0,
        "n_nonfog_samples_total": int(recordings["NonFOG_Samples"].sum()) if not recordings.empty else 0,
        "n_activity_unknown_code0_samples": int(recordings["Activity_Unknown_Code0"].sum()) if not recordings.empty else 0,
        "n_activity_unknown_code0_fog_samples": int(recordings["Activity_Unknown_Code0_FOG"].sum()) if not recordings.empty else 0,
        "n_activity_unknown_code0_nonfog_samples": int(recordings["Activity_Unknown_Code0_NonFOG"].sum()) if not recordings.empty else 0,
        "n_activity_missing_samples": int(recordings["Activity_Label_Missing"].sum()) if not recordings.empty else 0,
        "n_recording_groups_with_warnings": int((recordings["Status"] != "PASS").sum()) if not recordings.empty else 0,
        "canonical_sensor_units": {"accelerometer": "g", "gyroscope": "deg/s"},
        "unit_policy": "Scale source *_mg channel values by 0.001 for both modalities in the supplied derivative export; leave canonical acc (g) and gyro (deg/s) unchanged.",
        "files": file_summaries,
        "errors": errors,
        "warnings": warnings,
        "outputs": {
            "recording_audit": str(recordings_path),
            "channel_audit": str(channels_path),
            "subject_audit": str(subjects_path),
            "errors": str(errors_path),
            "report": str(report_path),
        },
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# FoG-STAR Dataset Audit Report",
        "",
        f"- Audit version: `{AUDIT_VERSION}`",
        f"- CSV files found: **{len(files)}**",
        f"- Files audited: **{len(file_summaries)}**",
        f"- Files failed/skipped: **{len(errors)}**",
        f"- Subjects: **{summary['n_subjects']}**",
        f"- Recording groups: **{summary['n_recording_groups']}**",
        f"- Total samples: **{summary['n_samples_total']:,}**",
        f"- FOG samples: **{summary['n_fog_samples_total']:,}**",
        f"- Non-FOG samples: **{summary['n_nonfog_samples_total']:,}**",
        f"- Activity=0 samples (Unknown): **{summary['n_activity_unknown_code0_samples']:,}**",
        f"  - within FOG: **{summary['n_activity_unknown_code0_fog_samples']:,}**",
        f"  - within Non-FOG: **{summary['n_activity_unknown_code0_nonfog_samples']:,}**",
        f"- Missing Activity samples: **{summary['n_activity_missing_samples']:,}**",
        "",
        "## Unit normalization",
        "",
        "FoG-STAR canonical units are Acceleration in g and Gyroscope in deg/s. The supplied `_mg` derivative has been numerically verified against official sample values as 1000x the canonical scale; audit reports apply 0.001 to those columns only.",
        "",
        "## Recording groups",
        "",
    ]
    if not recordings.empty:
        cols = ["Subject_ID", "Recording_ID", "Task_ID", "N_Samples", "Estimated_Fs_Hz", "Gaps_GT_0.10s", "FOG_Samples", "FOG_Ratio", "Status"]
        view = recordings[[c for c in cols if c in recordings.columns]].head(100)
        md.append(_markdown_table(view))
        if len(recordings) > 100:
            md.extend(["", f"Showing first 100 of {len(recordings)} recording groups. See recording audit CSV for all rows."])
    md.extend(["", "## Errors", ""])
    if errors:
        for item in errors:
            md.append(f"- `{item['Source_File']}`: {item['Error']}")
    else:
        md.append("None.")
    md.extend(["", "## Warnings", ""])
    if warnings:
        md.extend([f"- {w}" for w in warnings])
    else:
        md.append("None.")
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({k: summary[k] for k in (
        "n_csv_files_found", "n_files_audited", "n_files_failed_or_skipped",
        "n_recording_groups", "n_subjects", "n_samples_total",
        "n_fog_samples_total", "n_nonfog_samples_total", "n_recording_groups_with_warnings"
    )}, ensure_ascii=False, indent=2))
    print("\nCreated:")
    for value in summary["outputs"].values():
        print(value)
    print(summary_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Read-only quality and unit audit for FoG-STAR CSV recordings.")
    parser.add_argument("--input", nargs="+", required=True, help="CSV file(s) or folder(s) containing CSV files")
    parser.add_argument("--recursive", action="store_true", help="Recursively search folders for CSV files")
    parser.add_argument("--output", required=True, help="Output prefix, without extension")
    parser.add_argument("--fs", type=float, default=DEFAULT_FS)
    parser.add_argument("--gap-threshold", type=float, default=DEFAULT_GAP_THRESHOLD_SEC)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_audit(args.input, args.output, args.recursive, args.fs, args.gap_threshold)
        return 0
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
