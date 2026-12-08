"""Prepare all FoG-STAR recording CSVs into one dual-branch NPZ dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

from fogstar_hybrid import PreparationConfig, prepare_csv_files, export_prepared_dataset


CHANNEL_HEADER_TOKENS = (
    "anklel_acc_forward_mg", "ankler_acc_forward_mg",
    "anklel_acc_x", "ankler_acc_x",
)


def discover_sensor_csvs(input_dir: Path, recursive: bool) -> tuple[list[Path], list[Path]]:
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Không tìm thấy thư mục input: {input_dir}")
    paths = sorted(
        (p.resolve() for p in (input_dir.rglob("*.csv") if recursive else input_dir.glob("*.csv")) if p.is_file()),
        key=lambda p: str(p).lower(),
    )
    sensor_files: list[Path] = []
    skipped: list[Path] = []
    for path in paths:
        try:
            cols = [str(x).strip().lower() for x in pd.read_csv(path, nrows=0).columns]
        except Exception:
            skipped.append(path)
            continue
        if any(token in cols for token in CHANNEL_HEADER_TOKENS):
            sensor_files.append(path)
        else:
            skipped.append(path)
    return sensor_files, skipped


def run_batch(
    input_dir: str | Path,
    output_prefix: str | Path,
    recursive: bool = True,
    allow_partial_subjects: bool = False,
    expected_subjects: int = 22,
    config: PreparationConfig | None = None,
) -> dict:
    files, skipped = discover_sensor_csvs(Path(input_dir).expanduser().resolve(), recursive)
    if not files:
        raise ValueError("Không tìm thấy CSV FoG-STAR có các kênh cổ chân trong thư mục.")

    arrays, manifest, summary = prepare_csv_files(files, config or PreparationConfig())
    subjects = sorted(manifest["Subject_ID"].dropna().astype(str).unique().tolist())
    if not allow_partial_subjects and len(subjects) != expected_subjects:
        raise ValueError(
            f"Chỉ tìm thấy {len(subjects)}/{expected_subjects} subjects: {subjects}. "
            "Dùng --allow-partial-subjects nếu đang smoke-test một phần dữ liệu."
        )

    expected_ids = {f"S{i:02d}" for i in range(1, expected_subjects + 1)}
    missing_subjects = sorted(expected_ids - set(subjects))
    unexpected_subjects = sorted(set(subjects) - expected_ids)
    if unexpected_subjects:
        raise ValueError(f"Có Subject_ID ngoài phạm vi dự kiến: {unexpected_subjects}")
    if missing_subjects and not allow_partial_subjects:
        raise ValueError(f"Thiếu subjects: {missing_subjects}")

    manifest_subject = manifest.groupby("Subject_ID", sort=True).agg(
        N_Windows=("Window_ID", "count"),
        FOG_Windows=("Binary_Label", "sum"),
        N_Recordings=("Recording_ID", "nunique"),
        Activity_Supervised_Windows=("Activity_Supervision_Mask", "sum"),
        Activity_Partial_Windows=("Activity_Partial_Mask", "sum"),
        Activity_Unknown_Windows=("Activity_Target_Status", lambda x: int((x == "unknown").sum())),
    ).reset_index()
    summary["batch_input"] = {
        "input_dir": str(Path(input_dir).expanduser().resolve()),
        "recursive": recursive,
        "n_sensor_csv_files": len(files),
        "sensor_csv_files": [p.name for p in files],
        "n_skipped_csv_files": len(skipped),
        "skipped_csv_files": [p.name for p in skipped],
        "n_subjects_expected": expected_subjects,
        "missing_subjects": missing_subjects,
        "allow_partial_subjects": allow_partial_subjects,
    }
    summary["subject_window_counts"] = manifest_subject.to_dict(orient="records")
    outputs = export_prepared_dataset(arrays, manifest, summary, output_prefix)

    print(json.dumps({
        "n_files": len(files),
        "n_subjects": len(subjects),
        "subjects": subjects,
        "n_recordings": int(manifest["Recording_ID"].nunique()),
        "n_segments": int(manifest[["Recording_ID", "Segment_ID"]].drop_duplicates().shape[0]),
        "n_windows": int(len(manifest)),
        "n_fog_windows": int((manifest["Binary_Label"] == 1).sum()),
        "n_nonfog_windows": int((manifest["Binary_Label"] == 0).sum()),
        "n_activity_supervised_windows": int(manifest["Activity_Supervision_Mask"].sum()),
        "n_activity_partial_windows": int((manifest["Activity_Partial_Mask"] & ~manifest["Activity_Supervision_Mask"]).sum()),
        "n_activity_unknown_windows": int((manifest["Activity_Target_Status"] == "unknown").sum()),
        "n_activity_unknown_windows_fog": int(((manifest["Activity_Label_Coverage"] == 0) & (manifest["Binary_Label"] == 1)).sum()),
        "n_activity_unknown_windows_nonfog": int(((manifest["Activity_Label_Coverage"] == 0) & (manifest["Binary_Label"] == 0)).sum()),
        "n_activity_zero_samples_in_windows": int(manifest["Activity_Zero_Samples"].sum()),
        "n_skipped_non_sensor_csvs": len(skipped),
        "warnings": summary.get("warnings", []),
    }, ensure_ascii=False, indent=2))
    print("\nCreated:")
    for path in outputs:
        print(path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch-prepare all FoG-STAR recording CSVs.")
    parser.add_argument("--input-dir", required=True, help="Folder containing SxxRxx.csv recordings")
    parser.add_argument("--output", required=True, help="Output prefix for the merged NPZ/CSV files")
    parser.add_argument("--recursive", action="store_true", help="Search subfolders recursively")
    parser.add_argument("--allow-partial-subjects", action="store_true", help="Allow fewer than 22 subjects for smoke tests")
    parser.add_argument("--expected-subjects", type=int, default=22)
    parser.add_argument("--gap-threshold", type=float, default=0.10)
    parser.add_argument("--fog-threshold", type=float, default=0.25)
    parser.add_argument("--min-label-coverage", type=float, default=0.90,
                        help="Minimum FOG annotation coverage required to retain a window.")
    parser.add_argument("--activity-train-coverage", type=float, default=0.80,
                        help="Activity coverage for primary CNN supervised training mask.")
    parser.add_argument("--activity-partial-coverage", type=float, default=0.50,
                        help="Activity coverage for optional partial-label CNN ablation mask.")
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--overlap-pct", type=float, default=50.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = PreparationConfig(
            gap_threshold_sec=args.gap_threshold,
            fog_threshold=args.fog_threshold,
            min_label_coverage=args.min_label_coverage,
            activity_min_train_coverage=args.activity_train_coverage,
            activity_partial_coverage=args.activity_partial_coverage,
            window_sec=args.window_sec,
            overlap_pct=args.overlap_pct,
        )
        config.validate()
        run_batch(
            args.input_dir,
            args.output,
            recursive=args.recursive,
            allow_partial_subjects=args.allow_partial_subjects,
            expected_subjects=args.expected_subjects,
            config=config,
        )
        return 0
    except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
