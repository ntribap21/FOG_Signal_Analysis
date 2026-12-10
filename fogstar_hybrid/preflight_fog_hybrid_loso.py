#!/usr/bin/env python3
"""No-fit preflight for all nested subject-wise LOSO and Activity OOF splits.

This script validates the exact Group-CV split construction used by
train_fog_hybrid.py. It does not fit CNN/SVM, impute, scale, or select features.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import train_fog_hybrid as trainer


def _check_partition(
    parent_indices: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    subject_ids: np.ndarray,
    activity_supervision_mask: np.ndarray,
    y: np.ndarray,
    *,
    label: str,
) -> dict[str, Any]:
    parent = np.asarray(parent_indices, dtype=int)
    if not splits:
        raise RuntimeError(f"{label}: splitter returned no folds.")

    predictions = np.concatenate([np.asarray(val, dtype=int) for _, val in splits])
    if len(predictions) != len(parent) or len(np.unique(predictions)) != len(parent):
        raise RuntimeError(
            f"{label}: validation/OOF rows are not covered exactly once "
            f"(parent={len(parent)}, predicted={len(predictions)}, unique={len(np.unique(predictions))})."
        )
    if set(predictions.tolist()) != set(parent.tolist()):
        raise RuntimeError(f"{label}: validation/OOF row coverage differs from the parent training partition.")

    fold_rows = []
    for fold_no, (fit_idx, val_idx) in enumerate(splits, start=1):
        fit_idx = np.asarray(fit_idx, dtype=int)
        val_idx = np.asarray(val_idx, dtype=int)
        fit_subjects = set(subject_ids[fit_idx].tolist())
        val_subjects = set(subject_ids[val_idx].tolist())
        overlap = sorted(fit_subjects.intersection(val_subjects))
        if overlap:
            raise RuntimeError(f"{label} fold {fold_no}: subject leakage: {overlap}")
        n_activity = int(np.sum(activity_supervision_mask[fit_idx]))
        if n_activity < 2:
            raise RuntimeError(
                f"{label} fold {fold_no}: only {n_activity} Activity-supervised fit windows; CNN requires >=2."
            )
        y_val_classes = np.unique(y[val_idx])
        fold_rows.append({
            "fold": fold_no,
            "fit_subjects": len(fit_subjects),
            "validation_subjects": len(val_subjects),
            "fit_windows": int(len(fit_idx)),
            "validation_windows": int(len(val_idx)),
            "activity_supervised_fit_windows": n_activity,
            "validation_has_both_fog_classes": bool(len(y_val_classes) == 2),
        })
    return {
        "n_splits": len(splits),
        "n_parent_windows": int(len(parent)),
        "min_fit_subjects": min(r["fit_subjects"] for r in fold_rows),
        "min_activity_supervised_fit_windows": min(r["activity_supervised_fit_windows"] for r in fold_rows),
        "folds": fold_rows,
    }


def validate_nested_split_plan(
    data: dict[str, Any],
    *,
    trainer_config: trainer.TrainerConfig,
    outer_subjects: Sequence[str] | None = None,
) -> dict[str, Any]:
    subjects = np.unique(data["subject_id"])
    selected_subjects = sorted(subjects.tolist()) if outer_subjects is None else [str(x) for x in outer_subjects]
    unknown = sorted(set(selected_subjects) - set(subjects.tolist()))
    if unknown:
        raise ValueError(f"Unknown outer subjects: {unknown}")
    if outer_subjects is None and len(subjects) != 22:
        raise ValueError(f"Full LOSO requires 22 subjects; found {len(subjects)}")

    y = np.asarray(data["y"], dtype=np.int8)
    groups = np.asarray(data["subject_id"], dtype=str)
    valid = np.asarray(data["sensor_valid_mask"], dtype=bool)
    activity_mask = np.asarray(data["activity_supervision_mask"], dtype=bool)
    all_valid = np.flatnonzero(valid)

    fold_rows = []
    total_inner_splits = 0
    total_inner_oof_splits = 0
    total_outer_oof_splits = 0
    min_outer_train_valid = None
    min_outer_test_valid = None
    min_activity_fit = None
    max_activity_fit = 0

    for outer_fold, held_out in enumerate(selected_subjects, start=1):
        test_all = np.flatnonzero(groups == held_out)
        test_valid = test_all[valid[test_all]]
        train_idx = all_valid[groups[all_valid] != held_out]
        if len(test_valid) == 0:
            raise RuntimeError(f"Outer fold {held_out}: no sensor-valid test windows.")
        if len(np.unique(y[train_idx])) != 2:
            raise RuntimeError(f"Outer fold {held_out}: outer-training partition lacks one FOG class.")
        if len(np.unique(groups[train_idx])) < 3:
            raise RuntimeError(f"Outer fold {held_out}: fewer than 3 outer-training subjects.")
        n_outer_activity = int(np.sum(activity_mask[train_idx]))
        if n_outer_activity < 2:
            raise RuntimeError(f"Outer fold {held_out}: insufficient Activity-supervised outer training rows.")

        inner_splits = trainer.make_group_splits(
            train_idx, y, groups,
            n_splits=trainer_config.inner_folds,
            seed=trainer_config.seed + outer_fold,
            require_both_classes=True,
        )
        total_inner_splits += len(inner_splits)

        inner_rows = []
        for inner_no, (inner_train, inner_val) in enumerate(inner_splits, start=1):
            n_inner_activity = int(np.sum(activity_mask[inner_train]))
            if n_inner_activity < 2:
                raise RuntimeError(
                    f"Outer {held_out} inner {inner_no}: insufficient Activity-supervised inner-training rows."
                )
            inner_oof = trainer.make_group_splits(
                inner_train, y, groups,
                n_splits=trainer_config.oof_cnn_folds,
                seed=trainer_config.seed + outer_fold * 1000 + inner_no * 37,
                require_both_classes=False,
            )
            inner_oof_summary = _check_partition(
                inner_train, inner_oof, groups, activity_mask, y,
                label=f"Outer {held_out} inner {inner_no} Activity OOF",
            )
            total_inner_oof_splits += len(inner_oof)
            inner_rows.append({
                "inner_fold": inner_no,
                "inner_train_subjects": len(np.unique(groups[inner_train])),
                "inner_validation_subjects": len(np.unique(groups[inner_val])),
                "inner_train_windows": int(len(inner_train)),
                "inner_validation_windows": int(len(inner_val)),
                "inner_train_has_both_fog_classes": bool(len(np.unique(y[inner_train])) == 2),
                "inner_validation_has_both_fog_classes": bool(len(np.unique(y[inner_val])) == 2),
                "inner_train_activity_supervised_windows": n_inner_activity,
                "activity_oof": inner_oof_summary,
            })

        outer_oof = trainer.make_group_splits(
            train_idx, y, groups,
            n_splits=trainer_config.oof_cnn_folds,
            seed=trainer_config.seed + outer_fold * 10007,
            require_both_classes=False,
        )
        outer_oof_summary = _check_partition(
            train_idx, outer_oof, groups, activity_mask, y,
            label=f"Outer {held_out} Activity OOF",
        )
        total_outer_oof_splits += len(outer_oof)

        # Include every CNN fit represented by the nested protocol:
        # (a) each inner-training OOF CNN,
        # (b) the final CNN trained on each complete inner-training partition,
        # (c) each outer-training OOF CNN, and
        # (d) the final CNN trained on the complete outer-training partition.
        inner_oof_fit_counts = [
            int(fold["activity_supervised_fit_windows"])
            for inner_row in inner_rows
            for fold in inner_row["activity_oof"]["folds"]
        ]
        inner_full_fit_counts = [
            int(inner_row["inner_train_activity_supervised_windows"])
            for inner_row in inner_rows
        ]
        outer_oof_fit_counts = [
            int(fold["activity_supervised_fit_windows"])
            for fold in outer_oof_summary["folds"]
        ]
        all_fit_counts = inner_oof_fit_counts + inner_full_fit_counts + outer_oof_fit_counts + [n_outer_activity]
        fold_min = min(all_fit_counts)
        min_activity_fit = fold_min if min_activity_fit is None else min(min_activity_fit, fold_min)
        max_activity_fit = max(max_activity_fit, max(all_fit_counts))
        min_outer_train_valid = len(train_idx) if min_outer_train_valid is None else min(min_outer_train_valid, len(train_idx))
        min_outer_test_valid = len(test_valid) if min_outer_test_valid is None else min(min_outer_test_valid, len(test_valid))

        fold_rows.append({
            "outer_fold": outer_fold,
            "held_out_subject": held_out,
            "outer_train_subjects": len(np.unique(groups[train_idx])),
            "outer_train_sensor_valid_windows": int(len(train_idx)),
            "outer_train_activity_supervised_windows": n_outer_activity,
            "outer_test_all_windows": int(len(test_all)),
            "outer_test_sensor_valid_windows": int(len(test_valid)),
            "outer_test_a2_windows": int(np.sum(np.asarray(data["sensor_quality_class"], dtype=str)[test_all] == "A2_SENSOR_FAILURE")),
            "outer_test_a3_windows": int(np.sum(np.asarray(data["sensor_quality_class"], dtype=str)[test_all] == "A3_UNCERTAIN")),
            "outer_inner_splits": inner_rows,
            "outer_activity_oof": outer_oof_summary,
        })

    if outer_subjects is None and len(fold_rows) != 22:
        raise RuntimeError(f"Full LOSO split plan covers {len(fold_rows)} folds, expected 22.")

    candidates = trainer.make_param_grid(trainer_config, data["X_features"].shape[1])
    post_keys = {"threshold", "median_filter_size"}
    base_candidates = {
        tuple(sorted((key, value) for key, value in candidate.items() if key not in post_keys))
        for candidate in candidates
    }
    n_outer = len(selected_subjects)
    cnn_fits_per_outer = (
        trainer_config.inner_folds * (trainer_config.oof_cnn_folds + 1)
        + trainer_config.oof_cnn_folds + 1
    )
    return {
        "status": "NESTED_LOSO_SPLIT_PREFLIGHT_PASS",
        "trainer_version": trainer.TRAINER_VERSION,
        "dataset_version": trainer._scalar_string(data.get("dataset_version", "")),
        "dataset_path": data.get("dataset_path"),
        "dataset_sha256": data.get("dataset_sha256"),
        "is_full_22_fold_loso": bool(outer_subjects is None and len(fold_rows) == 22),
        "n_outer_folds": len(fold_rows),
        "n_inner_validation_splits_total": total_inner_splits,
        "n_inner_activity_oof_splits_total": total_inner_oof_splits,
        "n_outer_activity_oof_splits_total": total_outer_oof_splits,
        "n_candidates_per_inner_fold": len(candidates),
        "n_full_hyperparameter_combinations_per_inner_fold": len(candidates),
        "n_base_svm_parameter_sets_per_inner_fold": len(base_candidates),
        "n_threshold_median_variants_per_base_svm": int(len(candidates) // max(1, len(base_candidates))),
        "expected_inner_svm_model_fits": total_inner_splits * len(base_candidates),
        "expected_inner_postprocessing_evaluations": total_inner_splits * len(candidates),
        "expected_outer_final_svm_fits": n_outer,
        "expected_activity_cnn_fits": n_outer * cnn_fits_per_outer,
        "cnn_epochs_per_fit": 25,
        "min_outer_train_sensor_valid_windows": min_outer_train_valid,
        "min_outer_test_sensor_valid_windows": min_outer_test_valid,
        "min_activity_supervised_windows_in_any_cnn_fit": min_activity_fit,
        "max_activity_supervised_windows_in_any_cnn_fit": max_activity_fit,
        "device_auto": "cuda" if torch.cuda.is_available() else "cpu",
        "folds": fold_rows,
        "notes": [
            "This preflight validates group splits and fit-row counts only; it does not fit any CNN, imputer, scaler, CFS selector or SVM.",
            "The full run remains CPU-bound unless PyTorch reports CUDA available.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="No-fit validation of all nested 22-fold LOSO/Activity OOF splits.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--expected-sha256", default=trainer.CANONICAL_FROZEN_SHA256)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--oof-cnn-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", default="reports/preflight_nested_loso_v0_1_2.json")
    args = parser.parse_args(argv)

    if args.inner_folds < 2 or args.oof_cnn_folds < 2:
        parser.error("inner-folds and oof-cnn-folds must be >= 2")
    data = trainer.load_frozen_dataset(
        args.dataset,
        expected_sha256=args.expected_sha256 or None,
        require_canonical_shape=True,
    )
    config = trainer.TrainerConfig(
        inner_folds=args.inner_folds,
        oof_cnn_folds=args.oof_cnn_folds,
        seed=args.seed,
    )
    result = validate_nested_split_plan(data, trainer_config=config)
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "folds"}, indent=2, ensure_ascii=False))
    print(f"Per-fold detail: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
