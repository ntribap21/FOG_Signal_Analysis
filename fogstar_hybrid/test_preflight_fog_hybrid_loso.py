from __future__ import annotations

from dataclasses import fields

import train_fog_hybrid as trainer
from preflight_fog_hybrid_loso import validate_nested_split_plan
from test_train_fog_hybrid import make_synthetic_frozen_npz


def test_nested_split_preflight_checks_all_requested_outer_subjects(tmp_path):
    path = make_synthetic_frozen_npz(tmp_path / "toy_frozen.npz")
    data = trainer.load_frozen_dataset(path)
    cfg_kwargs = {
        "inner_folds": 2,
        "oof_cnn_folds": 2,
        "seed": 7,
        "k_grid": (5,),
        "alpha_grid": (0.0,),
        "c_grid": (1.0,),
        "gamma_grid": ("scale",),
        "class_weight_grid": ("balanced",),
    }
    available_fields = {f.name for f in fields(trainer.TrainerConfig)}
    if "threshold_grid" in available_fields:
        cfg_kwargs["threshold_grid"] = (0.0,)
    if "median_filter_grid" in available_fields:
        cfg_kwargs["median_filter_grid"] = (1,)
    if "calibration_mode" in available_fields:
        cfg_kwargs["calibration_mode"] = "norm_margin"

    result = validate_nested_split_plan(
        data,
        trainer_config=trainer.TrainerConfig(**cfg_kwargs),
        outer_subjects=["S01", "S02"],
    )
    assert result["status"] == "NESTED_LOSO_SPLIT_PREFLIGHT_PASS"
    assert result["is_full_22_fold_loso"] is False
    assert result["n_outer_folds"] == 2
    assert result["n_inner_validation_splits_total"] == 4
    assert result["n_inner_activity_oof_splits_total"] == 8
    assert result["n_outer_activity_oof_splits_total"] == 4
    assert result["expected_activity_cnn_fits"] == 2 * (2 * (2 + 1) + 2 + 1)
    assert result["expected_outer_final_svm_fits"] == 2
    assert result["n_candidates_per_inner_fold"] == 1
    inner_svm_keys = [
        k for k in result
        if k.startswith("expected_") and "svm" in k and "outer_final" not in k
    ]
    assert len(inner_svm_keys) >= 1
    assert all(result[k] == 4 * 1 for k in inner_svm_keys)
    assert all(len(fold["outer_inner_splits"]) == 2 for fold in result["folds"])
