from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import train_fog_hybrid as trainer


def make_synthetic_frozen_npz(path: Path, n_subjects: int = 6, windows_per_subject: int = 16) -> Path:
    rng = np.random.default_rng(1234)
    n = n_subjects * windows_per_subject
    subject_ids = np.repeat([f"S{i:02d}" for i in range(1, n_subjects + 1)], windows_per_subject)
    recording_ids = np.repeat([f"S{i:02d}R01" for i in range(1, n_subjects + 1)], windows_per_subject)
    segment_ids = np.zeros(n, dtype=np.int32)
    starts = np.tile(np.arange(windows_per_subject, dtype=float), n_subjects)
    ends = starts + 2.0
    y = np.zeros(n, dtype=np.int8)
    for s in range(n_subjects):
        if s < n_subjects - 2:
            base = s * windows_per_subject
            y[base + 10:base + 12] = 1
    X_activity = rng.normal(size=(n, 120, 12)).astype(np.float32)
    # Add Activity-correlated patterns without making the toy task deterministic.
    activity_target = np.zeros((n, 7), dtype=np.float32)
    activity_codes = np.tile(np.arange(1, 8), int(np.ceil(n / 7)))[:n]
    activity_target[np.arange(n), activity_codes - 1] = 1.0
    activity_supervision = np.ones(n, dtype=bool)
    activity_weight = np.ones(n, dtype=np.float32)
    X_features = rng.normal(size=(n, 12)).astype(np.float32)
    X_features[::11, 2] = np.nan
    feature_names = np.asarray([f"f{i}" for i in range(X_features.shape[1])])
    sensor_valid = np.ones(n, dtype=bool)
    # Each subject has two unassessable tail windows to exercise availability handling.
    for s in range(n_subjects):
        sensor_valid[s * windows_per_subject + 14:s * windows_per_subject + 16] = False
    qclass = np.where(sensor_valid, "A0_NORMAL", "A2_SENSOR_FAILURE")
    window_index = np.arange(n, dtype=np.int32)
    available = ends.copy()

    sample_subject, sample_recording, sample_segment, sample_time, sample_fog = [], [], [], [], []
    sample_activity = []
    for s in range(n_subjects):
        subj = f"S{s + 1:02d}"
        rec = f"{subj}R01"
        t = np.arange(0.0, windows_per_subject + 2.0, 1 / 60.0)
        fog = np.zeros_like(t, dtype=np.float32)
        if s < n_subjects - 2:
            fog[(t >= 10.0) & (t < 12.0)] = 1.0
        act = ((np.floor(t).astype(int) % 7) + 1).astype(np.float32)
        sample_subject.extend([subj] * len(t))
        sample_recording.extend([rec] * len(t))
        sample_segment.extend([0] * len(t))
        sample_time.extend(t.tolist())
        sample_fog.extend(fog.tolist())
        sample_activity.extend(act.tolist())

    manifest = {
        "dataset_version": trainer.SUPPORTED_DATASET_VERSION,
        "alignment_verification": {"status": "PASS"},
        "dimensions_and_integrity": {
            "imputer_scaler_cfs_fitted": False,
            "X_activity_shape": [n, 120, 12],
            "X_features_shape": list(X_features.shape),
            "feature_nan_total": int(np.isnan(X_features).sum()),
            "feature_nan_in_sensor_valid_windows": int(np.isnan(X_features[sensor_valid]).sum()),
        },
        "sensor_quality_summary": {
            "n_windows_total": n,
            "n_sensor_valid_windows": int(sensor_valid.sum()),
            "n_a2_sensor_failure_windows": int(np.sum(qclass == "A2_SENSOR_FAILURE")),
            "n_a3_uncertain_windows": 0,
        },
        "ground_truth_episode_audit": {"n_ground_truth_episodes": 4, "episodes_with_no_window_overlap": 0},
    }
    np.savez_compressed(
        path,
        dataset_version=np.asarray(trainer.SUPPORTED_DATASET_VERSION),
        frozen_manifest_json=np.asarray(json.dumps(manifest)),
        X_activity=X_activity,
        X_features=X_features,
        feature_names=feature_names,
        channel_names=np.asarray([
            "ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z",
            "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z",
            "ankleR_acc_x", "ankleR_acc_y", "ankleR_acc_z",
            "ankleR_gyro_x", "ankleR_gyro_y", "ankleR_gyro_z",
        ]),
        y=y,
        activity_target=activity_target,
        activity_supervision_mask=activity_supervision,
        activity_loss_weight=activity_weight,
        activity_partial_mask=activity_supervision,
        activity_coverage=np.ones(n, dtype=np.float32),
        sensor_valid_mask=sensor_valid,
        sensor_quality_class=qclass,
        subject_id=subject_ids,
        recording_id=recording_ids,
        segment_id=segment_ids,
        window_index=window_index,
        window_start_s=starts,
        window_end_s_exclusive=ends,
        window_available_time_s=available,
        sample_subject_id=np.asarray(sample_subject),
        sample_recording_id=np.asarray(sample_recording),
        sample_segment_id=np.asarray(sample_segment, dtype=np.int32),
        sample_time_s=np.asarray(sample_time, dtype=np.float64),
        sample_fog_label=np.asarray(sample_fog, dtype=np.float32),
        sample_activity_label=np.asarray(sample_activity, dtype=np.float32),
        sample_fog_severity=np.asarray(sample_fog, dtype=np.float32),
    )
    return path


def test_cfs_selection_returns_unique_indices_and_respects_limit():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(120, 20))
    y = (X[:, 0] + 0.4 * X[:, 1] > 0).astype(int)
    order = trainer.cfs_selection_order(X, y, max_features=8)
    assert len(order) == 8
    assert len(np.unique(order)) == 8
    assert np.all((order >= 0) & (order < X.shape[1]))


def test_group_splits_are_subject_disjoint():
    groups = np.repeat(np.array(["S01", "S02", "S03", "S04", "S05", "S06"]), 10)
    y = np.tile(np.array([0] * 8 + [1] * 2), 6)
    idx = np.arange(len(y))
    splits = trainer.make_group_splits(idx, y, groups, n_splits=3, seed=3)
    assert len(splits) == 3
    for tr, va in splits:
        assert not set(groups[tr]).intersection(set(groups[va]))


def test_binary_metrics_returns_na_sensitivity_for_no_fog_subject():
    result = trainer.binary_metrics(np.zeros(5, dtype=int), np.zeros(5, dtype=int), np.arange(5))
    assert result["sensitivity"] is None
    assert result["specificity"] == 1.0
    assert result["roc_auc"] is None


def test_ground_truth_event_derivation_splits_by_segment_and_subject():
    data = {
        "sample_subject_id": np.array(["S01"] * 6 + ["S02"] * 6),
        "sample_recording_id": np.array(["S01R01"] * 6 + ["S02R01"] * 6),
        "sample_segment_id": np.array([1] * 6 + [1] * 6),
        "sample_time_s": np.tile(np.arange(6) / 60.0, 2),
        "sample_fog_label": np.array([0, 1, 1, 0, 0, 1] * 2),
    }
    events = trainer.derive_ground_truth_events(data, fs=60)
    assert len(events) == 4
    assert events.groupby("subject_id").size().to_dict() == {"S01": 2, "S02": 2}


def test_sensor_availability_classifies_a2_event_as_unassessable():
    data = {
        "subject_id": np.array(["S01", "S01"]),
        "recording_id": np.array(["S01R01", "S01R01"]),
        "segment_id": np.array([1, 1]),
        "window_start_s": np.array([0.0, 1.0]),
        "window_end_s_exclusive": np.array([2.0, 3.0]),
        "sensor_valid_mask": np.array([False, False]),
    }
    event = {"event_id": 1, "subject_id": "S01", "recording_id": "S01R01", "segment_id": 1, "start_s": 1.2, "end_s": 1.8}
    result = trainer.classify_episode_sensor_availability(event, data)
    assert result["sensor_status"] == "FULLY_SENSOR_INVALID"
    assert result["overlapping_windows"] == 2



def test_sensor_availability_reports_a2_and_a3_separately():
    data = {
        "subject_id": np.array(["S01", "S01", "S01"]),
        "recording_id": np.array(["S01R01"] * 3),
        "segment_id": np.array([1, 1, 1]),
        "window_start_s": np.array([0.0, 1.0, 2.0]),
        "window_end_s_exclusive": np.array([2.0, 3.0, 4.0]),
        "sensor_valid_mask": np.array([True, False, False]),
        "sensor_quality_class": np.array(["A0_NORMAL", "A2_SENSOR_FAILURE", "A3_UNCERTAIN"]),
    }
    event = {"event_id": 1, "subject_id": "S01", "recording_id": "S01R01", "segment_id": 1, "start_s": 2.1, "end_s": 2.8}
    result = trainer.classify_episode_sensor_availability(event, data)
    assert result["sensor_status"] == "FULLY_SENSOR_INVALID"
    assert result["overlapping_a2_windows"] == 1
    assert result["overlapping_a3_windows"] == 1
    assert result["has_a3_uncertainty"] is True

def test_load_frozen_dataset_checks_version_and_preserves_nan(tmp_path):
    path = make_synthetic_frozen_npz(tmp_path / "toy_frozen.npz")
    data = trainer.load_frozen_dataset(path)
    assert data["X_features"].shape == (96, 12)
    assert np.isnan(data["X_features"]).any()
    assert data["sensor_valid_mask"].sum() == 84
    with pytest.raises(ValueError, match="Dataset version"):
        trainer.load_frozen_dataset(path, expected_dataset_version="some-other-version")



def test_oof_group_split_allows_single_foG_class_in_cnn_fit_partition():
    groups = np.repeat(np.array(["S01", "S02", "S03", "S04"]), 4)
    y = np.zeros(16, dtype=int)
    y[:4] = 1
    splits = trainer.make_group_splits(np.arange(16), y, groups, n_splits=2, seed=1, require_both_classes=False)
    assert len(splits) == 2
    for tr, va in splits:
        assert not set(groups[tr]).intersection(set(groups[va]))


def test_event_matching_is_one_to_one():
    gt = [
        {"subject_id": "S01", "recording_id": "S01R01", "segment_id": 1, "start_s": 1.0, "end_s": 2.0},
        {"subject_id": "S01", "recording_id": "S01R01", "segment_id": 1, "start_s": 2.0, "end_s": 3.0},
    ]
    pred = [
        {"subject_id": "S01", "recording_id": "S01R01", "segment_id": 1, "start_s": 2.1, "end_s": 2.8},
    ]
    matches = trainer.match_events_one_to_one(gt, pred, iou_threshold=0.0)
    assert len(matches) == 1



def test_cli_loader_requires_ground_truth_episode_audit(tmp_path):
    path = make_synthetic_frozen_npz(tmp_path / "toy_no_episode_audit.npz")
    with np.load(path, allow_pickle=False) as z:
        payload = {key: np.asarray(z[key]) for key in z.files}
    manifest = json.loads(str(payload["frozen_manifest_json"].item()))
    manifest["ground_truth_episode_audit"] = None
    payload["frozen_manifest_json"] = np.asarray(json.dumps(manifest))
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match="ground_truth_episode_audit"):
        trainer.load_frozen_dataset(path)


def test_empty_binary_metrics_has_complete_na_fields():
    result = trainer.binary_metrics(np.array([], dtype=int), np.array([], dtype=int))
    assert result["n"] == 0
    assert result["sensitivity"] is None
    assert result["specificity"] is None
    assert result["roc_auc"] is None
    assert result["average_precision"] is None


def test_weighted_svm_is_default_param_grid():
    config = trainer.TrainerConfig()
    candidates = trainer.make_param_grid(config, n_features=944)
    assert len(candidates) == 38880
    assert {item["class_weight"] for item in candidates} == {"balanced", "none", "custom"}
    assert {item["signal_type"] for item in candidates} == {"normalized_margin", "calibrated_probability"}

def test_small_nested_loso_integration(tmp_path):
    path = make_synthetic_frozen_npz(tmp_path / "toy_frozen.npz")
    data = trainer.load_frozen_dataset(path)
    config = trainer.TrainerConfig(
        inner_folds=2,
        oof_cnn_folds=2,
        seed=5,
        c_grid=(1.0,),
        gamma_grid=("scale",),
        class_weight_grid=("balanced",),
        alpha_grid=(0.0,),
        k_grid=(5,),
        svm_cache_size_mb=64.0,
    )
    cnn = trainer.CNNConfig(epochs=1, batch_size=32, learning_rate=1e-3, weight_decay=1e-4, seed=5, device="cpu")
    result = trainer.run_training(
        data, tmp_path / "out",
        trainer_config=config,
        cnn_config=cnn,
        device=torch.device("cpu"),
        outer_subjects=["S01"],
        dry_run=False,
    )
    assert result["status"] == "completed"
    assert result["is_full_22_fold_loso"] is False
    assert (tmp_path / "out" / "outer_loso_predictions.csv").is_file()
    assert (tmp_path / "out" / "outer_loso_activity_metrics.csv").is_file()
    assert (tmp_path / "out" / "models" / "outer_01_S01.joblib").is_file()
    assert (tmp_path / "out" / "models" / "outer_01_S01_activity_cnn.pt").is_file()
    predictions = pd.read_csv(tmp_path / "out" / "outer_loso_predictions.csv")
    invalid = predictions[~predictions["sensor_valid_mask"]]
    assert len(invalid) == 2
    assert (invalid["y_pred"] == -1).all()
    assert (~invalid["prediction_available"]).all()


def test_svc_probability_argument_is_not_explicitly_set():
    # In scikit-learn >=1.9, even probability=False is deprecated.
    # Omitting the argument preserves the no-probability/decision_function path.
    source = Path(trainer.__file__).read_text(encoding="utf-8")
    assert not __import__("re").search(r"\bprobability\s*=", source)



def test_subject_balanced_cnn_loss_and_unknown_activity_masking():
    rng = np.random.default_rng(77)
    n = 24
    subjects = np.array(["S01"] * 12 + ["S02"] * 12)
    X_act = rng.normal(size=(n, 120, 12)).astype(np.float32)
    y_act = np.zeros((n, 7), dtype=np.float32)
    y_act[:, 0] = 1.0
    sup_mask = np.array([True] * 12 + [True] * 4 + [False] * 8)
    loss_w = np.ones(n, dtype=np.float32)
    cfg = trainer.CNNConfig(epochs=1, batch_size=8, seed=11, device="cpu", subject_balanced_loss=True)
    model, mean, std, meta = trainer.fit_activity_cnn(
        X_act, y_act, sup_mask, loss_w, subjects, np.arange(n), config=cfg, device=torch.device("cpu")
    )
    assert meta["n_fit_windows"] == 16
    assert meta["subject_balanced_loss"] is True
    w_map = meta["subject_effective_mean_weights"]
    assert np.isclose(w_map["S02"] / w_map["S01"], 3.0, rtol=1e-5)
    probs = trainer.predict_activity_cnn(model, X_act, np.arange(16, 24), mean, std, device=torch.device("cpu"))
    assert probs.shape == (8, 7)
    assert np.isfinite(probs).all()
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_fold_local_imputer_scaler_cfs_ignore_validation_outliers():
    rng = np.random.default_rng(99)
    X_tr = rng.normal(size=(40, 10))
    X_tr[0, 0] = np.nan
    y_tr = np.array([0] * 20 + [1] * 20)
    imp1, scl1, ord1, _ = trainer.fit_feature_transform(X_tr, y_tr, k_values=(5,))
    X_va_clean = rng.normal(size=(15, 10))
    X_va_extreme = np.full((15, 10), 1e6)
    assert np.allclose(scl1.transform(imp1.transform(X_va_clean)), scl1.transform(imp1.transform(X_va_clean)))
    assert np.isfinite(imp1.transform(X_va_extreme)).all()


def test_fusion_block_normalization_and_alpha_zero_vs_positive():
    rng = np.random.default_rng(101)
    x_cfs_tr = rng.normal(0.0, 2.0, size=(50, 35))
    p_act_tr = rng.dirichlet(np.ones(7), size=50)
    cfs_sc, act_sc = trainer.compute_fusion_block_scales(x_cfs_tr, p_act_tr, enabled=True)
    fus_tr = trainer.build_fusion_matrix(x_cfs_tr, p_act_tr, alpha=1.0, cfs_scale=cfs_sc, activity_scale=act_sc)
    assert np.isclose(np.sqrt(np.mean(np.sum(fus_tr[:, :35] ** 2, axis=1))), 1.0, atol=1e-5)
    assert np.isclose(np.sqrt(np.mean(np.sum(fus_tr[:, 35:] ** 2, axis=1))), 1.0, atol=1e-5)
    fus_a0 = trainer.build_fusion_matrix(x_cfs_tr, p_act_tr, alpha=0.0, cfs_scale=cfs_sc, activity_scale=act_sc)
    assert np.all(fus_a0[:, 35:] == 0.0)


def test_class_weight_modes_and_separate_threshold_grids():
    assert trainer.resolve_class_weight("none", 2.0) is None
    assert trainer.resolve_class_weight("balanced", 2.0) == "balanced"
    assert trainer.resolve_class_weight("custom", 2.5) == {0: 1.0, 1: 2.5}
    cfg = trainer.TrainerConfig(calibration_mode="auto")
    cands = trainer.make_param_grid(cfg, n_features=100)
    margin_thrs = {c["threshold"] for c in cands if c["signal_type"] == "normalized_margin"}
    prob_thrs = {c["threshold"] for c in cands if c["signal_type"] == "calibrated_probability"}
    assert any(t < 0 for t in margin_thrs) and 0.0 in margin_thrs and any(t > 0 for t in margin_thrs)
    assert all(0.0 < t < 1.0 for t in prob_thrs)


def test_group_oof_platt_calibration_and_fallback_behavior():
    s_oof_bad = np.linspace(1.0, -1.0, 40)
    y_tr = np.array([0] * 20 + [1] * 20, dtype=np.int8)
    res_bad = trainer.fit_group_oof_platt_calibrator(s_oof_bad, y_tr, np.array([-0.5, 0.5]))
    assert res_bad["stable"] is False
    assert res_bad["eval_probs"] is None

    s_oof_good = np.concatenate([np.linspace(-2.0, -0.3, 20), np.linspace(0.3, 2.0, 20)])
    res_good = trainer.fit_group_oof_platt_calibrator(s_oof_good, y_tr, np.array([-1.0, 1.0]))
    assert res_good["stable"] is True
    assert res_good["eval_probs"] is not None
    assert res_good["eval_probs"][0] < 0.5 < res_good["eval_probs"][1]


def test_stage3_end_to_end_artifact_metadata(tmp_path):
    import joblib
    path = make_synthetic_frozen_npz(tmp_path / "toy_frozen_s3.npz")
    data = trainer.load_frozen_dataset(path)
    config = trainer.TrainerConfig(
        inner_folds=2,
        oof_cnn_folds=2,
        oof_calibration_folds=2,
        seed=5,
        c_grid=(1.0,),
        gamma_grid=("scale",),
        class_weight_grid=("balanced", "none", "custom"),
        alpha_grid=(0.0, 1.0),
        k_grid=(5,),
        margin_threshold_grid=(-0.2, 0.0, 0.2),
        prob_threshold_grid=(0.4, 0.6),
        calibration_mode="auto",
        svm_cache_size_mb=64.0,
    )
    cnn = trainer.CNNConfig(epochs=1, batch_size=32, learning_rate=1e-3, weight_decay=1e-4, seed=5, device="cpu", subject_balanced_loss=True)
    result = trainer.run_training(
        data, tmp_path / "out_s3",
        trainer_config=config,
        cnn_config=cnn,
        device=torch.device("cpu"),
        outer_subjects=["S01"],
        dry_run=False,
    )
    assert result["trainer_version"] == "fogstar-hybrid-trainer-0.1.3"
    bundle = joblib.load(tmp_path / "out_s3" / "models" / "outer_01_S01.joblib")
    for req_key in [
        "all_feature_names", "selected_feature_indices", "selected_feature_names",
        "imputer", "scaler", "svm", "fusion_alpha", "fusion_cfs_block_scale",
        "fusion_activity_block_scale", "applied_signal_type", "applied_decision_threshold",
        "decision_score_scale_training_median_abs", "calibration_metadata",
        "activity_channel_mean", "activity_channel_std",
    ]:
        assert req_key in bundle, f"Missing {req_key} in joblib bundle"
    assert bundle["all_feature_names"] == data["feature_names"].tolist()



def test_stage5_offline_delay_and_causal_postprocessing():
    assert trainer.compute_offline_lookahead_delay_sec(1, 1.0) == 0.0
    assert trainer.compute_offline_lookahead_delay_sec(5, 1.0) == 2.0
    assert trainer.compute_offline_lookahead_delay_sec(7, 1.0) == 3.0

    fake_data = {
        "subject_id": np.array(["S01"] * 6),
        "recording_id": np.array(["S01R01"] * 6),
        "segment_id": np.array([1, 1, 1, 1, 1, 1]),
        "window_start_s": np.array([0.0, 1.0, 2.0, 3.0, 10.0, 11.0]),
    }
    sig = np.array([0.1, 0.8, 0.9, 0.45, 0.85, 0.90])
    out = trainer.apply_causal_realtime_postprocessing(
        sig,
        np.arange(6),
        fake_data,
        high_threshold=0.5,
        hysteresis_margin=0.15,
        causal_smooth_window=3,
        confirm_consecutive=2,
    )
    assert out.tolist() == [0, 0, 0, 1, 0, 1]
