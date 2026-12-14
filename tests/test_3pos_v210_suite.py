"""Comprehensive unit tests for FoG-STAR 3-position v2.1.0 standardization."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
HYBRID_DIR = ROOT / "fogstar_hybrid"
for p in (str(ROOT), str(HYBRID_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fogstar_feature_extractor as ffe
import fogstar_hybrid as fh
import fogstar_sensor_schema as fss
import freeze_sensor_quality_dataset as fsq
import prepare_fogstar_batch as pfb


def _make_synthetic_recording_csv(
    path: Path,
    n_samples: int = 360,
    include_back: bool = True,
    back_nan_slice: slice | None = None,
) -> None:
    fs = 60.0
    rng = np.random.default_rng(123)
    t_ms = np.arange(n_samples, dtype=np.float64) * (1000.0 / fs)
    cols: dict[str, np.ndarray] = {
        "Time_ms": t_ms,
        "fog": np.zeros(n_samples, dtype=int),
        "activity": np.ones(n_samples, dtype=int),
    }
    cols["fog"][120:240] = 1
    prefixes = ["AnkleL", "AnkleR", "Back"] if include_back else ["AnkleL", "AnkleR"]
    for pos in prefixes:
        for axis, base in (("Forward", 50.0), ("Vertical", 1000.0), ("Lateral", -20.0)):
            cols[f"{pos}_Acc_{axis}_mg"] = base + rng.normal(0.0, 40.0, n_samples)
        for axis in ("Forward", "Vertical", "Lateral"):
            cols[f"{pos}_Gyro_{axis}_mg"] = rng.normal(0.0, 15000.0, n_samples)

    df = pd.DataFrame(cols)
    if include_back and back_nan_slice is not None:
        back_cols = [c for c in df.columns if c.startswith("Back_")]
        df.loc[back_nan_slice, back_cols] = np.nan
    df.to_csv(path, index=False)


def test_sensor_schema_18_channels_and_validation() -> None:
    ch_2 = fss.get_channels("2pos")
    ch_3 = fss.get_channels("3pos")
    assert len(ch_2) == 12
    assert len(ch_3) == 18
    assert ch_3[:12] == ch_2
    assert ch_3[12:] == (
        "back_acc_x", "back_acc_y", "back_acc_z",
        "back_gyro_x", "back_gyro_y", "back_gyro_z",
    )

    assert fss.validate_channel_order(ch_3, "3pos") == ch_3
    with pytest.raises(ValueError):
        fss.validate_channel_order(ch_3[::-1], "3pos")
    with pytest.raises(ValueError):
        fss.validate_channel_order(ch_2, "3pos")
    with pytest.raises(ValueError):
        fh.PreparationConfig(sensor_mode="4pos").validate()


def test_batch_preparation_3pos_requires_back_channels(tmp_path: Path) -> None:
    csv_ok = tmp_path / "S01R01.csv"
    csv_missing_back = tmp_path / "S02R01.csv"
    _make_synthetic_recording_csv(csv_ok, include_back=True)
    _make_synthetic_recording_csv(csv_missing_back, include_back=False)

    with pytest.raises(ValueError, match="back_acc_x"):
        pfb.run_batch(
            tmp_path,
            tmp_path / "out_fail",
            recursive=False,
            allow_partial_subjects=True,
            config=fh.PreparationConfig(sensor_mode="3pos"),
        )

    csv_missing_back.unlink()
    summary = pfb.run_batch(
        tmp_path,
        tmp_path / "out_pass",
        recursive=False,
        allow_partial_subjects=True,
        config=fh.PreparationConfig(sensor_mode="3pos"),
    )
    assert summary["batch_input"]["sensor_mode"] == "3pos"
    assert summary["batch_input"]["n_channels"] == 18
    assert summary["batch_input"]["sensor_schema_sha256"] == fss.sensor_schema_sha256("3pos")


def test_back_nonfinite_does_not_drop_ankle_windows(tmp_path: Path) -> None:
    csv_clean = tmp_path / "S01R01.csv"
    csv_back_nan = tmp_path / "S01R02.csv"
    _make_synthetic_recording_csv(csv_clean, n_samples=360, include_back=True, back_nan_slice=None)
    _make_synthetic_recording_csv(csv_back_nan, n_samples=360, include_back=True, back_nan_slice=slice(0, 120))

    arr_clean, _, _ = fh.prepare_csv_files([csv_clean], fh.PreparationConfig(sensor_mode="3pos"))
    arr_nan, _, _ = fh.prepare_csv_files([csv_back_nan], fh.PreparationConfig(sensor_mode="3pos"))

    assert len(arr_nan["y"]) == len(arr_clean["y"]) == 5
    assert arr_nan["ankle_pair_finite_mask"].all()
    assert not arr_nan["back_finite_mask"][0]
    assert not arr_nan["full_3pos_finite_mask"][0]
    assert np.isnan(arr_nan["X_activity"][0, :60, 12:18]).all()
    assert arr_nan["full_3pos_finite_mask"][-1]


def test_feature_schema_isolation_and_provenance() -> None:
    _, names_3pos, _ = ffe.feature_schema("3pos")
    _, names_2pos, _ = ffe.feature_schema("2pos")
    _, names_3pos_again, _ = ffe.feature_schema("3pos")

    assert len(names_2pos) == 944
    assert len(names_3pos) == 1434
    assert names_3pos == names_3pos_again
    assert len(set(names_3pos)) == 1434

    ater_cols = [c for c in names_3pos if c.startswith("Ankle_Trunk_LogATER_")]
    apa_cols = [c for c in names_3pos if c.startswith("Trunk_Pitch_Proxy_")]
    assert len(ater_cols) == 2
    assert len(apa_cols) == 4

    defs = {row["Feature_Name"]: row for row in ffe.feature_definition_rows(names_3pos, "3pos")}
    assert defs["Ankle_Trunk_LogATER_Loco"]["Feature_Group"] == "Ankle-Trunk Energy Ratio (ATER)"
    assert defs["Trunk_Pitch_Proxy_Std_deg"]["Feature_Group"] == "APA / Trunk Postural Context"
    assert "X_activity" in defs["Trunk_Pitch_Proxy_Std_deg"]["Source_Branch"]


def test_freezer_v210_rejects_1428_and_saves_3pos_masks(tmp_path: Path) -> None:
    n = 4
    prep_path = tmp_path / "prep.npz"
    feat_bad_path = tmp_path / "feat_1428.npz"
    feat_good_path = tmp_path / "feat_1434.npz"
    qa_csv_path = tmp_path / "qa.csv"

    _, names_1434, _ = ffe.feature_schema("3pos")
    ch_18 = np.asarray(fss.get_channels("3pos"), dtype=str)

    np.savez(
        prep_path,
        X_activity=np.zeros((n, 120, 18), dtype=np.float32),
        channel_names=ch_18,
        y=np.array([0, 1, 0, 1], dtype=np.int8),
        subject_id=np.array(["S01"] * n, dtype=str),
        recording_id=np.array(["S01R01"] * n, dtype=str),
        session_id=np.ones(n, dtype=np.int32),
        task_id=np.ones(n, dtype=np.int32),
        segment_id=np.zeros(n, dtype=np.int32),
        window_id=np.arange(n, dtype=np.int64),
        window_start_s=np.arange(n, dtype=np.float64),
        window_end_s_exclusive=np.arange(n, dtype=np.float64) + 2.0,
        window_available_time_s=np.arange(n, dtype=np.float64) + 2.0,
        fog_ratio=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        fog_coverage=np.ones(n, dtype=np.float32),
        activity_target=np.tile(np.array([1, 0, 0, 0, 0, 0, 0], dtype=np.float32), (n, 1)),
        activity_coverage=np.ones(n, dtype=np.float32),
        activity_supervision_mask=np.ones(n, dtype=bool),
        activity_partial_mask=np.ones(n, dtype=bool),
        activity_loss_weight=np.ones(n, dtype=np.float32),
        activity_zero_count=np.zeros(n, dtype=np.int16),
        activity_missing_count=np.zeros(n, dtype=np.int16),
        activity_unknown_count=np.zeros(n, dtype=np.int16),
    )

    common_feat = dict(
        subject_id=np.array(["S01"] * n, dtype=str),
        recording_id=np.array(["S01R01"] * n, dtype=str),
        session_id=np.ones(n, dtype=np.int32),
        task_id=np.ones(n, dtype=np.int32),
        segment_id=np.zeros(n, dtype=np.int32),
        window_id=np.arange(n, dtype=np.int64),
        window_start_s=np.arange(n, dtype=np.float64),
        window_end_s_exclusive=np.arange(n, dtype=np.float64) + 2.0,
        y=np.array([0, 1, 0, 1], dtype=np.int8),
    )
    np.savez(
        feat_bad_path,
        X_features=np.zeros((n, 1428), dtype=np.float32),
        feature_names=np.asarray(names_1434[:1428], dtype=str),
        **common_feat,
    )
    np.savez(
        feat_good_path,
        X_features=np.zeros((n, 1434), dtype=np.float32),
        feature_names=np.asarray(names_1434, dtype=str),
        **common_feat,
    )

    pd.DataFrame({
        "window_index": np.arange(n),
        "subject_id": ["S01"] * n,
        "recording_id": ["S01R01"] * n,
        "session_id": [1] * n,
        "task_id": [1] * n,
        "segment_id": [0] * n,
        "window_start": np.arange(n, dtype=float),
        "window_end": np.arange(n, dtype=float) + 2.0,
        "y_fog": [0, 1, 0, 1],
        "left_simultaneous_channels": [0, 0, 0, 0],
        "right_simultaneous_channels": [0, 0, 0, 0],
        "left_overlap_samples": [0, 0, 0, 0],
        "right_overlap_samples": [0, 0, 0, 0],
        "left_temporal_status": ["NO_FAILURE_EVENT"] * n,
        "right_temporal_status": ["NO_FAILURE_EVENT"] * n,
        "back_temporal_status": ["NO_FAILURE_EVENT", "SIMULTANEOUS_PASS", "NO_FAILURE_EVENT", "NO_FAILURE_EVENT"],
        "temporal_qa_status": ["NO_FAILURE_EVENT", "SIMULTANEOUS_PASS", "NO_FAILURE_EVENT", "NO_FAILURE_EVENT"],
        "original_sensor_valid_mask": [True, False, True, True],
        "revised_sensor_valid_mask": [True, False, True, True],
        "revised_ankleL_valid": [True, True, True, True],
        "revised_ankleR_valid": [True, True, True, True],
        "revised_back_valid": [True, False, True, True],
        "original_quality_class": ["A0_NORMAL", "A2_SENSOR_FAILURE", "A0_NORMAL", "A0_NORMAL"],
        "revised_quality_class": ["A0_NORMAL", "A2_SENSOR_FAILURE", "A0_NORMAL", "A0_NORMAL"],
        "revised_back_quality_class": ["A0_NORMAL", "A2_SENSOR_FAILURE", "A0_NORMAL", "A0_NORMAL"],
    }).to_csv(qa_csv_path, index=False)

    with pytest.raises(ValueError, match="1434"):
        fsq.freeze_dataset(
            prep_path, feat_bad_path, qa_csv_path,
            tmp_path / "bad_out.npz", tmp_path / "bad_rep",
            allow_subset=True, sensor_mode="3pos",
        )

    manifest = fsq.freeze_dataset(
        prep_path, feat_good_path, qa_csv_path,
        tmp_path / "good_out.npz", tmp_path / "good_rep",
        allow_subset=True, sensor_mode="3pos",
    )
    assert manifest["dataset_version"] == "fogstar-sensor-quality-dataset-3pos-v2.1.0"
    assert manifest["sensor_quality_summary"]["n_ankle_pair_valid_windows"] == 4
    assert manifest["sensor_quality_summary"]["n_back_valid_windows"] == 3
    assert manifest["sensor_quality_summary"]["n_full_3pos_valid_windows"] == 3
    assert len(manifest["dimensions_and_integrity"]["feature_schema_sha256"]) == 64
    assert manifest["dimensions_and_integrity"]["sensor_schema_sha256"] == fss.sensor_schema_sha256("3pos")
