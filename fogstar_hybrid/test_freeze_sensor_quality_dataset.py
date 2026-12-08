"""Integration tests for freezing FoG-STAR sensor-quality datasets."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from freeze_sensor_quality_dataset import freeze_dataset


def _make_inputs(root: Path) -> tuple[Path, Path, Path]:
    """Create a tiny aligned dataset containing A0, A2, and A3 windows."""
    n = 4
    prep_path = root / "prep.npz"
    feat_path = root / "features.npz"
    qa_path = root / "temporal_qa.csv"

    subject = np.asarray(["S01", "S01", "S02", "S03"])
    recording = np.asarray(["S01R01", "S01R01", "S02R01", "S03R01"])
    session = np.ones(n, dtype=np.int32)
    task = np.asarray([1, 2, 1, 1], dtype=np.int32)
    segment = np.zeros(n, dtype=np.int32)
    starts = np.arange(n, dtype=np.float64)
    ends = starts + 2.0
    y = np.asarray([1, 1, 0, 0], dtype=np.int8)
    x_activity = np.zeros((n, 120, 12), dtype=np.float32)

    activity_target = np.zeros((n, 7), dtype=np.float32)
    activity_target[0, 0] = 1.0
    activity_target[3, 1] = 1.0
    activity_coverage = np.asarray([1.0, 0.0, 0.0, 1.0], dtype=np.float32)
    activity_supervision = np.asarray([True, False, False, True])
    activity_partial = np.zeros(n, dtype=bool)
    activity_loss_weight = activity_supervision.astype(np.float32)

    x_features = np.arange(n * 5, dtype=np.float32).reshape(n, 5)
    x_features[0, 0] = np.nan
    x_features[1, :2] = np.nan
    x_features[2, 2] = np.nan
    feature_names = np.asarray([f"f{i}" for i in range(5)])

    # Original labels: A2 at rows 1 and 3; revised QA restores row 3 to A0.
    original_class = np.asarray([
        "A0_NORMAL", "A2_SENSOR_FAILURE", "A3_UNCERTAIN", "A2_SENSOR_FAILURE"
    ])
    revised_class = np.asarray([
        "A0_NORMAL", "A2_SENSOR_FAILURE", "A3_UNCERTAIN", "A0_NORMAL"
    ])
    original_valid = np.asarray([True, False, False, False])
    revised_valid = np.asarray([True, False, False, True])

    np.savez_compressed(
        prep_path,
        X_activity=x_activity,
        activity_target=activity_target,
        activity_coverage=activity_coverage,
        activity_supervision_mask=activity_supervision,
        activity_partial_mask=activity_partial,
        activity_loss_weight=activity_loss_weight,
        activity_zero_count=np.zeros(n, dtype=np.int16),
        activity_missing_count=np.zeros(n, dtype=np.int16),
        activity_unknown_count=np.zeros(n, dtype=np.int16),
        subject_id=subject,
        recording_id=recording,
        session_id=session,
        task_id=task,
        segment_id=segment,
        window_id=np.arange(100, 100 + n, dtype=np.int64),
        window_start_s=starts,
        window_end_s_exclusive=ends,
        window_available_time_s=ends,
        fog_ratio=y.astype(np.float32),
        fog_coverage=np.ones(n, dtype=np.float32),
        y=y,
        sample_fog_label=np.zeros(n * 120, dtype=np.int8),
    )
    np.savez_compressed(
        feat_path,
        X_features=x_features,
        feature_names=feature_names,
        X_activity=x_activity,
        subject_id=subject,
        recording_id=recording,
        session_id=session,
        task_id=task,
        segment_id=segment,
        window_start_s=starts,
        window_end_s_exclusive=ends,
        window_id=np.arange(100, 100 + n, dtype=np.int64),
        y=y,
        activity_target=activity_target,
        activity_coverage=activity_coverage,
        activity_supervision_mask=activity_supervision,
        activity_partial_mask=activity_partial,
        activity_loss_weight=activity_loss_weight,
        activity_zero_count=np.zeros(n, dtype=np.int16),
        activity_missing_count=np.zeros(n, dtype=np.int16),
        activity_unknown_count=np.zeros(n, dtype=np.int16),
    )

    df = pd.DataFrame({
        "window_index": np.arange(n),
        "subject_id": subject,
        "recording_id": recording,
        "session_id": session,
        "task_id": task,
        "segment_id": segment,
        "window_start_s": starts,
        "window_end_s_exclusive": ends,
        "y_fog": y,
        "left_simultaneous_channels": np.zeros(n, dtype=np.int16),
        "right_simultaneous_channels": np.zeros(n, dtype=np.int16),
        "left_overlap_samples": np.zeros(n, dtype=np.int16),
        "right_overlap_samples": np.zeros(n, dtype=np.int16),
        "left_temporal_status": ["NO_FAILURE_EVENT"] * n,
        "right_temporal_status": ["NO_FAILURE_EVENT"] * n,
        "temporal_qa_status": ["NO_FAILURE_EVENT"] * n,
        "original_sensor_valid_mask": original_valid,
        "revised_sensor_valid_mask": revised_valid,
        "revised_ankleL_valid": [True, False, True, True],
        "revised_ankleR_valid": [True, False, False, True],
        "original_quality_class": original_class,
        "revised_quality_class": revised_class,
    })
    df.to_csv(qa_path, index=False)
    return prep_path, feat_path, qa_path


def test_freeze_distinguishes_a2_and_a3_and_preserves_features(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    out_npz = tmp_path / "frozen.npz"
    out_prefix = tmp_path / "report" / "frozen"

    manifest = freeze_dataset(
        prep, features, qa, out_npz, out_prefix,
        allow_subset=True, expected_features=5,
    )

    sq = manifest["sensor_quality_summary"]
    assert sq["n_windows_total"] == 4
    assert sq["n_sensor_valid_windows"] == 2
    assert sq["n_a2_sensor_failure_windows"] == 1
    assert sq["n_a3_uncertain_windows"] == 1
    assert sq["n_sensor_invalid_windows"] == 2
    assert sq["original_v021_a2_windows"] == 2
    assert sq["original_v021_a3_uncertain_windows"] == 1
    assert sq["quality_class_changed_windows"] == 1
    assert sq["fog_windows_a2"] == 1
    assert sq["fog_windows_a3"] == 0
    assert sq["bilateral_a2"] == 1
    assert sq["ankleL_only_a2"] == 0
    assert sq["ankleR_only_a2"] == 0

    dims = manifest["dimensions_and_integrity"]
    assert dims["feature_nan_in_sensor_valid_windows"] == 1
    assert dims["feature_nan_in_a2_windows"] == 2
    assert dims["feature_nan_in_a3_windows"] == 1
    assert dims["feature_nan_in_sensor_invalid_windows"] == 3

    with np.load(out_npz, allow_pickle=False) as frozen:
        assert frozen["X_features"].shape == (4, 5)
        assert np.isnan(frozen["X_features"]).sum() == 4
        assert frozen["sensor_valid_mask"].tolist() == [True, False, False, True]
        assert frozen["sensor_quality_class"].tolist() == [
            "A0_NORMAL", "A2_SENSOR_FAILURE", "A3_UNCERTAIN", "A0_NORMAL"
        ]
        assert "sample_fog_label" in frozen.files

    subject_csv = pd.read_csv(Path(f"{out_prefix}_subject_summary.csv"))
    s01 = subject_csv.set_index("subject_id").loc["S01"]
    assert int(s01["n_a2_failure"]) == 1
    assert int(s01["n_a3_uncertain"]) == 0

    report = Path(f"{out_prefix}_report.md").read_text(encoding="utf-8")
    assert "A3_UNCERTAIN" in report

    external_manifest = json.loads(Path(f"{out_prefix}_manifest.json").read_text(encoding="utf-8"))
    assert external_manifest["alignment_verification"]["status"] == "PASS"


def test_freeze_rejects_original_mask_class_conflict(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    df = pd.read_csv(qa)
    df.loc[0, "original_sensor_valid_mask"] = False
    df.to_csv(qa, index=False)

    with pytest.raises(ValueError, match="original_sensor_valid_mask conflicts"):
        freeze_dataset(
            prep, features, qa, tmp_path / "frozen.npz", tmp_path / "report" / "frozen",
            allow_subset=True, expected_features=5,
        )


def test_freeze_rejects_metadata_misalignment(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    df = pd.read_csv(qa)
    df.loc[2, "subject_id"] = "S99"
    df.to_csv(qa, index=False)

    with pytest.raises(ValueError, match="Metadata alignment mismatch on 'subject_id"):
        freeze_dataset(
            prep, features, qa, tmp_path / "frozen.npz", tmp_path / "report" / "frozen",
            allow_subset=True, expected_features=5,
        )


def test_freeze_rejects_window_id_misalignment(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    with np.load(features, allow_pickle=False) as loaded:
        payload = {key: np.asarray(loaded[key]) for key in loaded.files}
    payload["window_id"] = payload["window_id"].copy()
    payload["window_id"][2] += 1000
    np.savez_compressed(features, **payload)

    with pytest.raises(ValueError, match=r"window_id \(prep vs feat\)"):
        freeze_dataset(
            prep, features, qa, tmp_path / "frozen.npz", tmp_path / "report" / "frozen",
            allow_subset=True, expected_features=5,
        )


def test_freeze_rejects_copied_activity_metadata_mismatch(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    with np.load(features, allow_pickle=False) as loaded:
        payload = {key: np.asarray(loaded[key]) for key in loaded.files}
    payload["activity_coverage"] = payload["activity_coverage"].copy()
    payload["activity_coverage"][1] = 0.5
    np.savez_compressed(features, **payload)

    with pytest.raises(ValueError, match=r"activity_coverage \(prep vs feat\)"):
        freeze_dataset(
            prep, features, qa, tmp_path / "frozen.npz", tmp_path / "report" / "frozen",
            allow_subset=True, expected_features=5,
        )


def test_freeze_accepts_original_a2_reclassified_to_a3_on_insufficient_overlap(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    df = pd.read_csv(qa)
    # The final row is originally A2. Under the v0.1.2 policy, insufficient
    # overlap must keep it excluded and revise its class to A3.
    df.loc[3, "temporal_qa_status"] = "INSUFFICIENT_OVERLAP"
    df.loc[3, "revised_sensor_valid_mask"] = False
    df.loc[3, "revised_quality_class"] = "A3_UNCERTAIN"
    df.to_csv(qa, index=False)

    out_npz = tmp_path / "frozen_v101.npz"
    out_prefix = tmp_path / "report" / "frozen_v101"
    manifest = freeze_dataset(
        prep, features, qa, out_npz, out_prefix,
        allow_subset=True, expected_features=5,
    )

    sq = manifest["sensor_quality_summary"]
    assert manifest["dataset_version"] == "fogstar-sensor-quality-dataset-v1.0.2"
    assert sq["n_sensor_valid_windows"] == 1
    assert sq["n_a2_sensor_failure_windows"] == 1
    assert sq["n_a3_uncertain_windows"] == 2
    assert sq["n_sensor_invalid_windows"] == 3
    assert sq["reclassified_a2_to_a3_uncertain_windows"] == 1

    with np.load(out_npz, allow_pickle=False) as frozen:
        assert frozen["sensor_quality_class"].tolist() == [
            "A0_NORMAL", "A2_SENSOR_FAILURE", "A3_UNCERTAIN", "A3_UNCERTAIN"
        ]
        assert frozen["sensor_valid_mask"].tolist() == [True, False, False, False]


def test_freeze_rejects_original_a2_insufficient_overlap_not_reclassified_to_a3(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    df = pd.read_csv(qa)
    df.loc[3, "temporal_qa_status"] = "INSUFFICIENT_OVERLAP"
    # Keep the legacy, unsafe A0 downgrade to ensure the freeze now fails closed.
    df.to_csv(qa, index=False)

    with pytest.raises(ValueError, match=r"original A2 \+ INSUFFICIENT_OVERLAP"):
        freeze_dataset(
            prep, features, qa, tmp_path / "frozen.npz", tmp_path / "report" / "frozen",
            allow_subset=True, expected_features=5,
        )


def test_ground_truth_episode_audit_accepts_fogstar_canonical_columns_and_matches_subject_segment(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)

    # Make the second S01 window a different segment. It is A2 but must not
    # be attached to an event that belongs only to segment 0.
    with np.load(prep, allow_pickle=False) as loaded:
        prep_payload = {k: np.asarray(loaded[k]) for k in loaded.files}
    with np.load(features, allow_pickle=False) as loaded:
        feat_payload = {k: np.asarray(loaded[k]) for k in loaded.files}
    prep_payload["segment_id"] = np.asarray([0, 1, 0, 0], dtype=np.int32)
    feat_payload["segment_id"] = np.asarray([0, 1, 0, 0], dtype=np.int32)
    np.savez_compressed(prep, **prep_payload)
    np.savez_compressed(features, **feat_payload)

    df_qa = pd.read_csv(qa)
    df_qa["segment_id"] = np.asarray([0, 1, 0, 0], dtype=np.int32)
    df_qa.to_csv(qa, index=False)

    events = pd.DataFrame({
        "Event_ID": [10, 11],
        "Subject_ID": ["S01", "S02"],
        "Recording_ID": ["S01R01", "S02R01"],
        "Segment_ID": [0, 0],
        "Onset_Time_S": [1.1, 2.1],
        "Offset_Time_S_Exclusive": [2.2, 3.5],
        "Duration_S": [1.1, 1.4],
        "N_FOG_Samples": [66, 84],
        "Dominant_Activity": [1, 6],
    })
    events_path = tmp_path / "fogstar_hybrid_all_ground_truth_events.csv"
    events.to_csv(events_path, index=False)

    manifest = freeze_dataset(
        prep, features, qa, tmp_path / "frozen.npz", tmp_path / "report" / "frozen",
        events_csv_path=events_path, allow_subset=True, expected_features=5,
    )

    audit = manifest["ground_truth_episode_audit"]
    assert audit is not None
    assert audit["n_ground_truth_episodes"] == 2
    assert audit["schema_columns_used"]["start"] == "Onset_Time_S"
    assert audit["schema_columns_used"]["end"] == "Offset_Time_S_Exclusive"
    assert audit["segment_filter_applied"] is True
    assert audit["episodes_with_window_overlap"] == 2
    assert audit["episodes_with_no_window_overlap"] == 0
    assert audit["episodes_clean_sensor"] == 1
    assert audit["episodes_with_a3_uncertain"] == 1
    assert len(audit["affected_episodes"]) == 1
    assert audit["affected_episodes"][0]["subject_id"] == "S02"
    assert audit["affected_episodes"][0]["overlapping_a3_windows"] == 1


def test_ground_truth_episode_audit_fails_loudly_on_unsupported_schema(tmp_path: Path) -> None:
    prep, features, qa = _make_inputs(tmp_path)
    events_path = tmp_path / "bad_events.csv"
    pd.DataFrame({"subject": ["S01"], "recording": ["S01R01"], "begin": [0.0], "finish": [1.0]}).to_csv(events_path, index=False)

    with pytest.raises(ValueError, match="Ground-truth events CSV schema is not recognized"):
        freeze_dataset(
            prep, features, qa, tmp_path / "frozen.npz", tmp_path / "report" / "frozen",
            events_csv_path=events_path, allow_subset=True, expected_features=5,
        )
