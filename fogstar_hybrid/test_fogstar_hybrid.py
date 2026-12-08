"""Synthetic tests for FoG-STAR hybrid preprocessing."""
import numpy as np
import pandas as pd
import pytest

from fogstar_hybrid import (
    CHANNELS,
    PreparationConfig,
    prepare_dataframe,
)


def _synthetic_recording(duration_s=8.0, fog_start=2.2, fog_end=2.9):
    fs = 60.0
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    data = {"timestamp": t * 1000.0}
    for i, channel in enumerate(CHANNELS):
        # Different, bounded signals on every channel to exercise the filters.
        data[channel] = 0.2 * np.sin(2 * np.pi * (1.0 + 0.1 * i) * t) + 0.01 * i
    activity = np.ones(n, dtype=int)
    activity[(t >= 1.0) & (t < 3.0)] = 6
    activity[(t >= 3.0) & (t < 5.0)] = 7
    data["activity"] = activity
    data["fog"] = ((t >= fog_start) & (t < fog_end)).astype(int)
    data["fog_severity"] = np.where(data["fog"] == 1, 2, 0)
    data["subjectID"] = np.ones(n, dtype=int)
    data["sessionID"] = np.ones(n, dtype=int)
    data["taskID"] = np.ones(n, dtype=int)
    return pd.DataFrame(data)


def test_dual_branch_shapes_and_soft_targets():
    df = _synthetic_recording()
    arrays, manifest, summary = prepare_dataframe(df)
    assert arrays["X_activity"].shape[1:] == (120, 12)
    assert arrays["X_fog"].shape[1:] == (120, 12)
    assert arrays["activity_target"].shape[1] == 7
    assert np.allclose(arrays["activity_target"].sum(axis=1), 1.0)
    assert set(np.unique(arrays["y"])) <= {0, 1}
    assert len(manifest) == arrays["y"].shape[0]
    assert summary["n_subjects"] == 1
    assert np.all(arrays["session_id"] == 1)
    assert np.all(arrays["task_id"] == 1)


def test_partial_fog_window_is_positive_at_25_percent():
    df = _synthetic_recording(duration_s=6.0, fog_start=2.0, fog_end=2.7)
    arrays, manifest, _ = prepare_dataframe(df, PreparationConfig(fog_threshold=0.25))
    partial = (arrays["fog_ratio"] >= 0.25) & (arrays["fog_ratio"] < 0.5)
    assert partial.any(), "Synthetic fixture should contain a partial-FOG window."
    assert np.all(arrays["y"][partial] == 1)


def test_activity_codes_are_1_to_7_and_timestamps_are_preserved():
    df = _synthetic_recording()
    arrays, manifest, _ = prepare_dataframe(df)
    assert np.all(manifest["End_Time_S_Exclusive"] > manifest["Start_Time_S"])
    assert np.allclose(arrays["window_available_time_s"], arrays["window_end_s_exclusive"])
    assert np.all(arrays["window_start_s"] >= 0)


def test_gap_over_threshold_splits_segments():
    df = _synthetic_recording(duration_s=10.0)
    # Remove samples 4.0s through 4.2s: the timestamp gap exceeds 0.10s.
    t = df["timestamp"].to_numpy() / 1000.0
    keep = ~((t >= 4.0) & (t < 4.2))
    df = df.loc[keep].reset_index(drop=True)
    arrays, manifest, summary = prepare_dataframe(df)
    assert manifest["Segment_ID"].nunique() >= 2
    assert summary["n_segments"] >= 2
    # No window may bridge the dropped interval.
    assert not np.any((arrays["window_start_s"] < 4.0) & (arrays["window_end_s_exclusive"] > 4.0))


def test_activity_invalid_code_raises():
    df = _synthetic_recording()
    df.loc[10, "activity"] = 8
    try:
        prepare_dataframe(df)
    except ValueError as exc:
        assert "activity" in str(exc)
    else:
        raise AssertionError("Invalid activity code should raise ValueError.")


def test_short_timestamp_gap_interpolates_signals_but_not_labels():
    df = _synthetic_recording(duration_s=6.0)
    # Remove four consecutive rows (~66.7 ms between the surrounding samples).
    t = df["timestamp"].to_numpy() / 1000.0
    keep = ~((t >= 2.0) & (t < 2.0 + 4.0 / 60.0))
    df = df.loc[keep].reset_index(drop=True)
    arrays, manifest, _ = prepare_dataframe(df)
    affected = (arrays["window_start_s"] <= 2.0) & (arrays["window_end_s_exclusive"] > 2.0)
    assert affected.any()
    assert np.all(arrays["fog_coverage"][affected] < 1.0)
    assert np.all(arrays["fog_coverage"][affected] >= 0.90)
    assert np.isfinite(arrays["X_activity"][affected]).all()
    assert np.isfinite(arrays["X_fog"][affected]).all()


def test_sample_annotations_and_ground_truth_events_are_preserved():
    from fogstar_hybrid import sample_annotations_to_frame, build_ground_truth_events
    df = _synthetic_recording(duration_s=6.0, fog_start=2.0, fog_end=2.7)
    arrays, _, _ = prepare_dataframe(df)
    sample_df = sample_annotations_to_frame(arrays)
    events = build_ground_truth_events(sample_df, fs=60.0)
    assert len(sample_df) > 0
    assert len(events) == 1
    assert events.iloc[0]["N_FOG_Samples"] == 42
    assert events.iloc[0]["Duration_S"] > 0.69


def test_regular_timestamp_grid_preserves_final_sample():
    df = _synthetic_recording(duration_s=8.0)
    arrays, _, _ = prepare_dataframe(df)
    assert len(arrays["sample_time_s"]) == len(df)


def test_recording_filename_supplies_missing_subject_and_recording_id():
    """Recording exports named SxxRxx may not carry subject/session/task columns."""
    df = _synthetic_recording(duration_s=8.0)
    df = df.drop(columns=["subjectID", "sessionID", "taskID"])
    # Some per-recording exports use elapsed seconds under the plain 'timestamp' name.
    df["timestamp"] = np.arange(len(df), dtype=float) / 60.0
    arrays, manifest, summary = prepare_dataframe(
        df,
        source_file=r"E:\dataset\fog_star_recordings\S01R01.csv",
    )
    assert set(manifest["Subject_ID"]) == {"S01"}
    assert set(manifest["Recording_ID"]) == {"S01R01"}
    assert summary["n_subjects"] == 1
    assert np.isclose(arrays["window_start_s"][1] - arrays["window_start_s"][0], 1.0)


def test_plain_timestamp_in_milliseconds_is_inferred_from_cadence():
    from fogstar_hybrid import _timestamp_seconds
    raw_ms = pd.Series(np.arange(300, dtype=float) * (1000.0 / 60.0))
    seconds, inferred = _timestamp_seconds(raw_ms, "timestamp", 60.0)
    assert not inferred
    assert np.isclose(np.median(np.diff(seconds)), 1.0 / 60.0, atol=1e-7)


def test_plain_timestamp_in_seconds_is_inferred_from_cadence():
    from fogstar_hybrid import _timestamp_seconds
    raw_s = pd.Series(np.arange(300, dtype=float) / 60.0)
    seconds, inferred = _timestamp_seconds(raw_s, "timestamp", 60.0)
    assert not inferred
    assert np.isclose(np.median(np.diff(seconds)), 1.0 / 60.0, atol=1e-7)


def test_descriptive_fogstar_channel_columns_and_legacy_label_1_2():
    """Accept per-recording export aliases and verify legacy Label via severity."""
    df = _synthetic_recording(duration_s=8.0, fog_start=2.0, fog_end=3.0)
    renamed = {}
    axis_names = {"x": "Forward", "y": "Vertical", "z": "Lateral"}
    position_names = {"ankleL": "AnkleL", "ankleR": "AnkleR"}
    modality_names = {"acc": "Acc", "gyro": "Gyro"}
    for channel in CHANNELS:
        position, modality, axis = channel.split("_")
        renamed[channel] = (
            f"{position_names[position]}_{modality_names[modality]}_{axis_names[axis]}_mg"
        )
    df = df.rename(columns=renamed)
    df = df.rename(columns={"timestamp": "Time_ms", "fog": "Label"})
    # FoG-STAR recording export variant: Label 1=Non-FOG, Label 2=FOG.
    df["Label"] = np.where(df["Label"].to_numpy() == 1, 2, 1)
    df["fog_severity"] = np.where(df["Label"].to_numpy() == 2, 3, 0)
    df = df.drop(columns=["subjectID", "sessionID", "taskID"])
    arrays, manifest, summary = prepare_dataframe(
        df, source_file=r"E:\datasets\fog_star_recordings\S01R01.csv"
    )
    assert arrays["X_activity"].shape[1:] == (120, 12)
    assert set(np.unique(arrays["y"])) == {0, 1}
    assert set(manifest["Subject_ID"]) == {"S01"}
    assert set(manifest["Recording_ID"]) == {"S01R01"}
    assert all("_mg" in value for value in summary["channel_column_mapping"].values())
    assert summary["fog_label_encodings"] == [
        "Label: 1->Non-FOG, 2->FOG (verified by fog_severity>0)"
    ]


def test_legacy_label_1_2_without_severity_is_rejected():
    df = _synthetic_recording()
    df = df.rename(columns={"fog": "Label"})
    df["Label"] = np.where(df["Label"].to_numpy() == 1, 2, 1)
    df = df.drop(columns=["fog_severity"])
    try:
        prepare_dataframe(df)
    except ValueError as exc:
        assert "fog_severity" in str(exc)
    else:
        raise AssertionError("Ambiguous Label 1/2 must be rejected without severity.")


def test_legacy_label_1_2_inconsistent_with_severity_is_rejected():
    df = _synthetic_recording()
    df = df.rename(columns={"fog": "Label"})
    df["Label"] = np.where(df["Label"].to_numpy() == 1, 2, 1)
    df.loc[0, "fog_severity"] = 3
    try:
        prepare_dataframe(df)
    except ValueError as exc:
        assert ("không thể xác định" in str(exc)) or ("không nhất quán" in str(exc))
    else:
        raise AssertionError("Inconsistent Label/severity mapping must be rejected.")


def test_legacy_label_mapping_is_resolved_before_task_grouping():
    """A task can contain only Label=1 or only Label=2; resolve globally first."""
    df = _synthetic_recording(duration_s=12.0, fog_start=6.0, fog_end=12.0)
    t = df["timestamp"].to_numpy() / 1000.0
    df["taskID"] = np.where(t < 6.0, 1, 2)
    df = df.rename(columns={"fog": "Label"})
    df["Label"] = np.where(df["Label"].to_numpy() == 1, 2, 1)
    df["fog_severity"] = np.where(df["Label"].to_numpy() == 2, 3, 0)
    arrays, manifest, summary = prepare_dataframe(df)
    by_task = manifest.groupby("Task_ID")["Binary_Label"].mean().to_dict()
    assert by_task[1] == 0.0
    assert by_task[2] == 1.0
    assert summary["fog_label_encodings"] == [
        "Label: 1->Non-FOG, 2->FOG (verified by fog_severity>0)"
    ]


def test_milli_scaled_recording_export_is_converted_to_canonical_units():
    """The derivative's _mg suffix stores every IMU value multiplied by 1000."""
    canonical = _synthetic_recording(duration_s=8.0)
    canonical_arrays, _, canonical_summary = prepare_dataframe(canonical)

    derivative = canonical.copy()
    renamed = {}
    axis_names = {"x": "Forward", "y": "Vertical", "z": "Lateral"}
    position_names = {"ankleL": "AnkleL", "ankleR": "AnkleR"}
    modality_names = {"acc": "Acc", "gyro": "Gyro"}
    for channel in CHANNELS:
        position, modality, axis = channel.split("_")
        column = f"{position_names[position]}_{modality_names[modality]}_{axis_names[axis]}_mg"
        renamed[channel] = column
        derivative[column] = derivative[channel] * 1000.0
    derivative = derivative.drop(columns=list(CHANNELS)).rename(columns=renamed)
    derivative_arrays, _, derivative_summary = prepare_dataframe(derivative)

    np.testing.assert_allclose(
        derivative_arrays["X_activity"], canonical_arrays["X_activity"], rtol=2e-4, atol=2e-5
    )
    np.testing.assert_allclose(
        derivative_arrays["X_fog"], canonical_arrays["X_fog"], rtol=2e-4, atol=2e-5
    )
    assert derivative_summary["signal_unit_handling"]["conversion_applied"] is True
    assert canonical_summary["signal_unit_handling"]["conversion_applied"] is False
    for item in derivative_summary["signal_unit_handling"]["channel_conversions"].values():
        assert item["scale_factor"] == 0.001


def test_canonical_gyroscope_columns_are_not_rescaled():
    df = _synthetic_recording(duration_s=8.0)
    arrays, _, summary = prepare_dataframe(df)
    assert summary["signal_unit_handling"]["conversion_applied"] is False
    assert all(
        item["scale_factor"] == 1.0
        for item in summary["signal_unit_handling"]["channel_conversions"].values()
    )


def test_activity_zero_windows_are_retained_for_both_fog_and_nonfog():
    df = _synthetic_recording(duration_s=8.0, fog_start=3.0, fog_end=5.0)
    df["activity"] = 0
    arrays, manifest, summary = prepare_dataframe(df)

    assert len(manifest) > 0
    assert set(np.unique(arrays["y"])) == {0, 1}
    assert np.all(arrays["activity_coverage"] == 0.0)
    assert np.all(arrays["activity_supervision_mask"] == 0)
    assert np.all(arrays["activity_partial_mask"] == 0)
    assert np.all(arrays["activity_loss_weight"] == 0.0)
    assert np.all(arrays["activity_target"].sum(axis=1) == 0.0)
    assert np.all(arrays["activity_zero_count"] == 120)
    assert np.all(arrays["activity_missing_count"] == 0)
    assert np.all(arrays["activity_unknown_count"] == 120)
    assert summary["n_windows_activity_unknown"] == len(manifest)


def test_partial_activity_unknown_builds_target_from_known_labels_only():
    df = _synthetic_recording(duration_s=6.0, fog_start=0.0, fog_end=1.0)
    df.loc[:59, "activity"] = 0
    df.loc[60:119, "activity"] = 6
    arrays, manifest, _ = prepare_dataframe(df)

    first = 0
    assert arrays["activity_coverage"][first] == pytest.approx(0.5)
    np.testing.assert_allclose(
        arrays["activity_target"][first],
        np.asarray([0, 0, 0, 0, 0, 1, 0], dtype=np.float32),
    )
    assert not arrays["activity_supervision_mask"][first]
    assert arrays["activity_partial_mask"][first]
    assert arrays["activity_loss_weight"][first] == pytest.approx(0.5)
    assert arrays["activity_zero_count"][first] == 60
    assert arrays["activity_unknown_count"][first] == 60
    assert arrays["y"][first] == 1


def test_activity_zero_does_not_change_fog_label_or_remove_nonfog_windows():
    df = _synthetic_recording(duration_s=8.0, fog_start=3.0, fog_end=5.0)
    base_arrays, base_manifest, _ = prepare_dataframe(df)
    df.loc[(df.index % 3) == 0, "activity"] = 0
    unknown_arrays, unknown_manifest, _ = prepare_dataframe(df)

    assert len(unknown_manifest) == len(base_manifest)
    np.testing.assert_array_equal(unknown_arrays["y"], base_arrays["y"])
    assert np.all(unknown_arrays["activity_coverage"] <= base_arrays["activity_coverage"])


def test_ground_truth_event_activity_ignores_unknown_code_zero():
    from fogstar_hybrid import build_ground_truth_events

    df = _synthetic_recording(duration_s=6.0, fog_start=2.0, fog_end=3.0)
    df.loc[(df["timestamp"] >= 2_000) & (df["timestamp"] < 3_000), "activity"] = 0
    arrays, _, _ = prepare_dataframe(df)
    from fogstar_hybrid import sample_annotations_to_frame
    events = build_ground_truth_events(sample_annotations_to_frame(arrays), fs=60.0)
    assert len(events) == 1
    assert int(events.iloc[0]["Dominant_Activity"]) == -1
