import json
from pathlib import Path

import pandas as pd
import pytest

from audit_sensor_temporal_overlap import (
    TEMPORAL_QA_VERSION,
    _evaluate_side_temporal_overlap,
    _as_bool,
    main,
)


def ev(channel, start, end, event_type="SAMPLE_AND_HOLD"):
    return {
        "event_type": event_type,
        "channel": channel,
        "start_s": start,
        "end_s_exclusive": end,
    }


def test_three_fixed_channels_overlap_30_samples_pass():
    events = [
        ev("ankleL_acc_x", 0.0, 0.5),
        ev("ankleL_acc_y", 0.0, 0.5),
        ev("ankleL_gyro_x", 0.0, 0.5),
    ]
    result = _evaluate_side_temporal_overlap(events, 0.0, 2.0)
    assert result["status"] == "SIMULTANEOUS_PASS"
    assert result["overlap_samples"] == 30
    assert result["failed"] is True


def test_27_samples_is_insufficient():
    events = [
        ev("ankleL_acc_x", 0.0, 0.45),
        ev("ankleL_acc_y", 0.0, 0.45),
        ev("ankleL_gyro_x", 0.0, 0.45),
    ]
    result = _evaluate_side_temporal_overlap(events, 0.0, 2.0)
    assert result["status"] == "INSUFFICIENT_OVERLAP"
    assert result["overlap_samples"] == 27
    assert result["failed"] is False


def test_rotating_channel_identity_does_not_get_summed():
    # 0-20: AccX + AccY + GyroX; 20-40: AccY + AccZ + GyroX.
    # A qualifying set exists at every instant, but no fixed trio lasts 30 samples.
    events = [
        ev("ankleL_acc_x", 0.0, 20 / 60),
        ev("ankleL_acc_y", 0.0, 40 / 60),
        ev("ankleL_gyro_x", 0.0, 40 / 60),
        ev("ankleL_acc_z", 20 / 60, 40 / 60),
    ]
    result = _evaluate_side_temporal_overlap(events, 0.0, 2.0)
    assert result["status"] == "INSUFFICIENT_OVERLAP"
    assert result["overlap_samples"] == 20
    assert result["failed"] is False


def test_same_trio_merges_across_unrelated_endpoint():
    # Core trio remains locked for 40 samples. GyroY adds an endpoint at 20 samples.
    events = [
        ev("ankleL_acc_x", 0.0, 40 / 60),
        ev("ankleL_acc_y", 0.0, 40 / 60),
        ev("ankleL_gyro_x", 0.0, 40 / 60),
        ev("ankleL_gyro_y", 0.0, 20 / 60),
    ]
    result = _evaluate_side_temporal_overlap(events, 0.0, 2.0)
    assert result["status"] == "SIMULTANEOUS_PASS"
    assert result["overlap_samples"] == 40


def test_acc_only_does_not_pass_multimodal_rule():
    events = [
        ev("ankleL_acc_x", 0.0, 1.0),
        ev("ankleL_acc_y", 0.0, 1.0),
        ev("ankleL_acc_z", 0.0, 1.0),
    ]
    result = _evaluate_side_temporal_overlap(events, 0.0, 2.0)
    assert result["status"] == "NON_SIMULTANEOUS"
    assert result["failed"] is False


def test_zero_fill_30_samples_confirms_failure():
    events = [ev("acc_magnitude", 0.0, 0.5, event_type="ZERO_FILL")]
    result = _evaluate_side_temporal_overlap(events, 0.0, 2.0)
    assert result["status"] == "ZERO_FILL_CONFIRMED"
    assert result["zero_fill_samples"] == 30
    assert result["failed"] is True


def test_bool_parser_handles_false_string():
    assert _as_bool("False", "flag") is False
    assert _as_bool("True", "flag") is True


def test_window_clipping_is_respected():
    events = [
        ev("ankleL_acc_x", -1.0, 0.5),
        ev("ankleL_acc_y", -1.0, 0.5),
        ev("ankleL_gyro_x", -1.0, 0.5),
    ]
    result = _evaluate_side_temporal_overlap(events, 0.0, 2.0)
    assert result["overlap_samples"] == 30
    assert result["failed"] is True


def test_temporal_qa_reclassifies_original_a2_insufficient_overlap_to_a3(tmp_path: Path):
    events_path = tmp_path / "events.csv"
    windows_path = tmp_path / "windows.csv"
    output_prefix = tmp_path / "qa" / "temporal_qa_v012"

    event_rows = []
    # Task 1: 27 simultaneous samples -> INSUFFICIENT_OVERLAP -> A3.
    for channel in ("ankleL_acc_x", "ankleL_acc_y", "ankleL_gyro_x"):
        event_rows.append({
            "recording_id": "S01R01", "task_id": 1, "session_id": 1,
            "side": "L", "event_type": "SAMPLE_AND_HOLD",
            "channel": channel, "start_s": 0.0, "end_s_exclusive": 27 / 60,
        })
    # Task 3: 30 simultaneous samples -> confirmed failure -> A2.
    for channel in ("ankleL_acc_x", "ankleL_acc_y", "ankleL_gyro_x"):
        event_rows.append({
            "recording_id": "S01R01", "task_id": 3, "session_id": 1,
            "side": "L", "event_type": "SAMPLE_AND_HOLD",
            "channel": channel, "start_s": 0.0, "end_s_exclusive": 30 / 60,
        })
    pd.DataFrame(event_rows).to_csv(events_path, index=False)

    windows = pd.DataFrame({
        "window_index": [0, 1, 2],
        "subject_id": ["S01"] * 3,
        "recording_id": ["S01R01"] * 3,
        "task_id": [1, 2, 3],
        "session_id": [1, 1, 1],
        "segment_id": [0, 0, 0],
        "window_start_s": [0.0, 0.0, 0.0],
        "window_end_s_exclusive": [2.0, 2.0, 2.0],
        "y_fog": [1, 0, 0],
        "sensor_valid_mask": [False, False, False],
        "sensor_quality_class": ["A2_SENSOR_FAILURE"] * 3,
    })
    windows.to_csv(windows_path, index=False)

    assert main([
        "--events-csv", str(events_path),
        "--windows-csv", str(windows_path),
        "--output", str(output_prefix),
        "--min-channels", "3",
        "--min-overlap-samples", "30",
        "--fs", "60",
    ]) == 0

    out_windows = pd.read_csv(Path(f"{output_prefix}_windows.csv"))
    assert out_windows["temporal_qa_status"].tolist() == [
        "INSUFFICIENT_OVERLAP", "NO_FAILURE_EVENT", "SIMULTANEOUS_PASS"
    ]
    assert out_windows["revised_quality_class"].tolist() == [
        "A3_UNCERTAIN", "A0_NORMAL", "A2_SENSOR_FAILURE"
    ]
    assert out_windows["revised_sensor_valid_mask"].tolist() == [False, True, False]

    summary = json.loads(Path(f"{output_prefix}_summary.json").read_text(encoding="utf-8"))
    assert summary["temporal_qa_version"] == "sensor-temporal-qa-0.1.2"
    assert summary["reclassified_a2_to_a3_uncertain_windows"] == 1
    assert summary["reclassified_a2_to_valid_windows"] == 1
    assert summary["after_temporal_qa_confirmed_a2_windows"] == 1
    assert summary["after_temporal_qa_a3_uncertain_windows"] == 1


def test_temporal_qa_version_bumped_for_a3_policy():
    assert TEMPORAL_QA_VERSION == "sensor-temporal-qa-0.1.2"
