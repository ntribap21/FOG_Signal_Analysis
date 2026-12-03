import pytest

from audit_sensor_temporal_overlap import _evaluate_side_temporal_overlap, _as_bool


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
