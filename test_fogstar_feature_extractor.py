import numpy as np
import pytest

import feature_registry as fr
import fogstar_feature_extractor as fx


def test_feature_schema_is_exactly_944_and_unique():
    config, names, axis_names = fx.feature_schema()
    assert len(axis_names) == 68
    assert len(axis_names) * 12 == 816
    assert len(names) == 944
    assert len(set(names)) == 944
    assert not any(name.startswith("Wavelet_D5_") for name in axis_names)
    assert len(fr.window_names(config)) == 128


def test_channel_mapping_covers_12_ankle_channels():
    channels = [item[2] for item in fx.CHANNEL_BINDINGS]
    assert len(channels) == 12
    assert len(set(channels)) == 12
    assert set(channels) == {
        "ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z",
        "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z",
        "ankleR_acc_x", "ankleR_acc_y", "ankleR_acc_z",
        "ankleR_gyro_x", "ankleR_gyro_y", "ankleR_gyro_z",
    }


def test_freq_std_low_uses_low_frequency_activity_signal():
    fs = 60.0
    t = np.arange(120) / fs
    x = np.sin(2 * np.pi * 0.3 * t)
    value = fx._freq_std_low_from_activity(x, fs)
    assert np.isfinite(value)
    assert value >= 0


def test_gyro_temporal_feature_name_has_correct_unit():
    source = "AnkleL_Gyro_Forward_RMS_Trend_g_s"
    assert fx._output_feature_name(source) == "AnkleL_Gyro_Forward_RMS_Trend_deg_s2"
    assert fx._output_feature_name("AnkleL_Acc_Forward_RMS_Trend_g_s") == "AnkleL_Acc_Forward_RMS_Trend_g_s"


def test_one_window_returns_aligned_944_vector(monkeypatch):
    config, names, axis_names = fx.feature_schema()
    exported_names = [fx._output_feature_name(name) for name in names]

    # Return the selected registry axis features in the same key convention
    # used by ProcessingEngine._compute_features (spaces instead of underscores).
    class FakeEngine:
        def _compute_features(self, x, fs):
            return {name.replace("_", " "): 0.25 for name in axis_names}

    temporal_names = set()
    for sensor in fx.SENSORS:
        for axis in fx.AXES:
            for feature in config["feature_options"]["window_features"]["temporal"]:
                temporal_names.add(f"{sensor}_{axis}_{feature}")

    all_window_names = fr.window_names(config)
    fake_shared = {name: 0.5 for name in all_window_names if name not in temporal_names}
    fake_temporal = {name: 0.75 for name in temporal_names}
    monkeypatch.setattr(fr, "window_extra", lambda signals, fs, cfg, values: dict(fake_shared))
    monkeypatch.setattr(fr, "temporal_extra", lambda history, current, start, cfg, fs: dict(fake_temporal))

    channel_index = {name: i for i, name in enumerate([
        "ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z",
        "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z",
        "ankleR_acc_x", "ankleR_acc_y", "ankleR_acc_z",
        "ankleR_gyro_x", "ankleR_gyro_y", "ankleR_gyro_z",
    ])}
    t = np.arange(120) / 60.0
    x = np.column_stack([np.sin(2 * np.pi * (0.5 + i * 0.1) * t) for i in range(12)])
    vec, current = fx.extract_one_window(
        x_fog=x,
        x_activity=x,
        channel_index=channel_index,
        config=config,
        names=names,
        engine=FakeEngine(),
        fs=60.0,
        history=[],
        start_s=0.0,
    )
    assert vec.shape == (944,)
    assert len(current) == 12
    assert np.isfinite(vec).all()
    assert len(exported_names) == 944


def test_prepared_npz_rejects_wrong_window_shape(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez_compressed(
        path,
        X_fog=np.zeros((2, 100, 12), dtype=np.float32),
        X_activity=np.zeros((2, 100, 12), dtype=np.float32),
        channel_names=np.asarray([x[2] for x in fx.CHANNEL_BINDINGS]),
        y=np.zeros(2, dtype=np.int8),
        subject_id=np.asarray(["S01", "S01"]),
        recording_id=np.asarray(["S01R01", "S01R01"]),
        segment_id=np.asarray([0, 0]),
        window_start_s=np.asarray([0.0, 1.0]),
    )
    with pytest.raises(ValueError, match="X_fog phải có dạng"):
        fx._load_prepared_npz(path)


def test_extract_dataset_resets_temporal_history_between_recordings(monkeypatch, tmp_path):
    """Temporal features must never carry history across different recordings."""
    n = 3
    channels = np.asarray([item[2] for item in fx.CHANNEL_BINDINGS], dtype=str)
    arrays = {
        "X_fog": np.zeros((n, 120, 12), dtype=np.float32),
        "X_activity": np.zeros((n, 120, 12), dtype=np.float32),
        "channel_names": channels,
        "y": np.asarray([0, 0, 0], dtype=np.int8),
        "subject_id": np.asarray(["S01"] * n),
        "session_id": np.asarray([1, 1, 1], dtype=np.int32),
        "task_id": np.asarray([1, 1, 1], dtype=np.int32),
        "recording_id": np.asarray(["S01R01", "S01R01", "S01R02"]),
        "segment_id": np.asarray([0, 0, 0], dtype=np.int32),
        "window_start_s": np.asarray([0.0, 1.0, 0.0]),
        "activity_target": np.asarray([
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [1, 0, 0, 0, 0, 0, 0],
        ], dtype=np.float32),
        "activity_coverage": np.asarray([0.0, 0.5, 0.9], dtype=np.float32),
        "activity_supervision_mask": np.asarray([False, False, True]),
        "activity_partial_mask": np.asarray([False, True, True]),
        "activity_loss_weight": np.asarray([0.0, 0.5, 0.9], dtype=np.float32),
        "activity_zero_count": np.asarray([120, 60, 0], dtype=np.int16),
        "activity_missing_count": np.asarray([0, 0, 12], dtype=np.int16),
        "activity_unknown_count": np.asarray([120, 60, 12], dtype=np.int16),
        "config_json": np.asarray('{"fs":60.0,"window_sec":2.0,"overlap_pct":50.0}'),
    }
    monkeypatch.setattr(fx, "_require_wavelets", lambda: {"pywavelets_version": "mock"})
    monkeypatch.setattr(fx, "_load_prepared_npz", lambda _: (arrays, 60.0, 1.0))
    seen_history_lengths = []

    def fake_extract_one_window(*args, **kwargs):
        history = kwargs["history"] if "history" in kwargs else args[7]
        seen_history_lengths.append(len(history))
        current = {(sensor, axis): {"RMS": 0.1, "Freeze_Index": 0.2} for sensor in fx.SENSORS for axis in fx.AXES}
        return np.zeros(944, dtype=np.float64), current

    monkeypatch.setattr(fx, "extract_one_window", fake_extract_one_window)
    mock_input = tmp_path / "mock.npz"
    mock_input.write_bytes(b"mock npz bytes for stable input hash")
    out = tmp_path / "features"
    summary = fx.extract_dataset(mock_input, out, write_csv=False, progress_every=0)
    assert seen_history_lengths == [0, 1, 0]
    assert summary["n_features"] == 944
    assert summary["axis_feature_total"] == 816
    assert summary["window_feature_count"] == 128
    saved = np.load(out.with_suffix(".npz"), allow_pickle=False)
    assert saved["session_id"].tolist() == [1, 1, 1]
    assert saved["task_id"].tolist() == [1, 1, 1]
    assert saved["activity_supervision_mask"].tolist() == [False, False, True]
    assert saved["activity_partial_mask"].tolist() == [False, True, True]
    np.testing.assert_allclose(saved["activity_coverage"], [0.0, 0.5, 0.9])
    np.testing.assert_allclose(saved["activity_target"][0], np.zeros(7))
    assert saved["activity_zero_count"].tolist() == [120, 60, 0]
    assert summary["n_windows_activity_unknown"] == 1
