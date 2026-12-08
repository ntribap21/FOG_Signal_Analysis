from pathlib import Path

import pandas as pd
import pytest

import prepare_fogstar_batch as batch


def test_discover_sensor_csvs_filters_non_sensor_csvs(tmp_path):
    sensor = tmp_path / "S01R01.csv"
    report = tmp_path / "audit_report.csv"
    pd.DataFrame(columns=["Time_ms", "AnkleL_Acc_Forward_mg", "Label"]).to_csv(sensor, index=False)
    pd.DataFrame(columns=["Subject_ID", "N_Samples"]).to_csv(report, index=False)
    selected, skipped = batch.discover_sensor_csvs(tmp_path, recursive=False)
    assert selected == [sensor.resolve()]
    assert skipped == [report.resolve()]


def test_discover_sensor_csvs_recursive(tmp_path):
    nested = tmp_path / "sub" / "S02R01.csv"
    nested.parent.mkdir()
    pd.DataFrame(columns=["Time_ms", "ankleL_acc_x", "fog"]).to_csv(nested, index=False)
    selected, skipped = batch.discover_sensor_csvs(tmp_path, recursive=True)
    assert selected == [nested.resolve()]
    assert not skipped


def test_batch_requires_full_subject_count_by_default(monkeypatch, tmp_path):
    csv_path = tmp_path / "S01R01.csv"
    pd.DataFrame(columns=["Time_ms", "AnkleL_Acc_Forward_mg"]).to_csv(csv_path, index=False)
    fake_manifest = pd.DataFrame({"Subject_ID": ["S01"], "Window_ID": [0], "Binary_Label": [0], "Recording_ID": ["S01R01"], "Segment_ID": [0]})
    monkeypatch.setattr(batch, "prepare_csv_files", lambda *a, **k: ({}, fake_manifest, {}))
    with pytest.raises(ValueError, match="1/22 subjects"):
        batch.run_batch(tmp_path, tmp_path / "out", recursive=False)


def test_batch_preserves_activity_unknown_masks_and_fog_labels(tmp_path):
    import numpy as np
    from fogstar_hybrid import CHANNELS

    fs = 60.0
    n = 480
    t = np.arange(n) / fs
    data = {"Time_ms": t * 1000.0}
    for i, channel in enumerate(CHANNELS):
        data[channel] = 0.2 * np.sin(2 * np.pi * (1.0 + i * 0.05) * t)
    data["fog"] = ((t >= 3.0) & (t < 5.0)).astype(int)
    data["activity"] = np.ones(n, dtype=int)
    data["activity"][:120] = 0
    data["activity"][180:300] = 0
    data["subjectID"] = 1
    data["sessionID"] = 1
    data["taskID"] = 1
    source = tmp_path / "S01R01.csv"
    pd.DataFrame(data).to_csv(source, index=False)

    output_prefix = tmp_path / "prepared" / "hybrid"
    batch.run_batch(
        tmp_path,
        output_prefix,
        recursive=False,
        allow_partial_subjects=True,
        expected_subjects=1,
    )
    saved = np.load(output_prefix.with_suffix(".npz"), allow_pickle=False)
    assert saved["X_activity"].shape[1:] == (120, 12)
    assert "activity_supervision_mask" in saved.files
    assert "activity_zero_count" in saved.files
    assert "activity_unknown_count" in saved.files
    assert np.any(saved["y"] == 1)
    assert np.any(saved["y"] == 0)
    unknown = saved["activity_coverage"] == 0
    assert unknown.any()
    assert np.all(saved["activity_supervision_mask"][unknown] == 0)
    assert np.all(saved["activity_target"][unknown].sum(axis=1) == 0)
