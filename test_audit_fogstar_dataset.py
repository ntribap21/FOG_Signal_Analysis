from pathlib import Path
import numpy as np
import pandas as pd

from audit_fogstar_dataset import audit_one_file, discover_csv_files, build_subject_summary
from fogstar_hybrid import CHANNELS


def _make_recording():
    fs = 60.0
    n = 600
    t = np.arange(n) / fs
    frame = {"Time_ms": t * 1000.0}
    axis_names = {"x": "Forward", "y": "Vertical", "z": "Lateral"}
    position_names = {"ankleL": "AnkleL", "ankleR": "AnkleR"}
    modality_names = {"acc": "Acc", "gyro": "Gyro"}
    for i, channel in enumerate(CHANNELS):
        position, modality, axis = channel.split("_")
        col = f"{position_names[position]}_{modality_names[modality]}_{axis_names[axis]}_mg"
        # Canonical signal values are multiplied by 1000 in this derivative.
        frame[col] = (0.3 * np.sin(2 * np.pi * (1 + i * 0.1) * t)) * 1000
    frame["Label"] = np.where((t >= 2) & (t < 3), 2, 1)
    frame["fog_severity"] = np.where(frame["Label"] == 2, 3, 0)
    frame["activity"] = np.where(t < 4, 1, 6)
    frame["subjectID"] = 1
    frame["taskID"] = 1
    return pd.DataFrame(frame)


def test_audit_reports_normalized_units_and_label_summary(tmp_path):
    path = tmp_path / "S01R01.csv"
    _make_recording().to_csv(path, index=False)
    records, channels, warnings, summary = audit_one_file(path, 60.0, 0.10)

    assert len(records) == 1
    assert records[0]["Subject_ID"] == "S01"
    assert records[0]["FOG_Samples"] == 60
    channels = pd.DataFrame(channels)
    assert len(channels) == 12
    assert set(channels["Scale_Factor"].unique()) == {0.001}
    assert set(channels["Output_Unit"].unique()) == {"g", "deg/s"}
    assert summary["n_rows"] == 600
    assert warnings == []


def test_discover_csv_files_from_directory(tmp_path):
    (tmp_path / "S01R01.csv").write_text("x\n1\n", encoding="utf-8")
    (tmp_path / "S01R02.csv").write_text("x\n2\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")
    found = discover_csv_files([str(tmp_path)])
    assert [p.name for p in found] == ["S01R01.csv", "S01R02.csv"]


def test_subject_summary_aggregates_gap_counts():
    frame = pd.DataFrame([
        {"Subject_ID": "S01", "Recording_ID": "R1", "N_Samples": 10, "Duration_S": 1.0,
         "FOG_Samples": 2, "NonFOG_Samples": 8, "Gaps_GT_0.10s": 1, "Status": "WARN"},
        {"Subject_ID": "S01", "Recording_ID": "R2", "N_Samples": 20, "Duration_S": 2.0,
         "FOG_Samples": 5, "NonFOG_Samples": 15, "Gaps_GT_0.10s": 2, "Status": "PASS"},
    ])
    out = build_subject_summary(frame)
    assert out.loc[0, "N_Recordings"] == 2
    assert out.loc[0, "N_Gaps_Over_Threshold"] == 3
    assert np.isclose(out.loc[0, "FOG_Ratio"], 7 / 30)


def test_activity_zero_is_unknown_not_invalid_and_is_split_by_fog(tmp_path):
    frame = _make_recording()
    frame.loc[frame.index[:20], "activity"] = 0
    # First 10 unknown Activity samples are Non-FOG; next 10 overlap with FOG.
    frame.loc[frame.index[120:130], "activity"] = 0
    path = tmp_path / "S01R01.csv"
    frame.to_csv(path, index=False)
    records, channels, warnings, summary = audit_one_file(path, 60.0, 0.10)

    assert records[0]["Activity_Unknown_Code0"] == 30
    assert records[0]["Activity_Unknown_Code0_FOG"] == 10
    assert records[0]["Activity_Unknown_Code0_NonFOG"] == 20
    assert records[0]["Invalid_Activity_Labels"] == 0
    assert records[0]["Status"] == "PASS"
    assert warnings == []
    assert summary["activity_unknown_code0_samples"] == 30


def test_audit_summary_reports_activity_zero_inside_fog_and_nonfog(tmp_path):
    import json
    from audit_fogstar_dataset import run_audit

    frame = _make_recording()
    frame.loc[0:9, "activity"] = 0  # Non-FOG
    frame.loc[120:129, "activity"] = 0  # FOG (FOG interval is 2s..3s)
    source = tmp_path / "S01R01.csv"
    frame.to_csv(source, index=False)
    prefix = tmp_path / "audit" / "fogstar"
    summary = run_audit([str(source)], str(prefix), recursive=False)

    assert summary["n_activity_unknown_code0_samples"] == 20
    assert summary["n_activity_unknown_code0_fog_samples"] == 10
    assert summary["n_activity_unknown_code0_nonfog_samples"] == 10
    assert summary["n_recording_groups_with_warnings"] == 0
    saved = json.loads(Path(str(prefix) + "_summary.json").read_text(encoding="utf-8"))
    assert saved["n_activity_unknown_code0_fog_samples"] == 10
