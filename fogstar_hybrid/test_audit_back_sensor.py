from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

import audit_back_sensor as abs_mod


def _write_back_csv(path, *, with_gap: bool = False, with_flatline: bool = False, drop_col: str | None = None):
    n = 180  # 3.0 s at 60 Hz
    rng = np.random.default_rng(123)
    time_s = np.arange(n, dtype=float) / 60.0
    if with_gap:
        time_s[90:] += 0.25

    df = pd.DataFrame({
        "subjectID": [1] * n,
        "sessionID": [1] * n,
        "taskID": [1] * n,
        "timestamp": time_s,
        "back_acc_x": rng.normal(0.0, 0.15, n),
        "back_acc_y": rng.normal(1.0, 0.15, n),
        "back_acc_z": rng.normal(0.0, 0.15, n),
        "back_gyro_x": rng.normal(0.0, 10.0, n),
        "back_gyro_y": rng.normal(0.0, 10.0, n),
        "back_gyro_z": rng.normal(0.0, 10.0, n),
        "fog": np.zeros(n, dtype=int),
        "activity": np.ones(n, dtype=int),
    })
    if with_flatline:
        df.loc[10:74, "back_acc_x"] = 0.0123

    if drop_col and drop_col in df.columns:
        df = df.drop(columns=[drop_col])

    df.to_csv(path, index=False)


def test_audit_back_sensor_pass_and_review_cases(tmp_path, monkeypatch):
    in_dir = tmp_path / "raw_csvs"
    in_dir.mkdir()
    _write_back_csv(in_dir / "S01R02.csv", with_gap=False, with_flatline=False)
    _write_back_csv(in_dir / "S01R01.csv", with_gap=True, with_flatline=True)

    out_dir = tmp_path / "audit_out"
    monkeypatch.setattr(sys, "argv", [
        "audit_back_sensor.py",
        "--input-dir", str(in_dir),
        "--output-dir", str(out_dir),
        "--gap-threshold-sec", "0.10",
        "--flatline-run-samples", "60",
    ])
    rc = abs_mod.main()
    assert rc in (0, None)

    rec_df = pd.read_csv(out_dir / "back_sensor_recording_audit.csv")
    issues_df = pd.read_csv(out_dir / "back_sensor_audit_issues.csv")

    assert len(rec_df) == 2
    status_map = {Path(str(r)).stem: s for r, s in zip(rec_df["recording"], rec_df["status"])}
    assert status_map["S01R02"] == "PASS_BASIC_SCHEMA"
    assert status_map["S01R01"] == "REVIEW_SIGNAL_QUALITY"

    issue_types = set(issues_df["issue"].tolist())
    assert "TIMESTAMP_GAPS" in issue_types
    assert "LONG_EXACT_CONSTANT_RUN_REVIEW" in issue_types


def test_audit_back_sensor_flags_missing_back_channel(tmp_path, monkeypatch):
    in_dir = tmp_path / "bad_csvs"
    in_dir.mkdir()
    _write_back_csv(in_dir / "S02R01.csv", drop_col="back_gyro_z")

    out_dir = tmp_path / "audit_bad_out"
    monkeypatch.setattr(sys, "argv", [
        "audit_back_sensor.py",
        "--input-dir", str(in_dir),
        "--output-dir", str(out_dir),
    ])
    rc = abs_mod.main()
    assert rc in (0, None)

    rec_df = pd.read_csv(out_dir / "back_sensor_recording_audit.csv")
    assert len(rec_df) == 1
    assert rec_df.loc[0, "status"] == "FAIL_MISSING_CHANNELS"
    assert "back_gyro_z" in str(rec_df.loc[0, "missing_back_channels"])
