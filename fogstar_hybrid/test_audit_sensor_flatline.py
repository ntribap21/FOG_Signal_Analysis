from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

import audit_sensor_flatline as asf


def _make_recording(values: dict[str, np.ndarray], n: int = 120) -> asf.RawRecording:
    time_s = np.arange(n) / 60.0
    return asf.RawRecording(
        path=Path("S01R01.csv"),
        recording_id="S01R01",
        subject_id="S01",
        frame=pd.DataFrame({"Timestamp_S": time_s}),
        time_s=time_s,
        timestamp_col="Timestamp_S",
        timestamp_unit="s",
        values=values,
        session_col=None,
        task_col=None,
        groups=[np.arange(n, dtype=int)],
    )


def test_flatline_audit_separates_a0_a3_review_and_a2_failure():
    n = 120
    rng = np.random.default_rng(42)
    base_values = {
        "AnkleL_Acc_Forward": rng.normal(0.0, 0.2, n),
        "AnkleL_Acc_Vertical": rng.normal(1.0, 0.2, n),
        "AnkleL_Acc_Lateral": rng.normal(0.0, 0.2, n),
        "AnkleL_Gyro_Forward": rng.normal(0.0, 15.0, n),
        "AnkleL_Gyro_Vertical": rng.normal(0.0, 15.0, n),
        "AnkleL_Gyro_Lateral": rng.normal(0.0, 15.0, n),
        "AnkleR_Acc_Forward": rng.normal(0.0, 0.2, n),
        "AnkleR_Acc_Vertical": rng.normal(1.0, 0.2, n),
        "AnkleR_Acc_Lateral": rng.normal(0.0, 0.2, n),
        "AnkleR_Gyro_Forward": rng.normal(0.0, 15.0, n),
        "AnkleR_Gyro_Vertical": rng.normal(0.0, 15.0, n),
        "AnkleR_Gyro_Lateral": rng.normal(0.0, 15.0, n),
    }

    # 1. Bilateral motion -> A0_NORMAL
    res_a0 = asf.classify_sensor_window(
        _make_recording(base_values, n), np.arange(n, dtype=int), min_constant_samples=30
    )
    assert res_a0["sensor_status"] == "A0_NORMAL"
    assert res_a0["sensor_usable_primary"] is True

    # 2. Unilateral stillness while contralateral moves -> ambiguous -> A3_REVIEW (unresolved)
    vals_a3 = {k: v.copy() for k, v in base_values.items()}
    vals_a3["AnkleL_Acc_Forward"][:] = 0.0
    vals_a3["AnkleL_Acc_Vertical"][:] = 1.0
    vals_a3["AnkleL_Acc_Lateral"][:] = 0.0
    vals_a3["AnkleL_Gyro_Forward"][:] = 0.0
    vals_a3["AnkleL_Gyro_Vertical"][:] = 0.0
    vals_a3["AnkleL_Gyro_Lateral"][:] = 0.0
    res_a3 = asf.classify_sensor_window(
        _make_recording(vals_a3, n), np.arange(n, dtype=int), min_constant_samples=30
    )
    assert res_a3["sensor_status"] == "A3_REVIEW"
    assert res_a3["sensor_status_resolved"] is False
    assert res_a3["sensor_usable_primary"] is None

    # 3. Zero-filled accelerometer triad on one side -> confirmed hardware failure -> A2_SENSOR_FAILURE
    vals_a2 = {k: v.copy() for k, v in base_values.items()}
    vals_a2["AnkleR_Acc_Forward"][:] = 0.0
    vals_a2["AnkleR_Acc_Vertical"][:] = 0.0
    vals_a2["AnkleR_Acc_Lateral"][:] = 0.0
    res_a2 = asf.classify_sensor_window(
        _make_recording(vals_a2, n), np.arange(n, dtype=int), min_constant_samples=30
    )
    assert res_a2["sensor_status"] == "A2_SENSOR_FAILURE"
    assert res_a2["sensor_status_resolved"] is True
    assert res_a2["sensor_usable_primary"] is False