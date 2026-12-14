"""Build a frozen sensor-quality mask for the FoG-STAR 944-feature dataset.

Detects recording-level Sample-and-Hold runs (bit-for-bit constant for >= N
consecutive samples on >= K channels of one ankle unit) and Zero-fill runs
(||Acc|| < threshold for >= N consecutive samples). Does not alter or delete
source windows or raw samples. A2 and unresolved A3 windows receive mask=False.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

MASK_BUILDER_VERSION = "sensor-valid-mask-0.3.0"
FS_HZ = 60.0
WINDOW_SAMPLES = 120

CANONICAL_CHANNELS_2POS = [
    "ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z",
    "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z",
    "ankleR_acc_x", "ankleR_acc_y", "ankleR_acc_z",
    "ankleR_gyro_x", "ankleR_gyro_y", "ankleR_gyro_z",
]
CANONICAL_CHANNELS_3POS = CANONICAL_CHANNELS_2POS + [
    "back_acc_x", "back_acc_y", "back_acc_z",
    "back_gyro_x", "back_gyro_y", "back_gyro_z",
]
CANONICAL_CHANNELS = CANONICAL_CHANNELS_2POS
CHANNEL_ALIASES: dict[str, list[str]] = {
    "ankleL_acc_x": ["ankleL_acc_x", "AnkleL_Acc_Forward_mg", "AnkleL_Acc_Forward_g", "AnkleL_Acc_X"],
    "ankleL_acc_y": ["ankleL_acc_y", "AnkleL_Acc_Vertical_mg", "AnkleL_Acc_Vertical_g", "AnkleL_Acc_Y"],
    "ankleL_acc_z": ["ankleL_acc_z", "AnkleL_Acc_Lateral_mg", "AnkleL_Acc_Lateral_g", "AnkleL_Acc_Z"],
    "ankleL_gyro_x": ["ankleL_gyro_x", "AnkleL_Gyro_Forward_mg", "AnkleL_Gyro_Forward_deg_s", "AnkleL_Gyro_Forward_dps", "AnkleL_Gyro_X"],
    "ankleL_gyro_y": ["ankleL_gyro_y", "AnkleL_Gyro_Vertical_mg", "AnkleL_Gyro_Vertical_deg_s", "AnkleL_Gyro_Vertical_dps", "AnkleL_Gyro_Y"],
    "ankleL_gyro_z": ["ankleL_gyro_z", "AnkleL_Gyro_Lateral_mg", "AnkleL_Gyro_Lateral_deg_s", "AnkleL_Gyro_Lateral_dps", "AnkleL_Gyro_Z"],
    "ankleR_acc_x": ["ankleR_acc_x", "AnkleR_Acc_Forward_mg", "AnkleR_Acc_Forward_g", "AnkleR_Acc_X"],
    "ankleR_acc_y": ["ankleR_acc_y", "AnkleR_Acc_Vertical_mg", "AnkleR_Acc_Vertical_g", "AnkleR_Acc_Y"],
    "ankleR_acc_z": ["ankleR_acc_z", "AnkleR_Acc_Lateral_mg", "AnkleR_Acc_Lateral_g", "AnkleR_Acc_Z"],
    "ankleR_gyro_x": ["ankleR_gyro_x", "AnkleR_Gyro_Forward_mg", "AnkleR_Gyro_Forward_deg_s", "AnkleR_Gyro_Forward_dps", "AnkleR_Gyro_X"],
    "ankleR_gyro_y": ["ankleR_gyro_y", "AnkleR_Gyro_Vertical_mg", "AnkleR_Gyro_Vertical_deg_s", "AnkleR_Gyro_Vertical_dps", "AnkleR_Gyro_Y"],
    "ankleR_gyro_z": ["ankleR_gyro_z", "AnkleR_Gyro_Lateral_mg", "AnkleR_Gyro_Lateral_deg_s", "AnkleR_Gyro_Lateral_dps", "AnkleR_Gyro_Z"],
    "back_acc_x": ["back_acc_x", "Back_Acc_Forward_mg", "Back_Acc_Forward_g", "Back_Acc_X", "Trunk_Acc_Forward_mg"],
    "back_acc_y": ["back_acc_y", "Back_Acc_Vertical_mg", "Back_Acc_Vertical_g", "Back_Acc_Y", "Trunk_Acc_Vertical_mg"],
    "back_acc_z": ["back_acc_z", "Back_Acc_Lateral_mg", "Back_Acc_Lateral_g", "Back_Acc_Z", "Trunk_Acc_Lateral_mg"],
    "back_gyro_x": ["back_gyro_x", "Back_Gyro_Forward_mg", "Back_Gyro_Forward_deg_s", "Back_Gyro_Forward_dps", "Back_Gyro_X"],
    "back_gyro_y": ["back_gyro_y", "Back_Gyro_Vertical_mg", "Back_Gyro_Vertical_deg_s", "Back_Gyro_Vertical_dps", "Back_Gyro_Y"],
    "back_gyro_z": ["back_gyro_z", "Back_Gyro_Lateral_mg", "Back_Gyro_Lateral_deg_s", "Back_Gyro_Lateral_dps", "Back_Gyro_Z"],
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def find_col(columns: list[str], candidates: list[str]) -> str | None:
    lookup = {str(c).lower(): str(c) for c in columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


def parse_timestamps_sec(df: pd.DataFrame) -> np.ndarray:
    col = find_col(list(df.columns), ["timestamp_s", "time_s", "timestamp_ms", "time_ms", "timestamp", "time", "Time_ms"])
    if col is None:
        raise ValueError("Raw CSV is missing a timestamp column.")
    values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    if col.lower().endswith("_ms"):
        return values / 1000.0
    if col.lower().endswith("_s"):
        return values
    finite = values[np.isfinite(values)]
    diffs = np.diff(finite)
    positive = diffs[diffs > 0]
    med = float(np.median(positive)) if positive.size else np.nan
    if np.isfinite(med) and med > 1.0:
        return values / 1000.0
    return values


def discover_raw_csvs(raw_dir: Path, recursive: bool) -> dict[str, Path]:
    pattern = "**/*.csv" if recursive else "*.csv"
    found: dict[str, Path] = {}
    duplicates: dict[str, list[str]] = {}
    for path in sorted(raw_dir.glob(pattern)):
        if re.fullmatch(r"S\d+R\d+", path.stem, flags=re.IGNORECASE):
            key = path.stem.upper()
            if key in found:
                duplicates.setdefault(key, [str(found[key])]).append(str(path.resolve()))
            else:
                found[key] = path.resolve()
    if duplicates:
        raise ValueError(f"Duplicate raw recording IDs found: {duplicates}")
    if not found:
        raise FileNotFoundError(f"No SxxRxx CSV files found in {raw_dir}")
    return found


def load_raw(path: Path, sensor_mode: str = "2pos") -> dict[str, Any]:
    channels = CANONICAL_CHANNELS_3POS if sensor_mode == "3pos" else CANONICAL_CHANNELS_2POS
    df = pd.read_csv(path, low_memory=False)
    ts = parse_timestamps_sec(df)
    if len(ts) != len(df) or not np.isfinite(ts).all():
        raise ValueError(f"{path.name}: timestamps contain NaN/Inf or length mismatch")
    if np.any(np.diff(ts) <= 0):
        raise ValueError(f"{path.name}: timestamps must be strictly increasing (no duplicates/out-of-order rows)")
    data = np.full((len(df), len(channels)), np.nan, dtype=np.float64)
    cols = list(df.columns)
    for j, channel in enumerate(channels):
        source = find_col(cols, CHANNEL_ALIASES[channel])
        if source is None:
            raise ValueError(f"{path.name}: missing required sensor channel {channel}")
        # This derivative family stores both Acc and Gyro in milli-scale columns.
        scale = 0.001 if source.lower().endswith("_mg") else 1.0
        data[:, j] = pd.to_numeric(df[source], errors="coerce").to_numpy(dtype=np.float64) * scale
    task_col = find_col(cols, ["taskID", "Task_ID", "task_id"])
    sess_col = find_col(cols, ["sessionID", "Session_ID", "session_id"])
    task = pd.to_numeric(df[task_col], errors="coerce").fillna(-1).astype(int).to_numpy() if task_col else np.full(len(df), -1, int)
    session = pd.to_numeric(df[sess_col], errors="coerce").fillna(-1).astype(int).to_numpy() if sess_col else np.full(len(df), -1, int)
    return {"recording_id": path.stem.upper(), "ts_s": ts, "data": data, "task_id": task, "session_id": session}


def contiguous_groups(raw: dict[str, Any], fs_hz: float) -> list[np.ndarray]:
    ts, task, sess = raw["ts_s"], raw["task_id"], raw["session_id"]
    dt = np.diff(ts)
    # Split at task/session boundaries and at timestamp gaps >1.5 nominal samples.
    cuts = np.where((dt > 1.5 / fs_hz) | (task[1:] != task[:-1]) | (sess[1:] != sess[:-1]))[0] + 1
    return [x for x in np.split(np.arange(len(ts)), cuts) if len(x)]


def true_runs(mask: np.ndarray, offset: int = 0) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if not mask.size:
        return []
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s + offset), int(e + offset)) for s, e in zip(starts, ends)]

def simultaneous_multimodal_lock(
    events: list[dict[str, Any]],
    side: str,
    start_s: float,
    end_s: float,
    min_stuck_channels: int,
    min_overlap_samples: int,
    fs_hz: float,
) -> tuple[bool, int, int, int]:
    """
    Detect simultaneous Sample-and-Hold across multiple channels
    belonging to the same sensor unit.

    Returns:
        is_locked:
            True if >= min_stuck_channels, covering both Acc and Gyro,
            overlap for >= min_overlap_samples.
        n_observed_channels:
            Number of distinct affected channels overlapping the window.
        max_simultaneous_channels:
            Maximum number of channels locked at the same sample.
        max_overlap_samples:
            Longest continuous qualifying overlap.
    """
    if side not in {"L", "R", "B"}:
        raise ValueError(f"Invalid sensor side: {side}")

    if end_s <= start_s:
        raise ValueError("end_s must be greater than start_s")

    intervals = []

    for event in events:
        if event.get("event_type") != "SAMPLE_AND_HOLD":
            continue

        if event.get("side") != side:
            continue

        channel = str(event["channel"]).lower()

        if "_acc_" in channel:
            modality = "ACC"
        elif "_gyro_" in channel:
            modality = "GYRO"
        else:
            continue

        event_start = max(float(event["start_s"]), start_s)
        event_end = min(float(event["end_s_exclusive"]), end_s)

        if event_end <= event_start:
            continue

        intervals.append({
            "channel": channel,
            "modality": modality,
            "start": event_start,
            "end": event_end,
        })

    if not intervals:
        return False, 0, 0, 0

    channels = sorted({x["channel"] for x in intervals})
    channel_index = {name: i for i, name in enumerate(channels)}

    n_samples = max(
        1,
        int(np.ceil((end_s - start_s) * fs_hz - 1e-9))
    )

    sample_times = start_s + np.arange(n_samples) / fs_hz
    active = np.zeros((n_samples, len(channels)), dtype=bool)

    for item in intervals:
        j = channel_index[item["channel"]]
        active[:, j] |= (
            (sample_times >= item["start"])
            & (sample_times < item["end"])
        )

    acc_indices = [
        j for j, name in enumerate(channels)
        if "_acc_" in name
    ]

    gyro_indices = [
        j for j, name in enumerate(channels)
        if "_gyro_" in name
    ]

    channel_count = active.sum(axis=1)

    has_acc = (
        active[:, acc_indices].any(axis=1)
        if acc_indices else np.zeros(n_samples, dtype=bool)
    )

    has_gyro = (
        active[:, gyro_indices].any(axis=1)
        if gyro_indices else np.zeros(n_samples, dtype=bool)
    )

    qualifying = (
        (channel_count >= min_stuck_channels)
        & has_acc
        & has_gyro
    )

    runs = true_runs(qualifying)
    max_overlap_samples = max(
        (end - start for start, end in runs),
        default=0
    )

    return (
        max_overlap_samples >= min_overlap_samples,
        len(channels),
        int(channel_count.max(initial=0)),
        int(max_overlap_samples),
    )


def detect_recording_events(raw: dict[str, Any], stuck_samples: int, zero_samples: int,
                            zero_acc_threshold: float, fs_hz: float,
                            sensor_mode: str = "2pos") -> list[dict[str, Any]]:
    """Detect qualifying runs globally per contiguous Task/Session/time segment."""
    channels = CANONICAL_CHANNELS_3POS if sensor_mode == "3pos" else CANONICAL_CHANNELS_2POS
    zero_units = (("L", (0, 1, 2)), ("R", (6, 7, 8)), ("B", (12, 13, 14))) if sensor_mode == "3pos" else (("L", (0, 1, 2)), ("R", (6, 7, 8)))
    events: list[dict[str, Any]] = []
    data, ts = raw["data"], raw["ts_s"]
    for indices in contiguous_groups(raw, fs_hz):
        if not len(indices):
            continue
        base = int(indices[0])
        block = data[indices]
        task_id = int(raw["task_id"][base])
        session_id = int(raw["session_id"][base])
        for ch in range(len(channels)):
            x = block[:, ch]
            equal = np.zeros(len(x), dtype=bool)
            if len(x) > 1:
                equal[1:] = np.isfinite(x[1:]) & np.isfinite(x[:-1]) & (x[1:] == x[:-1])
            # A run of N equal adjacent transitions contains N+1 samples.
            for s, e in true_runs(equal):
                run_start = s - 1
                run_end = e
                if run_end - run_start >= stuck_samples:
                    side_tag = "L" if ch < 6 else ("R" if ch < 12 else "B")
                    events.append({"recording_id": raw["recording_id"], "event_type": "SAMPLE_AND_HOLD",
                                   "channel": channels[ch], "side": side_tag,
                                   "start_s": float(ts[indices[run_start]]), "end_s_exclusive": float(ts[indices[run_end - 1]] + 1.0 / fs_hz),
                                   "n_samples": int(run_end - run_start), "task_id": task_id, "session_id": session_id})
        for side, acc_cols in zero_units:
            unit_name = f"Ankle{side}" if side in ("L", "R") else "Back"
            acc = block[:, acc_cols]
            mag = np.linalg.norm(acc, axis=1)
            low = np.isfinite(mag) & (mag < zero_acc_threshold)
            for s, e in true_runs(low):
                if e - s >= zero_samples:
                    events.append({"recording_id": raw["recording_id"], "event_type": "ZERO_FILL",
                                   "channel": f"{unit_name}_Acc_Vector", "side": side,
                                   "start_s": float(ts[indices[s]]), "end_s_exclusive": float(ts[indices[e - 1]] + 1.0 / fs_hz),
                                   "n_samples": int(e - s), "task_id": task_id, "session_id": session_id})
    return events


def validate_npz_alignment(prep: Any, feat: Any, sensor_mode: str = "2pos") -> tuple[int, dict[str, np.ndarray]]:
    expected_f = 1434 if sensor_mode == "3pos" else 944
    required_feat = ["X_features", "subject_id", "recording_id", "task_id", "session_id", "segment_id", "y"]
    missing = [k for k in required_feat if k not in feat]
    if missing:
        raise KeyError(f"Feature NPZ missing required arrays: {missing}")
    x = feat["X_features"]
    if x.ndim != 2 or x.shape[1] != expected_f:
        raise ValueError(f"Expected X_features shape (N, {expected_f}), got {x.shape}")
    n = x.shape[0]
    if n != 5326:
        raise ValueError(f"Expected 5,326 windows for this FoG-STAR v3 checkpoint, got {n}")
    aliases = {
        "subject_id": ["subject_id", "Subject_ID"], "recording_id": ["recording_id", "Recording_ID"],
        "task_id": ["task_id", "Task_ID"], "session_id": ["session_id", "Session_ID"],
        "window_start_s": ["window_start_s", "Window_Start_s"],
        "window_end_s_exclusive": ["window_end_s_exclusive", "window_end_s", "Window_End_s_exclusive"],
        "segment_id": ["segment_id", "Segment_ID"], "y": ["y", "y_fog", "binary_label"],
    }
    arrays: dict[str, np.ndarray] = {}
    for canonical, names in aliases.items():
        fkey = next((k for k in names if k in feat), None)
        pkey = next((k for k in names if k in prep), None)
        if canonical in {"subject_id", "recording_id", "task_id", "session_id", "segment_id", "window_start_s"} and fkey is None:
            raise KeyError(f"Feature NPZ missing alignment key {canonical}; tried {names}")
        if fkey is not None:
            arr = np.asarray(feat[fkey])
        elif canonical == "window_end_s_exclusive" and "window_start_s" in arrays:
            arr = arrays["window_start_s"] + 2.0
        else:
            arr = None
        if arr is not None:
            if arr.shape[0] != n:
                raise ValueError(f"Feature metadata {canonical} length {arr.shape[0]} != {n}")
            arrays[canonical] = arr
        if pkey is not None and canonical in arrays:
            parr = np.asarray(prep[pkey])
            if parr.shape[0] != n:
                raise ValueError(f"Prep metadata {canonical} length {parr.shape[0]} != feature N={n}")
            a, b = arrays[canonical], parr
            if a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
                equal = np.allclose(a.astype(float), b.astype(float), rtol=0, atol=1e-6, equal_nan=True)
            else:
                equal = np.array_equal(a.astype(str), b.astype(str))
            if not equal:
                raise ValueError(f"Prep/feature row-order mismatch detected in metadata key: {canonical}")
        elif pkey is None and canonical in {"subject_id", "recording_id", "task_id", "session_id", "segment_id", "window_start_s"}:
            raise KeyError(f"Prep NPZ missing required cross-check key {canonical}; tried {names}")
    if "window_end_s_exclusive" not in arrays:
        arrays["window_end_s_exclusive"] = arrays["window_start_s"].astype(float) + 2.0
    if "y" in arrays:
        y = arrays["y"].astype(int)
        if not np.isin(y, [0, 1]).all():
            raise ValueError("FOG target y must contain only binary 0/1")
        arrays["y"] = y
    else:
        arrays["y"] = np.asarray(feat["y"], dtype=int)
    if "segment_id" not in arrays:
        raise KeyError("Both prep and feature NPZ must expose segment_id for strict row-alignment validation")
    # Subject must agree with Sxx in Recording_ID.
    inferred = np.array([re.match(r"^(S\d+)", str(r).upper()).group(1) if re.match(r"^(S\d+)", str(r).upper()) else "" for r in arrays["recording_id"]])
    if np.any(inferred == "") or not np.array_equal(inferred, arrays["subject_id"].astype(str)):
        raise ValueError("subject_id does not consistently match recording_id (SxxRxx)")
    return n, arrays

def classify_window(
    raw: dict[str, Any],
    start: float,
    end: float,
    task_id: int,
    session_id: int,
    events: list[dict[str, Any]],
    min_raw_samples: int,
    nan_count: int,
    sensor_mode: str = "2pos",
    min_stuck_channels: int = 3,
    min_stuck_overlap_samples: int = 30,
    min_finite_fraction: float = 0.98,
    fs_hz: float = FS_HZ
) -> dict[str, Any]:

    if sensor_mode not in {"2pos", "3pos"}:
        raise ValueError(f"Invalid sensor_mode: {sensor_mode}")

    if end <= start:
        raise ValueError("Window end must be greater than start")

    ts = raw["ts_s"]
    data = raw["data"]

    if data.shape[1] != (18 if sensor_mode == "3pos" else 12):
        raise ValueError(
            f"Raw channel mismatch for {sensor_mode}: "
            f"expected {18 if sensor_mode == '3pos' else 12}, "
            f"got {data.shape[1]}"
        )

    # ---------------------------------------------------------
    # 1. Select raw samples belonging to this exact window
    # ---------------------------------------------------------
    idx = (ts >= start - 1e-5) & (ts < end - 1e-5)

    if task_id != -1:
        idx &= raw["task_id"] == task_id

    if session_id != -1:
        idx &= raw["session_id"] == session_id

    raw_seg = data[idx]
    matched_ts = ts[idx]
    n = len(raw_seg)

    # ---------------------------------------------------------
    # 2. Select recording-level events overlapping this window
    # ---------------------------------------------------------
    relevant = [
        e for e in events
        if e["recording_id"] == raw["recording_id"]
        and (task_id == -1 or e["task_id"] == task_id)
        and (session_id == -1 or e["session_id"] == session_id)
        and e["start_s"] < end
        and e["end_s_exclusive"] > start
    ]

    # ---------------------------------------------------------
    # 3. Classify one sensor position independently
    # ---------------------------------------------------------
    def classify_position(
        position: str,
        side: str,
        channel_start: int,
    ) -> dict[str, Any]:

        unit = raw_seg[:, channel_start:channel_start + 6]

        if unit.shape[1] != 6:
            return {
                "quality_class": "A3_UNCERTAIN",
                "valid": False,
                "failure_modes": ["MISSING_CHANNELS"],
                "finite_fraction": 0.0,
                "acc_mag_median": np.nan,
                "gyro_std_mean": np.nan,
                "stuck_channels": 0,
                "max_simultaneous_channels": 0,
                "max_stuck_overlap_samples": 0,
                "zero_fill": False,
                "sample_hold": False,
            }

        finite_fraction = (
            float(np.isfinite(unit).mean())
            if unit.size else 0.0
        )

        acc = unit[:, 0:3]
        gyro = unit[:, 3:6]

        # Use rows where all 3 axes are finite.
        acc_ok = np.isfinite(acc).all(axis=1)
        gyro_ok = np.isfinite(gyro).all(axis=1)

        if acc_ok.any():
            acc_mag = np.linalg.norm(acc[acc_ok], axis=1)
            acc_mag_median = float(np.median(acc_mag))
        else:
            acc_mag_median = np.nan

        if gyro_ok.any():
            gyro_std = np.std(gyro[gyro_ok], axis=0)
            gyro_std_mean = float(np.mean(gyro_std))
        else:
            gyro_std_mean = np.nan

        # Sample-and-Hold must satisfy simultaneous overlap.
        (
            sample_hold,
            stuck_channels,
            max_simultaneous,
            max_overlap,
        ) = simultaneous_multimodal_lock(
            events=relevant,
            side=side,
            start_s=start,
            end_s=end,
            min_stuck_channels=min_stuck_channels,
            min_overlap_samples=min_stuck_overlap_samples,
            fs_hz=fs_hz,
        )

        # Detect Zero-fill event for this sensor unit.
        zero_fill = any(
            e["event_type"] == "ZERO_FILL"
            and e["side"] == side
            for e in relevant
        )

        failure_modes = []

        if sample_hold:
            failure_modes.append("SAMPLE_AND_HOLD")

        if zero_fill:
            failure_modes.append("ZERO_FILL")

        # A2: confirmed failure evidence takes priority.
        if sample_hold or zero_fill:
            quality_class = "A2_SENSOR_FAILURE"

        # A3: insufficient or non-finite raw coverage.
        elif (
            n < min_raw_samples
            or finite_fraction < min_finite_fraction
        ):
            quality_class = "A3_UNCERTAIN"
            failure_modes.append("INSUFFICIENT_OR_NONFINITE_RAW")

        else:
            gravity_ok = (
                np.isfinite(acc_mag_median)
                and 0.75 <= acc_mag_median <= 1.25
            )

            gyro_still = (
                np.isfinite(gyro_std_mean)
                and gyro_std_mean < 0.5
            )

            if gravity_ok and gyro_still:
                quality_class = "A1_PHYSIOLOGICAL_STILLNESS"
            else:
                quality_class = "A0_NORMAL"

        valid = quality_class in {
            "A0_NORMAL",
            "A1_PHYSIOLOGICAL_STILLNESS",
        }

        return {
            "quality_class": quality_class,
            "valid": bool(valid),
            "failure_modes": failure_modes,
            "finite_fraction": finite_fraction,
            "acc_mag_median": acc_mag_median,
            "gyro_std_mean": gyro_std_mean,
            "stuck_channels": stuck_channels,
            "max_simultaneous_channels": max_simultaneous,
            "max_stuck_overlap_samples": max_overlap,
            "zero_fill": bool(zero_fill),
            "sample_hold": bool(sample_hold),
        }

    # ---------------------------------------------------------
    # 4. Independently classify AnkleL and AnkleR
    # ---------------------------------------------------------
    left = classify_position(
        position="AnkleL",
        side="L",
        channel_start=0,
    )

    right = classify_position(
        position="AnkleR",
        side="R",
        channel_start=6,
    )

    # ---------------------------------------------------------
    # 5. Independently classify Back in 3pos mode
    # ---------------------------------------------------------
    if sensor_mode == "3pos":
        back = classify_position(
            position="Back",
            side="B",
            channel_start=12,
        )
    else:
        back = {
            "quality_class": "NOT_APPLICABLE",
            "valid": False,
            "failure_modes": [],
            "finite_fraction": np.nan,
            "acc_mag_median": np.nan,
            "gyro_std_mean": np.nan,
            "stuck_channels": 0,
            "max_simultaneous_channels": 0,
            "max_stuck_overlap_samples": 0,
            "zero_fill": False,
            "sample_hold": False,
        }

    # ---------------------------------------------------------
    # 6. Aggregate quality classes
    # ---------------------------------------------------------
    def aggregate_quality(classes: list[str]) -> str:

        if "A2_SENSOR_FAILURE" in classes:
            return "A2_SENSOR_FAILURE"

        if "A3_UNCERTAIN" in classes:
            return "A3_UNCERTAIN"

        if all(
            x == "A1_PHYSIOLOGICAL_STILLNESS"
            for x in classes
        ):
            return "A1_PHYSIOLOGICAL_STILLNESS"

        return "A0_NORMAL"

    ankle_pair_quality = aggregate_quality([
        left["quality_class"],
        right["quality_class"],
    ])

    ankle_pair_valid = bool(
        left["valid"] and right["valid"]
    )

    if sensor_mode == "3pos":

        full_3pos_quality = aggregate_quality([
            left["quality_class"],
            right["quality_class"],
            back["quality_class"],
        ])

        full_3pos_valid = bool(
            ankle_pair_valid and back["valid"]
        )

        selected_quality = full_3pos_quality
        selected_valid = full_3pos_valid

        selected_positions = [left, right, back]

    else:

        full_3pos_quality = "NOT_APPLICABLE"
        full_3pos_valid = False

        selected_quality = ankle_pair_quality
        selected_valid = ankle_pair_valid

        selected_positions = [left, right]

    # ---------------------------------------------------------
    # 7. Aggregate failure information
    # ---------------------------------------------------------
    failure_parts = []

    position_names = ["AnkleL", "AnkleR"]

    if sensor_mode == "3pos":
        position_names.append("Back")

    for name, result in zip(position_names, selected_positions):

        if result["failure_modes"]:
            failure_parts.append(
                f"{name}:{'+'.join(result['failure_modes'])}"
            )

    failure_mode = (
        "|".join(failure_parts)
        if failure_parts else "NONE"
    )

    review_required = any(
        x["quality_class"] == "A3_UNCERTAIN"
        for x in selected_positions
    )

    selected_channels = (
        raw_seg[:, :18]
        if sensor_mode == "3pos"
        else raw_seg[:, :12]
    )

    raw_finite_fraction = (
        float(np.isfinite(selected_channels).mean())
        if selected_channels.size else 0.0
    )

    # ---------------------------------------------------------
    # 8. Return all fields required by main()
    # ---------------------------------------------------------
    return {
        # Primary validity: depends on sensor_mode.
        "sensor_valid_mask": bool(selected_valid),
        "sensor_quality_class": selected_quality,
        "sensor_review_required": bool(review_required),
        "failure_mode": failure_mode,

        # Individual positions.
        "ankleL_valid": bool(left["valid"]),
        "ankleR_valid": bool(right["valid"]),
        "back_valid": bool(back["valid"]),

        "ankleL_quality_class": left["quality_class"],
        "ankleR_quality_class": right["quality_class"],
        "back_quality_class": back["quality_class"],

        # Combined masks.
        "ankle_pair_valid": ankle_pair_valid,
        "ankle_pair_quality_class": ankle_pair_quality,
        "full_3pos_valid": full_3pos_valid,
        "full_3pos_quality_class": full_3pos_quality,

        # Sample-and-Hold.
        "left_stuck_channels": left["stuck_channels"],
        "right_stuck_channels": right["stuck_channels"],
        "back_stuck_channels": back["stuck_channels"],

        "left_max_simultaneous_stuck_channels":
            left["max_simultaneous_channels"],
        "right_max_simultaneous_stuck_channels":
            right["max_simultaneous_channels"],
        "back_max_simultaneous_stuck_channels":
            back["max_simultaneous_channels"],

        "left_max_stuck_overlap_samples":
            left["max_stuck_overlap_samples"],
        "right_max_stuck_overlap_samples":
            right["max_stuck_overlap_samples"],
        "back_max_stuck_overlap_samples":
            back["max_stuck_overlap_samples"],

        # Zero-fill.
        "left_zero_fill": left["zero_fill"],
        "right_zero_fill": right["zero_fill"],
        "back_zero_fill": back["zero_fill"],

        # Per-position finite coverage.
        "ankleL_finite_fraction": left["finite_fraction"],
        "ankleR_finite_fraction": right["finite_fraction"],
        "back_finite_fraction": back["finite_fraction"],

        # Signal statistics.
        "left_acc_mag_median_g": left["acc_mag_median"],
        "right_acc_mag_median_g": right["acc_mag_median"],
        "back_acc_mag_median_g": back["acc_mag_median"],

        "left_gyro_std_mean_dps": left["gyro_std_mean"],
        "right_gyro_std_mean_dps": right["gyro_std_mean"],
        "back_gyro_std_mean_dps": back["gyro_std_mean"],

        # Window metadata.
        "raw_samples_matched": int(n),
        "raw_finite_fraction": raw_finite_fraction,
        "feature_nan_count": int(nan_count),

        "raw_window_start_matched_s":
            float(matched_ts[0]) if n else np.nan,

        "raw_window_end_matched_s":
            float(matched_ts[-1]) if n else np.nan,
    }

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build frozen sensor_valid_mask for FoG-STAR features.")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--prep-npz", required=True)
    p.add_argument("--feature-npz", required=True)
    p.add_argument("--out-npz", required=True)
    p.add_argument("--out-report", required=True, help="Output prefix for CSV/JSON reports")
    p.add_argument("--stuck-samples", type=int, default=30)
    p.add_argument("--zero-fill-samples", type=int, default=30)
    p.add_argument("--min-stuck-channels", type=int, default=3)
    p.add_argument("--min-stuck-overlap-samples", type=int, default=30, help="Minimum simultaneous Sample-and-Hold overlap in samples",)
    p.add_argument("--min-finite-fraction", type=float, default=0.98, help="Minimum finite sensor coverage per sensor position",)
    p.add_argument("--zero-acc-threshold", type=float, default=0.05)
    p.add_argument("--min-raw-samples", type=int, default=108, help="Minimum raw samples per 2s window (default 90% of 120)")
    p.add_argument("--fs", type=float, default=FS_HZ)
    p.add_argument("--recursive", action="store_true")
    p.add_argument("--sensor-mode", choices=["2pos", "3pos"], default="2pos")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if min( args.stuck_samples, args.zero_fill_samples,
            args.min_stuck_channels, args.min_stuck_overlap_samples, args.min_raw_samples) < 1:
        raise ValueError("Sample/channel thresholds must be positive")

    if not 0 < args.min_finite_fraction <= 1:
        raise ValueError("min-finite-fraction must be in (0, 1]")

    if args.fs <= 0:
        raise ValueError("Sampling frequency must be positive")
    raw_dir, prep_path, feat_path = Path(args.raw_dir), Path(args.prep_npz), Path(args.feature_npz)
    out_npz, out_prefix = Path(args.out_npz), Path(args.out_report)
    if not raw_dir.is_dir() or not prep_path.is_file() or not feat_path.is_file():
        raise FileNotFoundError("raw-dir, prep-npz, and feature-npz must exist")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    with np.load(prep_path, allow_pickle=False) as prep, np.load(feat_path, allow_pickle=False) as feat:
        n, meta = validate_npz_alignment( prep, feat, sensor_mode=args.sensor_mode,)
        X = np.asarray(feat["X_features"])
        if not np.issubdtype(X.dtype, np.number):
            raise TypeError("X_features must be numeric")
        nan_per_window = np.isnan(X).sum(axis=1)
        inf_per_window = np.isinf(X).sum(axis=1)

        total_nan = int(nan_per_window.sum())
        total_inf = int(inf_per_window.sum())

        if total_inf > 0:
            raise ValueError(
                f"Feature matrix contains {total_inf} Inf values. "
                "Resolve feature extraction issues before building sensor masks."
            )
        raw_map = discover_raw_csvs(raw_dir, args.recursive)
        required_recs = sorted(set(str(x).upper() for x in meta["recording_id"]))
        missing = [r for r in required_recs if r not in raw_map]
        if missing:
            raise FileNotFoundError(f"Missing raw recordings: {missing}")
        raw_data = { r: load_raw( raw_map[r], sensor_mode=args.sensor_mode,) for r in required_recs}
        # Fail closed if a metadata dimension exists in NPZ but its raw CSV
        # counterpart is absent; otherwise task/session filtering could return
        # empty or incorrectly merged windows without an explicit error.
        for rec in required_recs:
            rec_rows = np.array([str(v).upper() == rec for v in meta["recording_id"]])
            raw = raw_data[rec]
            if np.any(meta["task_id"][rec_rows].astype(int) != -1) and np.all(raw["task_id"] == -1):
                raise ValueError(f"{rec}: NPZ has Task_ID values but raw CSV has no task column")
            if np.any(meta["session_id"][rec_rows].astype(int) != -1) and np.all(raw["session_id"] == -1):
                raise ValueError(f"{rec}: NPZ has Session_ID values but raw CSV has no session column")
        event_rows: list[dict[str, Any]] = []
        for r, raw in raw_data.items():
            event_rows.extend(
                detect_recording_events(
                    raw=raw,
                    stuck_samples=args.stuck_samples,
                    zero_samples=args.zero_fill_samples,
                    zero_acc_threshold=args.zero_acc_threshold,
                    fs_hz=args.fs,
                    sensor_mode=args.sensor_mode,
                )
            )
        event_df = pd.DataFrame(event_rows, columns=["recording_id", "event_type", "channel", "side", "start_s", "end_s_exclusive", "n_samples", "task_id", "session_id"])
        rows: list[dict[str, Any]] = []
        for i in range(n):
            rec = str(meta["recording_id"][i]).upper()

            result = classify_window(
                raw=raw_data[rec],
                start=float(meta["window_start_s"][i]),
                end=float(meta["window_end_s_exclusive"][i]),
                task_id=int(meta["task_id"][i]),
                session_id=int(meta["session_id"][i]),
                events=event_rows,
                min_raw_samples=args.min_raw_samples,
                nan_count=int(nan_per_window[i]),
                sensor_mode=args.sensor_mode,
                min_stuck_channels=args.min_stuck_channels,
                min_stuck_overlap_samples=args.min_stuck_overlap_samples,
                min_finite_fraction=args.min_finite_fraction,
                fs_hz=args.fs,
            )

            rows.append({
                "window_index": i,
                "subject_id": str(meta["subject_id"][i]),
                "recording_id": rec,
                "session_id": int(meta["session_id"][i]),
                "task_id": int(meta["task_id"][i]),
                "segment_id": str(meta["segment_id"][i]),
                "window_start_s": float(meta["window_start_s"][i]),
                "window_end_s_exclusive": float(
                    meta["window_end_s_exclusive"][i]
                ),
                "y_fog": int(meta["y"][i]),
                "feature_inf_count": int(inf_per_window[i]),
                **result,
            })
        df = pd.DataFrame(rows)
        valid = df["sensor_valid_mask"].to_numpy(dtype=bool)
        a2 = df["sensor_quality_class"].eq("A2_SENSOR_FAILURE").to_numpy()
        a3 = df["sensor_quality_class"].eq("A3_UNCERTAIN").to_numpy()
        a3_review = df["sensor_review_required"].to_numpy(dtype=bool)
        arrays = {k: feat[k] for k in feat.files}

        arrays.update({
            # Dataset mode
            "sensor_mode": np.array(args.sensor_mode),

            # Primary mask selected according to sensor mode
            "sensor_valid_mask": valid,

            # Independent position masks
            "ankleL_valid_mask":
                df["ankleL_valid"].to_numpy(dtype=bool),

            "ankleR_valid_mask":
                df["ankleR_valid"].to_numpy(dtype=bool),

            "back_valid_mask":
                df["back_valid"].to_numpy(dtype=bool),

            # Combined masks
            "ankle_pair_valid_mask":
                df["ankle_pair_valid"].to_numpy(dtype=bool),

            "full_3pos_valid_mask":
                df["full_3pos_valid"].to_numpy(dtype=bool),

            # Aggregate quality
            "sensor_quality_class":
                df["sensor_quality_class"].to_numpy(dtype="U32"),

            "sensor_failure_mode":
                df["failure_mode"].to_numpy(dtype="U256"),

            "sensor_review_required":
                df["sensor_review_required"].to_numpy(dtype=bool),

            # Per-position quality
            "ankleL_quality_class":
                df["ankleL_quality_class"].to_numpy(dtype="U32"),

            "ankleR_quality_class":
                df["ankleR_quality_class"].to_numpy(dtype="U32"),

            "back_quality_class":
                df["back_quality_class"].to_numpy(dtype="U32"),

            # Combined quality
            "ankle_pair_quality_class":
                df["ankle_pair_quality_class"].to_numpy(dtype="U32"),

            "full_3pos_quality_class":
                df["full_3pos_quality_class"].to_numpy(dtype="U32"),

            # Finite coverage
            "ankleL_finite_fraction":
                df["ankleL_finite_fraction"].to_numpy(dtype=np.float32),

            "ankleR_finite_fraction":
                df["ankleR_finite_fraction"].to_numpy(dtype=np.float32),

            "back_finite_fraction":
                df["back_finite_fraction"].to_numpy(dtype=np.float32),

            # Sample-and-Hold diagnostics
            "left_max_simultaneous_stuck_channels":
                df["left_max_simultaneous_stuck_channels"].to_numpy(dtype=np.int16),

            "right_max_simultaneous_stuck_channels":
                df["right_max_simultaneous_stuck_channels"].to_numpy(dtype=np.int16),

            "back_max_simultaneous_stuck_channels":
                df["back_max_simultaneous_stuck_channels"].to_numpy(dtype=np.int16),

            # Zero-fill diagnostics
            "left_zero_fill":
                df["left_zero_fill"].to_numpy(dtype=bool),

            "right_zero_fill":
                df["right_zero_fill"].to_numpy(dtype=bool),

            "back_zero_fill":
                df["back_zero_fill"].to_numpy(dtype=bool),
        })
        config = {
            "mask_builder_version": "sensor-valid-mask-0.3.0",
            "sensor_mode": args.sensor_mode,

            "source_feature_npz": str(feat_path.resolve()),
            "source_feature_sha256": sha256(feat_path),

            "source_prep_npz": str(prep_path.resolve()),
            "source_prep_sha256": sha256(prep_path),

            "stuck_samples_threshold": args.stuck_samples,
            "min_stuck_channels_per_unit": args.min_stuck_channels,
            "min_stuck_overlap_samples": args.min_stuck_overlap_samples,

            "zero_fill_samples_threshold": args.zero_fill_samples,
            "zero_acc_threshold_g": args.zero_acc_threshold,

            "min_raw_samples_per_window": args.min_raw_samples,
            "min_finite_fraction_per_position": args.min_finite_fraction,

            "sampling_frequency_hz": args.fs,

            "n_windows_total": n,
            "n_sensor_valid_windows": int(valid.sum()),
            "n_sensor_invalid_windows": int((~valid).sum()),

            "n_a2_windows": int(a2.sum()),
            "n_a3_windows": int(a3.sum()),
            "n_a3_review_windows": int(a3_review.sum()),

            "n_ankle_pair_valid_windows": int(
                df["ankle_pair_valid"].sum()
            ),

            "n_full_3pos_valid_windows": int(
                df["full_3pos_valid"].sum()
            ) if args.sensor_mode == "3pos" else 0,

            "policy": (
                "Keep all source windows. "
                "For 2pos, sensor_valid_mask means ankle_pair_valid. "
                "For 3pos, sensor_valid_mask means full_3pos_valid. "
                "A2 and A3 are excluded from primary model fitting. "
                "A1 physiological stillness remains sensor-valid. "
                "Back validity is assessed independently from ankle validity. "
                "A3 means unresolved sensor quality, not confirmed hardware failure."
            ),
        }
        arrays["sensor_mask_config_json"] = np.array(json.dumps(config, ensure_ascii=False))
        np.savez_compressed(out_npz, **arrays)

    win_csv = Path(f"{out_prefix}_windows.csv")
    subj_csv = Path(f"{out_prefix}_by_subject.csv")
    events_csv = Path(f"{out_prefix}_raw_failure_events.csv")
    summary_json = Path(f"{out_prefix}_summary.json")
    df.to_csv(win_csv, index=False, encoding="utf-8-sig")
    event_df.to_csv(events_csv, index=False, encoding="utf-8-sig")
    df["is_a2"] = df["sensor_quality_class"].eq(
    "A2_SENSOR_FAILURE")

    df["is_a3"] = df["sensor_quality_class"].eq(
        "A3_UNCERTAIN"
    )

    df["invalid_fog"] = (
        (~df["sensor_valid_mask"])
        & (df["y_fog"] == 1)
    )

    df["invalid_nonfog"] = (
        (~df["sensor_valid_mask"])
        & (df["y_fog"] == 0)
    )

    df["ankleL_invalid"] = ~df["ankleL_valid"]
    df["ankleR_invalid"] = ~df["ankleR_valid"]

    df["back_not_applicable"] = (
        df["back_quality_class"] == "NOT_APPLICABLE"
    )

    df["back_a2"] = (
        df["back_quality_class"] == "A2_SENSOR_FAILURE"
    )

    df["back_a3"] = (
        df["back_quality_class"] == "A3_UNCERTAIN"
    )

    df["back_invalid"] = (
        ~df["back_valid"]
        & ~df["back_not_applicable"]
    )

    df["full_3pos_invalid"] = (
        ~df["full_3pos_valid"]
        & (args.sensor_mode == "3pos")
    )
    subj = df.groupby(
        "subject_id",
        as_index=False,
    ).agg(
        n_windows=("window_index", "count"),

        n_fog_windows=("y_fog", "sum"),

        # Primary sensor mode
        n_sensor_valid=("sensor_valid_mask", "sum"),
        n_a2=("is_a2", "sum"),
        n_a3=("is_a3", "sum"),

        # FOG impact
        n_invalid_fog=("invalid_fog", "sum"),
        n_invalid_nonfog=("invalid_nonfog", "sum"),

        # Individual ankle
        n_ankleL_invalid=("ankleL_invalid", "sum"),
        n_ankleR_invalid=("ankleR_invalid", "sum"),

        # Back
        n_back_a2=("back_a2", "sum"),
        n_back_a3=("back_a3", "sum"),
        n_back_invalid=("back_invalid", "sum"),

        # Combined masks
        n_ankle_pair_valid=("ankle_pair_valid", "sum"),
        n_full_3pos_valid=("full_3pos_valid", "sum"),
        n_full_3pos_invalid=("full_3pos_invalid", "sum"),
    )
    subj.to_csv(subj_csv, index=False, encoding="utf-8-sig")
    position_quality_counts = {
        "AnkleL": {str(k): int(v) for k, v in df["ankleL_quality_class"].value_counts().items()},
        "AnkleR": {str(k): int(v) for k, v in df["ankleR_quality_class"].value_counts().items()},
        "Back": {str(k): int(v) for k, v in df["back_quality_class"].value_counts().items()},
    }
    summary = {
        **config,
        "frozen_npz_path": str(out_npz.resolve()),
        "frozen_npz_sha256": sha256(out_npz),
        "quality_class_counts": {str(k): int(v) for k, v in df["sensor_quality_class"].value_counts().items()},
        "position_quality_class_counts": position_quality_counts,
        "failure_mode_counts": {str(k): int(v) for k, v in df["failure_mode"].value_counts().items()},
        "n_back_a2_windows": int(df["back_a2"].sum()),
        "n_back_a3_windows": int(df["back_a3"].sum()),
        "n_back_invalid_windows": int(df["back_invalid"].sum()),
        "n_feature_nan_total": total_nan,
        "n_feature_inf_total": total_inf,
        "n_invalid_fog_windows": int(df["invalid_fog"].sum()),
        "n_invalid_nonfog_windows": int(df["invalid_nonfog"].sum()),
        "n_fog_windows_total": int(df["y_fog"].sum()),
        "n_nonfog_windows_total": int((df["y_fog"] == 0).sum()),
        "n_raw_failure_events": int(len(event_df)),
        "affected_subjects": subj[(subj["n_a2"] + subj["n_a3"]) > 0].to_dict(orient="records"),
        "outputs": {"frozen_npz": str(out_npz.resolve()), "windows_csv": str(win_csv.resolve()),
                    "by_subject_csv": str(subj_csv.resolve()), "raw_failure_events_csv": str(events_csv.resolve()),
                    "summary_json": str(summary_json.resolve())},
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
