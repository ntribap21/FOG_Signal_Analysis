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

MASK_BUILDER_VERSION = "sensor-valid-mask-0.2.1"
FS_HZ = 60.0
WINDOW_SAMPLES = 120

CANONICAL_CHANNELS = [
    "ankleL_acc_x", "ankleL_acc_y", "ankleL_acc_z",
    "ankleL_gyro_x", "ankleL_gyro_y", "ankleL_gyro_z",
    "ankleR_acc_x", "ankleR_acc_y", "ankleR_acc_z",
    "ankleR_gyro_x", "ankleR_gyro_y", "ankleR_gyro_z",
]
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


def load_raw(path: Path) -> dict[str, Any]:
    df = pd.read_csv(path, low_memory=False)
    ts = parse_timestamps_sec(df)
    if len(ts) != len(df) or not np.isfinite(ts).all():
        raise ValueError(f"{path.name}: timestamps contain NaN/Inf or length mismatch")
    if np.any(np.diff(ts) <= 0):
        raise ValueError(f"{path.name}: timestamps must be strictly increasing (no duplicates/out-of-order rows)")
    data = np.full((len(df), 12), np.nan, dtype=np.float64)
    cols = list(df.columns)
    for j, channel in enumerate(CANONICAL_CHANNELS):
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


def detect_recording_events(raw: dict[str, Any], stuck_samples: int, zero_samples: int,
                            zero_acc_threshold: float, fs_hz: float) -> list[dict[str, Any]]:
    """Detect qualifying runs globally per contiguous Task/Session/time segment."""
    events: list[dict[str, Any]] = []
    data, ts = raw["data"], raw["ts_s"]
    for indices in contiguous_groups(raw, fs_hz):
        if not len(indices):
            continue
        base = int(indices[0])
        block = data[indices]
        task_id = int(raw["task_id"][base])
        session_id = int(raw["session_id"][base])
        for ch in range(12):
            x = block[:, ch]
            equal = np.zeros(len(x), dtype=bool)
            if len(x) > 1:
                equal[1:] = np.isfinite(x[1:]) & np.isfinite(x[:-1]) & (x[1:] == x[:-1])
            # A run of N equal adjacent transitions contains N+1 samples.
            for s, e in true_runs(equal):
                run_start = s - 1
                run_end = e
                if run_end - run_start >= stuck_samples:
                    events.append({"recording_id": raw["recording_id"], "event_type": "SAMPLE_AND_HOLD",
                                   "channel": CANONICAL_CHANNELS[ch], "side": "L" if ch < 6 else "R",
                                   "start_s": float(ts[indices[run_start]]), "end_s_exclusive": float(ts[indices[run_end - 1]] + 1.0 / fs_hz),
                                   "n_samples": int(run_end - run_start), "task_id": task_id, "session_id": session_id})
        for side, acc_cols in (("L", (0, 1, 2)), ("R", (6, 7, 8))):
            acc = block[:, acc_cols]
            mag = np.linalg.norm(acc, axis=1)
            low = np.isfinite(mag) & (mag < zero_acc_threshold)
            for s, e in true_runs(low):
                if e - s >= zero_samples:
                    events.append({"recording_id": raw["recording_id"], "event_type": "ZERO_FILL",
                                   "channel": f"Ankle{side}_Acc_Vector", "side": side,
                                   "start_s": float(ts[indices[s]]), "end_s_exclusive": float(ts[indices[e - 1]] + 1.0 / fs_hz),
                                   "n_samples": int(e - s), "task_id": task_id, "session_id": session_id})
    return events


def validate_npz_alignment(prep: Any, feat: Any) -> tuple[int, dict[str, np.ndarray]]:
    required_feat = ["X_features", "subject_id", "recording_id", "task_id", "session_id", "segment_id", "y"]
    missing = [k for k in required_feat if k not in feat]
    if missing:
        raise KeyError(f"Feature NPZ missing required arrays: {missing}")
    x = feat["X_features"]
    if x.ndim != 2 or x.shape[1] != 944:
        raise ValueError(f"Expected X_features shape (N, 944), got {x.shape}")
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


def classify_window(raw: dict[str, Any], start: float, end: float, task_id: int, session_id: int,
                    events: list[dict[str, Any]], min_raw_samples: int, nan_count: int,
                    min_stuck_channels: int = 3) -> dict[str, Any]:
    ts = raw["ts_s"]
    idx = (ts >= start - 1e-5) & (ts < end - 1e-5)
    if task_id != -1:
        idx &= raw["task_id"] == task_id
    if session_id != -1:
        idx &= raw["session_id"] == session_id
    raw_seg = raw["data"][idx]
    matched_ts = ts[idx]
    n = len(raw_seg)
    # Determine event overlap with this exact recording/task/session/window.
    relevant = [e for e in events if e["recording_id"] == raw["recording_id"]
                and (task_id == -1 or e["task_id"] == task_id)
                and (session_id == -1 or e["session_id"] == session_id)
                and e["start_s"] < end and e["end_s_exclusive"] > start]
    left_sh = {e["channel"] for e in relevant if e["event_type"] == "SAMPLE_AND_HOLD" and e["side"] == "L"}
    right_sh = {e["channel"] for e in relevant if e["event_type"] == "SAMPLE_AND_HOLD" and e["side"] == "R"}
    left_zero = any(e["event_type"] == "ZERO_FILL" and e["side"] == "L" for e in relevant)
    right_zero = any(e["event_type"] == "ZERO_FILL" and e["side"] == "R" for e in relevant)
    # Avoid calling a naturally motionless gyro triad a hardware lock-up:
    # the >=3-channel rule must span Acc and Gyro modalities. This still catches
    # the documented 5/6- and 6/6-channel locked ankle blocks.
    def multi_modal_lock(channels: set[str]) -> bool:
        # Event channel names in CANONICAL_CHANNELS are lowercase, e.g.
        # ankleL_acc_x / ankleL_gyro_x. Normalize before modality matching.
        normalized = {str(c).lower() for c in channels}
        has_acc = any("_acc_" in c for c in normalized)
        has_gyro = any("_gyro_" in c for c in normalized)
        return len(normalized) >= min_stuck_channels and has_acc and has_gyro
    left_frozen = multi_modal_lock(left_sh)
    right_frozen = multi_modal_lock(right_sh)
    left_valid = not (left_frozen or left_zero)
    right_valid = not (right_frozen or right_zero)
    # Too few raw samples or inadequate finite sensor coverage is unresolved, not valid.
    finite_fraction = float(np.isfinite(raw_seg).mean()) if raw_seg.size else 0.0
    insufficient = n < min_raw_samples or finite_fraction < 0.98
    l_acc = np.linalg.norm(raw_seg[:, 0:3], axis=1) if n else np.array([])
    r_acc = np.linalg.norm(raw_seg[:, 6:9], axis=1) if n else np.array([])
    l_mag = float(np.nanmedian(l_acc)) if np.isfinite(l_acc).any() else np.nan
    r_mag = float(np.nanmedian(r_acc)) if np.isfinite(r_acc).any() else np.nan
    l_gyro_std = float(np.nanmean(np.nanstd(raw_seg[:, 3:6], axis=0))) if n else np.nan
    r_gyro_std = float(np.nanmean(np.nanstd(raw_seg[:, 9:12], axis=0))) if n else np.nan
    if not left_valid or not right_valid:
        qclass = "A2_SENSOR_FAILURE"
        modes = []
        if left_frozen or right_frozen: modes.append("SAMPLE_AND_HOLD")
        if left_zero or right_zero: modes.append("ZERO_FILL")
        side = "BILATERAL" if not left_valid and not right_valid else ("ANKLE_L" if not left_valid else "ANKLE_R")
        failure = f"{side}:{'+'.join(modes)}"
        valid_mask = False
        review = False
    elif insufficient:
        qclass, failure, valid_mask, review = "A3_UNCERTAIN", "INSUFFICIENT_OR_NONFINITE_RAW", False, True
    else:
        # A1 is descriptive only; feature NaN count never determines sensor status.
        gravity_ok = np.isfinite(l_mag) and np.isfinite(r_mag) and 0.75 <= l_mag <= 1.25 and 0.75 <= r_mag <= 1.25
        gyro_still = np.isfinite(l_gyro_std) and np.isfinite(r_gyro_std) and l_gyro_std < 0.5 and r_gyro_std < 0.5
        qclass = "A1_PHYSIOLOGICAL_STILLNESS" if gravity_ok and gyro_still else "A0_NORMAL"
        failure, valid_mask, review = "NONE", True, False
    return {
        "sensor_valid_mask": bool(valid_mask), "sensor_quality_class": qclass,
        "sensor_review_required": bool(review), "failure_mode": failure,
        "ankleL_valid": bool(left_valid and not insufficient), "ankleR_valid": bool(right_valid and not insufficient),
        "left_stuck_channels": len(left_sh), "right_stuck_channels": len(right_sh),
        "left_zero_fill": bool(left_zero), "right_zero_fill": bool(right_zero),
        "left_acc_mag_median_g": l_mag, "right_acc_mag_median_g": r_mag,
        "left_gyro_std_mean_dps": l_gyro_std, "right_gyro_std_mean_dps": r_gyro_std,
        "raw_samples_matched": int(n), "raw_finite_fraction": finite_fraction,
        "feature_nan_count": int(nan_count),
        "raw_window_start_matched_s": float(matched_ts[0]) if n else np.nan,
        "raw_window_end_matched_s": float(matched_ts[-1]) if n else np.nan,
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
    p.add_argument("--zero-acc-threshold", type=float, default=0.05)
    p.add_argument("--min-raw-samples", type=int, default=108, help="Minimum raw samples per 2s window (default 90% of 120)")
    p.add_argument("--fs", type=float, default=FS_HZ)
    p.add_argument("--recursive", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if min(args.stuck_samples, args.zero_fill_samples, args.min_stuck_channels, args.min_raw_samples) < 1:
        raise ValueError("Sample/channel thresholds must be positive")
    raw_dir, prep_path, feat_path = Path(args.raw_dir), Path(args.prep_npz), Path(args.feature_npz)
    out_npz, out_prefix = Path(args.out_npz), Path(args.out_report)
    if not raw_dir.is_dir() or not prep_path.is_file() or not feat_path.is_file():
        raise FileNotFoundError("raw-dir, prep-npz, and feature-npz must exist")
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    with np.load(prep_path, allow_pickle=False) as prep, np.load(feat_path, allow_pickle=False) as feat:
        n, meta = validate_npz_alignment(prep, feat)
        X = np.asarray(feat["X_features"])
        if not np.issubdtype(X.dtype, np.number):
            raise TypeError("X_features must be numeric")
        nan_per_window = np.isnan(X).sum(axis=1)
        raw_map = discover_raw_csvs(raw_dir, args.recursive)
        required_recs = sorted(set(str(x).upper() for x in meta["recording_id"]))
        missing = [r for r in required_recs if r not in raw_map]
        if missing:
            raise FileNotFoundError(f"Missing raw recordings: {missing}")
        raw_data = {r: load_raw(raw_map[r]) for r in required_recs}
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
            event_rows.extend(detect_recording_events(raw, args.stuck_samples, args.zero_fill_samples,
                                                       args.zero_acc_threshold, args.fs))
        event_df = pd.DataFrame(event_rows, columns=["recording_id", "event_type", "channel", "side", "start_s", "end_s_exclusive", "n_samples", "task_id", "session_id"])
        rows: list[dict[str, Any]] = []
        for i in range(n):
            rec = str(meta["recording_id"][i]).upper()
            result = classify_window(raw_data[rec], float(meta["window_start_s"][i]),
                                      float(meta["window_end_s_exclusive"][i]), int(meta["task_id"][i]),
                                      int(meta["session_id"][i]), event_rows, args.min_raw_samples,
                                      int(nan_per_window[i]), args.min_stuck_channels)
            rows.append({"window_index": i, "subject_id": str(meta["subject_id"][i]),
                         "recording_id": rec, "session_id": int(meta["session_id"][i]),
                         "task_id": int(meta["task_id"][i]), "segment_id": str(meta["segment_id"][i]),
                         "window_start_s": float(meta["window_start_s"][i]),
                         "window_end_s_exclusive": float(meta["window_end_s_exclusive"][i]),
                         "y_fog": int(meta["y"][i]), **result})
        df = pd.DataFrame(rows)
        valid = df["sensor_valid_mask"].to_numpy(dtype=bool)
        a2 = df["sensor_quality_class"].eq("A2_SENSOR_FAILURE").to_numpy()
        a3 = df["sensor_quality_class"].eq("A3_UNCERTAIN").to_numpy()
        arrays = {k: feat[k] for k in feat.files}
        arrays.update({
            "sensor_valid_mask": valid,
            "ankleL_valid_mask": df["ankleL_valid"].to_numpy(dtype=bool),
            "ankleR_valid_mask": df["ankleR_valid"].to_numpy(dtype=bool),
            "sensor_quality_class": df["sensor_quality_class"].to_numpy(dtype="U32"),
            "sensor_failure_mode": df["failure_mode"].to_numpy(dtype="U64"),
            "sensor_review_required": df["sensor_review_required"].to_numpy(dtype=bool),
        })
        config = {
            "mask_builder_version": MASK_BUILDER_VERSION,
            "source_feature_npz": str(feat_path.resolve()), "source_feature_sha256": sha256(feat_path),
            "source_prep_npz": str(prep_path.resolve()), "source_prep_sha256": sha256(prep_path),
            "stuck_samples_threshold": args.stuck_samples, "min_stuck_channels_per_unit": args.min_stuck_channels,
            "zero_fill_samples_threshold": args.zero_fill_samples, "zero_acc_threshold_g": args.zero_acc_threshold,
            "min_raw_samples_per_window": args.min_raw_samples, "sampling_frequency_hz": args.fs,
            "n_windows_total": n, "n_sensor_valid_windows": int(valid.sum()),
            "n_a2_windows": int(a2.sum()), "n_a3_review_windows": int(a3.sum()),
            "policy": "Keep all windows in frozen dataset. Exclude sensor_valid_mask=False from primary training loss/fitting; preserve all outer-test windows for primary benchmark with documented handling; report clean-sensor subset separately. A3 is review-required, not hardware-confirmed A2.",
        }
        arrays["sensor_mask_config_json"] = np.array(json.dumps(config, ensure_ascii=False))
        np.savez_compressed(out_npz, **arrays)

    win_csv = Path(f"{out_prefix}_windows.csv")
    subj_csv = Path(f"{out_prefix}_by_subject.csv")
    events_csv = Path(f"{out_prefix}_raw_failure_events.csv")
    summary_json = Path(f"{out_prefix}_summary.json")
    df.to_csv(win_csv, index=False, encoding="utf-8-sig")
    event_df.to_csv(events_csv, index=False, encoding="utf-8-sig")
    df["is_a2"] = df["sensor_quality_class"].eq("A2_SENSOR_FAILURE")
    df["is_a3"] = df["sensor_quality_class"].eq("A3_UNCERTAIN")
    df["invalid_fog"] = (~df["sensor_valid_mask"]) & (df["y_fog"] == 1)
    df["invalid_nonfog"] = (~df["sensor_valid_mask"]) & (df["y_fog"] == 0)
    df["ankleL_invalid"] = ~df["ankleL_valid"]
    df["ankleR_invalid"] = ~df["ankleR_valid"]
    subj = df.groupby("subject_id", as_index=False).agg(
        n_windows=("window_index", "count"), n_fog_windows=("y_fog", "sum"),
        n_sensor_valid=("sensor_valid_mask", "sum"), n_a2=("is_a2", "sum"), n_a3=("is_a3", "sum"),
        n_invalid_fog=("invalid_fog", "sum"), n_invalid_nonfog=("invalid_nonfog", "sum"),
        n_ankleL_invalid=("ankleL_invalid", "sum"), n_ankleR_invalid=("ankleR_invalid", "sum"))
    subj.to_csv(subj_csv, index=False, encoding="utf-8-sig")
    summary = {
        **config, "frozen_npz_path": str(out_npz.resolve()), "frozen_npz_sha256": sha256(out_npz),
        "quality_class_counts": {str(k): int(v) for k, v in df["sensor_quality_class"].value_counts().items()},
        "failure_mode_counts": {str(k): int(v) for k, v in df["failure_mode"].value_counts().items()},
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
