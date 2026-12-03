#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FoG-STAR Sensor Flatline & Quality Audit (standalone, read-only).

Version: 0.2.0

Cross-checks raw recording CSVs, the prepared-window NPZ and the extracted-feature
NPZ. The default report is limited to selected subjects and windows whose feature
matrix contains MORE THAN --nan-threshold NaN values.

Important design rules
----------------------
* Sensor status is computed from raw samples only. Feature NaNs are reported in a
  separate field and never decide whether a sensor is faulty.
* A static axis, a static gyroscope, or unilateral low movement is not sufficient
  evidence of hardware failure. Such ambiguous cases are A3_REVIEW.
* A2_SENSOR_FAILURE is deliberately conservative: it requires strong evidence
  such as a zero-filled accelerometer triad, or a largely invalid sensor block.
* A3_REVIEW is unresolved. `sensor_usable_primary` is left blank (None), rather
  than treating the window as either valid or invalid.
* Raw constant runs are split at Session/Task boundaries and timestamp gaps.
* Inputs are never modified. Outputs are written only to --out-dir.

Dependencies: numpy, pandas (standard scientific Python environment).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

VERSION = "0.2.0"
DEFAULT_SUBJECTS = "S17,S16,S18,S09"

# FoG-STAR recording-level derivative: Forward/Vertical/Lateral correspond to x/y/z.
AXES = ("Forward", "Vertical", "Lateral")
SIDES = ("L", "R")
MODALITIES = ("Acc", "Gyro")
CHANNELS = [f"Ankle{s}_{m}_{a}" for s in SIDES for m in MODALITIES for a in AXES]

META_ALIASES: Dict[str, Tuple[str, ...]] = {
    "subject_id": ("subject_id", "Subject_ID", "subject", "subjectID", "subjectId"),
    "recording_id": ("recording_id", "Recording_ID", "recording", "recordingID", "recordingId"),
    "session_id": ("session_id", "Session_ID", "session", "sessionID", "sessionId"),
    "task_id": ("task_id", "Task_ID", "task", "taskID", "taskId"),
    "segment_id": ("segment_id", "Segment_ID", "segment", "segmentID", "segmentId"),
    "window_start": (
        "window_start_ms", "window_start_sec", "window_start_s", "window_start",
        "start_time_ms", "start_time_sec", "start_time_s", "start_time",
        "start_ms", "start_sec", "t_start", "window_t_start", "window_start_time",
    ),
    "window_end": (
        "window_end_ms", "window_end_sec", "window_end_s", "window_end",
        "end_time_ms", "end_time_sec", "end_time_s", "end_time",
        "end_ms", "end_sec", "t_end", "window_t_end", "window_end_time",
    ),
}


def _norm_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _normalise_id(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    # Make numeric IDs such as 1.0 compare equal to 1.
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".", 1)[0]
    return s.upper() if re.fullmatch(r"s\d+", s, re.IGNORECASE) else s


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _find_key(keys: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    lookup = {_norm_key(k): k for k in keys}
    for candidate in candidates:
        found = lookup.get(_norm_key(candidate))
        if found is not None:
            return found
    return None


def _load_npz(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"NPZ not found: {path}")
    # allow_pickle is needed for some legacy object-string metadata arrays.
    # Only load NPZ files produced by the user's own FoG-STAR preparation workflow.
    with np.load(path, allow_pickle=True) as data:
        return {k: data[k] for k in data.files}


def _pick_feature_matrix(arrays: Mapping[str, np.ndarray], n_expected: int,
                         explicit_key: Optional[str] = None) -> Tuple[str, np.ndarray]:
    if explicit_key:
        if explicit_key not in arrays:
            raise KeyError(f"Feature key '{explicit_key}' not found. Keys: {list(arrays)}")
        matrix = np.asarray(arrays[explicit_key])
        if matrix.ndim != 2 or matrix.shape[0] != n_expected:
            raise ValueError(f"'{explicit_key}' must have shape (N,F) with N={n_expected}; got {matrix.shape}")
        return explicit_key, matrix

    preferred = ("X_features", "features", "feature_matrix", "X", "X_feature", "feature_data")
    for candidate in preferred:
        key = _find_key(arrays.keys(), (candidate,))
        if key is not None:
            x = np.asarray(arrays[key])
            if x.ndim == 2 and x.shape[0] == n_expected and np.issubdtype(x.dtype, np.number):
                return key, x

    candidates = []
    for key, value in arrays.items():
        x = np.asarray(value)
        if x.ndim == 2 and x.shape[0] == n_expected and np.issubdtype(x.dtype, np.number):
            if _norm_key(key) not in {_norm_key("X_activity"), _norm_key("X_fog")}:
                candidates.append((key, x))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        # Prefer the widest matrix; metadata/targets are typically much narrower.
        candidates.sort(key=lambda item: item[1].shape[1], reverse=True)
        if len(candidates) == 1 or candidates[0][1].shape[1] > candidates[1][1].shape[1]:
            return candidates[0]
        raise ValueError("Could not uniquely identify feature matrix. Use --feature-key. "
                         f"2-D candidates: {[(k, v.shape) for k, v in candidates]}")
    raise KeyError("Feature matrix not found. Expected one of X_features/features/feature_matrix/X; "
                   f"NPZ keys: {list(arrays)}. Supply --feature-key if the key has another name.")


def _meta_map(arrays: Mapping[str, np.ndarray], *, require_identity: bool) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for canonical, aliases in META_ALIASES.items():
        found = _find_key(arrays.keys(), aliases)
        if found is not None:
            result[canonical] = found
    if require_identity:
        missing = [k for k in ("subject_id", "recording_id") if k not in result]
        if missing:
            raise KeyError(f"NPZ missing required metadata {missing}; available keys: {list(arrays)}")
    return result


def _vector(arrays: Mapping[str, np.ndarray], key: str, n: int, label: str) -> np.ndarray:
    x = np.asarray(arrays[key]).reshape(-1)
    if len(x) != n:
        raise ValueError(f"Metadata '{label}' has {len(x)} rows; expected {n}")
    return x


def _npz_time_to_seconds(values: np.ndarray, key: str, requested_unit: str) -> np.ndarray:
    x = pd.to_numeric(pd.Series(np.asarray(values).reshape(-1)), errors="coerce").to_numpy(float)
    if requested_unit == "auto":
        kn = _norm_key(key)
        if kn.endswith("ms") or "millisecond" in kn:
            unit = "ms"
        elif kn.endswith("sec") or kn.endswith("s") or "second" in kn:
            unit = "s"
        else:
            finite = np.abs(x[np.isfinite(x)])
            med = float(np.median(finite)) if finite.size else 0.0
            unit = "ms" if med >= 100_000 else "s"
    else:
        unit = requested_unit
    return x / 1000.0 if unit == "ms" else x


def _find_column(columns: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lookup: Dict[str, str] = {}
    for c in columns:
        lookup.setdefault(_norm_key(c), c)
    for c in candidates:
        found = lookup.get(_norm_key(c))
        if found is not None:
            return found
    return None


def _resolve_raw_columns(df: pd.DataFrame) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    for side in SIDES:
        long_side = "AnkleL" if side == "L" else "AnkleR"
        for modality in MODALITIES:
            for axis in AXES:
                short_axis = {"Forward": "x", "Vertical": "y", "Lateral": "z"}[axis]
                aliases = [
                    f"{long_side}_{modality}_{axis}_mg", f"{long_side}_{modality}_{axis}",
                    f"{long_side}_{modality}_{short_axis}",
                    f"ankle{side.lower()}_{modality.lower()}_{short_axis}",
                    f"ankle{side.lower()}_{'acc' if modality == 'Acc' else 'gyro'}_{short_axis}",
                ]
                col = _find_column(list(df.columns), aliases)
                if col is None:
                    raise KeyError(f"Missing channel {long_side}_{modality}_{axis}; "
                                   f"tried aliases {aliases}. CSV columns: {list(df.columns)}")
                resolved[f"{long_side}_{modality}_{axis}"] = col
    return resolved


def _timestamp_seconds(df: pd.DataFrame, unit: str) -> Tuple[np.ndarray, str, str]:
    col = _find_column(list(df.columns), ("Time_ms", "timestamp_ms", "timestamp", "time", "Timestamp", "Time"))
    if col is None:
        raise KeyError(f"No timestamp column found in raw CSV. Columns: {list(df.columns)}")
    values = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    if unit == "auto":
        cn = _norm_key(col)
        if cn.endswith("ms") or "millisecond" in cn:
            actual = "ms"
        elif cn.endswith("sec") or cn.endswith("s") or "second" in cn:
            actual = "s"
        else:
            finite = np.abs(values[np.isfinite(values)])
            med = float(np.median(finite)) if finite.size else 0.0
            actual = "ms" if med >= 100 else "s"
    else:
        actual = unit
    return (values / 1000.0 if actual == "ms" else values), col, actual


def _column_values(df: pd.DataFrame, colmap: Mapping[str, str]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for canonical, source in colmap.items():
        values = pd.to_numeric(df[source], errors="coerce").to_numpy(float)
        # Only the user's known derivative family with `_mg` suffix is milli-scaled.
        # Do not scale canonical FoG-STAR columns without an explicit milli suffix.
        if _norm_key(source).endswith("mg"):
            values = values * 0.001
        out[canonical] = values
    return out


def _find_id_column(df: pd.DataFrame, canonical: str) -> Optional[str]:
    aliases = {
        "session_id": ("sessionID", "session_id", "Session_ID", "session"),
        "task_id": ("taskID", "task_id", "Task_ID", "task"),
    }[canonical]
    return _find_column(list(df.columns), aliases)


def _groups_for_flatlines(df: pd.DataFrame, time_s: np.ndarray, fs: float,
                          gap_threshold_sec: float) -> List[np.ndarray]:
    """Return row-index groups that never cross Session/Task/gap boundaries."""
    n = len(df)
    if n == 0:
        return []
    session_col = _find_id_column(df, "session_id")
    task_col = _find_id_column(df, "task_id")
    session = df[session_col].astype(str).to_numpy() if session_col else np.repeat("__NA__", n)
    task = df[task_col].astype(str).to_numpy() if task_col else np.repeat("__NA__", n)
    dt_limit = max(gap_threshold_sec, 1.5 / fs)
    good_t = np.isfinite(time_s)
    boundary = np.ones(n, dtype=bool)
    if n > 1:
        dt = np.diff(time_s)
        boundary[1:] = (
            (session[1:] != session[:-1]) |
            (task[1:] != task[:-1]) |
            (~good_t[1:]) | (~good_t[:-1]) |
            (dt <= 0) | (dt > dt_limit)
        )
    # A non-finite timestamp is always isolated from valid samples.
    starts = np.flatnonzero(boundary)
    ends = np.r_[starts[1:], n]
    return [np.arange(s, e, dtype=int) for s, e in zip(starts, ends) if e > s]


def _constant_runs(values: np.ndarray, indices: np.ndarray, min_len: int) -> List[Tuple[int, int, float]]:
    """Exact constant-value runs within one already-segmented index group."""
    x = np.asarray(values)[indices]
    if x.size == 0:
        return []
    finite = np.isfinite(x)
    runs: List[Tuple[int, int, float]] = []
    start = 0
    while start < len(x):
        if not finite[start]:
            start += 1
            continue
        end = start + 1
        while end < len(x) and finite[end] and x[end] == x[start]:
            end += 1
        if end - start >= min_len:
            # Return raw row-index start/end-exclusive and constant value.
            runs.append((int(indices[start]), int(indices[end - 1]) + 1, float(x[start])))
        start = end
    return runs


@dataclass
class RawRecording:
    path: Path
    recording_id: str
    subject_id: str
    frame: pd.DataFrame
    time_s: np.ndarray
    timestamp_col: str
    timestamp_unit: str
    values: Dict[str, np.ndarray]
    session_col: Optional[str]
    task_col: Optional[str]
    groups: List[np.ndarray]


def discover_raw_recordings(raw_dir: Path, fs: float, gap_threshold_sec: float,
                            timestamp_unit: str) -> Dict[str, RawRecording]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw directory not found: {raw_dir}")
    csv_paths = sorted(p for p in raw_dir.rglob("*.csv") if p.is_file())
    by_stem: Dict[str, Path] = {}
    for p in csv_paths:
        if re.fullmatch(r"S\d+R\d+", p.stem, re.IGNORECASE):
            rec = p.stem.upper()
            if rec in by_stem:
                raise ValueError(f"Duplicate recording stem '{rec}' found: {by_stem[rec]} and {p}. "
                                 "Resolve duplicate files rather than silently overwriting one.")
            by_stem[rec] = p

    recordings: Dict[str, RawRecording] = {}
    for rec_id, path in by_stem.items():
        frame = pd.read_csv(path)
        colmap = _resolve_raw_columns(frame)
        time_s, ts_col, ts_unit = _timestamp_seconds(frame, timestamp_unit)
        values = _column_values(frame, colmap)
        subject_match = re.match(r"^(S\d+)", rec_id, re.IGNORECASE)
        subject = subject_match.group(1).upper() if subject_match else "UNKNOWN"
        session_col = _find_id_column(frame, "session_id")
        task_col = _find_id_column(frame, "task_id")
        groups = _groups_for_flatlines(frame, time_s, fs, gap_threshold_sec)
        recordings[rec_id] = RawRecording(
            path=path, recording_id=rec_id, subject_id=subject, frame=frame,
            time_s=time_s, timestamp_col=ts_col, timestamp_unit=ts_unit,
            values=values, session_col=session_col, task_col=task_col, groups=groups,
        )
    if not recordings:
        raise FileNotFoundError(f"No recording CSV matching S<number>R<number>.csv found under {raw_dir}")
    return recordings


def audit_constant_intervals(recordings: Mapping[str, RawRecording], fs: float,
                              min_constant_sec: float) -> pd.DataFrame:
    min_len = max(2, int(np.ceil(min_constant_sec * fs)))
    rows: List[Dict[str, Any]] = []
    for rec_id, rec in recordings.items():
        sess = rec.frame[rec.session_col].to_numpy() if rec.session_col else np.repeat(None, len(rec.frame))
        task = rec.frame[rec.task_col].to_numpy() if rec.task_col else np.repeat(None, len(rec.frame))
        for group_no, group in enumerate(rec.groups):
            for channel, values in rec.values.items():
                for start_i, end_i, const_value in _constant_runs(values, group, min_len):
                    n = end_i - start_i
                    start_t = rec.time_s[start_i]
                    end_t = rec.time_s[end_i - 1]
                    rows.append({
                        "Subject_ID": rec.subject_id,
                        "Recording_ID": rec_id,
                        "Session_ID": _normalise_id(sess[start_i]),
                        "Task_ID": _normalise_id(task[start_i]),
                        "Group_Index": group_no,
                        "Channel": channel,
                        "Start_Row": start_i,
                        "End_Row_Exclusive": end_i,
                        "Sample_Count": n,
                        "Start_Time_s": start_t,
                        "End_Time_s": end_t,
                        "Duration_Sample_Span_s": (end_t - start_t) if np.isfinite(start_t) and np.isfinite(end_t) else None,
                        "Duration_Covered_s": n / fs,
                        "Constant_Value": const_value,
                        "Run_Type": "EXACT_CONSTANT",
                    })
    return pd.DataFrame(rows)


def _get_window_frame(rec: RawRecording, start_s: float, end_s: float,
                      session: Any, task: Any, expected_samples: int,
                      tolerance_sec: float = 0.003) -> Tuple[Optional[pd.DataFrame], str, np.ndarray]:
    time = rec.time_s
    mask = np.isfinite(time) & (time >= start_s - tolerance_sec) & (time < end_s + tolerance_sec)
    # Session/Task are required to disambiguate timestamps that may repeat after
    # a new task or session. Never silently match on time alone when raw CSV has them.
    if rec.session_col:
        if session is None or _normalise_id(session) == "":
            return None, "SESSION_METADATA_MISSING", np.asarray([], dtype=int)
        raw_session = rec.frame[rec.session_col].map(_normalise_id).to_numpy()
        mask &= raw_session == _normalise_id(session)
    if rec.task_col:
        if task is None or _normalise_id(task) == "":
            return None, "TASK_METADATA_MISSING", np.asarray([], dtype=int)
        raw_task = rec.frame[rec.task_col].map(_normalise_id).to_numpy()
        mask &= raw_task == _normalise_id(task)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return None, "NO_RAW_ROWS_IN_TIME_SESSION_TASK", idx
    # One extra sample can occur when an end timestamp is inclusive. More than
    # one extra match suggests duplicated/repeated time ranges and must not be guessed.
    if len(idx) > expected_samples + 1:
        return rec.frame.iloc[idx].copy(), f"AMBIGUOUS_RAW_MATCHES_{len(idx)}_EXPECTED_{expected_samples}", idx
    if len(idx) == expected_samples + 1:
        idx = idx[:expected_samples]
    if len(idx) < expected_samples:
        return rec.frame.iloc[idx].copy(), f"SHORT_RAW_WINDOW_{len(idx)}_EXPECTED_{expected_samples}", idx
    if np.any(np.diff(idx) != 1):
        return rec.frame.iloc[idx].copy(), "NONCONTIGUOUS_RAW_ROWS_WITHIN_WINDOW", idx
    local_dt = np.diff(time[idx])
    if local_dt.size and (np.any(local_dt <= 0) or np.any(local_dt > max(0.10, 1.5 / 60.0))):
        return rec.frame.iloc[idx].copy(), "TIME_GAP_OR_NONMONOTONIC_WITHIN_WINDOW", idx
    return rec.frame.iloc[idx].copy(), "MATCHED", idx


def _channel_matrix(rec: RawRecording, row_indices: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    names = list(rec.values.keys())
    matrix = np.column_stack([rec.values[n][row_indices] for n in names]) if len(row_indices) else np.empty((0, len(names)))
    return matrix, names


def _side_metrics(values: Mapping[str, np.ndarray], side: str) -> Dict[str, Any]:
    prefix = f"Ankle{side}_"
    acc_names = [f"{prefix}Acc_{a}" for a in AXES]
    gyro_names = [f"{prefix}Gyro_{a}" for a in AXES]
    acc = np.column_stack([values[n] for n in acc_names])
    gyro = np.column_stack([values[n] for n in gyro_names])
    finite_acc = np.isfinite(acc).all(axis=1)
    finite_gyro = np.isfinite(gyro).all(axis=1)
    finite_all = np.isfinite(np.column_stack((acc, gyro))).all(axis=1)
    acc_norm = np.linalg.norm(acc, axis=1)
    acc_norm_valid = acc_norm[np.isfinite(acc_norm)]
    acc_std = np.nanstd(acc, axis=0) if np.isfinite(acc).any() else np.full(3, np.nan)
    gyro_std = np.nanstd(gyro, axis=0) if np.isfinite(gyro).any() else np.full(3, np.nan)
    gyro_centered_rms = float(np.sqrt(np.nanmean((gyro - np.nanmean(gyro, axis=0)) ** 2))) if np.isfinite(gyro).any() else np.nan
    acc_zero_fraction = float(np.mean(np.isfinite(acc).all(axis=1) & (np.linalg.norm(np.nan_to_num(acc, nan=np.inf), axis=1) <= 0.05))) if len(acc) else np.nan
    return {
        "finite_fraction": float(np.mean(finite_all)) if len(finite_all) else 0.0,
        "acc_finite_fraction": float(np.mean(finite_acc)) if len(finite_acc) else 0.0,
        "gyro_finite_fraction": float(np.mean(finite_gyro)) if len(finite_gyro) else 0.0,
        "acc_norm_median_g": float(np.median(acc_norm_valid)) if acc_norm_valid.size else np.nan,
        "acc_norm_p05_g": float(np.percentile(acc_norm_valid, 5)) if acc_norm_valid.size else np.nan,
        "acc_norm_p95_g": float(np.percentile(acc_norm_valid, 95)) if acc_norm_valid.size else np.nan,
        "acc_axis_std_max_g": float(np.nanmax(acc_std)) if np.isfinite(acc_std).any() else np.nan,
        "gyro_axis_std_max_dps": float(np.nanmax(gyro_std)) if np.isfinite(gyro_std).any() else np.nan,
        "gyro_centered_rms_dps": gyro_centered_rms,
        "acc_zero_vector_fraction": acc_zero_fraction,
    }


def classify_sensor_window(raw: RawRecording, row_indices: np.ndarray,
                            min_constant_samples: int = 30) -> Dict[str, Any]:
    """Conservative A0/A1/A2/A3 classification based only on matched raw samples."""
    if len(row_indices) < 10:
        return {
            "sensor_status": "A3_REVIEW", "sensor_status_resolved": False,
            "sensor_usable_primary": None, "review_required": True,
            "sensor_evidence": "Too few matched raw samples to determine sensor state.",
            "raw_sample_count": int(len(row_indices)), "raw_finite_fraction": None,
        }

    local_values = {k: v[row_indices] for k, v in raw.values.items()}
    left = _side_metrics(local_values, "L")
    right = _side_metrics(local_values, "R")
    all_mat = np.column_stack(list(local_values.values()))
    finite_fraction = float(np.isfinite(all_mat).mean())

    # Count exact constant runs per channel, inside this window only.
    stuck_by_channel: Dict[str, int] = {}
    for name, arr in local_values.items():
        longest = 0
        valid = np.isfinite(arr)
        i = 0
        while i < len(arr):
            if not valid[i]:
                i += 1
                continue
            j = i + 1
            while j < len(arr) and valid[j] and arr[j] == arr[i]:
                j += 1
            longest = max(longest, j - i)
            i = j
        stuck_by_channel[name] = longest

    def side_active(m: Mapping[str, Any]) -> bool:
        a = m["acc_axis_std_max_g"]
        g = m["gyro_axis_std_max_dps"]
        return bool((np.isfinite(a) and a >= 0.015) or (np.isfinite(g) and g >= 1.0))

    def side_still(m: Mapping[str, Any]) -> bool:
        a = m["acc_axis_std_max_g"]
        g = m["gyro_centered_rms_dps"]
        norm = m["acc_norm_median_g"]
        return bool(np.isfinite(a) and a < 0.015 and np.isfinite(g) and g < 3.0
                    and np.isfinite(norm) and 0.75 <= norm <= 1.25)

    left_active, right_active = side_active(left), side_active(right)
    left_still, right_still = side_still(left), side_still(right)

    # Strong evidence of dropout: entire acceleration triad is effectively zero
    # for nearly the whole window, while the contralateral ankle retains a plausible
    # gravity vector. A fixed orientation (~1 g) is not a zero-fill signature.
    left_zero_fill = left["acc_zero_vector_fraction"] >= 0.95
    right_zero_fill = right["acc_zero_vector_fraction"] >= 0.95
    left_invalid = left["finite_fraction"] < 0.80
    right_invalid = right["finite_fraction"] < 0.80
    left_gravity_ok = np.isfinite(left["acc_norm_median_g"]) and 0.75 <= left["acc_norm_median_g"] <= 1.25
    right_gravity_ok = np.isfinite(right["acc_norm_median_g"]) and 0.75 <= right["acc_norm_median_g"] <= 1.25

    status = "A3_REVIEW"
    evidence: List[str] = []
    resolved: bool = False
    usable: Optional[bool] = None

    if finite_fraction < 0.80:
        status, resolved, usable = "A2_SENSOR_FAILURE", True, False
        evidence.append(f"Only {finite_fraction:.1%} of all ankle sensor values are finite (<80%).")
    elif (left_zero_fill and right_gravity_ok) or (right_zero_fill and left_gravity_ok):
        failed_side = "left" if left_zero_fill else "right"
        status, resolved, usable = "A2_SENSOR_FAILURE", True, False
        evidence.append(f"{failed_side} ankle acceleration triad is near-zero for >=95% of samples while the other ankle has a plausible gravity norm.")
    elif (left_invalid and right_active) or (right_invalid and left_active):
        failed_side = "left" if left_invalid else "right"
        status, resolved, usable = "A2_SENSOR_FAILURE", True, False
        evidence.append(f"{failed_side} ankle sensor block has <80% finite rows while the opposite ankle shows motion.")
    elif left_still and right_still:
        status, resolved, usable = "A1_PHYSIOLOGICAL_STILLNESS", True, True
        evidence.append("Both ankle accelerometer norms are gravity-plausible with low axis variability and low demeaned gyroscope activity.")
    elif left_active and right_active:
        status, resolved, usable = "A0_NORMAL", True, True
        evidence.append("Both ankles contain measurable movement; no strong sensor dropout signature was detected.")
    elif left_active != right_active:
        status, resolved, usable = "A3_REVIEW", False, None
        evidence.append("Unilateral movement/low movement is ambiguous (may be asymmetric gait or FOG); not labelled as sensor failure.")
    else:
        status, resolved, usable = "A3_REVIEW", False, None
        evidence.append("Raw signal does not satisfy conservative normal, stillness, or sensor-failure rules.")

    if left["acc_zero_vector_fraction"] >= 0.50 and not left_zero_fill:
        evidence.append("Left acceleration has substantial near-zero intervals; review the raw trace.")
    if right["acc_zero_vector_fraction"] >= 0.50 and not right_zero_fill:
        evidence.append("Right acceleration has substantial near-zero intervals; review the raw trace.")
    if any(v >= min_constant_samples for v in stuck_by_channel.values()):
        evidence.append("One or more channels contain an exact constant run; this alone is not treated as hardware failure.")

    return {
        "sensor_status": status,
        "sensor_status_resolved": resolved,
        "sensor_usable_primary": usable,
        "review_required": not resolved,
        "sensor_evidence": " ".join(evidence),
        "raw_sample_count": int(len(row_indices)),
        "raw_finite_fraction": finite_fraction,
        "left_max_exact_constant_run_samples": int(max(stuck_by_channel[k] for k in stuck_by_channel if k.startswith("AnkleL_"))),
        "right_max_exact_constant_run_samples": int(max(stuck_by_channel[k] for k in stuck_by_channel if k.startswith("AnkleR_"))),
        **{f"left_{k}": v for k, v in left.items()},
        **{f"right_{k}": v for k, v in right.items()},
    }


def _check_npz_alignment(prep: Mapping[str, np.ndarray], feat: Mapping[str, np.ndarray],
                         n_prep: int, n_feat: int,
                         prep_meta: Mapping[str, str], feat_meta: Mapping[str, str]) -> Dict[str, Any]:
    if n_prep != n_feat:
        raise ValueError(f"Window count mismatch: prep NPZ N={n_prep}, feature NPZ N={n_feat}")
    required_common = ("subject_id", "recording_id")
    for field in required_common:
        if field not in prep_meta or field not in feat_meta:
            raise KeyError(f"Cannot verify prep/feature alignment: '{field}' must exist in both NPZ files")
    shared = [field for field in META_ALIASES if field in prep_meta and field in feat_meta]
    details: Dict[str, Any] = {}
    for field in shared:
        p = _vector(prep, prep_meta[field], n_prep, f"prep.{field}")
        f = _vector(feat, feat_meta[field], n_feat, f"feature.{field}")
        # Compare normalized string forms so integer 1 and float 1.0 are equivalent.
        p_norm = np.asarray([_normalise_id(x) for x in p], dtype=str)
        f_norm = np.asarray([_normalise_id(x) for x in f], dtype=str)
        mismatch = np.flatnonzero(p_norm != f_norm)
        details[field] = {"matched": int(n_prep - len(mismatch)), "mismatched": int(len(mismatch))}
        if len(mismatch):
            examples = mismatch[:10].tolist()
            raise ValueError(f"Prep/feature metadata mismatch in '{field}' at rows {examples}; "
                             f"sample values prep={p_norm[examples].tolist()}, feature={f_norm[examples].tolist()}")
    return {"window_count": int(n_prep), "shared_metadata_checked": shared, "fields": details,
            "status": "PASS"}


def _match_recording(recordings: Mapping[str, RawRecording], recording_id: Any,
                     subject_id: Any) -> Optional[RawRecording]:
    rec = _normalise_id(recording_id).upper()
    if rec in recordings:
        return recordings[rec]
    # Do not guess a recording when the NPZ metadata only identifies a subject.
    return None


def _parse_subjects(value: str) -> Optional[set]:
    if not value.strip() or value.strip().lower() in {"all", "*"}:
        return None
    return {_normalise_id(x.strip()).upper() for x in value.split(",") if x.strip()}


def run_audit(args: argparse.Namespace) -> Dict[str, Any]:
    raw_dir = Path(args.raw_dir).expanduser().resolve()
    prep_path = Path(args.prep_npz).expanduser().resolve()
    feat_path = Path(args.feature_npz).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = _load_npz(prep_path)
    feat = _load_npz(feat_path)
    if "X_activity" not in prep or "X_fog" not in prep:
        raise KeyError("Prep NPZ must contain X_activity and X_fog arrays.")
    x_activity = np.asarray(prep["X_activity"])
    x_fog = np.asarray(prep["X_fog"])
    if x_activity.ndim != 3 or x_fog.ndim != 3:
        raise ValueError(f"Prep X_activity/X_fog must be 3-D (N,T,C), got {x_activity.shape}/{x_fog.shape}")
    if x_activity.shape[0] != x_fog.shape[0]:
        raise ValueError("Prep X_activity and X_fog window counts differ")
    n = int(x_activity.shape[0])
    prep_meta = _meta_map(prep, require_identity=True)
    feat_meta = _meta_map(feat, require_identity=True)
    feature_key, feature_matrix = _pick_feature_matrix(feat, n, args.feature_key)
    alignment = _check_npz_alignment(prep, feat, n, n, prep_meta, feat_meta)

    # Require Session/Task metadata to be checked when both NPZs provide it.
    for field in ("session_id", "task_id", "segment_id", "window_start", "window_end"):
        if field in prep_meta and field in feat_meta:
            pass

    subject = _vector(feat, feat_meta["subject_id"], n, "feature.subject_id")
    recording = _vector(feat, feat_meta["recording_id"], n, "feature.recording_id")
    session = _vector(feat, feat_meta["session_id"], n, "feature.session_id") if "session_id" in feat_meta else np.repeat(None, n)
    task = _vector(feat, feat_meta["task_id"], n, "feature.task_id") if "task_id" in feat_meta else np.repeat(None, n)
    segment = _vector(feat, feat_meta["segment_id"], n, "feature.segment_id") if "segment_id" in feat_meta else np.repeat(None, n)

    start_key = args.start_key or feat_meta.get("window_start") or prep_meta.get("window_start")
    end_key = args.end_key or feat_meta.get("window_end") or prep_meta.get("window_end")
    if start_key is None:
        raise KeyError("Could not find window start timestamp in NPZ metadata. "
                       "Expected e.g. window_start_ms/window_start_sec/start_time; pass --start-key.")
    start_source = feat if start_key in feat else prep
    starts = _npz_time_to_seconds(_vector(start_source, start_key, n, "window_start"), start_key, args.window_time_unit)
    if end_key is not None:
        end_source = feat if end_key in feat else prep
        ends = _npz_time_to_seconds(_vector(end_source, end_key, n, "window_end"), end_key, args.window_time_unit)
    else:
        ends = starts + args.window_sec

    # If start/end metadata exists in both archives, explicitly verify values too.
    for field, source_key in (("window_start", start_key), ("window_end", end_key)):
        if source_key is None:
            continue
        if field in prep_meta and field in feat_meta:
            pk, fk = prep_meta[field], feat_meta[field]
            p_arr = _npz_time_to_seconds(_vector(prep, pk, n, f"prep.{field}"), pk, args.window_time_unit)
            f_arr = _npz_time_to_seconds(_vector(feat, fk, n, f"feature.{field}"), fk, args.window_time_unit)
            finite = np.isfinite(p_arr) & np.isfinite(f_arr)
            maxdiff = float(np.max(np.abs(p_arr[finite] - f_arr[finite]))) if finite.any() else None
            if not finite.all() or (maxdiff is not None and maxdiff > 1e-6):
                raise ValueError(f"Prep/feature {field} timestamps are not aligned; max abs difference={maxdiff}")

    nan_per_window = np.isnan(feature_matrix).sum(axis=1)
    inf_per_window = np.isinf(feature_matrix).sum(axis=1)
    subjects_selected = _parse_subjects(args.subjects)
    selected_subject_mask = np.asarray([
        subjects_selected is None or _normalise_id(x).upper() in subjects_selected for x in subject
    ], dtype=bool)
    if args.all_windows:
        selected_nan_mask = np.ones(n, dtype=bool)
    else:
        selected_nan_mask = nan_per_window > args.nan_threshold
    selected_indices = np.flatnonzero(selected_subject_mask & selected_nan_mask)

    recordings = discover_raw_recordings(raw_dir, args.fs, args.gap_threshold_sec, args.timestamp_unit)
    flatlines = audit_constant_intervals(recordings, args.fs, args.min_constant_sec)

    rows: List[Dict[str, Any]] = []
    unmatched = 0
    for i in selected_indices:
        sid = _normalise_id(subject[i])
        rid = _normalise_id(recording[i]).upper()
        sess = _normalise_id(session[i]) if session[i] is not None else ""
        tid = _normalise_id(task[i]) if task[i] is not None else ""
        segid = _normalise_id(segment[i]) if segment[i] is not None else ""
        base = {
            "Window_Index": int(i),
            "Subject_ID": sid,
            "Recording_ID": rid,
            "Session_ID": sess,
            "Task_ID": tid,
            "Segment_ID": segid,
            "Window_Start_s": float(starts[i]) if np.isfinite(starts[i]) else None,
            "Window_End_s": float(ends[i]) if np.isfinite(ends[i]) else None,
            "Feature_NaN_Count": int(nan_per_window[i]),
            "Feature_Inf_Count": int(inf_per_window[i]),
            "Feature_NaN_Status": "HIGH_NAN" if nan_per_window[i] > args.nan_threshold else "OK",
            "Feature_Matrix_Key": feature_key,
        }
        rec = _match_recording(recordings, rid, sid)
        if rec is None:
            unmatched += 1
            rows.append({**base,
                "Raw_Match_Status": "RECORDING_NOT_FOUND",
                "sensor_status": "A3_REVIEW", "sensor_status_resolved": False,
                "sensor_usable_primary": None, "review_required": True,
                "sensor_evidence": "No raw CSV matched Recording_ID; sensor condition not assessed.",
                "raw_sample_count": 0, "raw_finite_fraction": None,
            })
            continue
        if not (np.isfinite(starts[i]) and np.isfinite(ends[i]) and ends[i] > starts[i]):
            unmatched += 1
            rows.append({**base,
                "Raw_Match_Status": "INVALID_WINDOW_TIME",
                "sensor_status": "A3_REVIEW", "sensor_status_resolved": False,
                "sensor_usable_primary": None, "review_required": True,
                "sensor_evidence": "Window timestamps are missing, non-finite, or end <= start.",
                "raw_sample_count": 0, "raw_finite_fraction": None,
            })
            continue
        _, match_status, row_idx = _get_window_frame(
            rec, float(starts[i]), float(ends[i]), session[i], task[i],
            expected_samples=int(x_activity.shape[1]),
        )
        if match_status != "MATCHED":
            unmatched += 1
        if match_status == "MATCHED":
            classification = classify_sensor_window(rec, row_idx)
        else:
            classification = {
                "sensor_status": "A3_REVIEW", "sensor_status_resolved": False,
                "sensor_usable_primary": None, "review_required": True,
                "sensor_evidence": f"Raw window was not fully/uniquely matched ({match_status}); sensor state was not classified.",
                "raw_sample_count": int(len(row_idx)), "raw_finite_fraction": None,
            }
        rows.append({**base, "Raw_Match_Status": match_status, **classification})

    windows_df = pd.DataFrame(rows)
    windows_csv = out_dir / "sensor_flatline_window_audit.csv"
    flatlines_csv = out_dir / "sensor_exact_flatline_intervals.csv"
    windows_df.to_csv(windows_csv, index=False, encoding="utf-8-sig")
    flatlines.to_csv(flatlines_csv, index=False, encoding="utf-8-sig")

    counts = windows_df["sensor_status"].value_counts(dropna=False).to_dict() if not windows_df.empty else {}
    raw_match_counts = windows_df["Raw_Match_Status"].value_counts(dropna=False).to_dict() if not windows_df.empty else {}
    summary = {
        "tool": "audit_sensor_flatline.py",
        "version": VERSION,
        "status": "COMPLETED_WITH_REVIEW" if unmatched or counts.get("A3_REVIEW", 0) else "COMPLETED",
        "inputs": {
            "raw_dir": str(raw_dir), "prep_npz": str(prep_path), "feature_npz": str(feat_path),
            "raw_recordings_discovered": len(recordings),
            "prep_npz_sha256": _sha256(prep_path), "feature_npz_sha256": _sha256(feat_path),
        },
        "npz_schema": {
            "prep_X_activity_shape": list(x_activity.shape),
            "prep_X_fog_shape": list(x_fog.shape),
            "feature_matrix_key": feature_key,
            "feature_matrix_shape": list(feature_matrix.shape),
            "feature_nan_total": int(np.isnan(feature_matrix).sum()),
            "feature_inf_total": int(np.isinf(feature_matrix).sum()),
            "alignment": alignment,
        },
        "selection": {
            "subjects": sorted(subjects_selected) if subjects_selected is not None else "ALL",
            "nan_threshold_strictly_greater_than": None if args.all_windows else int(args.nan_threshold),
            "all_windows": bool(args.all_windows),
            "eligible_subject_windows": int(selected_subject_mask.sum()),
            "selected_windows": int(len(selected_indices)),
        },
        "audit": {
            "sensor_status_counts": _json_safe(counts),
            "raw_match_status_counts": _json_safe(raw_match_counts),
            "unmatched_or_incomplete_raw_windows": int(unmatched),
            "exact_flatline_intervals": int(len(flatlines)),
            "flatline_min_duration_sec": float(args.min_constant_sec),
            "note": "A3_REVIEW is unresolved; sensor_usable_primary is blank. No windows are deleted or relabelled.",
        },
        "outputs": {
            "window_audit_csv": str(windows_csv),
            "exact_flatline_intervals_csv": str(flatlines_csv),
            "summary_json": str(out_dir / "sensor_flatline_audit_summary.json"),
        },
    }
    summary_path = out_dir / "sensor_flatline_audit_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] Sensor flatline audit v{VERSION}")
    print(f"     prep windows:       {n}")
    print(f"     feature matrix:     {feature_matrix.shape} ({feature_key})")
    print(f"     selected windows:   {len(selected_indices)}")
    print(f"     raw recordings:     {len(recordings)}")
    print(f"     raw unmatched:      {unmatched}")
    print(f"     sensor status:      {counts}")
    print(f"     exact flatlines:    {len(flatlines)}")
    print(f"     output:             {out_dir}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cross-check FoG-STAR raw CSV, prep NPZ and feature NPZ; audit high-NaN windows and exact sensor flatlines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--raw-dir", required=True, help="Folder containing recording-level CSVs such as S01R01.csv")
    p.add_argument("--prep-npz", required=True, help="Prepared NPZ containing X_activity, X_fog and window metadata")
    p.add_argument("--feature-npz", required=True, help="Feature NPZ containing feature matrix and aligned window metadata")
    p.add_argument("--out-dir", default="sensor_flatline_audit", help="Output folder (inputs remain unchanged)")
    p.add_argument("--subjects", default=DEFAULT_SUBJECTS,
                   help="Comma-separated Subject_ID values; use 'all' for all subjects")
    p.add_argument("--nan-threshold", type=int, default=200,
                   help="Select windows with NaN count strictly greater than this value")
    p.add_argument("--all-windows", action="store_true",
                   help="Audit all selected-subject windows, not only high-NaN windows")
    p.add_argument("--feature-key", default=None,
                   help="Explicit 2-D feature matrix key in feature NPZ if auto-detection is ambiguous")
    p.add_argument("--start-key", default=None, help="Explicit window-start key (normally auto-detected)")
    p.add_argument("--end-key", default=None, help="Explicit window-end key (normally auto-detected); defaults to start + window-sec")
    p.add_argument("--fs", type=float, default=60.0, help="Raw recording sample rate in Hz")
    p.add_argument("--window-sec", type=float, default=2.0, help="Window duration used if end timestamps are absent")
    p.add_argument("--min-constant-sec", type=float, default=0.5,
                   help="Minimum exact-constant run duration reported in raw CSVs")
    p.add_argument("--gap-threshold-sec", type=float, default=0.10,
                   help="Split raw flatline scanning at timestamp gaps larger than this")
    p.add_argument("--timestamp-unit", choices=("auto", "ms", "s"), default="auto",
                   help="Timestamp unit in raw CSV")
    p.add_argument("--window-time-unit", choices=("auto", "ms", "s"), default="auto",
                   help="Timestamp unit in NPZ window metadata")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.fs <= 0 or args.window_sec <= 0:
        parser.error("--fs and --window-sec must be > 0")
    if args.nan_threshold < 0:
        parser.error("--nan-threshold must be >= 0")
    if args.min_constant_sec <= 0 or args.gap_threshold_sec <= 0:
        parser.error("--min-constant-sec and --gap-threshold-sec must be > 0")
    try:
        run_audit(args)
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
