"""FoG-STAR dual-branch preparation for the Hybrid CNN-CFS-SVM pipeline.

This module is intentionally separate from the established v5 GUI/CLI pipeline.
It creates a reproducible window-level NPZ containing:
  * X_activity: low-pass filtered 12-channel windows for the Activity CNN
  * X_fog: band-pass filtered 12-channel windows for handcrafted FOG features
  * y: binary FOG labels derived from sample-level annotations
  * activity_target: seven-class soft targets
  * subject/recording/segment/window identifiers and original timestamps

Dataset schema is based on the FoG-STAR sensor_data.csv (31 columns).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy import signal

PREPARATION_VERSION = "fogstar-hybrid-prep-0.5.0"
DEFAULT_FS = 60.0
DEFAULT_GAP_THRESHOLD_SEC = 0.10
DEFAULT_WINDOW_SEC = 2.0
DEFAULT_OVERLAP_PCT = 50.0
DEFAULT_FOG_THRESHOLD = 0.25
DEFAULT_MIN_LABEL_COVERAGE = 0.90
DEFAULT_ACTIVITY_MIN_TRAIN_COVERAGE = 0.80
DEFAULT_ACTIVITY_PARTIAL_COVERAGE = 0.50

from fogstar_sensor_schema import (
    AXES,
    MODALITIES,
    POSITIONS_BY_MODE,
    get_channel_aliases,
    get_channels,
    sensor_schema_sha256,
    validate_sensor_mode,
)

POSITIONS_2POS = POSITIONS_BY_MODE["2pos"]
POSITIONS_3POS = POSITIONS_BY_MODE["3pos"]
POSITIONS = POSITIONS_2POS


def build_channels(positions: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        f"{position}_{modality}_{axis}"
        for position in positions
        for modality in MODALITIES
        for axis in AXES
    )


CHANNELS = get_channels("2pos")
ACTIVITY_CODES = tuple(range(1, 8))
ACTIVITY_NAMES = (
    "Walking",
    "Sit",
    "Stand",
    "Sit-to-Stand",
    "Stand-to-Sit",
    "Turn Right",
    "Turn Left",
)


def _infer_identity_from_filename(source_file: str) -> Optional[dict[str, object]]:
    """Infer subject/recording identity from recording filenames such as S01R01.csv.

    This fallback is used only when the CSV does not contain subject/session/task
    metadata. The filename is not used to infer FOG or Activity labels.
    """
    # Accept both POSIX and Windows path separators, including Windows paths
    # passed to this function while tests run on POSIX.
    filename = re.split(r"[\\/]", str(source_file))[-1]
    stem = Path(filename).stem
    match = re.fullmatch(r"S(?P<subject>\d{1,2})R(?P<recording>\d{1,3})", stem, flags=re.IGNORECASE)
    if not match:
        return None
    subject_num = int(match.group("subject"))
    recording_num = int(match.group("recording"))
    if not 1 <= subject_num <= 22 or recording_num < 1:
        return None
    return {
        "subject_num": subject_num,
        "subject_id": f"S{subject_num:02d}",
        "recording_id": f"S{subject_num:02d}R{recording_num:02d}",
    }


@dataclass(frozen=True)
class PreparationConfig:
    fs: float = DEFAULT_FS
    gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC
    window_sec: float = DEFAULT_WINDOW_SEC
    overlap_pct: float = DEFAULT_OVERLAP_PCT
    fog_threshold: float = DEFAULT_FOG_THRESHOLD
    min_label_coverage: float = DEFAULT_MIN_LABEL_COVERAGE
    activity_min_train_coverage: float = DEFAULT_ACTIVITY_MIN_TRAIN_COVERAGE
    activity_partial_coverage: float = DEFAULT_ACTIVITY_PARTIAL_COVERAGE
    activity_lowpass_hz: float = 20.0
    fog_bandpass_low_hz: float = 0.5
    fog_bandpass_high_hz: float = 20.0
    filter_order: int = 4
    sensor_mode: str = "2pos"

    @property
    def channels(self) -> tuple[str, ...]:
        return get_channels(self.sensor_mode)

    def validate(self) -> None:
        validate_sensor_mode(self.sensor_mode)
        if self.fs <= 0:
            raise ValueError("fs phải lớn hơn 0.")
        if not 0 < self.gap_threshold_sec <= 1.0:
            raise ValueError("gap_threshold_sec phải nằm trong (0, 1].")
        if self.window_sec <= 0:
            raise ValueError("window_sec phải lớn hơn 0.")
        if not 0 <= self.overlap_pct < 100:
            raise ValueError("overlap_pct phải nằm trong [0, 100).")
        if not 0 < self.fog_threshold <= 1:
            raise ValueError("fog_threshold phải nằm trong (0, 1].")
        if not 0 < self.min_label_coverage <= 1:
            raise ValueError("min_label_coverage (FOG label coverage) phải nằm trong (0, 1].")
        if not 0 <= self.activity_partial_coverage <= 1:
            raise ValueError("activity_partial_coverage phải nằm trong [0, 1].")
        if not 0 <= self.activity_min_train_coverage <= 1:
            raise ValueError("activity_min_train_coverage phải nằm trong [0, 1].")
        if self.activity_partial_coverage > self.activity_min_train_coverage:
            raise ValueError("activity_partial_coverage không được lớn hơn activity_min_train_coverage.")
        if not 0 < self.activity_lowpass_hz < self.fs / 2:
            raise ValueError("activity_lowpass_hz phải nhỏ hơn Nyquist.")
        if not 0 < self.fog_bandpass_low_hz < self.fog_bandpass_high_hz < self.fs / 2:
            raise ValueError("Dải band-pass không hợp lệ so với Nyquist.")
        if self.filter_order < 1:
            raise ValueError("filter_order phải >= 1.")

def _norm_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).strip().lower())


def _column_map(columns: Iterable[object]) -> dict[str, str]:
    result: dict[str, str] = {}
    for col in columns:
        key = _norm_key(col)
        if key in result and result[key] != str(col):
            raise ValueError(f"Tên cột bị trùng sau chuẩn hóa: {result[key]!r}, {col!r}.")
        result[key] = str(col)
    return result


def _resolve_column(column_map: dict[str, str], candidates: Iterable[str], required: bool = True) -> Optional[str]:
    for candidate in candidates:
        actual = column_map.get(_norm_key(candidate))
        if actual is not None:
            return actual
    if required:
        raise ValueError(f"Không tìm thấy cột bắt buộc. Đã thử: {', '.join(candidates)}")
    return None


def _channel_column_candidates(channel: str) -> tuple[str, ...]:
    """Return known FoG-STAR column aliases for one canonical channel."""
    return get_channel_aliases(channel)


def _channel_scale_factor(channel: str, source_column: str) -> tuple[float, str, str]:
    """Return conversion to FoG-STAR canonical physical units.

    Official units are acceleration in g and angular velocity in deg/s.
    In the supplied recording-level export, all channels have an `_mg`
    suffix and numerical values are 1000x canonical (verified against the
    first samples of the official FoG-STAR sensor_data.csv). Therefore this
    derivative's `_mg` suffix means milli-scaled values for both modalities;
    for gyro it is a misleading unit label, not milligravity.
    """
    modality = channel.split("_")[1]
    key = _norm_key(source_column)
    if key.endswith("mg"):
        return 0.001, ("g" if modality == "acc" else "deg/s"), "milli-scaled derivative (_mg suffix), divide by 1000"
    if modality == "acc":
        return 1.0, "g", "already canonical g"
    return 1.0, "deg/s", "already canonical deg/s"


def _resolve_schema(df: pd.DataFrame, channels: tuple[str, ...] = CHANNELS) -> dict[str, object]:
    cmap = _column_map(df.columns)
    resolved: dict[str, object] = {}
    resolved["subject"] = _resolve_column(cmap, ("subjectID", "subject_id", "Subject_ID"))
    resolved["session"] = _resolve_column(cmap, ("sessionID", "session_id"), required=False)
    resolved["task"] = _resolve_column(cmap, ("taskID", "task_id"), required=False)
    resolved["recording_id"] = _resolve_column(
        cmap, ("recordingID", "recording_id", "Recording_ID", "recording"), required=False
    )
    resolved["timestamp"] = _resolve_column(
        cmap, ("timestamp", "Time_ms", "time_ms", "Time_s", "time_s", "time"), required=False
    )
    resolved["fog"] = _resolve_column(cmap, ("fog", "Binary_Label", "label"))
    resolved["activity"] = _resolve_column(cmap, ("activity", "activity_label", "Activity"))
    resolved["severity"] = _resolve_column(cmap, ("fog_severity", "severity"), required=False)
    resolved["signals"] = {}
    for channel in channels:
        actual = _resolve_column(cmap, _channel_column_candidates(channel), required=True)
        resolved["signals"][channel] = actual
    return resolved


def _normalize_fog_labels(
    raw_labels: np.ndarray,
    label_column: str,
    severity_values: Optional[np.ndarray],
    recording_id: str,
) -> tuple[np.ndarray, str]:
    """Normalize FoG annotations without guessing ambiguous encodings.

    Accepted encodings:
      * binary 0/1 in a `fog` or `Binary_Label`-style column;
      * legacy `Label` encoding, verified sample-by-sample against severity.
        The common legacy mapping is 1=Non-FOG, 2=FOG, but a single-class
        recording is disambiguated using fog_severity rather than value range.
    """
    values = np.asarray(raw_labels, dtype=float)
    finite = np.isfinite(values)
    unique_values = set(np.unique(values[finite]).tolist())
    norm_name = _norm_key(label_column)

    if norm_name == "label" and unique_values and unique_values.issubset({1.0, 2.0}):
        if severity_values is None:
            raise ValueError(
                f"{recording_id}: cột Label có mã 1/2 nhưng không có fog_severity để xác minh ánh xạ. "
                "Không tự đoán ý nghĩa nhãn."
            )
        severity = np.asarray(severity_values, dtype=float)
        check = finite & np.isfinite(severity)
        if not check.any() or not np.all(check[finite]):
            raise ValueError(
                f"{recording_id}: thiếu fog_severity tại một số mẫu Label; "
                "không đủ thông tin xác minh ánh xạ 1/2."
            )
        severity_is_fog = severity[check] > 0
        legacy_is_fog = values[check] == 2
        legacy_match = np.array_equal(legacy_is_fog, severity_is_fog)

        # Label==1 may also mean binary FoG=1 in a single-class export.
        # Accept that interpretation only if it is independently confirmed
        # by severity and the whole observed label range is binary-compatible.
        binary_possible = unique_values.issubset({0.0, 1.0})
        binary_match = (
            binary_possible
            and np.array_equal(values[check] == 1, severity_is_fog)
        )
        if legacy_match and not binary_match:
            mapped = np.full(values.shape, np.nan, dtype=float)
            mapped[finite] = (values[finite] == 2).astype(float)
            return mapped, "Label: 1->Non-FOG, 2->FOG (verified by fog_severity>0)"
        if binary_match and not legacy_match:
            mapped = np.full(values.shape, np.nan, dtype=float)
            mapped[finite] = (values[finite] == 1).astype(float)
            return mapped, "Label: 0->Non-FOG, 1->FOG (verified by fog_severity>0)"
        raise ValueError(
            f"{recording_id}: không thể xác định duy nhất ánh xạ Label dựa trên fog_severity. "
            "Kiểm tra lại annotation gốc."
        )

    if unique_values.issubset({0.0, 1.0}):
        return values.astype(float, copy=True), f"{label_column}: 0->Non-FOG, 1->FOG"

    raise ValueError(
        f"{recording_id}: nhãn FOG không hợp lệ trong cột {label_column!r}; "
        f"các giá trị hữu hạn={sorted(unique_values)}. Hỗ trợ 0/1 hoặc Label legacy 1/2 có fog_severity xác nhận."
    )


def _timestamp_seconds(series: pd.Series, column_name: Optional[str], fs: float) -> tuple[np.ndarray, bool]:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Timestamp có giá trị thiếu hoặc không hữu hạn.")
    if column_name is None:
        return np.arange(len(values), dtype=float) / fs, True
    norm = _norm_key(column_name)
    # Explicit unit suffixes take precedence. A plain `timestamp` is inferred
    # from its sampling cadence because distributed FoG-STAR derivatives have
    # appeared with both seconds-like (0.0167) and milliseconds-like (16.67)
    # increments despite sharing the same column name.
    if norm in {"timems", "timestampms", "timeinms"}:
        return values / 1000.0, False
    if norm in {"times", "timestampsec", "timestampseconds", "timeinseconds"}:
        return values, False
    diffs = np.diff(values)
    positive = diffs[diffs > 0]
    if positive.size == 0:
        raise ValueError("Không thể suy ra đơn vị Timestamp từ dữ liệu.")
    median = float(np.median(positive))
    # At 60 Hz the expected intervals are approximately 0.0167 s or 16.67 ms.
    if median >= 1.0:
        return values / 1000.0, False
    return values, False


def _nearest_annotations(
    source_times: np.ndarray,
    target_times: np.ndarray,
    values: np.ndarray,
    fs: float,
) -> np.ndarray:
    """Assign labels only to near-original sample times; never interpolate labels."""
    output = np.full(target_times.shape, np.nan, dtype=float)
    if source_times.size == 0:
        return output
    right = np.searchsorted(source_times, target_times, side="left")
    left = np.clip(right - 1, 0, source_times.size - 1)
    right_clip = np.clip(right, 0, source_times.size - 1)
    dl = np.abs(target_times - source_times[left])
    dr = np.abs(target_times - source_times[right_clip])
    choose_right = dr < dl
    chosen = np.where(choose_right, right_clip, left)
    distance = np.minimum(dl, dr)
    tolerance = (0.51 / fs) + 1e-9
    valid = (distance <= tolerance) & np.isfinite(values[chosen])
    output[valid] = values[chosen[valid]]
    return output


def _limited_linear_interpolation(
    source_times: np.ndarray,
    source_values: np.ndarray,
    target_times: np.ndarray,
    max_gap_sec: float,
) -> np.ndarray:
    """Interpolate sensor values only where the bracketing observations are close enough."""
    output = np.full(target_times.shape, np.nan, dtype=float)
    finite = np.isfinite(source_values) & np.isfinite(source_times)
    tx = source_times[finite]
    vx = source_values[finite]
    if tx.size == 0:
        return output
    if tx.size == 1:
        exact = np.isclose(target_times, tx[0], atol=1e-9, rtol=0)
        output[exact] = vx[0]
        return output

    right = np.searchsorted(tx, target_times, side="left")
    exact_idx = np.clip(right, 0, tx.size - 1)
    exact = (right < tx.size) & np.isclose(tx[exact_idx], target_times, atol=1e-8, rtol=0)
    output[exact] = vx[exact_idx[exact]]

    needs_interp = ~exact & (right > 0) & (right < tx.size)
    if np.any(needs_interp):
        ri = right[needs_interp]
        li = ri - 1
        spans = tx[ri] - tx[li]
        allowed = (spans > 0) & (spans <= max_gap_sec + 1e-9)
        target = target_times[needs_interp]
        frac = np.zeros_like(target)
        frac[allowed] = (target[allowed] - tx[li[allowed]]) / spans[allowed]
        interpolated = vx[li] + frac * (vx[ri] - vx[li])
        local = output[needs_interp]
        local[allowed] = interpolated[allowed]
        output[needs_interp] = local
    return output


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if mask.size == 0:
        return []
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _filter_segment(values: np.ndarray, config: PreparationConfig) -> tuple[np.ndarray, np.ndarray]:
    min_len = max(32, int(round(1.0 * config.fs)))
    if values.shape[0] < min_len:
        raise ValueError(f"Segment quá ngắn để lọc ổn định: {values.shape[0]} samples.")
    sos_activity = signal.butter(
        config.filter_order,
        config.activity_lowpass_hz,
        btype="lowpass",
        fs=config.fs,
        output="sos",
    )
    sos_fog = signal.butter(
        config.filter_order,
        (config.fog_bandpass_low_hz, config.fog_bandpass_high_hz),
        btype="bandpass",
        fs=config.fs,
        output="sos",
    )
    try:
        activity = signal.sosfiltfilt(sos_activity, values, axis=0)
        fog = signal.sosfiltfilt(sos_fog, values, axis=0)
    except ValueError as exc:
        raise ValueError(f"Không đủ mẫu để áp dụng zero-phase filter: {values.shape[0]} samples.") from exc
    return activity.astype(np.float32), fog.astype(np.float32)


def _make_recording_id(subject: int, session: int, task: int) -> str:
    return f"S{subject:02d}Session{session:02d}Task{task:02d}"


def _subject_name(value: object) -> tuple[int, str]:
    number = int(value)
    if number < 1:
        raise ValueError(f"subjectID không hợp lệ: {value}")
    return number, f"S{number:02d}"


def _process_recording_group(
    group: pd.DataFrame,
    schema: dict[str, object],
    config: PreparationConfig,
    source_file: str,
    segment_id_start: int,
    window_id_start: int,
    timestamps_inferred: bool,
) -> tuple[list[dict[str, np.ndarray]], list[dict[str, object]], int, int, list[str]]:
    subject_col = str(schema["subject"])
    session_col = schema["session"]
    task_col = schema["task"]
    timestamp_col = schema["timestamp"]
    fog_col = str(schema["fog"])
    activity_col = str(schema["activity"])
    severity_col = schema["severity"]
    signal_cols: dict[str, str] = schema["signals"]  # type: ignore[assignment]

    subject_num, subject_id = _subject_name(group[subject_col].iloc[0])
    recording_col = schema.get("recording_id")
    if recording_col:
        recording_id = str(group[str(recording_col)].iloc[0])
    else:
        session_num = int(group[str(session_col)].iloc[0]) if session_col else 1
        task_num = int(group[str(task_col)].iloc[0]) if task_col else 1
        recording_id = _make_recording_id(subject_num, session_num, task_num)

    work = group.copy()
    if timestamp_col:
        times, inferred = _timestamp_seconds(work[str(timestamp_col)], str(timestamp_col), config.fs)
        timestamps_inferred = timestamps_inferred or inferred
    else:
        times, _ = _timestamp_seconds(pd.Series(np.arange(len(work))), None, config.fs)
        timestamps_inferred = True
    work["__time_s"] = times
    work = work.sort_values("__time_s", kind="stable").reset_index(drop=True)
    times = work["__time_s"].to_numpy(dtype=float)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{recording_id}: timestamp bị trùng hoặc không tăng.")

    signal_values = np.column_stack([
        pd.to_numeric(work[signal_cols[channel]], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(float)
        * _channel_scale_factor(channel, signal_cols[channel])[0]
        for channel in config.channels
    ])
    fog_values = pd.to_numeric(work[fog_col], errors="coerce").to_numpy(float)
    activity_values = pd.to_numeric(work[activity_col], errors="coerce").to_numpy(float)
    severity_values = (
        pd.to_numeric(work[str(severity_col)], errors="coerce").to_numpy(float)
        if severity_col else np.full(len(work), np.nan, dtype=float)
    )
    fog_label_encoding = str(schema.get("fog_label_encoding", "Binary FOG 0/1"))
    if np.isinf(fog_values).any() or np.any(np.isfinite(fog_values) & ~np.isin(fog_values, [0, 1])):
        raise ValueError(f"{recording_id}: nhãn FOG sau chuẩn hóa phải chứa 0/1 hoặc missing.")
    # Activity code 0 is an explicit Unknown/Unannotated state in some
    # recording-level files. It is NOT an eighth class and does not invalidate
    # the independent FOG label. Missing Activity values are treated the same
    # way for supervised Activity training. Other finite codes remain errors.
    valid_activity_values = activity_values[np.isfinite(activity_values)]
    allowed_activity_values = np.asarray((0, *ACTIVITY_CODES), dtype=float)
    if valid_activity_values.size and not np.isin(valid_activity_values, allowed_activity_values).all():
        bad = np.unique(valid_activity_values[~np.isin(valid_activity_values, allowed_activity_values)])
        raise ValueError(
            f"{recording_id}: activity chỉ được nằm trong 0..7; 0=Unknown, "
            f"giá trị không hợp lệ {bad[:10].tolist()}."
        )

    # Split at timestamp gaps greater than the configured threshold.
    break_idx = np.flatnonzero(np.diff(times) > config.gap_threshold_sec) + 1
    raw_chunks = np.split(np.arange(len(work)), break_idx)
    windows: list[dict[str, np.ndarray]] = []
    manifest: list[dict[str, object]] = []
    sample_annotations: list[dict[str, np.ndarray]] = []
    segment_id = segment_id_start
    window_id = window_id_start
    warnings: list[str] = []
    window_samples = int(round(config.window_sec * config.fs))
    step_samples = max(1, int(round(window_samples * (1.0 - config.overlap_pct / 100.0))))

    for raw_idx in raw_chunks:
        if raw_idx.size < 2:
            continue
        raw_t = times[raw_idx]
        # Build a strictly 60-Hz time grid without extrapolating past observed data.
        # Round the interval count to avoid losing the final sample through
        # floating-point representation of millisecond timestamps (e.g. 6.983333 * 60).
        n_grid = int(np.round((raw_t[-1] - raw_t[0]) * config.fs)) + 1
        if n_grid < 1:
            continue
        grid_t = raw_t[0] + np.arange(n_grid, dtype=float) / config.fs
        # Timestamp columns are rounded to ~1 ms in some recording exports.
        # If rounding places the nominal final grid point a fraction of a
        # millisecond beyond the observed endpoint, snap it to the endpoint
        # instead of dropping the final sample (no extrapolation is performed).
        endpoint_error = float(grid_t[-1] - raw_t[-1])
        if abs(endpoint_error) <= 0.0015:
            grid_t[-1] = raw_t[-1]
        raw_signals = signal_values[raw_idx]
        grid_signals = np.column_stack([
            _limited_linear_interpolation(raw_t, raw_signals[:, ch], grid_t, config.gap_threshold_sec)
            for ch in range(raw_signals.shape[1])
        ])
        raw_fog = fog_values[raw_idx]
        raw_activity = activity_values[raw_idx]
        raw_severity = severity_values[raw_idx]
        grid_fog = _nearest_annotations(raw_t, grid_t, raw_fog, config.fs)
        grid_activity = _nearest_annotations(raw_t, grid_t, raw_activity, config.fs)
        grid_severity = _nearest_annotations(raw_t, grid_t, raw_severity, config.fs)

        ankleL_finite = np.isfinite(grid_signals[:, 0:6]).all(axis=1)
        ankleR_finite = np.isfinite(grid_signals[:, 6:12]).all(axis=1)
        ankle_pair_finite = ankleL_finite & ankleR_finite
        is_3pos = (config.sensor_mode == "3pos")
        back_finite = (
            np.isfinite(grid_signals[:, 12:18]).all(axis=1)
            if is_3pos else np.zeros(len(grid_t), dtype=bool)
        )

        ankleL_finite = np.isfinite(grid_signals[:, 0:6]).all(axis=1)
        ankleR_finite = np.isfinite(grid_signals[:, 6:12]).all(axis=1)
        ankle_pair_finite = ankleL_finite & ankleR_finite
        is_3pos = (config.sensor_mode == "3pos")
        back_finite = (
            np.isfinite(grid_signals[:, 12:18]).all(axis=1)
            if is_3pos else np.zeros(len(grid_t), dtype=bool)
        )

        for run_start, run_end in _contiguous_true_runs(ankle_pair_finite):
            run_signals = grid_signals[run_start:run_end]
            run_times = grid_t[run_start:run_end]
            run_fog = grid_fog[run_start:run_end]
            run_activity = grid_activity[run_start:run_end]
            run_severity = grid_severity[run_start:run_end]
            run_ankleL_ok = ankleL_finite[run_start:run_end]
            run_ankleR_ok = ankleR_finite[run_start:run_end]
            run_back_ok = back_finite[run_start:run_end]
            current_segment_id = segment_id
            segment_id += 1
            sample_annotations.append({
                "time_s": run_times.astype(np.float64),
                "fog_label": run_fog.astype(np.float32),
                "activity_label": run_activity.astype(np.float32),
                "fog_severity": run_severity.astype(np.float32),
                "subject_id": np.asarray([subject_id] * len(run_times), dtype=str),
                "recording_id": np.asarray([recording_id] * len(run_times), dtype=str),
                "segment_id": np.full(len(run_times), current_segment_id, dtype=np.int32),
            })
            if run_signals.shape[0] < window_samples:
                continue

            if not is_3pos or run_back_ok.all():
                activity_filtered, fog_filtered = _filter_segment(run_signals, config)
            else:
                # Lọc 12 kênh cổ chân độc lập; với 6 kênh Back chỉ lọc trên các đoạn hữu hạn,
                # tuyệt đối không thay mẫu Back lỗi bằng 0.
                act_ank, fog_ank = _filter_segment(run_signals[:, 0:12], config)
                act_back = np.full((len(run_signals), 6), np.nan, dtype=np.float32)
                fog_back = np.full((len(run_signals), 6), np.nan, dtype=np.float32)
                min_filter_len = max(32, int(round(1.0 * config.fs)))
                for b_start, b_end in _contiguous_true_runs(run_back_ok):
                    if (b_end - b_start) >= min_filter_len:
                        sub_act, sub_fog = _filter_segment(run_signals[b_start:b_end, 12:18], config)
                        act_back[b_start:b_end] = sub_act
                        fog_back[b_start:b_end] = sub_fog
                activity_filtered = np.concatenate([act_ank, act_back], axis=1)
                fog_filtered = np.concatenate([fog_ank, fog_back], axis=1)

            for start in range(0, len(run_signals) - window_samples + 1, step_samples):
                stop = start + window_samples
                fog_labels = run_fog[start:stop]
                activity_labels = run_activity[start:stop]
                fog_valid = np.isfinite(fog_labels)
                # Only labels 1..7 are supervised Activity annotations. Code 0
                # and NaN are Unknown and must not be counted as an activity.
                activity_valid = np.isfinite(activity_labels) & np.isin(activity_labels, ACTIVITY_CODES)
                fog_coverage = float(np.mean(fog_valid))
                activity_coverage = float(np.mean(activity_valid))
                # Window retention is controlled by FOG annotation coverage only.
                # Activity=0 must never delete an otherwise valid FOG/Non-FOG row.
                if fog_coverage < config.min_label_coverage:
                    continue

                fog_ratio = float(np.mean(fog_labels[fog_valid] == 1))
                y = int(fog_ratio >= config.fog_threshold)
                activity_int = activity_labels[activity_valid].astype(int)
                activity_counts = np.bincount(activity_int - 1, minlength=7).astype(np.float32)
                n_activity_valid = int(activity_counts.sum())
                if n_activity_valid > 0:
                    activity_target = activity_counts / float(n_activity_valid)
                else:
                    # All-zero target is a sentinel only. CNN training MUST use
                    # activity_supervision_mask / activity_loss_weight.
                    activity_target = np.zeros(7, dtype=np.float32)
                activity_supervision_mask = bool(
                    activity_coverage >= config.activity_min_train_coverage
                )
                activity_partial_mask = bool(
                    activity_coverage >= config.activity_partial_coverage
                )
                activity_loss_weight = float(activity_coverage)
                activity_zero_count = int(np.sum(np.isfinite(activity_labels) & (activity_labels == 0)))
                activity_missing_count = int(np.sum(~np.isfinite(activity_labels)))
                activity_unknown_count = activity_zero_count + activity_missing_count
                if activity_supervision_mask and not np.isclose(float(activity_target.sum()), 1.0, atol=1e-6):
                    raise RuntimeError("Activity soft target hợp lệ phải có tổng bằng 1.")

                win_ankleL_finite = bool(run_ankleL_ok[start:stop].all())
                win_ankleR_finite = bool(run_ankleR_ok[start:stop].all())
                win_ankle_pair_finite = bool(win_ankleL_finite and win_ankleR_finite)
                win_back_finite = bool(run_back_ok[start:stop].all()) if is_3pos else False
                win_full_3pos_finite = bool(win_ankle_pair_finite and win_back_finite) if is_3pos else False

                x_activity = activity_filtered[start:stop]
                x_fog = fog_filtered[start:stop]
                start_time = float(run_times[start])
                end_exclusive = float(start_time + config.window_sec)
                last_sample_time = float(run_times[stop - 1])

                windows.append({
                    "X_activity": x_activity.astype(np.float32, copy=False),
                    "X_fog": x_fog.astype(np.float32, copy=False),
                    "activity_target": activity_target.astype(np.float32),
                    "y": np.asarray(y, dtype=np.int8),
                    "fog_ratio": np.asarray(fog_ratio, dtype=np.float32),
                    "fog_coverage": np.asarray(fog_coverage, dtype=np.float32),
                    "activity_coverage": np.asarray(activity_coverage, dtype=np.float32),
                    "activity_supervision_mask": np.asarray(activity_supervision_mask, dtype=np.bool_),
                    "activity_partial_mask": np.asarray(activity_partial_mask, dtype=np.bool_),
                    "activity_loss_weight": np.asarray(activity_loss_weight, dtype=np.float32),
                    "activity_zero_count": np.asarray(activity_zero_count, dtype=np.int16),
                    "activity_missing_count": np.asarray(activity_missing_count, dtype=np.int16),
                    "activity_unknown_count": np.asarray(activity_unknown_count, dtype=np.int16),
                    "ankleL_finite_mask": np.asarray(win_ankleL_finite, dtype=np.bool_),
                    "ankleR_finite_mask": np.asarray(win_ankleR_finite, dtype=np.bool_),
                    "back_finite_mask": np.asarray(win_back_finite, dtype=np.bool_),
                    "ankle_pair_finite_mask": np.asarray(win_ankle_pair_finite, dtype=np.bool_),
                    "full_3pos_finite_mask": np.asarray(win_full_3pos_finite, dtype=np.bool_),
                })
                session_value = int(group[str(session_col)].iloc[0]) if session_col else -1
                task_value = int(group[str(task_col)].iloc[0]) if task_col else -1
                manifest.append({
                    "Subject_ID": subject_id,
                    "Session_ID": session_value,
                    "Task_ID": task_value,
                    "Recording_ID": recording_id,
                    "Segment_ID": int(current_segment_id),
                    "Window_ID": int(window_id),
                    "Window_Index_In_Segment": int(start // step_samples),
                    "Start_Time_S": start_time,
                    "End_Time_S_Exclusive": end_exclusive,
                    "Last_Sample_Time_S": last_sample_time,
                    "Window_Available_Time_S": end_exclusive,
                    "FOG_Ratio": fog_ratio,
                    "Binary_Label": y,
                    "FOG_Label_Coverage": fog_coverage,
                    "FOG_Label_Encoding": fog_label_encoding,
                    "Sensor_Units": "acc:g;gyro:deg/s",
                    "AnkleL_Finite_Mask": win_ankleL_finite,
                    "AnkleR_Finite_Mask": win_ankleR_finite,
                    "Back_Finite_Mask": win_back_finite,
                    "Ankle_Pair_Finite_Mask": win_ankle_pair_finite,
                    "Full_3Pos_Finite_Mask": win_full_3pos_finite,
                    "Activity_Label_Coverage": activity_coverage,
                    "Activity_Zero_Samples": activity_zero_count,
                    "Activity_Missing_Samples": activity_missing_count,
                    "Activity_Unknown_Samples": activity_unknown_count,
                    "Activity_Supervision_Mask": activity_supervision_mask,
                    "Activity_Partial_Mask": activity_partial_mask,
                    "Activity_Loss_Weight": activity_loss_weight,
                    "Activity_Target_Status": (
                        "supervised" if activity_supervision_mask else
                        "partial" if activity_partial_mask else
                        "low_coverage" if activity_coverage > 0 else "unknown"
                    ),
                    "Activity_Target": json.dumps(activity_target.tolist()),
                    "Source_File": source_file,
                    "Timestamps_Inferred": bool(timestamps_inferred),
                })
                window_id += 1

    if not windows:
        warnings.append(f"{recording_id}: không tạo được window hợp lệ.")
    return windows, manifest, sample_annotations, segment_id, window_id, warnings


def sample_annotations_to_frame(arrays: dict[str, np.ndarray]) -> pd.DataFrame:
    """Return sample-level annotations preserved on the regular 60-Hz grid."""
    return pd.DataFrame({
        "Subject_ID": arrays["sample_subject_id"],
        "Recording_ID": arrays["sample_recording_id"],
        "Segment_ID": arrays["sample_segment_id"],
        "Timestamp_S": arrays["sample_time_s"],
        "FOG_Label": arrays["sample_fog_label"],
        "Activity_Label": arrays["sample_activity_label"],
        "FOG_Severity": arrays["sample_fog_severity"],
    })


def build_ground_truth_events(sample_annotations: pd.DataFrame, fs: float = DEFAULT_FS) -> pd.DataFrame:
    """Derive FOG episodes from preserved sample annotations, not window labels.

    Missing annotation samples break an episode rather than being imputed.
    Event end is exclusive: last positive sample time + one sample period.
    """
    columns = [
        "Event_ID", "Subject_ID", "Recording_ID", "Segment_ID",
        "Onset_Time_S", "Offset_Time_S_Exclusive", "Duration_S", "N_FOG_Samples",
        "Dominant_Activity",
    ]
    if sample_annotations.empty:
        return pd.DataFrame(columns=columns)
    records: list[dict[str, object]] = []
    event_counter = 0
    for keys, group in sample_annotations.groupby(["Subject_ID", "Recording_ID", "Segment_ID"], sort=False):
        group = group.sort_values("Timestamp_S", kind="stable").reset_index(drop=True)
        times = group["Timestamp_S"].to_numpy(float)
        fog = group["FOG_Label"].to_numpy(float)
        activity = group["Activity_Label"].to_numpy(float)
        positive = np.isfinite(fog) & (fog == 1)
        # A new run starts after non-FOG/missing labels or a discontinuous sample interval.
        run_starts: list[int] = []
        run_ends: list[int] = []
        active_start: Optional[int] = None
        max_step = (1.5 / fs) + 1e-8
        for i in range(len(fog)):
            contiguous = (
                i > 0 and positive[i] and positive[i - 1]
                and (times[i] - times[i - 1]) <= max_step
            )
            if positive[i] and active_start is None:
                active_start = i
            elif positive[i] and active_start is not None and not contiguous:
                run_starts.append(active_start)
                run_ends.append(i)
                active_start = i
            elif not positive[i] and active_start is not None:
                run_starts.append(active_start)
                run_ends.append(i)
                active_start = None
        if active_start is not None:
            run_starts.append(active_start)
            run_ends.append(len(fog))

        for start, end in zip(run_starts, run_ends):
            event_activity = activity[start:end]
            event_activity = event_activity[
                np.isfinite(event_activity) & np.isin(event_activity, ACTIVITY_CODES)
            ]
            if event_activity.size:
                vals, counts = np.unique(event_activity.astype(int), return_counts=True)
                dominant_activity = int(vals[np.argmax(counts)])
            else:
                dominant_activity = -1
            onset = float(times[start])
            offset = float(times[end - 1] + (1.0 / fs))
            records.append({
                "Event_ID": int(event_counter),
                "Subject_ID": str(keys[0]),
                "Recording_ID": str(keys[1]),
                "Segment_ID": int(keys[2]),
                "Onset_Time_S": onset,
                "Offset_Time_S_Exclusive": offset,
                "Duration_S": max(0.0, offset - onset),
                "N_FOG_Samples": int(end - start),
                "Dominant_Activity": dominant_activity,
            })
            event_counter += 1
    return pd.DataFrame(records, columns=columns)


def prepare_dataframe(
    df: pd.DataFrame,
    config: Optional[PreparationConfig] = None,
    source_file: str = "<dataframe>",
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, object]]:
    """Create dual-branch windows from one FoG-STAR sensor dataframe."""
    config = config or PreparationConfig()
    config.validate()
    if df.empty:
        raise ValueError("Input CSV rỗng.")

    # Per-recording exports such as S01R01.csv may omit subjectID/sessionID/taskID.
    # In that case infer only the identity from the filename; labels and signals
    # must still be present as actual CSV columns.
    work_df = df.copy()
    filename_identity = _infer_identity_from_filename(source_file)
    initial_cmap = _column_map(work_df.columns)
    subject_existing = _resolve_column(
        initial_cmap, ("subjectID", "subject_id", "Subject_ID"), required=False
    )
    if subject_existing is None:
        if filename_identity is None:
            available = ", ".join(str(c) for c in work_df.columns)
            raise ValueError(
                "Không tìm thấy cột subjectID/subject_id/Subject_ID và không thể suy ra "
                "Subject_ID từ tên file. Với recording đơn, dùng tên dạng S01R01.csv. "
                f"Các cột hiện có: {available}"
            )
        work_df["subjectID"] = int(filename_identity["subject_num"])

    try:
        schema = _resolve_schema(work_df, config.channels)
    except ValueError as exc:
        available = ", ".join(str(c) for c in work_df.columns)
        raise ValueError(f"{exc} Các cột hiện có trong CSV: {available}") from exc

    # Normalize the label encoding globally, before grouping by task/session.
    # Otherwise a task containing only Label=1 could be mistaken for binary
    # 1=FOG even though the complete recording uses legacy 1=Non-FOG, 2=FOG.
    original_fog_col = str(schema["fog"])
    original_severity_col = schema.get("severity")
    severity_for_mapping = (
        pd.to_numeric(work_df[str(original_severity_col)], errors="coerce").to_numpy(float)
        if original_severity_col else None
    )
    normalized_fog, fog_label_encoding = _normalize_fog_labels(
        pd.to_numeric(work_df[original_fog_col], errors="coerce").to_numpy(float),
        original_fog_col,
        severity_for_mapping,
        Path(source_file).name,
    )
    work_df["__fog_binary"] = normalized_fog
    schema["fog"] = "__fog_binary"
    schema["fog_label_encoding"] = fog_label_encoding

    # If recording-level CSV has no explicit recording/session/task identifiers,
    # preserve its filename identity instead of collapsing every file into the
    # same default SxxSession01Task01 recording.
    if (schema.get("recording_id") is None and filename_identity is not None
            and (schema.get("session") is None or schema.get("task") is None)):
        work_df["recordingID"] = str(filename_identity["recording_id"])
        schema["recording_id"] = "recordingID"

    subject_col = str(schema["subject"])
    session_col = schema["session"]
    task_col = schema["task"]
    recording_col = schema.get("recording_id")
    group_cols = [subject_col]
    if recording_col:
        group_cols.append(str(recording_col))
    if session_col:
        group_cols.append(str(session_col))
    if task_col:
        group_cols.append(str(task_col))

    # The data file is expected to contain one recording per subject/session/task.
    windows_all: list[dict[str, np.ndarray]] = []
    manifest_all: list[dict[str, object]] = []
    sample_annotations_all: list[dict[str, np.ndarray]] = []
    warnings: list[str] = []
    segment_id = 0
    window_id = 0
    timestamps_inferred = schema["timestamp"] is None

    for _, group in work_df.groupby(group_cols, sort=False, dropna=False):
        group_windows, group_manifest, group_samples, segment_id, window_id, group_warnings = _process_recording_group(
            group,
            schema,
            config,
            source_file,
            segment_id,
            window_id,
            timestamps_inferred,
        )
        windows_all.extend(group_windows)
        manifest_all.extend(group_manifest)
        sample_annotations_all.extend(group_samples)
        warnings.extend(group_warnings)

    if not windows_all:
        raise ValueError("Không tạo được window hợp lệ. Kiểm tra timestamp, gap, nhãn và độ dài Segment.")

    arrays: dict[str, np.ndarray] = {
        "X_activity": np.stack([item["X_activity"] for item in windows_all]).astype(np.float32),
        "X_fog": np.stack([item["X_fog"] for item in windows_all]).astype(np.float32),
        "activity_target": np.stack([item["activity_target"] for item in windows_all]).astype(np.float32),
        "y": np.asarray([item["y"] for item in windows_all], dtype=np.int8),
        "fog_ratio": np.asarray([item["fog_ratio"] for item in windows_all], dtype=np.float32),
        "fog_coverage": np.asarray([item["fog_coverage"] for item in windows_all], dtype=np.float32),
        "activity_coverage": np.asarray([item["activity_coverage"] for item in windows_all], dtype=np.float32),
        "activity_supervision_mask": np.asarray([item["activity_supervision_mask"] for item in windows_all], dtype=np.bool_),
        "activity_partial_mask": np.asarray([item["activity_partial_mask"] for item in windows_all], dtype=np.bool_),
        "activity_loss_weight": np.asarray([item["activity_loss_weight"] for item in windows_all], dtype=np.float32),
        "activity_zero_count": np.asarray([item["activity_zero_count"] for item in windows_all], dtype=np.int16),
        "activity_missing_count": np.asarray([item["activity_missing_count"] for item in windows_all], dtype=np.int16),
        "activity_unknown_count": np.asarray([item["activity_unknown_count"] for item in windows_all], dtype=np.int16),
        "ankleL_finite_mask": np.asarray([item["ankleL_finite_mask"] for item in windows_all], dtype=np.bool_),
        "ankleR_finite_mask": np.asarray([item["ankleR_finite_mask"] for item in windows_all], dtype=np.bool_),
        "back_finite_mask": np.asarray([item["back_finite_mask"] for item in windows_all], dtype=np.bool_),
        "ankle_pair_finite_mask": np.asarray([item["ankle_pair_finite_mask"] for item in windows_all], dtype=np.bool_),
        "full_3pos_finite_mask": np.asarray([item["full_3pos_finite_mask"] for item in windows_all], dtype=np.bool_),
        "subject_id": np.asarray([row["Subject_ID"] for row in manifest_all], dtype=str),
        "session_id": np.asarray([row["Session_ID"] for row in manifest_all], dtype=np.int32),
        "task_id": np.asarray([row["Task_ID"] for row in manifest_all], dtype=np.int32),
        "recording_id": np.asarray([row["Recording_ID"] for row in manifest_all], dtype=str),
        "segment_id": np.asarray([row["Segment_ID"] for row in manifest_all], dtype=np.int32),
        "window_id": np.asarray([row["Window_ID"] for row in manifest_all], dtype=np.int64),
        "window_start_s": np.asarray([row["Start_Time_S"] for row in manifest_all], dtype=np.float64),
        "window_end_s_exclusive": np.asarray([row["End_Time_S_Exclusive"] for row in manifest_all], dtype=np.float64),
        "window_available_time_s": np.asarray([row["Window_Available_Time_S"] for row in manifest_all], dtype=np.float64),
        "channel_names": np.asarray(config.channels, dtype=str),
        "activity_names": np.asarray(ACTIVITY_NAMES, dtype=str),
        "activity_codes": np.asarray(ACTIVITY_CODES, dtype=np.int8),
    }
    manifest = pd.DataFrame(manifest_all)
    sample_keys = ("time_s", "fog_label", "activity_label", "fog_severity", "subject_id", "recording_id", "segment_id")
    sample_arrays = {
        f"sample_{key}": np.concatenate([item[key] for item in sample_annotations_all], axis=0)
        for key in sample_keys
    }
    arrays.update(sample_arrays)
    events = build_ground_truth_events(sample_annotations_to_frame(arrays), config.fs)
    summary = {
        "preparation_version": PREPARATION_VERSION,
        "sensor_mode": config.sensor_mode,
        "sensor_schema_sha256": sensor_schema_sha256(config.sensor_mode),
        "config": asdict(config),
        "source_file": source_file,
        "n_windows": int(len(manifest)),
        "n_subjects": int(manifest["Subject_ID"].nunique()),
        "n_recordings": int(manifest["Recording_ID"].nunique()),
        "n_segments": int(manifest[["Recording_ID", "Segment_ID"]].drop_duplicates().shape[0]),
        "n_fog_windows": int(np.sum(arrays["y"] == 1)),
        "n_nonfog_windows": int(np.sum(arrays["y"] == 0)),
        "n_windows_with_partial_fog": int(np.sum((arrays["fog_ratio"] > 0) & (arrays["fog_ratio"] < 1))),
        "n_sample_annotations": int(len(arrays["sample_time_s"])),
        "n_ground_truth_fog_episodes": int(len(events)),
        "channel_column_mapping": {key: value for key, value in schema["signals"].items()},
        "fog_label_encodings": sorted(manifest["FOG_Label_Encoding"].dropna().unique().tolist()),
        "activity_class_window_counts": {
            name: int(np.sum(arrays["activity_target"][:, index] > 0))
            for index, name in enumerate(ACTIVITY_NAMES)
        },
        "activity_sample_counts": {
            name: int(np.sum(np.isfinite(arrays["sample_activity_label"]) & (arrays["sample_activity_label"] == code)))
            for code, name in enumerate(ACTIVITY_NAMES, start=1)
        },
        "n_activity_unknown_samples": int(np.sum(
            ~np.isfinite(arrays["sample_activity_label"]) | (arrays["sample_activity_label"] == 0)
        )),
        "n_activity_unknown_samples_fog": int(np.sum(
            ((~np.isfinite(arrays["sample_activity_label"])) | (arrays["sample_activity_label"] == 0))
            & (arrays["sample_fog_label"] == 1)
        )),
        "n_activity_unknown_samples_nonfog": int(np.sum(
            ((~np.isfinite(arrays["sample_activity_label"])) | (arrays["sample_activity_label"] == 0))
            & (arrays["sample_fog_label"] == 0)
        )),
        "n_windows_activity_supervised": int(np.sum(arrays["activity_supervision_mask"])),
        "n_windows_activity_supervised_fog": int(np.sum(arrays["activity_supervision_mask"] & (arrays["y"] == 1))),
        "n_windows_activity_supervised_nonfog": int(np.sum(arrays["activity_supervision_mask"] & (arrays["y"] == 0))),
        "n_windows_activity_partial": int(np.sum(
            arrays["activity_partial_mask"] & ~arrays["activity_supervision_mask"]
        )),
        "n_windows_activity_low_coverage": int(np.sum(
            (arrays["activity_coverage"] > 0) & ~arrays["activity_partial_mask"]
        )),
        "n_windows_activity_unknown": int(np.sum(arrays["activity_coverage"] == 0)),
        "activity_coverage_thresholds": {
            "primary_cnn_supervision": config.activity_min_train_coverage,
            "partial_ablation": config.activity_partial_coverage,
        },
        "warnings": warnings,
        "signal_unit_handling": {
            "conversion_applied": any(
                _channel_scale_factor(channel, column)[0] != 1.0
                for channel, column in schema["signals"].items()
            ),
            "canonical_units": {"accelerometer": "g", "gyroscope": "deg/s"},
            "channel_conversions": {
                channel: {
                    "source_column": column,
                    "scale_factor": _channel_scale_factor(channel, column)[0],
                    "output_unit": _channel_scale_factor(channel, column)[1],
                    "rule": _channel_scale_factor(channel, column)[2],
                }
                for channel, column in schema["signals"].items()
            },
            "note": "Values are converted to FoG-STAR canonical physical units before filtering. For the supplied recording-level derivative, *_mg values are numerically 1000x the official values; this applies to both Acc (g) and Gyro (deg/s), despite the misleading gyro suffix.",
        },
        "notes": [
            "Labels are never interpolated; near-sample annotations are assigned to the 60-Hz grid.",
            "Activity code 0 and missing Activity are Unknown, not an eighth class; they do not remove FOG windows.",
            "activity_target is normalized over known Activity codes 1..7; all-zero target means no known Activity and must be masked from CNN loss.",
            "Short signal gaps are linearly interpolated only when bracketing observations are within gap_threshold_sec.",
            "Window end is stored as an exclusive time boundary; window_available_time_s is the nominal time when 120 samples are available.",
            "X_activity is zero-phase low-pass filtered; it is suitable for offline training, not directly for causal real-time inference.",
            "X_fog is zero-phase band-pass filtered; real-time deployment requires a separate causal preprocessing path.",
        ],
    }
    return arrays, manifest, summary


def prepare_csv_files(
    paths: Iterable[str | Path],
    config: Optional[PreparationConfig] = None,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, object]]:
    config = config or PreparationConfig()
    paths = list(paths)
    all_arrays: list[dict[str, np.ndarray]] = []
    all_manifest: list[pd.DataFrame] = []
    all_summaries: list[dict[str, object]] = []
    seen_recordings: set[str] = set()
    global_segment_offset = 0
    global_window_offset = 0
    for raw_path in paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy input: {path}")
        if path.suffix.lower() != ".csv":
            raise ValueError(f"Chỉ hỗ trợ CSV sensor_data.csv ở giai đoạn này: {path}")
        df = pd.read_csv(path)
        arrays, manifest, summary = prepare_dataframe(df, config, str(path))
        duplicate = seen_recordings.intersection(set(manifest["Recording_ID"].unique()))
        if duplicate:
            raise ValueError("Recording bị trùng giữa input files: " + ", ".join(sorted(duplicate)[:10]))
        seen_recordings.update(manifest["Recording_ID"].unique())
        if global_segment_offset or global_window_offset:
            manifest = manifest.copy()
            manifest["Segment_ID"] += global_segment_offset
            manifest["Window_ID"] += global_window_offset
            arrays["segment_id"] = arrays["segment_id"] + global_segment_offset
            arrays["sample_segment_id"] = arrays["sample_segment_id"] + global_segment_offset
            arrays["window_id"] = arrays["window_id"] + global_window_offset
        global_segment_offset = int(arrays["sample_segment_id"].max()) + 1
        global_window_offset = int(arrays["window_id"].max()) + 1
        arrays["source_file"] = np.asarray([str(path)] * len(manifest), dtype=str)
        all_arrays.append(arrays)
        all_manifest.append(manifest)
        all_summaries.append(summary)

    if not all_arrays:
        raise ValueError("Không có CSV input.")
    merged: dict[str, np.ndarray] = {}
    concat_keys = (
        "X_activity", "X_fog", "activity_target", "y", "fog_ratio", "fog_coverage",
        "activity_coverage", "activity_supervision_mask", "activity_partial_mask", "activity_loss_weight",
        "activity_zero_count", "activity_missing_count", "activity_unknown_count",
        "ankleL_finite_mask", "ankleR_finite_mask", "back_finite_mask",
        "ankle_pair_finite_mask", "full_3pos_finite_mask",
        "subject_id", "session_id", "task_id", "recording_id", "segment_id", "window_id",
        "window_start_s", "window_end_s_exclusive", "window_available_time_s", "source_file",
        "sample_time_s", "sample_fog_label", "sample_activity_label", "sample_fog_severity",
        "sample_subject_id", "sample_recording_id", "sample_segment_id",
    )
    for key in concat_keys:
        merged[key] = np.concatenate([item[key] for item in all_arrays], axis=0)
    merged["channel_names"] = all_arrays[0]["channel_names"]
    merged["activity_names"] = all_arrays[0]["activity_names"]
    merged["activity_codes"] = all_arrays[0]["activity_codes"]
    merged["config_json"] = np.asarray(json.dumps(asdict(config), ensure_ascii=False))
    manifest = pd.concat(all_manifest, ignore_index=True)
    summary = {
        "preparation_version": PREPARATION_VERSION,
        "sensor_mode": config.sensor_mode,
        "sensor_schema_sha256": sensor_schema_sha256(config.sensor_mode),
        "config": asdict(config),
        "input_files": [str(Path(p).expanduser().resolve()) for p in paths],
        "n_windows": int(len(manifest)),
        "n_subjects": int(manifest["Subject_ID"].nunique()),
        "n_recordings": int(manifest["Recording_ID"].nunique()),
        "n_segments": int(manifest[["Recording_ID", "Segment_ID"]].drop_duplicates().shape[0]),
        "n_fog_windows": int(np.sum(merged["y"] == 1)),
        "n_nonfog_windows": int(np.sum(merged["y"] == 0)),
        "n_windows_with_partial_fog": int(np.sum((merged["fog_ratio"] > 0) & (merged["fog_ratio"] < 1))),
        "n_sample_annotations": int(len(merged["sample_time_s"])),
        "n_ground_truth_fog_episodes": int(len(build_ground_truth_events(sample_annotations_to_frame(merged), config.fs))),
        "channel_column_mapping": all_summaries[0].get("channel_column_mapping", {}),
        "fog_label_encodings": sorted({
            encoding for item in all_summaries for encoding in item.get("fog_label_encodings", [])
        }),
        "signal_unit_handling": {
            "canonical_units": {"accelerometer": "g", "gyroscope": "deg/s"},
            "per_input_file": {
                str(Path(item.get("source_file", "unknown")).name): item.get("signal_unit_handling", {})
                for item in all_summaries
            },
            "conversion_applied": any(
                bool(item.get("signal_unit_handling", {}).get("conversion_applied", False))
                for item in all_summaries
            ),
            "note": "Each file is normalized independently according to its actual channel suffixes; inspect per_input_file before combining datasets.",
        },
        "activity_class_window_counts": {
            name: int(np.sum(merged["activity_target"][:, index] > 0))
            for index, name in enumerate(ACTIVITY_NAMES)
        },
        "activity_sample_counts": {
            name: int(np.sum(np.isfinite(merged["sample_activity_label"]) & (merged["sample_activity_label"] == code)))
            for code, name in enumerate(ACTIVITY_NAMES, start=1)
        },
        "n_activity_unknown_samples": int(np.sum(
            ~np.isfinite(merged["sample_activity_label"]) | (merged["sample_activity_label"] == 0)
        )),
        "n_activity_unknown_samples_fog": int(np.sum(
            ((~np.isfinite(merged["sample_activity_label"])) | (merged["sample_activity_label"] == 0))
            & (merged["sample_fog_label"] == 1)
        )),
        "n_activity_unknown_samples_nonfog": int(np.sum(
            ((~np.isfinite(merged["sample_activity_label"])) | (merged["sample_activity_label"] == 0))
            & (merged["sample_fog_label"] == 0)
        )),
        "n_windows_activity_supervised": int(np.sum(merged["activity_supervision_mask"])),
        "n_windows_activity_supervised_fog": int(np.sum(merged["activity_supervision_mask"] & (merged["y"] == 1))),
        "n_windows_activity_supervised_nonfog": int(np.sum(merged["activity_supervision_mask"] & (merged["y"] == 0))),
        "n_windows_activity_partial": int(np.sum(
            merged["activity_partial_mask"] & ~merged["activity_supervision_mask"]
        )),
        "n_windows_activity_low_coverage": int(np.sum(
            (merged["activity_coverage"] > 0) & ~merged["activity_partial_mask"]
        )),
        "n_windows_activity_unknown": int(np.sum(merged["activity_coverage"] == 0)),
        "activity_coverage_thresholds": {
            "primary_cnn_supervision": config.activity_min_train_coverage,
            "partial_ablation": config.activity_partial_coverage,
        },
        "input_sha256": {
            str(Path(p).expanduser().resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in paths
        },
        "warnings": [warning for item in all_summaries for warning in item.get("warnings", [])],
        "notes": all_summaries[0].get("notes", []),
    }
    return merged, manifest, summary


def export_prepared_dataset(
    arrays: dict[str, np.ndarray],
    manifest: pd.DataFrame,
    summary: dict[str, object],
    output_prefix: str | Path,
) -> list[Path]:
    prefix = Path(output_prefix).expanduser().resolve()
    if prefix.suffix.lower() in {".npz", ".csv", ".json", ".py"}:
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path = prefix.with_suffix(".npz")
    manifest_path = Path(str(prefix) + "_manifest.csv")
    sample_path = Path(str(prefix) + "_sample_annotations.csv")
    events_path = Path(str(prefix) + "_ground_truth_events.csv")
    summary_path = Path(str(prefix) + "_summary.json")
    payload = dict(arrays)
    payload["preparation_version"] = np.asarray(PREPARATION_VERSION)
    np.savez_compressed(npz_path, **payload)
    manifest.to_csv(manifest_path, index=False)
    sample_annotations = sample_annotations_to_frame(arrays)
    sample_annotations.to_csv(sample_path, index=False)
    events = build_ground_truth_events(sample_annotations, float(summary["config"]["fs"]))
    events.to_csv(events_path, index=False)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return [npz_path, manifest_path, sample_path, events_path, summary_path]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare FoG-STAR dual-branch 12-channel windows for the Hybrid CNN-CFS-SVM pipeline."
    )
    parser.add_argument("--input", nargs="+", required=True, help="Path(s) to FoG-STAR sensor_data.csv or per-recording CSV")
    parser.add_argument("--output", required=True, help="Output prefix (file extension is optional), e.g. data/fogstar_hybrid")
    parser.add_argument("--fs", type=float, default=DEFAULT_FS)
    parser.add_argument("--gap-threshold", type=float, default=DEFAULT_GAP_THRESHOLD_SEC)
    parser.add_argument("--window-sec", type=float, default=DEFAULT_WINDOW_SEC)
    parser.add_argument("--overlap-pct", type=float, default=DEFAULT_OVERLAP_PCT)
    parser.add_argument("--fog-threshold", type=float, default=DEFAULT_FOG_THRESHOLD)
    parser.add_argument("--min-label-coverage", type=float, default=DEFAULT_MIN_LABEL_COVERAGE,
                        help="Minimum FOG annotation coverage required to retain a window.")
    parser.add_argument("--activity-train-coverage", type=float, default=DEFAULT_ACTIVITY_MIN_TRAIN_COVERAGE,
                        help="Activity coverage threshold for primary supervised CNN training mask.")
    parser.add_argument("--activity-partial-coverage", type=float, default=DEFAULT_ACTIVITY_PARTIAL_COVERAGE,
                        help="Coverage threshold for optional partial-label CNN ablation mask.")
    parser.add_argument("--activity-lowpass", type=float, default=20.0)
    parser.add_argument("--fog-lowcut", type=float, default=0.5)
    parser.add_argument("--fog-highcut", type=float, default=20.0)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--sensor-mode", choices=["2pos", "3pos"], default="2pos",
                        help="2pos: 12 kênh (ankleL+ankleR); 3pos: 18 kênh (ankleL+ankleR+back)",)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config = PreparationConfig(
            fs=args.fs,
            gap_threshold_sec=args.gap_threshold,
            window_sec=args.window_sec,
            overlap_pct=args.overlap_pct,
            fog_threshold=args.fog_threshold,
            min_label_coverage=args.min_label_coverage,
            activity_min_train_coverage=args.activity_train_coverage,
            activity_partial_coverage=args.activity_partial_coverage,
            activity_lowpass_hz=args.activity_lowpass,
            fog_bandpass_low_hz=args.fog_lowcut,
            fog_bandpass_high_hz=args.fog_highcut,
            filter_order=args.filter_order,
            sensor_mode=args.sensor_mode, 
        )
        config.validate()
        arrays, manifest, summary = prepare_csv_files(args.input, config)
        outputs = export_prepared_dataset(arrays, manifest, summary, args.output)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("\nCreated files:")
        for path in outputs:
            print(path)
        return 0
    except (ValueError, OSError, KeyError, pd.errors.ParserError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
