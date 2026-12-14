#!/usr/bin/env python3
"""Temporal QA Audit for FoG-STAR Sensor Failure Events.

Read-only diagnostic. It verifies whether Sample-and-Hold or Zero-fill
failure events overlap within each 2-second window and the same
Recording/Task/Session/Ankle.

Sample-and-Hold rule (strict): at least ``min_channels`` *same channel
identities* must remain simultaneously locked for at least
``min_overlap_samples``; the selected set must include both Acc and Gyro.
Adjacent sweep-line slices are merged only while that same channel set
remains active. A different channel taking over does not extend the run.

Zero-fill rule: each ZERO_FILL row is assumed to represent the ankle-level
accelerometer-magnitude condition produced by the raw audit
(||Acc|| < threshold). A single such event lasting long enough confirms
failure. Verify this assumption against the event CSV schema before relying
on ZERO_FILL results.

The script does not modify Raw CSVs, source reports, or NPZ files.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TEMPORAL_QA_VERSION = "sensor-temporal-qa-0.1.2"
FS_HZ = 60.0
EPS = 1e-9

STATUS_PRIORITY = {
    "ZERO_FILL_CONFIRMED": 5,
    "SIMULTANEOUS_PASS": 4,
    "INSUFFICIENT_OVERLAP": 3,
    "NON_SIMULTANEOUS": 2,
    "NO_FAILURE_EVENT": 1,
}

EVENT_REQUIRED_COLUMNS = {
    "recording_id", "task_id", "session_id", "side",
    "event_type", "start_s", "end_s_exclusive",
}
WINDOW_REQUIRED_COLUMNS = {
    "window_index", "subject_id", "recording_id", "task_id",
    "session_id", "segment_id", "window_start_s",
    "window_end_s_exclusive", "y_fog", "sensor_valid_mask",
    "sensor_quality_class",
}


def _empty_result(status: str = "NO_FAILURE_EVENT") -> dict[str, Any]:
    return {
        "status": status,
        "simultaneous_channels": 0,
        "simultaneous_channel_names": "",
        "peak_active_channels_during_overlap": 0,
        "overlap_samples": 0,
        "overlap_sec": 0.0,
        "zero_fill_samples": 0,
        "zero_fill_event_count": 0,
        "raw_event_channels": 0,
        "failed": False,
    }


def _as_int(value: Any, field: str) -> int:
    """Parse an integer-like CSV value while rejecting missing/non-integral data."""
    if pd.isna(value):
        raise ValueError(f"Missing value in required integer field: {field}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer value for {field}: {value!r}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise ValueError(f"Invalid integer value for {field}: {value!r}")
    return int(number)


def _as_finite_float(value: Any, field: str) -> float:
    if pd.isna(value):
        raise ValueError(f"Missing value in required numeric field: {field}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {field}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Non-finite value for {field}: {value!r}")
    return number


def _safe_float(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _as_bool(value: Any, field: str) -> bool:
    """Parse CSV booleans safely; bool('False') is deliberately avoided."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        raise ValueError(f"Missing boolean value in field: {field}")
    if isinstance(value, (int, np.integer, float, np.floating)):
        if value in (0, 1):
            return bool(int(value))
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value for {field}: {value!r}")


def _require_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{label} CSV is missing required columns: {missing}")


def _clip_interval(
    start: Any,
    end: Any,
    win_start: float,
    win_end: float,
    *,
    field_prefix: str,
) -> tuple[float, float] | None:
    event_start = _as_finite_float(start, f"{field_prefix}.start_s")
    event_end = _as_finite_float(end, f"{field_prefix}.end_s_exclusive")
    if event_end <= event_start:
        raise ValueError(
            f"Invalid event interval ({event_start}, {event_end}) for {field_prefix}"
        )
    clipped_start = max(win_start, event_start)
    clipped_end = min(win_end, event_end)
    if clipped_end <= clipped_start + EPS:
        return None
    return clipped_start, clipped_end


def _merge_channel_intervals(
    intervals: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge overlapping/touching intervals belonging to the same channel."""
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[list[float]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        if start <= merged[-1][1] + EPS:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _channel_active(
    intervals: list[tuple[float, float]], midpoint: float
) -> bool:
    return any(start <= midpoint < end for start, end in intervals)


def _evaluate_side_temporal_overlap(
    side_events: list[dict[str, Any]],
    win_start: float,
    win_end: float,
    min_channels: int = 3,
    min_overlap_samples: int = 30,
    fs_hz: float = FS_HZ,
) -> dict[str, Any]:
    """Evaluate one ankle's events against one window.

    For Sample-and-Hold, this finds the longest intersection for one fixed
    combination of channel identities that spans Acc and Gyro. It does not
    add durations from different channel combinations.
    """
    if not side_events:
        return _empty_result()
    if not (math.isfinite(win_start) and math.isfinite(win_end)):
        raise ValueError("Window start/end must be finite")
    if win_end <= win_start:
        raise ValueError(f"Invalid window interval: {win_start} to {win_end}")
    if min_channels < 2:
        raise ValueError("min_channels must be >= 2 to include Acc and Gyro")
    if min_overlap_samples < 1:
        raise ValueError("min_overlap_samples must be >= 1")
    if not math.isfinite(fs_hz) or fs_hz <= 0:
        raise ValueError("fs_hz must be a finite positive number")

    zero_intervals: list[tuple[float, float]] = []
    sh_by_channel: dict[str, list[tuple[float, float]]] = {}

    for idx, ev in enumerate(side_events):
        event_type = str(ev.get("event_type", "")).strip().upper()
        clipped = _clip_interval(
            ev.get("start_s"),
            ev.get("end_s_exclusive"),
            win_start,
            win_end,
            field_prefix=f"event[{idx}]",
        )
        if clipped is None:
            continue

        if event_type == "ZERO_FILL":
            zero_intervals.append(clipped)
        elif event_type == "SAMPLE_AND_HOLD":
            channel = str(ev.get("channel", "")).strip().lower()
            if not channel:
                raise ValueError(
                    f"SAMPLE_AND_HOLD event[{idx}] has an empty channel name"
                )
            sh_by_channel.setdefault(channel, []).append(clipped)

    # ZERO_FILL is treated as an independent ankle-level event. We use the
    # longest individual event; separate events are not concatenated.
    zero_lengths = [
        int(round((end - start) * fs_hz))
        for start, end in zero_intervals
    ]
    zero_samples = max(zero_lengths, default=0)

    merged_by_channel = {
        channel: _merge_channel_intervals(intervals)
        for channel, intervals in sh_by_channel.items()
    }
    raw_channels = len(merged_by_channel)

    if zero_samples >= min_overlap_samples:
        return {
            "status": "ZERO_FILL_CONFIRMED",
            "simultaneous_channels": 0,
            "simultaneous_channel_names": "",
            "peak_active_channels_during_overlap": 0,
            "overlap_samples": zero_samples,
            "overlap_sec": round(zero_samples / fs_hz, 4),
            "zero_fill_samples": zero_samples,
            "zero_fill_event_count": len(zero_intervals),
            "raw_event_channels": raw_channels,
            "failed": True,
        }

    if not merged_by_channel:
        status = "INSUFFICIENT_OVERLAP" if zero_samples > 0 else "NO_FAILURE_EVENT"
        result = _empty_result(status)
        result.update({
            "overlap_samples": zero_samples,
            "overlap_sec": round(zero_samples / fs_hz, 4),
            "zero_fill_samples": zero_samples,
            "zero_fill_event_count": len(zero_intervals),
        })
        return result

    channels = sorted(merged_by_channel)
    endpoints = sorted({
        point
        for intervals in merged_by_channel.values()
        for start, end in intervals
        for point in (start, end)
    })

    best_samples = 0
    best_peak_active_channels = 0
    best_channel_names: tuple[str, ...] = ()
    any_eligible_overlap = False

    # A fixed set of channel identities must be active together for the
    # qualifying duration. This is deliberately stricter than merely having
    # a rotating set of >=N active channels at every instant.
    candidates = []
    for combo in itertools.combinations(channels, min_channels):
        has_acc = any("_acc_" in ch for ch in combo)
        has_gyro = any("_gyro_" in ch for ch in combo)
        if has_acc and has_gyro:
            candidates.append(combo)

    for combo in candidates:
        run_start: float | None = None
        run_end: float | None = None
        run_peak_channels = 0

        def finalize_candidate_run() -> None:
            nonlocal best_samples, best_peak_active_channels
            nonlocal best_channel_names, any_eligible_overlap
            nonlocal run_start, run_end, run_peak_channels
            if run_start is None or run_end is None:
                return
            samples = int(round((run_end - run_start) * fs_hz))
            if samples > 0:
                any_eligible_overlap = True
            if samples > best_samples:
                best_samples = samples
                best_peak_active_channels = run_peak_channels
                best_channel_names = combo
            run_start = None
            run_end = None
            run_peak_channels = 0

        for i in range(len(endpoints) - 1):
            seg_start = endpoints[i]
            seg_end = endpoints[i + 1]
            if seg_end <= seg_start + EPS:
                continue
            midpoint = 0.5 * (seg_start + seg_end)

            combo_active = all(
                _channel_active(merged_by_channel[channel], midpoint)
                for channel in combo
            )

            if combo_active:
                active_count = sum(
                    _channel_active(intervals, midpoint)
                    for intervals in merged_by_channel.values()
                )
                if run_end is not None and abs(seg_start - run_end) <= EPS:
                    # The same channel combination remains active; safely
                    # merge adjacent sweep slices even if other channels
                    # start/end at the boundary.
                    run_end = seg_end
                    run_peak_channels = max(run_peak_channels, active_count)
                else:
                    finalize_candidate_run()
                    run_start = seg_start
                    run_end = seg_end
                    run_peak_channels = active_count
            else:
                finalize_candidate_run()

        finalize_candidate_run()

    if best_samples >= min_overlap_samples:
        return {
            "status": "SIMULTANEOUS_PASS",
            "simultaneous_channels": len(best_channel_names),
            "simultaneous_channel_names": ";".join(best_channel_names),
            "peak_active_channels_during_overlap": best_peak_active_channels,
            "overlap_samples": best_samples,
            "overlap_sec": round(best_samples / fs_hz, 4),
            "zero_fill_samples": zero_samples,
            "zero_fill_event_count": len(zero_intervals),
            "raw_event_channels": raw_channels,
            "failed": True,
        }

    if any_eligible_overlap:
        return {
            "status": "INSUFFICIENT_OVERLAP",
            "simultaneous_channels": len(best_channel_names),
            "simultaneous_channel_names": ";".join(best_channel_names),
            "peak_active_channels_during_overlap": best_peak_active_channels,
            "overlap_samples": best_samples,
            "overlap_sec": round(best_samples / fs_hz, 4),
            "zero_fill_samples": zero_samples,
            "zero_fill_event_count": len(zero_intervals),
            "raw_event_channels": raw_channels,
            "failed": False,
        }

    return {
        "status": "NON_SIMULTANEOUS",
        "simultaneous_channels": 0,
        "simultaneous_channel_names": "",
        "peak_active_channels_during_overlap": 0,
        "overlap_samples": 0,
        "overlap_sec": 0.0,
        "zero_fill_samples": zero_samples,
        "zero_fill_event_count": len(zero_intervals),
        "raw_event_channels": raw_channels,
        "failed": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-csv", required=True,
                        help="Path to sensor_valid_mask_v021_raw_failure_events.csv")
    parser.add_argument("--windows-csv", required=True,
                        help="Path to sensor_valid_mask_v021_windows.csv")
    parser.add_argument("--output", required=True,
                        help="Output prefix for Temporal QA reports (without extension)")
    parser.add_argument("--min-channels", type=int, default=3,
                        help="Minimum same channels simultaneously locked per ankle (default: 3)")
    parser.add_argument("--min-overlap-samples", type=int, default=30,
                        help="Minimum overlap duration in samples (default: 30 = 0.5s at 60Hz)")
    parser.add_argument("--fs", type=float, default=FS_HZ,
                        help="Sampling frequency in Hz (default: 60.0)")
    return parser


def _is_a1_stillness(row: dict[str, Any]) -> bool:
    """Use the current v0.2.1 A1 heuristic; keep thresholds synchronized there."""
    left_acc = _safe_float(row.get("left_acc_mag_median_g"))
    right_acc = _safe_float(row.get("right_acc_mag_median_g"))
    left_gyro = _safe_float(row.get("left_gyro_std_mean_dps"))
    right_gyro = _safe_float(row.get("right_gyro_std_mean_dps"))
    return bool(
        np.isfinite(left_acc) and np.isfinite(right_acc)
        and 0.75 <= left_acc <= 1.25
        and 0.75 <= right_acc <= 1.25
        and np.isfinite(left_gyro) and np.isfinite(right_gyro)
        and left_gyro < 0.5 and right_gyro < 0.5
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    return value


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.min_channels < 2:
        raise ValueError("--min-channels must be >= 2")
    if args.min_overlap_samples < 1:
        raise ValueError("--min-overlap-samples must be >= 1")
    if not math.isfinite(args.fs) or args.fs <= 0:
        raise ValueError("--fs must be a finite positive number")

    events_path = Path(args.events_csv)
    windows_path = Path(args.windows_csv)
    out_prefix = Path(args.output)
    if out_prefix.suffix.lower() in {".csv", ".json"}:
        out_prefix = out_prefix.with_suffix("")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    if not events_path.is_file():
        raise FileNotFoundError(f"Events CSV not found: {events_path}")
    if not windows_path.is_file():
        raise FileNotFoundError(f"Windows CSV not found: {windows_path}")

    df_events = pd.read_csv(events_path)
    df_win = pd.read_csv(windows_path)
    _require_columns(df_events, EVENT_REQUIRED_COLUMNS, "Events")
    _require_columns(df_win, WINDOW_REQUIRED_COLUMNS, "Windows")
    if "channel" not in df_events.columns:
        raise ValueError("Events CSV is missing required column: channel")
    if df_win.empty:
        raise ValueError("Windows CSV contains no rows")
    if df_win["window_index"].duplicated().any():
        duplicates = df_win.loc[df_win["window_index"].duplicated(), "window_index"].tolist()[:10]
        raise ValueError(f"Duplicate window_index values found (first 10): {duplicates}")

    event_index: dict[tuple[str, int, int, str], list[dict[str, Any]]] = {}
    for row_number, row in enumerate(df_events.to_dict(orient="records"), start=2):
        rec_value = row.get("recording_id")
        side_value = row.get("side")
        if pd.isna(rec_value) or pd.isna(side_value):
            raise ValueError(f"Missing recording_id/side in events CSV row {row_number}")
        rec = str(rec_value).strip().upper()
        side = str(side_value).strip().upper()
        if side not in {"L", "R", "B"}:
            raise ValueError(f"Unexpected side {side!r} in events CSV row {row_number}; expected L/R/B")
        task_id = _as_int(row.get("task_id"), f"events row {row_number}.task_id")
        sess_id = _as_int(row.get("session_id"), f"events row {row_number}.session_id")
        event_index.setdefault((rec, task_id, sess_id, side), []).append(row)

    qa_rows: list[dict[str, Any]] = []
    for row_number, row in enumerate(df_win.to_dict(orient="records"), start=2):
        rec_value = row.get("recording_id")
        subject_value = row.get("subject_id")
        if pd.isna(rec_value) or pd.isna(subject_value):
            raise ValueError(f"Missing recording_id/subject_id in windows CSV row {row_number}")
        rec = str(rec_value).strip().upper()
        subject = str(subject_value).strip()
        task_id = _as_int(row.get("task_id"), f"windows row {row_number}.task_id")
        sess_id = _as_int(row.get("session_id"), f"windows row {row_number}.session_id")
        w_start = _as_finite_float(row.get("window_start_s"), f"windows row {row_number}.window_start_s")
        w_end = _as_finite_float(row.get("window_end_s_exclusive"), f"windows row {row_number}.window_end_s_exclusive")
        if w_end <= w_start:
            raise ValueError(f"Invalid window interval at windows CSV row {row_number}")
        orig_valid = _as_bool(row.get("sensor_valid_mask"), f"windows row {row_number}.sensor_valid_mask")
        y_fog = _as_int(row.get("y_fog"), f"windows row {row_number}.y_fog")
        if y_fog not in (0, 1):
            raise ValueError(f"y_fog must be binary at windows CSV row {row_number}; got {y_fog}")

        l_events = event_index.get((rec, task_id, sess_id, "L"), [])
        r_events = event_index.get((rec, task_id, sess_id, "R"), [])
        l_res = _evaluate_side_temporal_overlap(
            l_events, w_start, w_end, args.min_channels,
            args.min_overlap_samples, args.fs,
        )
        r_res = _evaluate_side_temporal_overlap(
            r_events, w_start, w_end, args.min_channels,
            args.min_overlap_samples, args.fs,
        )
        b_events = event_index.get((rec, task_id, sess_id, "B"), [])
        b_res = _evaluate_side_temporal_overlap(
            b_events, w_start, w_end, args.min_channels,
            args.min_overlap_samples, args.fs,
        )

        if STATUS_PRIORITY[l_res["status"]] >= STATUS_PRIORITY[r_res["status"]]:
            win_status = l_res["status"]
        else:
            win_status = r_res["status"]

        original_quality = str(row.get("sensor_quality_class", "")).strip()
        allowed_quality = {
            "A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS",
            "A2_SENSOR_FAILURE", "A3_UNCERTAIN",
        }
        if original_quality not in allowed_quality:
            raise ValueError(
                f"Unexpected sensor_quality_class {original_quality!r} "
                f"at windows CSV row {row_number}"
            )
        if (original_quality in {"A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS"}) != orig_valid:
            raise ValueError(
                f"sensor_valid_mask conflicts with sensor_quality_class "
                f"at windows CSV row {row_number}: "
                f"mask={orig_valid}, class={original_quality}"
            )

        # 1. Đánh giá độc lập cặp cổ chân (giữ nguyên invariant 2pos)
        raw_ankle_q = row.get("ankle_pair_quality_class")
        orig_ankle_q = (
            str(raw_ankle_q).strip()
            if raw_ankle_q is not None and not pd.isna(raw_ankle_q) and str(raw_ankle_q).strip()
            else original_quality
        )
        ankle_temporal_failure = bool(l_res["failed"] or r_res["failed"])
        if ankle_temporal_failure:
            revised_ankle_valid = False
            revised_ankle_qclass = "A2_SENSOR_FAILURE"
        elif orig_ankle_q == "A3_UNCERTAIN":
            revised_ankle_valid = False
            revised_ankle_qclass = "A3_UNCERTAIN"
        elif orig_ankle_q == "A2_SENSOR_FAILURE" and win_status == "INSUFFICIENT_OVERLAP":
            revised_ankle_valid = False
            revised_ankle_qclass = "A3_UNCERTAIN"
        elif orig_ankle_q == "A2_SENSOR_FAILURE":
            revised_ankle_valid = True
            revised_ankle_qclass = (
                "A1_PHYSIOLOGICAL_STILLNESS"
                if _is_a1_stillness(row)
                else "A0_NORMAL"
            )
        else:
            revised_ankle_valid = orig_ankle_q in {"A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS"}
            revised_ankle_qclass = orig_ankle_q

        # 2. Đánh giá độc lập cảm biến lưng (Back)
        raw_back_q = row.get("back_quality_class")
        orig_back_q = (
            str(raw_back_q).strip()
            if raw_back_q is not None and not pd.isna(raw_back_q) and str(raw_back_q).strip()
            else "NOT_APPLICABLE"
        )
        is_3pos_row = (orig_back_q != "NOT_APPLICABLE")
        if not is_3pos_row:
            rev_back_valid = False
            rev_back_q = "NOT_APPLICABLE"
        elif b_res["failed"]:
            rev_back_valid = False
            rev_back_q = "A2_SENSOR_FAILURE"
        elif orig_back_q == "A3_UNCERTAIN":
            rev_back_valid = False
            rev_back_q = "A3_UNCERTAIN"
        elif orig_back_q == "A2_SENSOR_FAILURE" and b_res["status"] == "INSUFFICIENT_OVERLAP":
            rev_back_valid = False
            rev_back_q = "A3_UNCERTAIN"
        elif orig_back_q == "A2_SENSOR_FAILURE":
            b_acc = _safe_float(row.get("back_acc_mag_median_g"))
            b_gyro = _safe_float(row.get("back_gyro_std_mean_dps"))
            b_still = bool(
                np.isfinite(b_acc) and 0.75 <= b_acc <= 1.25
                and np.isfinite(b_gyro) and b_gyro < 0.5
            )
            rev_back_valid = True
            rev_back_q = "A1_PHYSIOLOGICAL_STILLNESS" if b_still else "A0_NORMAL"
        else:
            rev_back_valid = orig_back_q in {"A0_NORMAL", "A1_PHYSIOLOGICAL_STILLNESS"}
            rev_back_q = orig_back_q

        # 3. Tổng hợp mask & quality class theo chế độ
        ankle_pair_valid = bool(revised_ankle_valid)
        full_3pos_valid = bool(ankle_pair_valid and rev_back_valid) if is_3pos_row else False

        if is_3pos_row:
            revised_valid = full_3pos_valid
            unit_classes = [revised_ankle_qclass, rev_back_q]
            if "A2_SENSOR_FAILURE" in unit_classes:
                revised_qclass = "A2_SENSOR_FAILURE"
            elif "A3_UNCERTAIN" in unit_classes:
                revised_qclass = "A3_UNCERTAIN"
            elif all(c == "A1_PHYSIOLOGICAL_STILLNESS" for c in unit_classes):
                revised_qclass = "A1_PHYSIOLOGICAL_STILLNESS"
            else:
                revised_qclass = "A0_NORMAL"
            if STATUS_PRIORITY[b_res["status"]] > STATUS_PRIORITY[win_status]:
                win_status = b_res["status"]
        else:
            revised_valid = ankle_pair_valid
            revised_qclass = revised_ankle_qclass

        qa_rows.append({
            "window_index": _as_int(row.get("window_index"), f"windows row {row_number}.window_index"),
            "subject_id": subject,
            "recording_id": rec,
            "session_id": sess_id,
            "task_id": task_id,
            "segment_id": str(row.get("segment_id", "")),
            "window_start": w_start,
            "window_end": w_end,
            "y_fog": y_fog,
            "left_simultaneous_channels": l_res["simultaneous_channels"],
            "right_simultaneous_channels": r_res["simultaneous_channels"],
            "left_simultaneous_channel_names": l_res["simultaneous_channel_names"],
            "right_simultaneous_channel_names": r_res["simultaneous_channel_names"],
            "left_peak_active_channels_during_overlap": l_res["peak_active_channels_during_overlap"],
            "right_peak_active_channels_during_overlap": r_res["peak_active_channels_during_overlap"],
            "left_overlap_samples": l_res["overlap_samples"],
            "right_overlap_samples": r_res["overlap_samples"],
            "left_zero_fill_samples": l_res["zero_fill_samples"],
            "right_zero_fill_samples": r_res["zero_fill_samples"],
            "left_temporal_status": l_res["status"],
            "right_temporal_status": r_res["status"],
            "temporal_qa_status": win_status,
            "original_sensor_valid_mask": orig_valid,
            "revised_sensor_valid_mask": revised_valid,
            "revised_ankleL_valid": not l_res["failed"],
            "revised_ankleR_valid": not r_res["failed"],
            "original_quality_class": original_quality,
            "revised_quality_class": revised_qclass,
            "back_simultaneous_channels": b_res["simultaneous_channels"],
            "back_simultaneous_channel_names": b_res["simultaneous_channel_names"],
            "back_peak_active_channels_during_overlap": b_res["peak_active_channels_during_overlap"],
            "back_overlap_samples": b_res["overlap_samples"],
            "back_zero_fill_samples": b_res["zero_fill_samples"],
            "back_temporal_status": b_res["status"] if is_3pos_row else "NOT_APPLICABLE",
            "original_back_quality_class": orig_back_q,
            "revised_back_valid": rev_back_valid,
            "revised_back_quality_class": rev_back_q,
            "ankle_pair_valid_mask": ankle_pair_valid,
            "full_3pos_valid_mask": full_3pos_valid,
        })

    df_qa = pd.DataFrame(qa_rows)

    # Derive every column used by the subject summary before groupby.
    df_qa["orig_a2"] = df_qa["original_quality_class"].eq("A2_SENSOR_FAILURE")
    df_qa["rev_a2"] = df_qa["revised_quality_class"].eq("A2_SENSOR_FAILURE")
    df_qa["rev_a3"] = df_qa["revised_quality_class"].eq("A3_UNCERTAIN")
    df_qa["rev_a2_fog"] = df_qa["rev_a2"] & (df_qa["y_fog"] == 1)
    df_qa["rev_a2_nonfog"] = df_qa["rev_a2"] & (df_qa["y_fog"] == 0)
    df_qa["rev_a3_fog"] = df_qa["rev_a3"] & (df_qa["y_fog"] == 1)
    df_qa["rev_a3_nonfog"] = df_qa["rev_a3"] & (df_qa["y_fog"] == 0)
    df_qa["rev_ankleL_invalid"] = ~df_qa["revised_ankleL_valid"]
    df_qa["rev_ankleR_invalid"] = ~df_qa["revised_ankleR_valid"]
    df_qa["downgraded_a2_to_valid"] = df_qa["orig_a2"] & df_qa["revised_sensor_valid_mask"]
    df_qa["reclassified_a2_to_a3"] = (
        df_qa["orig_a2"]
        & df_qa["rev_a3"]
        & df_qa["temporal_qa_status"].eq("INSUFFICIENT_OVERLAP")
    )
    df_qa["newly_flagged_as_a2"] = (~df_qa["orig_a2"]) & df_qa["rev_a2"]
    df_qa["mask_changed"] = (
        df_qa["original_sensor_valid_mask"] != df_qa["revised_sensor_valid_mask"]
    )
    df_qa["quality_class_changed"] = (
        df_qa["original_quality_class"] != df_qa["revised_quality_class"]
    )

    df_subj = df_qa.groupby("subject_id", as_index=False).agg(
        n_windows=("window_index", "count"),
        n_fog_windows=("y_fog", "sum"),
        orig_valid_windows=("original_sensor_valid_mask", "sum"),
        orig_a2_windows=("orig_a2", "sum"),
        revised_valid_windows=("revised_sensor_valid_mask", "sum"),
        confirmed_a2_windows=("rev_a2", "sum"),
        uncertain_a3_windows=("rev_a3", "sum"),
        downgraded_from_a2=("downgraded_a2_to_valid", "sum"),
        reclassified_a2_to_a3=("reclassified_a2_to_a3", "sum"),
        newly_flagged_a2=("newly_flagged_as_a2", "sum"),
        confirmed_a2_fog_windows=("rev_a2_fog", "sum"),
        confirmed_a2_nonfog_windows=("rev_a2_nonfog", "sum"),
        uncertain_a3_fog_windows=("rev_a3_fog", "sum"),
        uncertain_a3_nonfog_windows=("rev_a3_nonfog", "sum"),
        confirmed_ankleL_invalid=("rev_ankleL_invalid", "sum"),
        confirmed_ankleR_invalid=("rev_ankleR_invalid", "sum"),
    )

    out_win_csv = Path(f"{out_prefix}_windows.csv")
    out_subj_csv = Path(f"{out_prefix}_by_subject.csv")
    out_changed_csv = Path(f"{out_prefix}_reclassified_windows.csv")
    out_sum_json = Path(f"{out_prefix}_summary.json")

    df_qa.to_csv(out_win_csv, index=False, encoding="utf-8-sig")
    df_subj.to_csv(out_subj_csv, index=False, encoding="utf-8-sig")
    df_qa[df_qa["mask_changed"] | df_qa["quality_class_changed"]].to_csv(
        out_changed_csv, index=False, encoding="utf-8-sig"
    )

    status_counts = {
        str(key): int(value)
        for key, value in df_qa["temporal_qa_status"].value_counts().items()
    }
    summary = {
        "temporal_qa_version": TEMPORAL_QA_VERSION,
        "source_events_csv": str(events_path.resolve()),
        "source_windows_csv": str(windows_path.resolve()),
        "min_simultaneous_channels": int(args.min_channels),
        "min_overlap_samples": int(args.min_overlap_samples),
        "min_overlap_sec": round(args.min_overlap_samples / args.fs, 4),
        "sampling_frequency_hz": float(args.fs),
        "sample_hold_rule": "same fixed set of channels remains simultaneously active; set includes Acc and Gyro",
        "zero_fill_rule": "one ankle-level ZERO_FILL event lasting at least the threshold confirms failure; verify event semantics",
        "n_windows_total": int(len(df_qa)),
        "before_temporal_qa_a2_windows": int(df_qa["orig_a2"].sum()),
        "after_temporal_qa_confirmed_a2_windows": int(df_qa["rev_a2"].sum()),
        "after_temporal_qa_a3_uncertain_windows": int(df_qa["rev_a3"].sum()),
        "reclassified_a2_to_valid_windows": int(df_qa["downgraded_a2_to_valid"].sum()),
        "reclassified_a2_to_a3_uncertain_windows": int(df_qa["reclassified_a2_to_a3"].sum()),
        "newly_flagged_a2_windows": int(df_qa["newly_flagged_as_a2"].sum()),
        "mask_changed_windows": int(df_qa["mask_changed"].sum()),
        "quality_class_changed_windows": int(df_qa["quality_class_changed"].sum()),
        "after_temporal_qa_valid_windows": int(df_qa["revised_sensor_valid_mask"].sum()),
        "after_temporal_qa_a3_review_windows": int(
            df_qa["revised_quality_class"].eq("A3_UNCERTAIN").sum()
        ),
        "temporal_qa_status_counts": status_counts,
        "confirmed_a2_fog_windows": int(df_qa["rev_a2_fog"].sum()),
        "confirmed_a2_nonfog_windows": int(df_qa["rev_a2_nonfog"].sum()),
        "affected_subjects_summary": df_subj[
            (df_subj["orig_a2_windows"] > 0)
            | (df_subj["confirmed_a2_windows"] > 0)
            | (df_subj["uncertain_a3_windows"] > 0)
        ].to_dict(orient="records"),
        "outputs": {
            "windows_csv": str(out_win_csv.resolve()),
            "by_subject_csv": str(out_subj_csv.resolve()),
            "reclassified_windows_csv": str(out_changed_csv.resolve()),
            "summary_json": str(out_sum_json.resolve()),
        },
    }
    out_sum_json.write_text(
        json.dumps(_json_safe(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(_json_safe(summary), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
