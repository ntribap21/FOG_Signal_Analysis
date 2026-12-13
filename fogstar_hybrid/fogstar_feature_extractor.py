"""Extract the deterministic 944-feature FoG-STAR ankle feature schema.

Input: NPZ exported by fogstar_hybrid.py (X_fog, X_activity, window metadata).
Output: X_features (N, 944), feature names, metadata and optional CSV.

All feature formulas are delegated to the existing v5 feature_registry.py and
signal_processing.ProcessingEngine to avoid a second, drifting implementation.
No Imputer, Scaler, CFS, calibration or model fitting occurs in this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import feature_registry as fr
    from signal_processing import ProcessingEngine
except Exception as exc:  # pragma: no cover - reported by CLI
    raise ImportError(
        "Không import được feature_registry.py / signal_processing.py. "
        "Đặt fogstar_feature_extractor.py cùng thư mục source v5."
    ) from exc

EXTRACTOR_VERSION = "fogstar-feature-extractor-0.3.0"
FEATURE_SCHEMA_NAME = "FoG-STAR bilateral ankle 944 v1"
DEFAULT_FS = 60.0
SENSORS_2POS = ("AnkleL_Acc", "AnkleL_Gyro", "AnkleR_Acc", "AnkleR_Gyro")
SENSORS_3POS = SENSORS_2POS + ("Back_Acc", "Back_Gyro")
SENSORS = SENSORS_2POS
AXES = ("Forward", "Vertical", "Lateral")
CHANNEL_BINDINGS = (
    ("AnkleL_Acc", "Forward", "ankleL_acc_x", "acc"),
    ("AnkleL_Acc", "Vertical", "ankleL_acc_y", "acc"),
    ("AnkleL_Acc", "Lateral", "ankleL_acc_z", "acc"),
    ("AnkleL_Gyro", "Forward", "ankleL_gyro_x", "gyro"),
    ("AnkleL_Gyro", "Vertical", "ankleL_gyro_y", "gyro"),
    ("AnkleL_Gyro", "Lateral", "ankleL_gyro_z", "gyro"),
    ("AnkleR_Acc", "Forward", "ankleR_acc_x", "acc"),
    ("AnkleR_Acc", "Vertical", "ankleR_acc_y", "acc"),
    ("AnkleR_Acc", "Lateral", "ankleR_acc_z", "acc"),
    ("AnkleR_Gyro", "Forward", "ankleR_gyro_x", "gyro"),
    ("AnkleR_Gyro", "Vertical", "ankleR_gyro_y", "gyro"),
    ("AnkleR_Gyro", "Lateral", "ankleR_gyro_z", "gyro"),
)
CHANNEL_BINDINGS_2POS = CHANNEL_BINDINGS
CHANNEL_BINDINGS_3POS = CHANNEL_BINDINGS_2POS + (
    ("Back_Acc", "Forward", "back_acc_x", "acc"),
    ("Back_Acc", "Vertical", "back_acc_y", "acc"),
    ("Back_Acc", "Lateral", "back_acc_z", "acc"),
    ("Back_Gyro", "Forward", "back_gyro_x", "gyro"),
    ("Back_Gyro", "Vertical", "back_gyro_y", "gyro"),
    ("Back_Gyro", "Lateral", "back_gyro_z", "gyro"),
)

FEATURE_SCHEMA_NAMES = {
    "2pos": "FoG-STAR bilateral ankle 944 v1",
    "3pos": "FoG-STAR 3-pos ankle-back 1434 v2.1",
}
EXPECTED_FEATURE_COUNTS = {"2pos": 944, "3pos": 1434}


def _sensors_for_mode(sensor_mode: str) -> tuple[str, ...]:
    if sensor_mode == "3pos":
        return SENSORS_3POS
    if sensor_mode == "2pos":
        return SENSORS_2POS
    raise ValueError(f"sensor_mode không hợp lệ: {sensor_mode!r}")


def _bindings_for_mode(sensor_mode: str) -> tuple[tuple[str, str, str, str], ...]:
    if sensor_mode == "3pos":
        return CHANNEL_BINDINGS_3POS
    if sensor_mode == "2pos":
        return CHANNEL_BINDINGS_2POS
    raise ValueError(f"sensor_mode không hợp lệ: {sensor_mode!r}")

def _axis_feature_selection() -> list[str]:
    """Select all registry axis features, excluding D5 (not supported at N=120/db4)."""
    selected: list[str] = []
    for section_features in fr.AXIS_FEATURE_SECTIONS.values():
        for name in section_features:
            if name.startswith("Wavelet_D5_"):
                continue
            if name not in selected:
                selected.append(name)
    return selected

def build_feature_config(sensor_mode: str = "2pos") -> dict[str, Any]:
    """Return deterministic feature configuration for 2pos (944) or 3pos (1434)."""
    sensors = _sensors_for_mode(sensor_mode)
    is_3pos = (sensor_mode == "3pos")
    windows = {
        "magnitude": list(fr.WINDOW_FEATURE_SECTIONS["MAGNITUDE FEATURES (per sensor)"]),
        "temporal": list(fr.WINDOW_FEATURE_SECTIONS["TEMPORAL FEATURES (per sensor / axis)"]),
        "corr": list(fr.WINDOW_FEATURE_SECTIONS["WITHIN-SENSOR AXIS CORRELATION"]),
        "crosscorr": list(fr.WINDOW_FEATURE_SECTIONS["BETWEEN-SENSOR CROSS-CORRELATION"]),
        "ater": list(fr.WINDOW_FEATURE_SECTIONS["ANKLE–TRUNK ENERGY RATIO (ATER)"]) if is_3pos else [],
        "cwt": list(fr.WINDOW_FEATURE_SECTIONS["CWT FEATURES (Forward / Anterior axis)"]),
        "rodriguez_window": list(fr.WINDOW_FEATURE_SECTIONS["RODRIGUEZ / AHLRICHS MULTI-AXIS FEATURES"]),
        "apa": list(fr.WINDOW_FEATURE_SECTIONS["APA / TRUNK POSTURAL CONTEXT"]) if is_3pos else [],
        "sensor_fusion": [],
    }
    return {
        "sensors": list(sensors),
        "axes": list(AXES),
        "feature_options": {
            "axis_features": _axis_feature_selection(),
            "window_features": windows,
        },
        "wavelet_name": "db4",
        "wavelet_level": 4,
        "wavelet_mode": "symmetric",
        "entropy_m": 2,
        "entropy_r_ratio": 0.2,
        "autocorr_min_s": 0.35,
        "autocorr_max_s": 1.0,
        "crosscorr_max_s": 0.25,
        "ater_epsilon_g2": 1e-8,
        "magnitude_mode": "dynamic",
        "harmonic_f0_hz": 1.0,
        "harmonic_count": 8,
        "temporal_history": 3,
        "cfs": False,
        "cfs_max_features": 30,
        "apa_gravity_cutoff_hz": 0.5,
    }


def feature_schema(sensor_mode: str = "2pos") -> tuple[dict[str, Any], list[str], list[str]]:
    config = build_feature_config(sensor_mode)
    opts = fr.options(config)
    config["feature_options"] = fr.serialize_options(opts)
    names = fr.feature_names(config)
    expected = EXPECTED_FEATURE_COUNTS[sensor_mode]
    if len(names) != expected:
        raise RuntimeError(
            f"Feature schema ({sensor_mode}) phải đúng {expected} cột: nhận được {len(names)}."
        )
    if len(names) != len(set(names)):
        raise RuntimeError("Feature schema có tên cột trùng lặp.")
    return config, names, list(opts["axis_features"])


def feature_definition_rows(names: list[str], sensor_mode: str = "2pos") -> list[dict[str, str]]:
    """Attach provenance/group hints to every output feature column."""
    rows: list[dict[str, str]] = []
    sensors = _sensors_for_mode(sensor_mode)
    sensor_units = {
        "AnkleL_Acc": "g", "AnkleR_Acc": "g", "Back_Acc": "g",
        "AnkleL_Gyro": "deg/s", "AnkleR_Gyro": "deg/s", "Back_Gyro": "deg/s",
    }
    config = build_feature_config(sensor_mode)
    original_window_names = set(fr.window_names(config))
    window_names = {_output_feature_name(name) for name in original_window_names}
    axis_names = set(config["feature_options"]["axis_features"])

    for exported in [_output_feature_name(x) for x in names]:
        sensor = next((s for s in sensors if exported.startswith(s + "_")), "")
        rest = exported[len(sensor) + 1:] if sensor else exported
        axis = ""
        feature = rest
        group = ""
        branch = "X_fog"

        if exported in window_names:
            if exported.startswith("Ankle_Trunk_LogATER_"):
                group = "Ankle-Trunk Energy Ratio (ATER)"
                sensor = "Ankle_Back"
                branch = "X_fog"
            elif exported.startswith("Trunk_Pitch_Proxy_"):
                group = "APA / Trunk Postural Context"
                sensor = "Back_Acc"
                branch = "X_activity (gravity <=0.5 Hz)"
            elif "_Magnitude_" in exported:
                group = "Magnitude feature"
            elif "_Delta_" in exported or "_RMS_Trend_" in exported:
                group = "Temporal feature"
                branch = "X_fog + previous windows in same Segment"
            elif "_Mag_XCorr" in exported:
                group = "Between-sensor magnitude cross-correlation"
            elif "_Corr_" in exported:
                group = "Within-sensor axis correlation"
            elif "_CWT_" in exported:
                group = "CWT feature (Forward axis)"
            else:
                group = "Rodriguez/Ahlrichs multi-axis feature"
        else:
            for candidate in AXES:
                prefix = candidate + "_"
                if rest.startswith(prefix):
                    axis = candidate
                    feature = rest[len(prefix):]
                    break
            if not axis or feature not in axis_names:
                raise RuntimeError(f"Không phân loại được feature schema: {exported}")
            if feature == "Freq_Std_Low":
                group, branch = "Axis low-frequency feature", "X_activity"
            elif feature.startswith("Wavelet_"):
                group = "Axis DWT feature"
            elif feature in fr.RODRIGUEZ_AXIS_FEATURES:
                group = "Axis Rodriguez/Mazilu feature"
            elif feature in fr.BASE:
                group = "Axis basic feature"
            else:
                group = "Axis statistical/spectral feature"

        unit = sensor_units.get(sensor, "derived / dimensionless")
        if exported.startswith("Ankle_Trunk_LogATER_"):
            unit = "log-ratio (dimensionless)"
        elif exported == "Trunk_Pitch_Proxy_Slope_deg_s":
            unit = "deg/s"
        elif exported.startswith("Trunk_Pitch_Proxy_"):
            unit = "deg"
        elif feature.startswith("Wavelet_"):
            if feature.endswith("_Relative_Energy") or feature == "Wavelet_D3_D4_Energy_Ratio":
                unit = "dimensionless"
            elif feature.endswith("_Energy"):
                unit = f"{unit}^2"
            elif feature.endswith("_Entropy"):
                unit = "bits (dimensionless)"
        elif feature in {"Variance", "Total_Power", "Loco_Power", "Freeze_Power"}:
            unit = f"{unit}^2 (or PSD-integrated equivalent)"
        elif feature in {"Dominant_Frequency", "Spectral_Centroid", "Spectral_Spread", "Freq_Std_Low", "Freq_Std_High", "Peak_Freq_Locomotor", "Peak_Freq_Freeze"}:
            unit = "Hz"
        elif "Corr" in feature or "CWT_FOG_Index" in feature or feature.startswith("PCA_") or feature in {"Freeze_Index", "Low_Freq_Ratio", "PSE"}:
            unit = "dimensionless"
        if "RMS_Trend_deg_s2" in exported:
            unit = "(deg/s)/s = deg/s^2"
        elif "RMS_Trend_g_s" in exported:
            unit = "g/s"
        rows.append({
            "Feature_Name": exported,
            "Feature_Group": group,
            "Sensor_Group": sensor,
            "Axis": axis,
            "Source_Branch": branch,
            "Unit_Note": unit,
        })
    return rows

def _channel_index(channel_names: np.ndarray, sensor_mode: str = "2pos") -> dict[str, int]:
    bindings = _bindings_for_mode(sensor_mode)
    names = [str(x) for x in np.asarray(channel_names).tolist()]
    if len(names) != len(set(names)):
        raise ValueError("channel_names trong NPZ bị trùng.")
    missing = [binding[2] for binding in bindings if binding[2] not in names]
    if missing:
        raise ValueError(
            "NPZ thiếu kênh bắt buộc: " + ", ".join(missing) +
            ". Hãy tạo NPZ bằng fogstar_hybrid.py phiên bản mới."
        )
    return {name: names.index(name) for name in names}


def _canonical_axis_values(raw: dict[str, Any]) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in raw.items():
        if key in {"FFT_Freq", "FFT_Mag", "PSD_Freq", "PSD_Power"}:
            continue
        canonical = str(key).replace(" ", "_")
        if np.isscalar(value):
            result[canonical] = float(value)
    return result


def _freq_std_low_from_activity(x: np.ndarray, fs: float) -> float:
    """Compute the registry's 0.1-0.68 Hz feature from low-passed branch.

    The FOG branch is high-passed at 0.5 Hz, so it cannot faithfully represent
    the complete 0.1-0.68 Hz interval. Use X_activity (low-pass <=20 Hz) here.
    The feature formula itself remains the v5 registry formula.
    """
    f, p = fr.window_psd(np.asarray(x, dtype=float), fs)
    return float(fr._freq_std_band(f, p, 0.1, 0.68))


def _output_feature_name(name: str) -> str:
    """Clarify derivative units for Gyroscope temporal features without changing count."""
    if name.startswith(("AnkleL_Gyro_", "AnkleR_Gyro_", "Back_Gyro_")) and name.endswith("_RMS_Trend_g_s"):
        return name[:-len("RMS_Trend_g_s")] + "RMS_Trend_deg_s2"
    return name


def _require_wavelets() -> dict[str, str]:
    try:
        import pywt
    except ImportError as exc:
        raise RuntimeError(
            "Bộ 944 features cần PyWavelets cho DWT và CWT. "
            "Cài trong .venv bằng: python -m pip install PyWavelets"
        ) from exc
    return {"pywavelets_version": str(pywt.__version__)}


def _metadata_value(arrays: dict[str, np.ndarray], key: str, n: int, default: Any = None) -> np.ndarray:
    if key in arrays:
        value = np.asarray(arrays[key])
        if len(value) != n:
            raise ValueError(f"Metadata '{key}' có {len(value)} hàng, cần {n}.")
        return value
    if default is None:
        raise ValueError(f"NPZ thiếu metadata bắt buộc '{key}'.")
    if isinstance(default, np.ndarray):
        if len(default) != n:
            raise ValueError(f"Giá trị mặc định cho metadata '{key}' không khớp số window.")
        return default
    return np.full(n, default)


def _load_prepared_npz(path: Path) -> tuple[dict[str, np.ndarray], float, float, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy NPZ: {path}")
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    required = ("X_fog", "X_activity", "channel_names", "y", "subject_id",
                "recording_id", "segment_id", "window_start_s")
    missing = [key for key in required if key not in arrays]
    if missing:
        raise ValueError("NPZ thiếu arrays: " + ", ".join(missing))
    x_fog = np.asarray(arrays["X_fog"])
    x_activity = np.asarray(arrays["X_activity"])

    if x_fog.ndim != 3 or x_fog.shape[1] != 120 or x_fog.shape[2] not in (12, 18):
        raise ValueError(f"X_fog phải có dạng (N,120,12) hoặc (N,120,18), nhận {x_fog.shape}.")
    sensor_mode = "3pos" if x_fog.shape[2] == 18 else "2pos"
    if x_activity.shape != x_fog.shape:
        raise ValueError(f"X_activity {x_activity.shape} không khớp X_fog {x_fog.shape}.")
    if not np.isfinite(x_fog).all() or not np.isfinite(x_activity).all():
        raise ValueError("X_fog/X_activity chứa NaN hoặc Inf; kiểm tra preprocessing trước.")
    n = int(x_fog.shape[0])
    for key in required[3:]:
        _metadata_value(arrays, key, n)
    if not np.isin(np.asarray(arrays["y"]), [0, 1]).all():
        raise ValueError("y phải là Binary FOG 0/1.")

    # Use stored preparation config when present; otherwise this project protocol is 60 Hz.
    fs = DEFAULT_FS
    if "config_json" in arrays:
        try:
            cfg = json.loads(str(np.asarray(arrays["config_json"]).item()))
            fs = float(cfg.get("fs", DEFAULT_FS))
        except Exception:
            pass
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"Fs không hợp lệ: {fs}")

    # Extractor is defined for 2 s windows at 50% overlap. Refuse incompatible inputs.
    window_sec = 120.0 / fs
    if not np.isclose(window_sec, 2.0, atol=1e-9):
        raise ValueError(f"Schema 944 yêu cầu 120 mẫu/2 giây; Fs hiện tại={fs} Hz.")
    overlap_pct = 50.0
    if "config_json" in arrays:
        try:
            cfg = json.loads(str(np.asarray(arrays["config_json"]).item()))
            overlap_pct = float(cfg.get("overlap_pct", 50.0))
            configured_window = float(cfg.get("window_sec", 2.0))
            if not np.isclose(configured_window, 2.0, atol=1e-9):
                raise ValueError(f"Schema 944 yêu cầu window_sec=2.0; NPZ có {configured_window}.")
            if not np.isclose(overlap_pct, 50.0, atol=1e-9):
                raise ValueError(f"Schema 944 yêu cầu overlap_pct=50; NPZ có {overlap_pct}.")
        except json.JSONDecodeError as exc:
            raise ValueError("config_json trong NPZ không hợp lệ.") from exc
    return arrays, fs, 1.0, sensor_mode

def extract_one_window(
    x_fog: np.ndarray,
    x_activity: np.ndarray,
    channel_index: dict[str, int],
    config: dict[str, Any],
    names: list[str],
    engine: Any,
    fs: float,
    history: list[tuple[float, dict[tuple[str, str], dict[str, float]]]],
    start_s: float,
    sensor_mode: str = "2pos",
) -> tuple[np.ndarray, dict[tuple[str, str], dict[str, float]]]:
    """Calculate the 944 features for one window using the v5 registry."""
    signals: dict[str, np.ndarray] = {}
    channel_values: dict[tuple[str, str], dict[str, float]] = {}
    row_values: dict[str, float] = {}

    for sensor, axis, channel, _modality in _bindings_for_mode(sensor_mode):
        idx = channel_index[channel]
        fog_signal = np.asarray(x_fog[:, idx], dtype=float)
        activity_signal = np.asarray(x_activity[:, idx], dtype=float)
        if fog_signal.shape != (120,) or activity_signal.shape != (120,):
            raise ValueError(f"Cửa sổ của {channel} không có đúng 120 mẫu.")

        raw_features = engine._compute_features(fog_signal, fs)
        axis_values = _canonical_axis_values(raw_features)
        # The low-frequency spread must use the gravity-preserving branch.
        axis_values["Freq_Std_Low"] = _freq_std_low_from_activity(activity_signal, fs)
        expected_axis = config["feature_options"]["axis_features"]
        missing_axis = [key for key in expected_axis if key not in axis_values]
        if missing_axis:
            raise RuntimeError(
                f"Registry không sinh đủ axis features cho {channel}: {missing_axis[:8]}"
            )
        for feature in expected_axis:
            row_values[f"{sensor}_{axis}_{feature}"] = axis_values[feature]
        channel_values[(sensor, axis)] = axis_values
        signals[f"{sensor}_{axis}_mg"] = fog_signal

    if sensor_mode == "3pos":
        signals["Trunk_Posture_Forward_mg"] = np.asarray(x_activity[:, channel_index["back_acc_x"]], dtype=float)
        signals["Trunk_Posture_Vertical_mg"] = np.asarray(x_activity[:, channel_index["back_acc_y"]], dtype=float)
        signals["Trunk_Posture_Lateral_mg"] = np.asarray(x_activity[:, channel_index["back_acc_z"]], dtype=float)

    shared = fr.window_extra(signals, fs, config, channel_values)
    temporal = fr.temporal_extra(history, channel_values, start_s, config, fs)
    shared.update(temporal)
    row_values.update(shared)

    # Apply descriptive unit-aware rename only at the exported column level.
    renamed = {_output_feature_name(k): v for k, v in row_values.items()}
    final_names = [_output_feature_name(k) for k in names]
    missing = [key for key in final_names if key not in renamed]
    extra = [key for key in renamed if key not in set(final_names)]
    if missing or extra:
        raise RuntimeError(
            f"Feature mismatch: missing={missing[:10]}, extra={extra[:10]}"
        )
    vector = np.asarray([renamed[key] for key in final_names], dtype=np.float64)
    vector[~np.isfinite(vector)] = np.nan
    return vector, channel_values


def extract_dataset(
    input_npz: str | Path,
    output_prefix: str | Path,
    limit_windows: int | None = None,
    progress_every: int = 100,
    write_csv: bool = True,
) -> dict[str, Any]:
    input_path = Path(input_npz).expanduser().resolve()
    output = Path(output_prefix).expanduser().resolve()
    if output.suffix.lower() in {".npz", ".csv", ".json", ".py"}:
        output = output.with_suffix("")
    output.parent.mkdir(parents=True, exist_ok=True)

    wavelet_info = _require_wavelets()
    arrays, fs, _, sensor_mode = _load_prepared_npz(input_path)
    n_total = int(arrays["X_fog"].shape[0])
    n = min(n_total, int(limit_windows)) if limit_windows is not None else n_total
    if n <= 0:
        raise ValueError("Không có window để trích xuất.")
    config, names, axis_names = feature_schema(sensor_mode)
    bindings = _bindings_for_mode(sensor_mode)
    schema_name = FEATURE_SCHEMA_NAMES[sensor_mode]
    exported_names = [_output_feature_name(k) for k in names]
    if len(exported_names) != len(names) or len(set(exported_names)) != len(names):
        raise RuntimeError("Tên feature sau chuẩn hóa đơn vị không còn đúng 944 cột.")
    channel_index = _channel_index(arrays["channel_names"], sensor_mode)

    engine = ProcessingEngine.__new__(ProcessingEngine)
    engine.feature_config = config

    subject = _metadata_value(arrays, "subject_id", n_total).astype(str)
    recording = _metadata_value(arrays, "recording_id", n_total).astype(str)
    segment = _metadata_value(arrays, "segment_id", n_total).astype(np.int64)
    session = _metadata_value(arrays, "session_id", n_total, np.full(n_total, -1)).astype(np.int64)
    task = _metadata_value(arrays, "task_id", n_total, np.full(n_total, -1)).astype(np.int64)
    starts = _metadata_value(arrays, "window_start_s", n_total).astype(float)
    y = _metadata_value(arrays, "y", n_total).astype(np.int8)
    activity_target = _metadata_value(arrays, "activity_target", n_total)
    activity_coverage = _metadata_value(
        arrays, "activity_coverage", n_total,
        (np.asarray(activity_target).sum(axis=1) > 0).astype(np.float32),
    ).astype(np.float32)
    activity_supervision_mask = _metadata_value(
        arrays, "activity_supervision_mask", n_total, activity_coverage >= 0.80
    ).astype(bool)
    activity_partial_mask = _metadata_value(
        arrays, "activity_partial_mask", n_total, activity_coverage >= 0.50
    ).astype(bool)
    activity_loss_weight = _metadata_value(
        arrays, "activity_loss_weight", n_total, activity_coverage
    ).astype(np.float32)
    activity_zero_count = _metadata_value(
        arrays, "activity_zero_count", n_total, np.zeros(n_total, dtype=np.int16)
    ).astype(np.int16)
    activity_missing_count = _metadata_value(
        arrays, "activity_missing_count", n_total, np.zeros(n_total, dtype=np.int16)
    ).astype(np.int16)
    activity_unknown_count = _metadata_value(
        arrays, "activity_unknown_count", n_total,
        activity_zero_count + activity_missing_count,
    ).astype(np.int16)
    window_ids = _metadata_value(arrays, "window_id", n_total, np.arange(n_total))
    end_times = _metadata_value(arrays, "window_end_s_exclusive", n_total, starts + 2.0)
    fog_ratios = _metadata_value(arrays, "fog_ratio", n_total, np.zeros(n_total, dtype=float))
    source_files = _metadata_value(arrays, "source_file", n_total, np.full(n_total, "", dtype=str))
    if activity_target.ndim != 2 or activity_target.shape[1] != 7:
        raise ValueError("activity_target phải có dạng (N,7).")

    feature_matrix = np.full((n, len(names)), np.nan, dtype=np.float32)
    metadata_rows: list[dict[str, Any]] = []
    history: list[tuple[float, dict[tuple[str, str], dict[str, float]]]] = []
    previous_group_key: tuple[str, str, int, int, int] | None = None
    previous_start: float | None = None
    window_sec = 2.0
    overlap = 0.5
    step_sec = window_sec * (1.0 - overlap)

    t0 = time.time()
    for i in range(n):
        current_segment = int(segment[i])
        current_start = float(starts[i])
        current_group_key = (
            str(subject[i]), str(recording[i]), current_segment,
            int(session[i]), int(task[i]),
        )
        if (previous_group_key is None or current_group_key != previous_group_key or
                previous_start is None or not (0 < current_start - previous_start <= step_sec + 1.5 / fs)):
            history = []

        vec, current_values = extract_one_window(
            arrays["X_fog"][i], arrays["X_activity"][i], channel_index,
            config, names, engine, fs, history, current_start,
            sensor_mode=sensor_mode,
        )
        feature_matrix[i] = vec.astype(np.float32)
        history.append((current_start, current_values))
        history = history[-int(fr.options(config)["temporal_history"]):]
        previous_group_key = current_group_key
        previous_start = current_start

        meta = {
            "Subject_ID": str(subject[i]),
            "Session_ID": int(session[i]),
            "Task_ID": int(task[i]),
            "Recording_ID": str(recording[i]),
            "Segment_ID": int(segment[i]),
            "Window_ID": int(window_ids[i]),
            "Start_Time_S": current_start,
            "End_Time_S_Exclusive": float(end_times[i]),
            "Binary_Label": int(y[i]),
            "FOG_Ratio": float(fog_ratios[i]),
            "Activity_Label_Coverage": float(activity_coverage[i]),
            "Activity_Supervision_Mask": bool(activity_supervision_mask[i]),
            "Activity_Partial_Mask": bool(activity_partial_mask[i]),
            "Activity_Loss_Weight": float(activity_loss_weight[i]),
            "Activity_Zero_Samples": int(activity_zero_count[i]),
            "Activity_Missing_Samples": int(activity_missing_count[i]),
            "Activity_Unknown_Samples": int(activity_unknown_count[i]),
            "Activity_Target_Status": (
                "supervised" if activity_supervision_mask[i] else
                "partial" if activity_partial_mask[i] else
                "low_coverage" if activity_coverage[i] > 0 else "unknown"
            ),
            "Source_File": str(source_files[i]),
        }
        metadata_rows.append(meta)
        if progress_every > 0 and ((i + 1) % progress_every == 0 or i + 1 == n):
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0.0
            print(f"[{i + 1}/{n}] windows | {rate:.2f} windows/s | elapsed {elapsed:.1f}s")

    feature_frame = pd.DataFrame(feature_matrix, columns=exported_names)
    meta_frame = pd.DataFrame(metadata_rows)
    output_frame = pd.concat([meta_frame, feature_frame], axis=1)

    nan_counts = feature_frame.isna().sum()
    finite_std = feature_frame.std(axis=0, skipna=True, ddof=0)
    all_nan = nan_counts[nan_counts == n].index.tolist()
    near_constant = finite_std[(finite_std.fillna(0.0) <= 1e-12)].index.tolist()
    high_nan = {
        str(col): float(nan_counts[col] / n)
        for col in feature_frame.columns if nan_counts[col] / n >= 0.5
    }

    output_npz = output.with_suffix(".npz")
    output_json = Path(str(output) + "_summary.json")
    output_csv = Path(str(output) + ".csv")
    schema_csv = Path(str(output) + "_feature_schema.csv")
    payload: dict[str, Any] = {
        "X_features": feature_matrix,
        "feature_names": np.asarray(exported_names, dtype=str),
        "X_activity": np.asarray(arrays["X_activity"][:n], dtype=np.float32),
        "activity_target": np.asarray(activity_target[:n], dtype=np.float32),
        "activity_coverage": activity_coverage[:n],
        "activity_supervision_mask": activity_supervision_mask[:n],
        "activity_partial_mask": activity_partial_mask[:n],
        "activity_loss_weight": activity_loss_weight[:n],
        "activity_zero_count": activity_zero_count[:n],
        "activity_missing_count": activity_missing_count[:n],
        "activity_unknown_count": activity_unknown_count[:n],
        "y": y[:n],
        "subject_id": subject[:n],
        "session_id": session[:n],
        "task_id": task[:n],
        "recording_id": recording[:n],
        "segment_id": segment[:n],
        "window_start_s": starts[:n],
        "window_id": np.asarray(window_ids[:n]),
        "config_json": np.asarray(json.dumps({
            "extractor_version": EXTRACTOR_VERSION,
            "feature_schema": schema_name,
            "feature_count": len(exported_names),
            "feature_registry_version": getattr(fr, "RELEASE_VERSION", "unknown"),
            "fs_hz": fs,
            "wavelet": "db4",
            "dwt_level": 4,
            "axis_features_per_channel": len(axis_names),
            "window_feature_count": len(fr.window_names(config)),
            "freq_std_low_source": "X_activity (low-pass gravity-preserving branch)",
            "imputer_scaler_cfs_fitted": False,
            "activity_unknown_policy": "activity code 0/missing are not class 8; use activity_supervision_mask for primary CNN loss and activity_partial_mask for partial-label ablation",
        }, ensure_ascii=False)),
    }
    if "task_id" in arrays:
        payload["task_id"] = arrays["task_id"][:n]
    if "session_id" in arrays:
        payload["session_id"] = arrays["session_id"][:n]
    if "window_end_s_exclusive" in arrays:
        payload["window_end_s_exclusive"] = arrays["window_end_s_exclusive"][:n]
    if "window_available_time_s" in arrays:
        payload["window_available_time_s"] = arrays["window_available_time_s"][:n]
    if "fog_ratio" in arrays:
        payload["fog_ratio"] = arrays["fog_ratio"][:n]
    if "fog_coverage" in arrays:
        payload["fog_coverage"] = arrays["fog_coverage"][:n]
    if "activity_coverage" in arrays:
        payload["activity_coverage"] = arrays["activity_coverage"][:n]

    np.savez_compressed(output_npz, **payload)
    if write_csv:
        output_frame.to_csv(output_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(feature_definition_rows(names, sensor_mode)).to_csv(schema_csv, index=False, encoding="utf-8-sig")

    feature_groups: dict[str, int] = {}
    for definition in feature_definition_rows(names, sensor_mode):
        group = definition["Feature_Group"]
        feature_groups[group] = feature_groups.get(group, 0) + 1
    summary = {
        "extractor_version": EXTRACTOR_VERSION,
        "feature_schema": schema_name,
        "input_npz": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "n_windows_input": n_total,
        "n_windows_extracted": n,
        "n_windows_activity_supervised": int(activity_supervision_mask[:n].sum()),
        "n_windows_activity_partial": int((activity_partial_mask[:n] & ~activity_supervision_mask[:n]).sum()),
        "n_windows_activity_low_coverage": int(((activity_coverage[:n] > 0) & ~activity_partial_mask[:n]).sum()),
        "n_windows_activity_unknown": int((activity_coverage[:n] == 0).sum()),
        "n_activity_zero_samples_in_windows": int(activity_zero_count[:n].sum()),
        "n_activity_missing_samples_in_windows": int(activity_missing_count[:n].sum()),
        "n_subjects": int(pd.Series(subject[:n]).nunique()),
        "n_features": len(exported_names),
        "axis_features_per_channel": len(axis_names),
        "axis_feature_total": len(axis_names) * len(bindings),
        "channel_count": len(bindings),
        "window_feature_count": len(fr.window_names(config)),
        "feature_group_counts": feature_groups,
        "wavelet_info": wavelet_info,
        "feature_registry_version": getattr(fr, "RELEASE_VERSION", "unknown"),
        "feature_names": exported_names,
        "n_nan_values": int(nan_counts.sum()),
        "n_all_nan_features": len(all_nan),
        "all_nan_features": all_nan,
        "n_near_constant_features": len(near_constant),
        "near_constant_features": near_constant,
        "features_with_nan_ratio_ge_50pct": high_nan,
        "imputer_scaler_cfs_applied": False,
        "notes": [
            "This stage computes deterministic window features only; it does not fit an Imputer, Scaler, CFS, CNN, SVM or threshold.",
            "D5 wavelet features are excluded because db4 with 120 samples has useful maximum decomposition level 4.",
            "Freq_Std_Low (0.1-0.68 Hz) is computed from X_activity because X_fog is high-passed at 0.5 Hz.",
            "Gyroscope temporal RMS trend column names use deg_s2; accelerometer names use g_s.",
            "CWT features are computed on the Forward axis for all four sensor-modality groups; gyro CWT is an exploratory extension and should be tested by ablation.",
            "NaNs are preserved for fold-local imputation; no global imputation or feature filtering is performed.",
        ],
        "outputs": {
            "npz": str(output_npz),
            "csv": str(output_csv) if write_csv else None,
            "feature_schema_csv": str(schema_csv),
            "summary": str(output_json),
        },
    }
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFeature extraction complete:")
    print(json.dumps({k: summary[k] for k in (
        "n_windows_input", "n_windows_extracted", "n_subjects", "n_features",
        "n_nan_values", "n_all_nan_features", "n_near_constant_features"
    )}, ensure_ascii=False, indent=2))
    print(f"Created: {output_npz}")
    if write_csv:
        print(f"Created: {output_csv}")
    print(f"Created: {output_json}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract the 944-feature FoG-STAR bilateral ankle schema.")
    parser.add_argument("--input", help="NPZ generated by fogstar_hybrid.py")
    parser.add_argument("--output", help="Output prefix; extension optional")
    parser.add_argument("--limit-windows", type=int, default=None, help="Optional smoke-test limit")
    parser.add_argument("--progress-every", type=int, default=100)
    parser.add_argument("--no-csv", action="store_true", help="Write NPZ+summary only")
    parser.add_argument("--show-schema", action="store_true", help="Print feature count and names without extracting")
    parser.add_argument("--sensor-mode", choices=["2pos", "3pos"], default="2pos", help="Sensor mode used with --show-schema (default: 2pos)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.show_schema:
            config, names, axis_names = feature_schema(args.sensor_mode)
            bindings = _bindings_for_mode(args.sensor_mode)
            print(json.dumps({
                "sensor_mode": args.sensor_mode,
                "schema": FEATURE_SCHEMA_NAMES[args.sensor_mode],
                "feature_count": len(names),
                "axis_features_per_channel": len(axis_names),
                "axis_feature_total": len(axis_names) * len(bindings),
                "window_feature_total": len(names) - len(axis_names) * len(bindings),
                "feature_names": [_output_feature_name(x) for x in names],
            }, ensure_ascii=False, indent=2))
            return 0
        if not args.input or not args.output:
            raise ValueError("Khi trích xuất cần cả --input NPZ và --output prefix.")
        extract_dataset(
            args.input, args.output,
            limit_windows=args.limit_windows,
            progress_every=args.progress_every,
            write_csv=not args.no_csv,
        )
        return 0
    except (OSError, ValueError, KeyError, RuntimeError, ImportError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
