from __future__ import annotations
import hashlib
import json
from typing import Iterable

VALID_SENSOR_MODES = ("2pos", "3pos")
POSITIONS_BY_MODE: dict[str, tuple[str, ...]] = {
    "2pos": ("ankleL", "ankleR"),
    "3pos": ("ankleL", "ankleR", "back"),
}
MODALITIES = ("acc", "gyro")
AXES = ("x", "y", "z")
UNIT_BY_MODALITY = {"acc": "g", "gyro": "deg/s"}

POSITION_ALIASES: dict[str, tuple[str, ...]] = {
    "ankleL": ("AnkleL",),
    "ankleR": ("AnkleR",),
    "back": ("Back", "LowerBack", "Trunk"),
}

def validate_sensor_mode(sensor_mode: str) -> str:
    if sensor_mode not in VALID_SENSOR_MODES:
        raise ValueError(f"sensor_mode không hợp lệ: {sensor_mode!r}. Chỉ chấp nhận {VALID_SENSOR_MODES}.")
    return sensor_mode

def get_channels(sensor_mode: str = "2pos") -> tuple[str, ...]:
    mode = validate_sensor_mode(sensor_mode)
    return tuple(
        f"{pos}_{mod}_{axis}"
        for pos in POSITIONS_BY_MODE[mode]
        for mod in MODALITIES
        for axis in AXES
    )

def validate_channel_order(channel_names: Iterable[str], sensor_mode: str) -> tuple[str, ...]:
    expected = get_channels(sensor_mode)
    actual = tuple(str(c) for c in channel_names)
    if len(actual) != len(set(actual)):
        raise ValueError("Danh sách channel bị trùng lặp.")
    if actual != expected:
        raise ValueError(f"Sai thứ tự hoặc thiếu channel cho mode={sensor_mode}. Expected={expected}, got={actual}")
    return actual

def sensor_schema_sha256(sensor_mode: str) -> str:
    payload = {
        "sensor_mode": validate_sensor_mode(sensor_mode),
        "channels": list(get_channels(sensor_mode)),
        "units": UNIT_BY_MODALITY,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


MODALITY_ALIASES: dict[str, str] = {
    "acc": "Acc",
    "gyro": "Gyro",
}

AXIS_ALIASES: dict[str, str] = {
    "x": "Forward",
    "y": "Vertical",
    "z": "Lateral",
}


def get_channel_aliases(canonical_channel: str) -> tuple[str, ...]:
    parts = canonical_channel.split("_")
    if len(parts) != 3 or parts[0] not in POSITION_ALIASES or parts[1] not in MODALITIES or parts[2] not in AXES:
        raise ValueError(f"Tên kênh canonical không hợp lệ: {canonical_channel!r}")
    position, modality, axis = parts
    mod_name = MODALITY_ALIASES[modality]
    axis_name = AXIS_ALIASES[axis]
    suffixes = ("_mg", "_g", "") if modality == "acc" else ("_mg", "_deg_s", "_dps", "")
    candidates = [canonical_channel]
    for pos_name in POSITION_ALIASES[position]:
        for suffix in suffixes:
            candidates.append(f"{pos_name}_{mod_name}_{axis_name}{suffix}")
        candidates.append(f"{pos_name}_{mod_name}_{axis}")
    return tuple(dict.fromkeys(candidates))