from __future__ import annotations

import json
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

from .utils import finite_angle

APP_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = APP_ROOT / "config"
DEFAULT_CONFIG_PATH = CONFIG_DIR / "default_config.json"
USER_CONFIG_PATH = CONFIG_DIR / "user_config.json"


Config = Dict[str, Any]
DEFAULT_MOTOR_DIRECTION = [1, 1, 1, 1, 1, 1, 1, 1]


def _ensure_config_dir() -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Config:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Config) -> None:
    # Never truncate the active calibration if serialization or a write fails.
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def merge_dict(base: Config, override: Config) -> Config:
    result = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = merge_dict(result[k], v)
        else:
            result[k] = deepcopy(v)
    return result


def load_config() -> Config:
    _ensure_config_dir()
    default_cfg = load_json(DEFAULT_CONFIG_PATH)
    if USER_CONFIG_PATH.exists():
        user_cfg = load_json(USER_CONFIG_PATH)
        return merge_dict(default_cfg, user_cfg)
    return default_cfg


def save_user_config(config: Config) -> None:
    save_json(USER_CONFIG_PATH, config)


def hand_expected_ids(config: Config, hand_name: str) -> list[int]:
    return [int(x) for x in config["hands"][hand_name]["ids"]]


def hand_middle_positions(config: Config, hand_name: str) -> list[float]:
    return [finite_angle(x) for x in config["hands"][hand_name]["middle_pos_deg"]]


def hand_motor_directions(config: Config, hand_name: str) -> list[int]:
    hand_cfg = config["hands"][hand_name]
    raw = hand_cfg.get("motor_direction", DEFAULT_MOTOR_DIRECTION)

    out: list[int] = []
    for idx in range(8):
        value = raw[idx] if idx < len(raw) else DEFAULT_MOTOR_DIRECTION[idx]
        out.append(1 if finite_angle(value) >= 0 else -1)
    return out
