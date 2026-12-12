from __future__ import annotations

from typing import Any

from .config import hand_expected_ids, hand_middle_positions, hand_motor_directions
from .utils import clamp_angle, finite_angle

SERVO_ABS_LIMIT_DEG = 150.0
VALID_FINGER_STATES = {"open", "middle", "close"}


def _clamp_deg(value: float, lo: float = -SERVO_ABS_LIMIT_DEG, hi: float = SERVO_ABS_LIMIT_DEG) -> float:
    return clamp_angle(value, lo, hi)


def normalize_finger_state(value: str) -> str:
    state = str(value or "").strip().lower()
    if state not in VALID_FINGER_STATES:
        raise ValueError("finger state must be open|middle|close")
    return state


def normalize_finger_states(states: list[str]) -> list[str]:
    if len(states) != 4:
        raise ValueError("states must contain exactly 4 finger states")
    return [normalize_finger_state(state) for state in states]


def close_sign_for_finger(hand_name: str, finger_index: int) -> float:
    hand = hand_name.strip().lower()
    idx = int(finger_index)
    if hand == "left":
        return 1.0 if idx == 3 else -1.0
    return 1.0


def close_command_for_state(config: dict[str, Any], hand_name: str, finger_index: int, state: str) -> float:
    normalized_state = normalize_finger_state(state)
    if normalized_state == "middle":
        return 0.0

    safety = config.get("safety", {}) if isinstance(config.get("safety"), dict) else {}
    open_angle = abs(finite_angle(safety.get("open_angle_deg", 35.0)))
    close_angle = abs(finite_angle(safety.get("close_angle_deg", 90.0)))
    sign = close_sign_for_finger(hand_name, finger_index)

    if normalized_state == "open":
        return -open_angle * sign
    return close_angle * sign


def pair_targets_from_state(
    config: dict[str, Any],
    hand_name: str,
    finger_index: int,
    state: str,
) -> dict[str, Any]:
    ids = hand_expected_ids(config, hand_name)
    mids = hand_middle_positions(config, hand_name)
    dirs = hand_motor_directions(config, hand_name)

    if len(ids) != 8 or len(mids) != 8 or len(dirs) != 8:
        raise ValueError("hand config must include 8 ids, middle_pos_deg and motor_direction values")
    if len(set(ids)) != len(ids) or any(not 1 <= motor_id <= 253 for motor_id in ids):
        raise ValueError("hand config must include distinct motor IDs in range 1..253")
    if finger_index < 0 or finger_index > 3:
        raise ValueError("finger_index must be 0..3")

    normalized_state = normalize_finger_state(state)
    base = finger_index * 2
    close_cmd = close_command_for_state(config, hand_name, finger_index, normalized_state)
    cmd_a = _clamp_deg(close_cmd)
    cmd_b = _clamp_deg(-close_cmd)

    motor_id_a = int(ids[base])
    motor_id_b = int(ids[base + 1])
    mid_a = float(mids[base])
    mid_b = float(mids[base + 1])
    dir_a = 1 if int(dirs[base]) >= 0 else -1
    dir_b = 1 if int(dirs[base + 1]) >= 0 else -1
    target_a = _clamp_deg(mid_a + dir_a * cmd_a)
    target_b = _clamp_deg(mid_b + dir_b * cmd_b)

    return {
        "finger_index": int(finger_index),
        "state": normalized_state,
        "ids": [motor_id_a, motor_id_b],
        "middle_pos_deg": [mid_a, mid_b],
        "motor_direction": [dir_a, dir_b],
        "close_sign": close_sign_for_finger(hand_name, finger_index),
        "close_deg": close_cmd,
        "command_deg": [cmd_a, cmd_b],
        "target_deg": [target_a, target_b],
    }


def hand_targets_from_states(config: dict[str, Any], hand_name: str, states: list[str]) -> dict[str, Any]:
    normalized_states = normalize_finger_states(states)
    pairs = [pair_targets_from_state(config, hand_name, finger_index, state) for finger_index, state in enumerate(normalized_states)]

    ids: list[int] = []
    middle_pos_deg: list[float] = []
    motor_direction: list[int] = []
    command_deg: list[float] = []
    target_deg: list[float] = []

    for pair in pairs:
        ids.extend([int(pair["ids"][0]), int(pair["ids"][1])])
        middle_pos_deg.extend([float(pair["middle_pos_deg"][0]), float(pair["middle_pos_deg"][1])])
        motor_direction.extend([int(pair["motor_direction"][0]), int(pair["motor_direction"][1])])
        command_deg.extend([float(pair["command_deg"][0]), float(pair["command_deg"][1])])
        target_deg.extend([float(pair["target_deg"][0]), float(pair["target_deg"][1])])

    return {
        "hand": hand_name.strip().lower(),
        "states": normalized_states,
        "ids": ids,
        "middle_pos_deg": middle_pos_deg,
        "motor_direction": motor_direction,
        "command_deg": command_deg,
        "target_deg": target_deg,
        "pairs": pairs,
    }
