from __future__ import annotations
# ruff: noqa: E402

import base64
import hashlib
import importlib.util
import io
import ipaddress
import json
import os
import pickle
import re
import socket
import shutil
import subprocess
import sys
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
import httpx
import numpy as np
from pydantic import BaseModel, Field, FiniteFloat
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
import torch
import torch.nn as nn

try:
    from google import genai as google_genai
    from google.genai import types as google_genai_types
except Exception:
    google_genai = None
    google_genai_types = None

try:
    import xgboost as xgb
except Exception:
    xgb = None

ROOT = Path(__file__).resolve().parents[1]
TRAINING_DATA_DIR = ROOT / "data"
TRAINING_DATASET_PATH = TRAINING_DATA_DIR / "ai-hand-training-dataset.json"
TRAINING_DATASET_LOCK = threading.Lock()
MOTOR_TRAINING_SESSIONS_PATH = TRAINING_DATA_DIR / "motor-training-sessions.json"
MOTOR_TRAIN_TEST_SAMPLES_PER_STEP = 1
MOTOR_TRAIN_CV_FOLDS = 3
MOTOR_TRAIN_CV_REPEATS = 3
MOTOR_TRAIN_AUG_COPIES_PER_SAMPLE = 5
MOTOR_TRAIN_AUG_SCALE_STD = 0.018
MOTOR_TRAIN_AUG_SHIFT_STD_XY = 0.005
MOTOR_TRAIN_AUG_SHIFT_STD_Z = 0.003
MOTOR_TRAIN_AUG_DROPOUT_PROB = 0.018
MOTOR_TRAIN_AUG_ROTATION_STD_RAD = 0.055
MOTOR_TRAIN_AUG_TILT_STD_RAD = 0.03
MOTOR_TRAINING_MODEL_SPECS: list[tuple[str, str]] = [
    ("mlp", "MLP PyTorch"),
    ("mlp_v2", "MLP v2 Residual"),
    ("landmark_mixer", "Landmark Mixer DL"),
    ("xgboost", "XGBoost"),
    ("knn", "kNN Distance"),
    ("ridge", "Ridge Linear"),
    ("pls", "PLS Regression"),
    ("extra_trees", "Extra Trees"),
]
MOTOR_TRAIN_PARALLEL_MODELS = max(1, min(len(MOTOR_TRAINING_MODEL_SPECS), int(os.getenv("MYSETUP_MOTOR_TRAIN_PARALLEL_MODELS", "3"))))
MOTOR_TRAIN_TREE_THREADS = max(1, int(os.getenv("MYSETUP_MOTOR_TRAIN_TREE_THREADS", "1")))
MOTOR_TRAIN_TORCH_THREADS = max(1, int(os.getenv("MYSETUP_MOTOR_TRAIN_TORCH_THREADS", "1")))
MOTOR_TRAIN_FINGER_LANDMARK_GROUPS: dict[str, tuple[int, ...]] = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
MOTOR_TRAIN_FINGER_ORDER: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
MOTOR_TRAIN_ACTUATED_FINGER_ORDER: tuple[str, ...] = ("index", "middle", "ring", "thumb")
MOTOR_TRAIN_PALM_LANDMARKS: tuple[int, ...] = (0, 1, 2, 5, 9, 13, 17)
MOTOR_TRAIN_TIP_LANDMARKS: tuple[int, ...] = (4, 8, 12, 16, 20)
MOTOR_TRAIN_FINGER_ROOTS: tuple[int, ...] = (1, 5, 9, 13, 17)
MOTOR_TRAIN_BONE_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)
_MOTOR_BONE_EDGE_TO_INDEX = {edge: index for index, edge in enumerate(MOTOR_TRAIN_BONE_EDGES)}
MOTOR_TRAIN_FINGER_BONE_GROUPS: dict[str, tuple[int, ...]] = {
    "thumb": tuple(_MOTOR_BONE_EDGE_TO_INDEX[edge] for edge in ((0, 1), (1, 2), (2, 3), (3, 4))),
    "index": tuple(_MOTOR_BONE_EDGE_TO_INDEX[edge] for edge in ((0, 5), (5, 6), (6, 7), (7, 8))),
    "middle": tuple(_MOTOR_BONE_EDGE_TO_INDEX[edge] for edge in ((0, 9), (9, 10), (10, 11), (11, 12))),
    "ring": tuple(_MOTOR_BONE_EDGE_TO_INDEX[edge] for edge in ((0, 13), (13, 14), (14, 15), (15, 16))),
    "pinky": tuple(_MOTOR_BONE_EDGE_TO_INDEX[edge] for edge in ((0, 17), (17, 18), (18, 19), (19, 20))),
}

try:
    torch.set_num_threads(MOTOR_TRAIN_TORCH_THREADS)
except Exception:
    pass
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mysetup.audit import render_audit_report, run_hardware_audit, save_audit_report
from mysetup.config import (
    hand_expected_ids,
    hand_middle_positions,
    hand_motor_directions,
    load_config,
    save_json,
    save_user_config,
)
from mysetup.controller import AHController, SetupError
from mysetup.device_detect import auto_connect_candidates, choose_best_port, list_serial_devices
from mysetup.motor_mapping import close_sign_for_finger, hand_targets_from_states, pair_targets_from_state
from mysetup.arduino_bridge import (
    DEFAULT_DISCOVERY_TIMEOUT_MS,
    ArduinoBridge,
    build_bridge_from_env,
    discover_esp32_devices,
    infer_hand_profile_from_ids,
)
from mysetup.runtime_logs import get_run_logger
from mysetup.sequential_test import SequentialHandTester
from mysetup.utils import clamp_angle

SERVO_ABS_LIMIT_DEG = 150.0
MAX_SERVO_SPEED = 200
ESP32_WIFI_DEFAULT_SSID = "AmazingHand-Setup"
ESP32_WIFI_DEFAULT_PASSWORD = "change-me"
ESP32_WIFI_DEFAULT_TCP_PORT = 7777
ESP32_WIFI_DEFAULT_DEVICE_HOST = "esp32.local"
WIFI_DISCOVERY_DEFAULT_SCAN_INTERVAL_MS = 25_000
WIFI_DISCOVERY_DEFAULT_TIMEOUT_MS = 90
WIFI_DISCOVERY_DEFAULT_MAX_HOSTS = 72
DISCOVERY_PROFILE_CACHE_TTL_MS = 15_000
DISCOVERY_ID_PROBE_TIMEOUT_S = 0.025
DISCOVERY_ID_PROBE_MAX_ID = 32
GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
GEMINI_PIANO_MODEL = os.getenv("GEMINI_PIANO_MODEL", "gemini-2.5-flash")
GEMINI_PIANO_TTS_MODEL = os.getenv("GEMINI_PIANO_TTS_MODEL", "gemini-2.5-pro-preview-tts")
GEMINI_PIANO_TTS_VOICE = os.getenv("GEMINI_PIANO_TTS_VOICE", "Kore")
GEMINI_PIANO_LIVE_MODEL = os.getenv("GEMINI_PIANO_LIVE_MODEL", "gemini-2.5-flash-native-audio-preview-12-2025")
GEMINI_HTTP_TIMEOUT_S = 45.0

_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_PIANO_KEY_RE = re.compile(r"^[A-G](?:#|b)?[0-8]$")
DEBUG_LOGS_ENABLED = os.getenv("MYSETUP_DEBUG_LOGS", "1").strip().lower() in {"1", "true", "yes", "y", "on"}
DEFAULT_ROUTED_CONTROLLER_IDLE_S = 8.0
RUN_LOGGER = get_run_logger()


def _debug_log(message: str) -> None:
    if not DEBUG_LOGS_ENABLED:
        return
    stamp = time.strftime("%H:%M:%S")
    print(f"[FULL-DASHBOARD][{stamp}] {message}", flush=True)
    RUN_LOGGER.write_backend("DEBUG", message, {"source": "api.app"})


def _to_port_dict(d: Any) -> dict[str, Any]:
    return {
        "device": d.device,
        "board_type": d.board_type,
        "vid_pid": d.vid_pid,
        "description": d.description,
        "manufacturer": d.manufacturer,
        "product": d.product,
    }


def _describe_connection_mode(board_type: str, ids: list[int]) -> str:
    has_bus = bool(ids)

    if has_bus and board_type in {"Waveshare", "USB-UART bridge", "USB CDC serial"}:
        return f"Feetech bus OK ({len(ids)} motors responsive)"

    if has_bus and board_type in {"Arduino", "Arduino-compatible", "ESP32"}:
        return f"Bridge mode possible ({len(ids)} motors responsive)"

    if (not has_bus) and board_type in {"Arduino", "Arduino-compatible", "ESP32"}:
        return "MCU serial detected, but no Feetech response (firmware/wiring/baud?)"

    if not has_bus:
        return "No Feetech response (check power + wiring + IDs + baudrate)"

    return f"Protocol reachable ({len(ids)} motors responsive)"


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_training_dataset_payload(payload: dict[str, Any] | None) -> dict[str, Any]:
    now = _iso_utc_now()
    raw = payload if isinstance(payload, dict) else {}
    samples = raw.get("samples")
    return {
        "version": str(raw.get("version") or "ai-hand-training-v1"),
        "createdAt": str(raw.get("createdAt") or now),
        "updatedAt": str(raw.get("updatedAt") or now),
        "samples": samples if isinstance(samples, list) else [],
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _parse_iso_datetime(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass
class RuntimeState:
    lock: threading.RLock = field(default_factory=threading.RLock)
    config: dict[str, Any] = field(default_factory=load_config)
    controller: AHController | None = None
    connected_port: str = ""
    last_probe_ids: list[int] = field(default_factory=list)
    last_connection_audit: dict[str, Any] | None = None
    last_bridge_diagnosis: dict[str, Any] | None = None
    last_hardware_audit: dict[str, Any] | None = None
    arduino_bridge: ArduinoBridge | None = None
    arduino_bridge_cache_key: str = ""
    wifi_discovery_targets: list[str] = field(default_factory=list)
    wifi_discovery_last_scan_ts: float = 0.0
    wifi_discovery_scan_in_progress: bool = False
    routed_controllers: dict[str, AHController] = field(default_factory=dict)
    routed_controller_last_used_ts: dict[str, float] = field(default_factory=dict)
    routed_port_baud_cache: dict[str, int] = field(default_factory=dict)
    discovery_profile_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    motor_training_job: dict[str, Any] | None = None
    motor_model_cache: dict[str, dict[str, Any]] = field(default_factory=dict)


state = RuntimeState()


class ConnectRequest(BaseModel):
    port: str | None = None
    baudrate: int = 1_000_000
    timeout: float = 0.1
    auto_detect: bool = True


class ProbeRequest(BaseModel):
    min_id: int | None = None
    max_id: int | None = None


class GeminiPianoComposeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1200)
    include_audio: bool = True
    voice_name: str | None = Field(default=None, max_length=64)
    fixed_notes_by_hand: dict[str, list[str]] | None = None


class GeminiPianoLiveTokenRequest(BaseModel):
    voice_name: str | None = Field(default=None, max_length=64)
    fixed_notes_by_hand: dict[str, list[str]] | None = None


class ConnectionAuditRequest(BaseModel):
    wait_seconds: float = Field(default=8.0, ge=1.0, le=30.0)
    auto_connect_if_found: bool = True


class BridgeDiagnosisRequest(BaseModel):
    port: str | None = None
    baudrates: list[int] = Field(default_factory=lambda: [1_000_000, 115_200, 500_000])
    min_id: int | None = None
    max_id: int | None = None
    timeout: float = Field(default=0.08, ge=0.02, le=0.5)
    auto_connect_on_success: bool = True


class Esp32FlashRequest(BaseModel):
    port: str | None = None
    fqbn: str = "esp32:esp32:esp32"
    upload: bool = True
    extra_flags: str = ""
    wifi_ssid: str | None = None
    wifi_password: str | None = None
    wifi_tcp_port: int | None = Field(default=None, ge=1, le=65535)


class Esp32FirmwareWifiRequest(BaseModel):
    ssid: str = ""
    password: str = ""
    tcp_port: int = Field(default=ESP32_WIFI_DEFAULT_TCP_PORT, ge=1, le=65535)
    device_host: str = ESP32_WIFI_DEFAULT_DEVICE_HOST


class HandUpdateRequest(BaseModel):
    ids: list[int] | None = None
    middle_pos_deg: list[FiniteFloat] | None = None
    motor_direction: list[int] | None = None


class TorqueRequest(BaseModel):
    mode: int = Field(default=1, ge=0, le=3)


class MotionRequest(BaseModel):
    action: str = Field(default="test")
    cycles: int = Field(default=1, ge=1, le=20)
    pause: float = Field(default=0.5, ge=0.0, le=5.0)


class FingerMotionRequest(BaseModel):
    state: str = Field(default="toggle")
    speed: int | None = None


class HandStateTargetsRequest(BaseModel):
    states: list[str] = Field(default_factory=list)


class FingerVectorRequest(BaseModel):
    close_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    side_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    speed: int | None = None
    port: str | None = None
    baudrate: int | None = Field(default=None, ge=9_600, le=2_000_000)
    timeout: float | None = Field(default=None, ge=0.01, le=1.0)


class HandMotorTargetsRequest(BaseModel):
    target_deg: list[FiniteFloat] = Field(default_factory=list)
    speed: int | None = None
    port: str | None = None
    baudrate: int | None = Field(default=None, ge=9_600, le=2_000_000)
    timeout: float | None = Field(default=None, ge=0.01, le=1.0)


class FingerVectorItem(BaseModel):
    finger_index: int = Field(ge=0, le=3)
    close_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    side_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


class FingerVectorBatchRequest(BaseModel):
    vectors: list[FingerVectorItem] = Field(default_factory=list)
    speed: int | None = None
    port: str | None = None
    baudrate: int | None = Field(default=None, ge=9_600, le=2_000_000)
    timeout: float | None = Field(default=None, ge=0.01, le=1.0)


class DualHandVectorBatchRequest(BaseModel):
    left_vectors: list[FingerVectorItem] = Field(default_factory=list)
    right_vectors: list[FingerVectorItem] = Field(default_factory=list)
    speed: int | None = None
    left_port: str | None = None
    right_port: str | None = None
    baudrate: int | None = Field(default=None, ge=9_600, le=2_000_000)
    timeout: float | None = Field(default=None, ge=0.01, le=1.0)


class MotorMoveRequest(BaseModel):
    target_deg: float = Field(default=0.0, ge=-150.0, le=150.0)
    speed: int | None = None


class MotorTorqueRequest(BaseModel):
    mode: int = Field(default=1, ge=0, le=3)


class SequentialMotionRequest(BaseModel):
    hands: list[str] = Field(default_factory=lambda: ["right", "left"])
    cycles: int = Field(default=1, ge=1, le=20)
    pause: float = Field(default=0.5, ge=0.0, le=5.0)


class ChangeIdRequest(BaseModel):
    old_id: int
    new_id: int


class AutoMapRequest(BaseModel):
    hand: str = Field(default="right")
    found_ids: list[int] | None = None


class IdMapPairRequest(BaseModel):
    old_id: int
    new_id: int


class IdMappingRequest(BaseModel):
    pairs: list[IdMapPairRequest] = Field(default_factory=list)


class SafetyUpdateRequest(BaseModel):
    max_speed: int | None = None
    close_angle_deg: FiniteFloat | None = None
    open_angle_deg: FiniteFloat | None = None


class HardwareAuditRequest(BaseModel):
    hands: list[str] = Field(default_factory=lambda: ["right", "left"])
    scans: int = Field(default=3, ge=1, le=10)


class MotorTrainingSampleRequest(BaseModel):
    step_id: str = Field(default="")
    features: list[float] = Field(default_factory=list)
    motor_targets_deg: list[float] = Field(default_factory=list)


class MotorTrainingStartRequest(BaseModel):
    hand: str = Field(default="right")
    samples: list[MotorTrainingSampleRequest] = Field(default_factory=list)
    epochs: int = Field(default=180, ge=20, le=1000)


class MotorTrainingEdaRequest(BaseModel):
    hand: str = Field(default="right")
    samples: list[MotorTrainingSampleRequest] = Field(default_factory=list)


class MotorInferenceRequest(BaseModel):
    hand: str = Field(default="right")
    session_id: str = Field(default="")
    model_name: str = Field(default="mlp")
    features: list[float] = Field(default_factory=list)
    include_trace: bool = Field(default=False)


class MotorInferenceBatchRequest(BaseModel):
    items: list[MotorInferenceRequest] = Field(default_factory=list)


class MotorModelSelectionRequest(BaseModel):
    hand: str = Field(default="right")
    session_id: str = Field(default="")
    model_name: str = Field(default="mlp")


class TrainingDatasetPersistRequest(BaseModel):
    version: Literal["ai-hand-training-v1"] = "ai-hand-training-v1"
    createdAt: str = Field(default="")
    updatedAt: str = Field(default="")
    samples: list[dict[str, Any]]
    base_revision: str | None = Field(default=None, max_length=64)


class ArduinoExecuteActionRequest(BaseModel):
    action: str = Field(default="hand_status")
    hand: str | None = Field(default=None)
    angle: FiniteFloat | None = Field(default=None)


class FrontendDebugLogRequest(BaseModel):
    level: str = Field(default="INFO")
    event: str = Field(default="frontend_event")
    payload: dict[str, Any] | None = None


app = FastAPI(title="Full Dashboard AmazingHand API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_log_middleware(request: Request, call_next):
    started_at = time.perf_counter()
    path = str(request.url.path)
    query = str(request.url.query or "")
    client_host = request.client.host if request.client else ""
    method = str(request.method or "GET")
    try:
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
        level = "WARN" if elapsed_ms > 900 else "INFO"
        RUN_LOGGER.write_request(
            level,
            "request completed",
            {
                "method": method,
                "path": path,
                "query": query,
                "status_code": int(response.status_code),
                "elapsed_ms": elapsed_ms,
                "client": client_host,
            },
        )
        return response
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started_at) * 1000.0, 1)
        RUN_LOGGER.write_request(
            "ERROR",
            "request failed",
            {
                "method": method,
                "path": path,
                "query": query,
                "elapsed_ms": elapsed_ms,
                "client": client_host,
                "error": str(exc),
            },
        )
        raise


@app.on_event("startup")
async def _log_startup_context() -> None:
    RUN_LOGGER.write_backend("INFO", "API startup", RUN_LOGGER.context())
    _debug_log(f"log run directory: {RUN_LOGGER.context().get('run_dir', '')}")


def _ports() -> list[Any]:
    return list_serial_devices()


def _controller_or_400() -> AHController:
    if state.controller is None or not state.controller.is_connected():
        raise HTTPException(status_code=400, detail="Not connected")
    return state.controller


def _serial_port_key(path: str) -> str:
    raw = str(path or "").strip()
    if raw.startswith("/dev/cu."):
        return raw[len("/dev/cu.") :]
    if raw.startswith("/dev/tty."):
        return raw[len("/dev/tty.") :]
    return raw


def _routed_idle_timeout_s() -> float:
    raw = os.getenv("ARDUINO_ROUTED_CONTROLLER_IDLE_S", str(DEFAULT_ROUTED_CONTROLLER_IDLE_S))
    try:
        value = float(raw)
    except Exception:
        return DEFAULT_ROUTED_CONTROLLER_IDLE_S
    return max(1.0, min(value, 120.0))


def _cleanup_routed_controllers_locked(*, force: bool = False) -> None:
    now = time.monotonic()
    idle_s = _routed_idle_timeout_s()
    stale_keys: list[str] = []
    for key, ctl in state.routed_controllers.items():
        last_used = float(state.routed_controller_last_used_ts.get(key, 0.0))
        should_close = force or (not ctl.is_connected()) or (now - last_used > idle_s)
        if should_close:
            try:
                ctl.disconnect()
            except Exception:
                pass
            stale_keys.append(key)
    for key in stale_keys:
        state.routed_controllers.pop(key, None)
        state.routed_controller_last_used_ts.pop(key, None)
    if stale_keys:
        _debug_log(f"closed {len(stale_keys)} routed controller(s): {', '.join(stale_keys)}")


def _routed_controller_or_connect_locked(*, port: str, baudrate: int, timeout: float) -> AHController:
    target = str(port or "").strip()
    if not target:
        raise HTTPException(status_code=400, detail="port is required for routed controller")

    key = _serial_port_key(target)
    if (
        state.controller is not None
        and state.controller.is_connected()
        and _serial_port_key(str(state.connected_port or "")) == key
    ):
        state.routed_controller_last_used_ts[key] = time.monotonic()
        try:
            _remember_routed_baud_locked(target, int(getattr(state.controller, "baudrate", baudrate)))
        except Exception:
            _remember_routed_baud_locked(target, int(baudrate))
        return state.controller

    cached = state.routed_controllers.get(key)
    if cached is not None:
        if (
            cached.is_connected()
            and int(cached.baudrate) == int(baudrate)
            and abs(float(cached.timeout) - float(timeout)) < 1e-9
        ):
            state.routed_controller_last_used_ts[key] = time.monotonic()
            _remember_routed_baud_locked(target, int(cached.baudrate))
            return cached
        try:
            cached.disconnect()
        except Exception:
            pass
        state.routed_controllers.pop(key, None)
        state.routed_controller_last_used_ts.pop(key, None)

    ctl = AHController(serial_port=target, baudrate=int(baudrate), timeout=float(timeout))
    ctl.connect()
    state.routed_controllers[key] = ctl
    state.routed_controller_last_used_ts[key] = time.monotonic()
    _remember_routed_baud_locked(target, int(baudrate))
    _debug_log(f"routed controller connected on {target} @ {baudrate}")
    return ctl


def _resolve_routed_serial_params(
    *,
    baudrate: int | None,
    timeout: float | None,
) -> tuple[int, float]:
    serial_cfg = state.config.get("serial", {})
    fallback_baud = int(serial_cfg.get("baudrate", 1_000_000))
    fallback_timeout = float(serial_cfg.get("timeout", 0.1))
    resolved_baud = int(baudrate if baudrate is not None else fallback_baud)
    resolved_timeout = float(timeout if timeout is not None else fallback_timeout)
    resolved_baud = max(9_600, min(resolved_baud, 2_000_000))
    resolved_timeout = max(0.01, min(resolved_timeout, 1.0))
    return resolved_baud, resolved_timeout


def _remember_routed_baud_locked(port: str, baudrate: int) -> None:
    key = _serial_port_key(port)
    if not key:
        return
    value = int(baudrate)
    if value < 9_600 or value > 2_000_000:
        return
    state.routed_port_baud_cache[key] = value


def _cached_routed_baud_locked(port: str) -> int | None:
    key = _serial_port_key(port)
    if not key:
        return None
    cached = state.routed_port_baud_cache.get(key)
    if isinstance(cached, int) and 9_600 <= int(cached) <= 2_000_000:
        return int(cached)
    profile = _get_cached_discovery_profile_locked(port)
    if profile is None:
        return None
    try:
        baud = int(profile.get("baudrate"))
    except Exception:
        return None
    if 9_600 <= baud <= 2_000_000:
        return baud
    return None


def _probe_baud_candidates_for_port_locked(port: str, preferred_baud: int) -> list[int]:
    out: list[int] = []

    def _add(raw: int | None) -> None:
        if raw is None:
            return
        value = int(raw)
        if value < 9_600 or value > 2_000_000:
            return
        if value not in out:
            out.append(value)

    serial_cfg = state.config.get("serial", {})
    _add(_cached_routed_baud_locked(port))
    _add(preferred_baud)
    _add(int(serial_cfg.get("baudrate", 1_000_000)))
    _add(1_000_000)
    _add(115_200)
    _add(500_000)
    _add(921_600)
    _add(230_400)
    return out


def _resolve_routed_serial_params_for_port(
    *,
    port: str,
    baudrate: int | None,
    timeout: float | None,
) -> tuple[int, float]:
    resolved_baud, resolved_timeout = _resolve_routed_serial_params(baudrate=baudrate, timeout=timeout)
    cached_baud = _cached_routed_baud_locked(port)
    if cached_baud is not None:
        resolved_baud = int(cached_baud)
    return resolved_baud, resolved_timeout


def _discovery_profile_cache_ttl_s() -> float:
    raw = os.getenv("ARDUINO_DISCOVERY_PROFILE_CACHE_TTL_MS", str(DISCOVERY_PROFILE_CACHE_TTL_MS))
    try:
        ttl_ms = int(raw)
    except Exception:
        ttl_ms = DISCOVERY_PROFILE_CACHE_TTL_MS
    ttl_ms = max(1_000, min(ttl_ms, 120_000))
    return float(ttl_ms) / 1000.0


def _discovery_probe_timeout_s() -> float:
    raw = os.getenv("ARDUINO_DISCOVERY_ID_PROBE_TIMEOUT_S", str(DISCOVERY_ID_PROBE_TIMEOUT_S))
    try:
        timeout = float(raw)
    except Exception:
        timeout = DISCOVERY_ID_PROBE_TIMEOUT_S
    return max(0.005, min(timeout, 0.15))


def _discovery_probe_max_id() -> int:
    raw = os.getenv("ARDUINO_DISCOVERY_ID_PROBE_MAX_ID", str(DISCOVERY_ID_PROBE_MAX_ID))
    try:
        value = int(raw)
    except Exception:
        value = DISCOVERY_ID_PROBE_MAX_ID
    return max(8, min(value, 253))


def _get_cached_discovery_profile_locked(port: str) -> dict[str, Any] | None:
    key = _serial_port_key(port)
    if not key:
        return None
    cached = state.discovery_profile_cache.get(key)
    if not cached:
        return None
    age_s = time.monotonic() - float(cached.get("updated_at", 0.0))
    profile = str(cached.get("handProfile", "unknown")).strip().lower()
    ttl_s = _discovery_profile_cache_ttl_s() if profile in {"left", "right", "both"} else min(3.0, _discovery_profile_cache_ttl_s())
    if age_s > ttl_s:
        return None
    return dict(cached)


def _set_cached_discovery_profile_locked(port: str, payload: dict[str, Any]) -> None:
    key = _serial_port_key(port)
    if not key:
        return
    data = dict(payload)
    data["updated_at"] = time.monotonic()
    state.discovery_profile_cache[key] = data


def _infer_profile_from_ids_stable(
    ids: list[int],
    *,
    bridge: ArduinoBridge,
    previous_profile: str = "unknown",
) -> tuple[str, int, int]:
    id_set = {int(x) for x in ids if 1 <= int(x) <= 253}
    if not id_set:
        return "unknown", 0, 0

    left_hits = len(id_set & set(bridge.left_ids))
    right_hits = len(id_set & set(bridge.right_ids))
    if left_hits > 0 and right_hits > 0:
        return "both", left_hits, right_hits

    candidate = "left" if left_hits > 0 else "right" if right_hits > 0 else "unknown"
    prev = str(previous_profile or "").strip().lower()
    if (
        candidate in {"left", "right"}
        and prev in {"left", "right"}
        and candidate != prev
        and max(left_hits, right_hits) <= 1
    ):
        # Avoid left/right jitter on sparse detections.
        return prev, left_hits, right_hits

    return candidate, left_hits, right_hits


def _probe_serial_ids_for_discovery_locked(*, port: str, bridge: ArduinoBridge) -> dict[str, Any]:
    cached = _get_cached_discovery_profile_locked(port)
    if cached is not None:
        cached_baud = cached.get("baudrate")
        if isinstance(cached_baud, int):
            _remember_routed_baud_locked(port, int(cached_baud))
        return cached

    base_baudrate = int(state.config.get("serial", {}).get("baudrate", 1_000_000))
    timeout = _discovery_probe_timeout_s()
    probe_max_id = _discovery_probe_max_id()
    expected_from_config = {
        int(x)
        for x in (hand_expected_ids(state.config, "left") + hand_expected_ids(state.config, "right"))
        if 1 <= int(x) <= probe_max_id
    }
    preferred_ids = sorted(
        {
            int(x)
            for x in (set(bridge.left_ids) | set(bridge.right_ids) | expected_from_config)
            if 1 <= int(x) <= probe_max_id
        }
    )
    if not preferred_ids:
        preferred_ids = list(range(1, min(16, probe_max_id) + 1))

    t0 = time.perf_counter()
    ids: list[int] = []
    error_text = ""
    selected_baud = base_baudrate
    last_controller: AHController | None = None
    for candidate_baud in _probe_baud_candidates_for_port_locked(port, base_baudrate):
        selected_baud = int(candidate_baud)
        try:
            controller = _routed_controller_or_connect_locked(
                port=port,
                baudrate=selected_baud,
                timeout=timeout,
            )
            last_controller = controller
            local_ids: list[int] = []
            for motor_id in preferred_ids:
                if controller.ping(int(motor_id)):
                    local_ids.append(int(motor_id))
            if local_ids:
                ids = sorted({int(x) for x in local_ids})
                _remember_routed_baud_locked(port, selected_baud)
                break
        except Exception as exc:
            error_text = str(exc)
            continue

    allow_scan_fallback = _env_bool_local("ARDUINO_DISCOVERY_ID_SCAN_FALLBACK", default=False)
    if (not ids) and allow_scan_fallback and last_controller is not None:
        try:
            scan_cfg = state.config.get("scan", {})
            min_id = int(scan_cfg.get("min_id", 1))
            max_id = int(scan_cfg.get("max_id", 30))
            min_id = max(1, min(min_id, probe_max_id))
            max_id = max(1, min(max_id, probe_max_id))
            if min_id > max_id:
                min_id, max_id = max_id, min_id
            ids = sorted(last_controller.scan_ids(min_id=min_id, max_id=max_id, per_id_sleep=0.0))
            if ids:
                _remember_routed_baud_locked(port, selected_baud)
        except Exception as exc:
            error_text = str(exc)
            ids = []

    previous_profile = str((cached or {}).get("handProfile", "unknown"))
    inferred_profile, left_hits, right_hits = _infer_profile_from_ids_stable(
        ids,
        bridge=bridge,
        previous_profile=previous_profile,
    )
    motor_count = 2 if inferred_profile == "both" else 1 if inferred_profile in {"left", "right"} else None
    payload: dict[str, Any] = {
        "handProfile": inferred_profile,
        "handProfileSource": "device" if inferred_profile != "unknown" else "unknown",
        "motorCount": motor_count,
        "detectedIds": sorted({int(x) for x in ids if 1 <= int(x) <= 253}),
        "leftHits": left_hits,
        "rightHits": right_hits,
        "baudrate": int(selected_baud),
        "probeError": error_text,
    }
    _set_cached_discovery_profile_locked(port, payload)
    _cleanup_routed_controllers_locked(force=False)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    _debug_log(
        f"discovery ids probe port={port} ids={len(payload['detectedIds'])} hand={payload['handProfile']} leftHits={left_hits} rightHits={right_hits} elapsed_ms={elapsed_ms}"
    )
    return payload


def _normalize_ids(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    out: list[int] = []
    seen: set[int] = set()
    for raw in value:
        try:
            motor_id = int(raw)
        except Exception:
            continue
        if motor_id < 1 or motor_id > 253:
            continue
        if motor_id in seen:
            continue
        out.append(motor_id)
        seen.add(motor_id)
    return out


def _resolve_hand_ids_for_route_locked(*, hand: str, route_port: str) -> tuple[list[int], str]:
    expected = [int(x) for x in hand_expected_ids(state.config, hand)]
    target = str(route_port or "").strip()
    if not target:
        return expected, "configured"

    bridge = _get_arduino_bridge_locked()
    detected_payload = _probe_serial_ids_for_discovery_locked(port=target, bridge=bridge)
    detected_ids = _normalize_ids(detected_payload.get("detectedIds"))
    if len(detected_ids) < 2:
        return expected, "configured"

    overlap = len(set(detected_ids) & set(expected))
    if overlap > 0:
        return expected, "configured"

    if len(detected_ids) >= len(expected):
        remapped = detected_ids[: len(expected)]
        _debug_log(
            f"routed ids remap hand={hand} port={target} expected={expected} detected={remapped}"
        )
        return remapped, "detected"

    merged = detected_ids + [motor_id for motor_id in expected if motor_id not in set(detected_ids)]
    remapped = merged[: len(expected)]
    _debug_log(
        f"routed ids partial-remap hand={hand} port={target} expected={expected} detected={detected_ids} merged={remapped}"
    )
    return remapped, "detected_partial"


def _validate_hand(hand: str) -> str:
    hand = hand.strip().lower()
    if hand not in {"right", "left"}:
        raise HTTPException(status_code=400, detail="hand must be 'right' or 'left'")
    return hand


def _empty_motor_training_model_state(model_name: str, label: str) -> dict[str, Any]:
    return {
        "model_name": model_name,
        "label": label,
        "status": "pending",
        "phase": "queued",
        "message": "Queued",
        "artifact_path": "",
        "train_mae": None,
        "val_mae": None,
        "train_rmse": None,
        "val_rmse": None,
        "test_mae": None,
        "test_rmse": None,
        "epochs": 0,
        "epoch": 0,
        "total_epochs": 0,
        "best_iteration": None,
        "history": [],
        "final_history": [],
        "fold_runs": [],
        "cv_fold_count": int(MOTOR_TRAIN_CV_FOLDS),
        "cv_repeat_count": int(MOTOR_TRAIN_CV_REPEATS),
        "cv_run_count": int(MOTOR_TRAIN_CV_FOLDS * MOTOR_TRAIN_CV_REPEATS),
        "cv_runs_completed": 0,
        "augmentation": None,
        "error": None,
        "updated_at": time.time(),
    }


def _ensure_motor_training_model_locked(job: dict[str, Any], model_name: str, label: str | None = None) -> dict[str, Any]:
    models = job.setdefault("models", [])
    for model in models:
        if isinstance(model, dict) and str(model.get("model_name") or "") == model_name:
            if label and not str(model.get("label") or "").strip():
                model["label"] = label
            return model

    fallback_label = label or model_name
    model = _empty_motor_training_model_state(model_name, fallback_label)
    models.append(model)
    order_map = {name: index for index, (name, _) in enumerate(MOTOR_TRAINING_MODEL_SPECS)}
    models.sort(key=lambda entry: order_map.get(str(entry.get("model_name") or ""), 10_000))
    return model


def _refresh_motor_training_job_counts_locked(job: dict[str, Any]) -> None:
    models = [entry for entry in job.get("models", []) if isinstance(entry, dict)]
    job["total_models"] = int(len(models))
    job["completed_models"] = int(sum(1 for entry in models if str(entry.get("status") or "") in {"done", "error"}))


def _motor_training_status_locked() -> dict[str, Any]:
    job = state.motor_training_job
    if not isinstance(job, dict):
        return {
            "ok": True,
            "job_id": None,
            "status": "idle",
            "hand": None,
            "sample_count": 0,
            "epoch": 0,
            "total_epochs": 0,
            "history": [],
            "message": "No motor training job yet.",
            "summary": None,
            "error": None,
            "models": [],
            "completed_models": 0,
            "total_models": 0,
        }
    return json.loads(json.dumps(job))


def _motor_training_job_matches_locked(job_id: str) -> bool:
    return isinstance(state.motor_training_job, dict) and state.motor_training_job.get("job_id") == job_id


def _set_motor_training_progress(
    job_id: str,
    *,
    epoch: int | None = None,
    total_epochs: int | None = None,
    history: list[dict[str, Any]] | None = None,
    message: str | None = None,
    model_name: str | None = None,
    model_label: str | None = None,
    model_patch: dict[str, Any] | None = None,
) -> bool:
    with state.lock:
        if not _motor_training_job_matches_locked(job_id):
            return False
        job = state.motor_training_job
        if epoch is not None:
            job["epoch"] = int(epoch)
        if total_epochs is not None:
            job["total_epochs"] = int(total_epochs)
        if history is not None:
            job["history"] = history
        if message is not None:
            job["message"] = message
        if model_name is not None:
            model = _ensure_motor_training_model_locked(job, model_name, model_label)
            if epoch is not None:
                model["epoch"] = int(epoch)
            if total_epochs is not None:
                model["total_epochs"] = int(total_epochs)
            if history is not None:
                model["history"] = history
            if message is not None:
                model["message"] = message
            if model_patch:
                for key, value in model_patch.items():
                    model[key] = value
            model["updated_at"] = time.time()
            _refresh_motor_training_job_counts_locked(job)
        job["updated_at"] = time.time()
        return True


def _regression_metrics_deg(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    diff = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    mse = float(np.mean(np.square(diff)))
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(mse)),
        "loss": mse,
    }


def _prepare_motor_training_samples(
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, np.ndarray, np.ndarray, list[str]]:
    valid_samples: list[dict[str, Any]] = []
    for sample in samples:
        features = [float(value) for value in sample.get("features", [])]
        targets = [float(value) for value in sample.get("motor_targets_deg", [])]
        if len(features) == 0 or len(targets) != 8:
            continue
        valid_samples.append(
            {
                "step_id": str(sample.get("step_id", "")),
                "features": features,
                "motor_targets_deg": targets,
            }
        )

    if len(valid_samples) < 2:
        raise RuntimeError("need at least 2 valid motor samples")

    feature_count = len(valid_samples[0]["features"])
    if feature_count <= 0:
        raise RuntimeError("feature vectors are empty")

    for sample in valid_samples:
        if len(sample["features"]) != feature_count:
            raise RuntimeError("inconsistent feature vector length in dataset")

    xs = np.asarray([sample["features"] for sample in valid_samples], dtype=np.float32)
    ys = np.asarray([sample["motor_targets_deg"] for sample in valid_samples], dtype=np.float32)
    step_ids = sorted({str(sample["step_id"]) for sample in valid_samples if str(sample["step_id"]).strip()})
    return valid_samples, feature_count, xs, ys, step_ids


def _build_motor_eda_bundle(
    xs: np.ndarray,
    ys: np.ndarray,
    step_labels: list[str],
) -> dict[str, Any]:
    eda_preview_rng = np.random.default_rng(2_024_315)
    xs_aug_preview, _, augmentation_preview = _augment_motor_training_features(
        xs,
        ys,
        eda_preview_rng,
    )
    copies_per_sample = int(augmentation_preview.get("copies_per_sample") or 0)
    eda_before = _build_motor_eda_summary(
        xs,
        step_labels,
        np.random.default_rng(2_024_316),
        point_kinds=["base"] * len(step_labels),
    )
    eda_after = _build_motor_eda_summary(
        xs_aug_preview,
        step_labels * max(1, copies_per_sample + 1),
        np.random.default_rng(2_024_317),
        point_kinds=(["base"] * len(step_labels)) + (["aug"] * len(step_labels) * copies_per_sample),
    )
    return {
        "before": eda_before,
        "after": eda_after,
        "augmentation_preview": {
            **augmentation_preview,
            "sample_multiplier": round(
                float((augmentation_preview.get("augmented_samples") or 0) / max(1, augmentation_preview.get("base_samples") or 1)),
                6,
            ),
            "mean_separation_delta": round(
                float((eda_after.get("mean_separation_score") or 0.0) - (eda_before.get("mean_separation_score") or 0.0)),
                6,
            ),
            "mean_spread_ratio": round(
                float((eda_after.get("mean_within_spread") or 0.0) / max(1e-6, eda_before.get("mean_within_spread") or 1e-6)),
                6,
            ),
        },
    }


def _build_motor_train_val_split(
    valid_samples: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    val_ratio: float = 0.2,
) -> tuple[list[int], list[int]]:
    buckets: dict[str, list[int]] = {}
    for sample_index, sample in enumerate(valid_samples):
        step_id = str(sample.get("step_id") or f"step_{sample_index}")
        buckets.setdefault(step_id, []).append(sample_index)

    train_idx: list[int] = []
    val_idx: list[int] = []
    for step_id in sorted(buckets):
        indices = list(buckets[step_id])
        rng.shuffle(indices)
        if len(indices) <= 1:
            train_idx.extend(indices)
            continue

        val_count = max(1, int(round(len(indices) * val_ratio)))
        val_count = min(len(indices) - 1, val_count)
        val_idx.extend(indices[:val_count])
        train_idx.extend(indices[val_count:])

    if not train_idx or not val_idx:
        all_indices = list(range(len(valid_samples)))
        rng.shuffle(all_indices)
        split_index = max(1, min(len(all_indices) - 1, int(round(len(all_indices) * (1.0 - val_ratio)))))
        train_idx = all_indices[:split_index]
        val_idx = all_indices[split_index:]

    return sorted(train_idx), sorted(val_idx)


def _augment_motor_training_features(
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    rng: np.random.Generator,
    *,
    copies_per_sample: int = MOTOR_TRAIN_AUG_COPIES_PER_SAMPLE,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    xs_base = np.asarray(xs_train, dtype=np.float32)
    ys_base = np.asarray(ys_train, dtype=np.float32)
    if xs_base.size == 0 or copies_per_sample <= 0:
        return xs_base, ys_base, {
            "base_samples": int(xs_base.shape[0]),
            "augmented_samples": int(xs_base.shape[0]),
            "copies_per_sample": 0,
            "noise_std_min": 0.0,
            "noise_std_max": 0.0,
            "global_scale_std": 0.0,
            "global_shift_std_xy": 0.0,
            "global_shift_std_z": 0.0,
            "landmark_dropout_prob": 0.0,
        }

    feature_count = int(xs_base.shape[1]) if xs_base.ndim == 2 else 0
    landmark_count = feature_count // 3 if feature_count % 3 == 0 else 0
    feature_std = np.std(xs_base, axis=0)
    noise_scale = np.clip(feature_std * 0.04, 0.0015, 0.035).astype(np.float32)

    xs_parts = [xs_base]
    ys_parts = [ys_base]
    coords_base = xs_base.reshape(xs_base.shape[0], landmark_count, 3) if landmark_count > 0 else None
    for _ in range(int(copies_per_sample)):
        jitter = rng.normal(0.0, 1.0, size=xs_base.shape).astype(np.float32) * noise_scale
        scale = rng.normal(1.0, MOTOR_TRAIN_AUG_SCALE_STD, size=(xs_base.shape[0], 1)).astype(np.float32)
        if coords_base is not None:
            wrist = coords_base[:, :1, :]
            centered = coords_base - wrist
            rot_x = rng.normal(0.0, MOTOR_TRAIN_AUG_TILT_STD_RAD, size=(xs_base.shape[0],)).astype(np.float32)
            rot_y = rng.normal(0.0, MOTOR_TRAIN_AUG_TILT_STD_RAD, size=(xs_base.shape[0],)).astype(np.float32)
            rot_z = rng.normal(0.0, MOTOR_TRAIN_AUG_ROTATION_STD_RAD, size=(xs_base.shape[0],)).astype(np.float32)
            cx = np.cos(rot_x)
            sx = np.sin(rot_x)
            cy = np.cos(rot_y)
            sy = np.sin(rot_y)
            cz = np.cos(rot_z)
            sz = np.sin(rot_z)
            rot_mat_x = np.stack(
                (
                    np.stack((np.ones_like(cx), np.zeros_like(cx), np.zeros_like(cx)), axis=1),
                    np.stack((np.zeros_like(cx), cx, -sx), axis=1),
                    np.stack((np.zeros_like(cx), sx, cx), axis=1),
                ),
                axis=1,
            )
            rot_mat_y = np.stack(
                (
                    np.stack((cy, np.zeros_like(cy), sy), axis=1),
                    np.stack((np.zeros_like(cy), np.ones_like(cy), np.zeros_like(cy)), axis=1),
                    np.stack((-sy, np.zeros_like(cy), cy), axis=1),
                ),
                axis=1,
            )
            rot_mat_z = np.stack(
                (
                    np.stack((cz, -sz, np.zeros_like(cz)), axis=1),
                    np.stack((sz, cz, np.zeros_like(cz)), axis=1),
                    np.stack((np.zeros_like(cz), np.zeros_like(cz), np.ones_like(cz)), axis=1),
                ),
                axis=1,
            )
            rotation = np.einsum("nij,njk,nkl->nil", rot_mat_z, rot_mat_y, rot_mat_x, optimize=True).astype(np.float32)
            shift = np.zeros((xs_base.shape[0], 1, 3), dtype=np.float32)
            shift[:, :, 0:2] = rng.normal(
                0.0,
                MOTOR_TRAIN_AUG_SHIFT_STD_XY,
                size=(xs_base.shape[0], 1, 2),
            ).astype(np.float32)
            shift[:, :, 2:3] = rng.normal(
                0.0,
                MOTOR_TRAIN_AUG_SHIFT_STD_Z,
                size=(xs_base.shape[0], 1, 1),
            ).astype(np.float32)
            rotated = np.einsum("nij,nkj->nki", rotation, centered, optimize=True)
            augmented_coords = wrist + (rotated * scale[:, None, :]) + shift + jitter.reshape(xs_base.shape[0], landmark_count, 3)
            if MOTOR_TRAIN_AUG_DROPOUT_PROB > 0:
                dropout_mask = rng.random((xs_base.shape[0], landmark_count, 1)) < MOTOR_TRAIN_AUG_DROPOUT_PROB
                augmented_coords = np.where(dropout_mask, coords_base, augmented_coords)
            xs_parts.append(augmented_coords.reshape(xs_base.shape[0], feature_count))
        else:
            xs_parts.append(xs_base * scale + jitter)
        ys_parts.append(ys_base.copy())

    xs_aug = np.concatenate(xs_parts, axis=0)
    ys_aug = np.concatenate(ys_parts, axis=0)
    return xs_aug, ys_aug, {
        "base_samples": int(xs_base.shape[0]),
        "augmented_samples": int(xs_aug.shape[0]),
        "copies_per_sample": int(copies_per_sample),
        "noise_std_min": round(float(np.min(noise_scale)), 6),
        "noise_std_max": round(float(np.max(noise_scale)), 6),
        "global_scale_std": round(float(MOTOR_TRAIN_AUG_SCALE_STD), 6),
        "global_shift_std_xy": round(float(MOTOR_TRAIN_AUG_SHIFT_STD_XY), 6),
        "global_shift_std_z": round(float(MOTOR_TRAIN_AUG_SHIFT_STD_Z), 6),
        "landmark_dropout_prob": round(float(MOTOR_TRAIN_AUG_DROPOUT_PROB), 6),
        "global_rotation_std_rad": round(float(MOTOR_TRAIN_AUG_ROTATION_STD_RAD), 6),
        "global_tilt_std_rad": round(float(MOTOR_TRAIN_AUG_TILT_STD_RAD), 6),
    }


def _build_motor_mlp(
    feature_count: int,
    *,
    hidden_dims: tuple[int, ...] = (96, 64, 32),
    dropout: float = 0.08,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    input_dim = int(feature_count)
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(input_dim, int(hidden_dim)))
        layers.append(nn.LayerNorm(int(hidden_dim)))
        layers.append(nn.GELU())
        if dropout > 0:
            layers.append(nn.Dropout(float(dropout)))
        input_dim = int(hidden_dim)
    layers.append(nn.Linear(input_dim, 8))
    return nn.Sequential(*layers)


class _ResidualFeedForward(nn.Module):
    def __init__(self, dim: int, *, expansion: int = 2, dropout: float = 0.08) -> None:
        super().__init__()
        hidden_dim = int(dim * expansion)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ff(self.norm(x))


class _MotorFeatureMLPV2(nn.Module):
    def __init__(
        self,
        feature_count: int,
        *,
        hidden_dim: int = 192,
        block_count: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if int(feature_count) != 63:
            raise ValueError("MLP v2 expects 63 hand-landmark features")
        self.feature_count = int(feature_count)
        self.hidden_dim = int(hidden_dim)
        self.block_count = int(block_count)
        self.dropout = float(dropout)
        bone_parents = [edge[0] for edge in MOTOR_TRAIN_BONE_EDGES]
        bone_children = [edge[1] for edge in MOTOR_TRAIN_BONE_EDGES]
        self.register_buffer("bone_parent_idx", torch.tensor(bone_parents, dtype=torch.long), persistent=False)
        self.register_buffer("bone_child_idx", torch.tensor(bone_children, dtype=torch.long), persistent=False)
        self.register_buffer("tip_idx", torch.tensor(MOTOR_TRAIN_TIP_LANDMARKS, dtype=torch.long), persistent=False)
        self.register_buffer("root_idx", torch.tensor(MOTOR_TRAIN_FINGER_ROOTS, dtype=torch.long), persistent=False)
        derived_dim = (21 * 3) + (21 * 3) + (len(MOTOR_TRAIN_BONE_EDGES) * 3) + len(MOTOR_TRAIN_BONE_EDGES) + (len(MOTOR_TRAIN_TIP_LANDMARKS) * 3)
        self.stem = nn.Sequential(
            nn.Linear(derived_dim, int(hidden_dim)),
            nn.LayerNorm(int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.blocks = nn.ModuleList(
            [_ResidualFeedForward(int(hidden_dim), expansion=2, dropout=dropout) for _ in range(int(block_count))]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(int(hidden_dim)),
            nn.Linear(int(hidden_dim), 96),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(96, 8),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        coords = x.view(batch, 21, 3)
        wrist = coords[:, :1, :]
        rel = coords - wrist
        bones = rel[:, self.bone_child_idx] - rel[:, self.bone_parent_idx]
        bone_lengths = torch.linalg.norm(bones, dim=-1)
        tip_vectors = rel[:, self.tip_idx] - rel[:, self.root_idx]
        flat = torch.cat(
            (
                coords.reshape(batch, -1),
                rel.reshape(batch, -1),
                bones.reshape(batch, -1),
                bone_lengths,
                tip_vectors.reshape(batch, -1),
            ),
            dim=1,
        )
        hidden = self.stem(flat)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)


class _MotorLandmarkMixer(nn.Module):
    def __init__(
        self,
        feature_count: int,
        *,
        token_dim: int = 48,
        bone_dim: int = 32,
        flat_dim: int = 64,
        head_hidden_dims: tuple[int, int] = (160, 80),
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        if int(feature_count) != 63:
            raise ValueError("Landmark Mixer expects 63 hand-landmark features")
        self.feature_count = int(feature_count)
        self.token_dim = int(token_dim)
        self.bone_dim = int(bone_dim)
        self.flat_dim = int(flat_dim)
        self.dropout = float(dropout)
        bone_parents = [edge[0] for edge in MOTOR_TRAIN_BONE_EDGES]
        bone_children = [edge[1] for edge in MOTOR_TRAIN_BONE_EDGES]
        self.register_buffer("bone_parent_idx", torch.tensor(bone_parents, dtype=torch.long), persistent=False)
        self.register_buffer("bone_child_idx", torch.tensor(bone_children, dtype=torch.long), persistent=False)
        self.register_buffer("palm_idx", torch.tensor(MOTOR_TRAIN_PALM_LANDMARKS, dtype=torch.long), persistent=False)
        self.finger_landmark_indices = {
            name: torch.tensor(indices, dtype=torch.long)
            for name, indices in MOTOR_TRAIN_FINGER_LANDMARK_GROUPS.items()
        }
        self.finger_bone_indices = {
            name: torch.tensor(indices, dtype=torch.long)
            for name, indices in MOTOR_TRAIN_FINGER_BONE_GROUPS.items()
        }
        self.point_encoder = nn.Sequential(
            nn.Linear(6, int(token_dim)),
            nn.LayerNorm(int(token_dim)),
            nn.GELU(),
            nn.Linear(int(token_dim), int(token_dim)),
            nn.GELU(),
        )
        self.point_blocks = nn.ModuleList(
            [_ResidualFeedForward(int(token_dim), expansion=2, dropout=dropout) for _ in range(2)]
        )
        self.bone_encoder = nn.Sequential(
            nn.Linear(4, int(bone_dim)),
            nn.LayerNorm(int(bone_dim)),
            nn.GELU(),
            nn.Linear(int(bone_dim), int(bone_dim)),
            nn.GELU(),
        )
        self.bone_blocks = nn.ModuleList(
            [_ResidualFeedForward(int(bone_dim), expansion=2, dropout=dropout) for _ in range(2)]
        )
        self.flat_encoder = nn.Sequential(
            nn.Linear(feature_count, int(flat_dim)),
            nn.LayerNorm(int(flat_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        head_input_dim = (8 * int(token_dim)) + (6 * int(bone_dim)) + int(flat_dim)
        head_layers: list[nn.Module] = []
        input_dim = int(head_input_dim)
        for hidden_dim in head_hidden_dims:
            head_layers.extend(
                [
                    nn.Linear(input_dim, int(hidden_dim)),
                    nn.LayerNorm(int(hidden_dim)),
                    nn.GELU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            input_dim = int(hidden_dim)
        head_layers.append(nn.Linear(input_dim, 8))
        self.head = nn.Sequential(*head_layers)

    def _mean_pool(self, tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        return tokens[:, indices.to(tokens.device), :].mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        coords = x.view(batch, 21, 3)
        wrist = coords[:, :1, :]
        rel = coords - wrist

        point_tokens = self.point_encoder(torch.cat((coords, rel), dim=-1))
        for block in self.point_blocks:
            point_tokens = block(point_tokens)

        bones = rel[:, self.bone_child_idx] - rel[:, self.bone_parent_idx]
        bone_lengths = torch.linalg.norm(bones, dim=-1, keepdim=True)
        bone_tokens = self.bone_encoder(torch.cat((bones, bone_lengths), dim=-1))
        for block in self.bone_blocks:
            bone_tokens = block(bone_tokens)

        point_contexts = [
            point_tokens.mean(dim=1),
            point_tokens.max(dim=1).values,
            self._mean_pool(point_tokens, self.palm_idx),
        ]
        for name in MOTOR_TRAIN_FINGER_ORDER:
            point_contexts.append(self._mean_pool(point_tokens, self.finger_landmark_indices[name]))

        bone_contexts = [
            bone_tokens.mean(dim=1),
            bone_tokens.max(dim=1).values,
        ]
        for name in MOTOR_TRAIN_ACTUATED_FINGER_ORDER:
            bone_contexts.append(self._mean_pool(bone_tokens, self.finger_bone_indices[name]))

        flat_context = self.flat_encoder(x)
        head_input = torch.cat(point_contexts + bone_contexts + [flat_context], dim=1)
        return self.head(head_input)


def _build_motor_mlp_v2(
    feature_count: int,
    *,
    hidden_dim: int = 192,
    block_count: int = 3,
    dropout: float = 0.1,
) -> _MotorFeatureMLPV2:
    return _MotorFeatureMLPV2(
        feature_count,
        hidden_dim=hidden_dim,
        block_count=block_count,
        dropout=dropout,
    )


def _build_motor_landmark_mixer(
    feature_count: int,
    *,
    token_dim: int = 48,
    bone_dim: int = 32,
    flat_dim: int = 64,
    head_hidden_dims: tuple[int, int] = (160, 80),
    dropout: float = 0.08,
) -> _MotorLandmarkMixer:
    return _MotorLandmarkMixer(
        feature_count,
        token_dim=token_dim,
        bone_dim=bone_dim,
        flat_dim=flat_dim,
        head_hidden_dims=head_hidden_dims,
        dropout=dropout,
    )


def _ensure_2d_prediction(pred: Any) -> np.ndarray:
    arr = np.asarray(pred, dtype=np.float32)
    if arr.ndim == 1:
        return arr[:, None]
    return arr


def _sample_motor_eda_indices(
    step_ids: list[str],
    point_kinds: list[str],
    rng: np.random.Generator,
    *,
    max_points: int = 900,
) -> list[int]:
    total = len(step_ids)
    if total <= max_points:
        return list(range(total))

    buckets: dict[tuple[str, str], list[int]] = {}
    for index, (step_id, point_kind) in enumerate(zip(step_ids, point_kinds)):
        buckets.setdefault((str(step_id), str(point_kind)), []).append(index)

    sampled: list[int] = []
    per_bucket = max(1, max_points // max(1, len(buckets)))
    for bucket_key in sorted(buckets):
        bucket = list(buckets[bucket_key])
        rng.shuffle(bucket)
        sampled.extend(bucket[:per_bucket])

    if len(sampled) < max_points:
        remainder = [idx for idx in range(total) if idx not in set(sampled)]
        rng.shuffle(remainder)
        sampled.extend(remainder[: max_points - len(sampled)])
    elif len(sampled) > max_points:
        rng.shuffle(sampled)
        sampled = sampled[:max_points]
    return sorted(sampled)


def _build_motor_eda_summary(
    xs: np.ndarray,
    step_ids: list[str],
    rng: np.random.Generator,
    *,
    point_kinds: list[str] | None = None,
    max_scatter_points: int = 900,
) -> dict[str, Any]:
    xs = np.asarray(xs, dtype=np.float32)
    labels = [str(step_id or "") for step_id in step_ids]
    unique_labels = sorted({label for label in labels if label})
    if xs.ndim != 2 or xs.shape[0] == 0 or not unique_labels:
        return {
            "sample_count": int(xs.shape[0]) if xs.ndim == 2 else 0,
            "pose_count": len(unique_labels),
            "nearest_neighbor_pose_accuracy": 0.0,
            "mean_within_spread": 0.0,
            "mean_nearest_distance": 0.0,
            "mean_separation_score": 0.0,
            "median_separation_score": 0.0,
            "top_overlap_risks": [],
            "pca": {"explained_variance_ratio": [0.0, 0.0], "points": []},
        }

    grouped_indices: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        grouped_indices.setdefault(label, []).append(index)

    centroids: dict[str, np.ndarray] = {}
    within_spreads: dict[str, float] = {}
    for label in unique_labels:
        pose_x = xs[grouped_indices[label]]
        centroid = pose_x.mean(axis=0)
        centroids[label] = centroid
        within_spreads[label] = float(np.mean(np.linalg.norm(pose_x - centroid, axis=1)))

    nearest_pose: dict[str, str] = {}
    nearest_distance: dict[str, float] = {}
    separation_score: dict[str, float] = {}
    for label in unique_labels:
        centroid = centroids[label]
        other_labels = [other for other in unique_labels if other != label]
        if not other_labels:
            nearest_pose[label] = ""
            nearest_distance[label] = 0.0
            separation_score[label] = 0.0
            continue
        distances = [(other, float(np.linalg.norm(centroid - centroids[other]))) for other in other_labels]
        nearest_label, nearest_dist = min(distances, key=lambda item: item[1])
        nearest_pose[label] = nearest_label
        nearest_distance[label] = nearest_dist
        separation_score[label] = nearest_dist / max(within_spreads[label], 1e-6)

    pairwise = np.linalg.norm(xs[:, None, :] - xs[None, :, :], axis=2)
    np.fill_diagonal(pairwise, np.inf)
    nearest_index = np.argmin(pairwise, axis=1)
    nearest_labels = [labels[index] for index in nearest_index.tolist()]
    nn_accuracy = float(np.mean(np.asarray(nearest_labels) == np.asarray(labels)))

    pose_nn_accuracy: dict[str, float] = {}
    for label in unique_labels:
        indices = grouped_indices[label]
        pose_nn_accuracy[label] = float(np.mean([1.0 if nearest_labels[idx] == label else 0.0 for idx in indices]))

    overlap_rows = [
        {
            "step_id": label,
            "count": int(len(grouped_indices[label])),
            "within_spread": round(within_spreads[label], 6),
            "nearest_step_id": nearest_pose[label],
            "nearest_distance": round(nearest_distance[label], 6),
            "separation_score": round(separation_score[label], 6),
            "nearest_neighbor_accuracy": round(pose_nn_accuracy[label], 6),
        }
        for label in unique_labels
    ]
    overlap_rows.sort(key=lambda item: (item["separation_score"], item["nearest_neighbor_accuracy"]))

    pca_points: list[dict[str, Any]] = []
    explained_variance_ratio = [0.0, 0.0]
    if xs.shape[0] >= 2 and xs.shape[1] >= 2:
        point_kinds = point_kinds or ["base"] * xs.shape[0]
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(xs)
        explained_variance_ratio = [round(float(value), 6) for value in pca.explained_variance_ratio_[:2]]
        sample_indices = _sample_motor_eda_indices(labels, point_kinds, rng, max_points=max_scatter_points)
        pca_points = [
            {
                "step_id": labels[index],
                "kind": str(point_kinds[index]),
                "x": round(float(coords[index, 0]), 6),
                "y": round(float(coords[index, 1]), 6),
            }
            for index in sample_indices
        ]

    separation_values = np.asarray([separation_score[label] for label in unique_labels], dtype=np.float64)
    nearest_values = np.asarray([nearest_distance[label] for label in unique_labels], dtype=np.float64)
    spread_values = np.asarray([within_spreads[label] for label in unique_labels], dtype=np.float64)
    return {
        "sample_count": int(xs.shape[0]),
        "pose_count": int(len(unique_labels)),
        "nearest_neighbor_pose_accuracy": round(nn_accuracy, 6),
        "mean_within_spread": round(float(np.mean(spread_values)), 6),
        "mean_nearest_distance": round(float(np.mean(nearest_values)), 6),
        "mean_separation_score": round(float(np.mean(separation_values)), 6),
        "median_separation_score": round(float(np.median(separation_values)), 6),
        "top_overlap_risks": overlap_rows[:12],
        "pca": {
            "explained_variance_ratio": explained_variance_ratio,
            "points": pca_points,
        },
    }


def _history_value(values: list[float] | np.ndarray, index: int) -> float | None:
    if index >= len(values):
        return None
    value = float(values[index])
    if not np.isfinite(value):
        return None
    return round(value, 6)


def _build_training_history_points(
    *,
    label: str,
    train_loss: list[float] | np.ndarray,
    val_loss: list[float] | np.ndarray,
    train_mae: list[float] | np.ndarray,
    val_mae: list[float] | np.ndarray,
    train_rmse: list[float] | np.ndarray,
    val_rmse: list[float] | np.ndarray,
) -> list[dict[str, Any]]:
    point_count = max(
        len(train_loss),
        len(val_loss),
        len(train_mae),
        len(val_mae),
        len(train_rmse),
        len(val_rmse),
    )
    history: list[dict[str, Any]] = []
    for idx in range(point_count):
        history.append(
            {
                "epoch": idx + 1,
                "label": label,
                "loss": _history_value(train_loss, idx),
                "val_loss": _history_value(val_loss, idx),
                "train_mae": _history_value(train_mae, idx),
                "val_mae": _history_value(val_mae, idx),
                "train_rmse": _history_value(train_rmse, idx),
                "val_rmse": _history_value(val_rmse, idx),
            }
        )
    return history


def _train_torch_motor_candidate(
    *,
    job_id: str,
    hand: str,
    model_name: str,
    model_label: str,
    model_kind: str,
    build_model: Any,
    optimizer_factory: Any,
    artifact_meta: dict[str, Any],
    progress_model_name: str,
    progress_model_label: str,
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    output_mean: np.ndarray,
    output_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "Torch",
    progress_enabled: bool = True,
    batch_size_min: int = 8,
    batch_size_max: int = 24,
    criterion_beta: float = 0.75,
    seed: int = 42,
    grad_clip_norm: float = 0.0,
    early_stop_patience: int = 0,
    min_epochs: int = 0,
    early_stop_min_delta: float = 1e-6,
    scheduler_factory: Any | None = None,
) -> dict[str, Any]:
    torch.manual_seed(int(seed))

    xs_train_aug_n = ((xs_train_aug - input_mean) / input_std).astype(np.float32)
    ys_train_aug_n = ((ys_train_aug - output_mean) / output_std).astype(np.float32)
    xs_train_n = ((xs_train - input_mean) / input_std).astype(np.float32)
    ys_train_n = ((ys_train - output_mean) / output_std).astype(np.float32)
    xs_val_n = ((xs_val - input_mean) / input_std).astype(np.float32)
    ys_val_n = ((ys_val - output_mean) / output_std).astype(np.float32)

    xs_train_aug_t = torch.tensor(xs_train_aug_n, dtype=torch.float32)
    ys_train_aug_t = torch.tensor(ys_train_aug_n, dtype=torch.float32)
    xs_train_t = torch.tensor(xs_train_n, dtype=torch.float32)
    ys_train_t = torch.tensor(ys_train_n, dtype=torch.float32)
    xs_val_t = torch.tensor(xs_val_n, dtype=torch.float32)
    ys_val_t = torch.tensor(ys_val_n, dtype=torch.float32)
    output_mean_t = torch.tensor(output_mean.astype(np.float32), dtype=torch.float32)
    output_std_t = torch.tensor(output_std.astype(np.float32), dtype=torch.float32)

    model = build_model()
    optimizer = optimizer_factory(model.parameters())
    scheduler = scheduler_factory(optimizer) if scheduler_factory else None
    criterion = nn.SmoothL1Loss(beta=float(criterion_beta))
    batch_size = max(int(batch_size_min), min(int(batch_size_max), int(xs_train_aug_t.shape[0])))

    history: list[dict[str, Any]] = []
    best_epoch = 1
    best_val_mae = float("inf")
    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    no_improve_epochs = 0

    for epoch_index in range(int(epochs)):
        model.train()
        epoch_perm = torch.randperm(xs_train_aug_t.shape[0])

        for start in range(0, xs_train_aug_t.shape[0], batch_size):
            batch_idx = epoch_perm[start:start + batch_size]
            batch_x = xs_train_aug_t[batch_idx]
            batch_y = ys_train_aug_t[batch_idx]
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            if grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        model.eval()
        with torch.no_grad():
            train_pred_n = model(xs_train_t)
            val_pred_n = model(xs_val_t)
            train_loss = float(criterion(train_pred_n, ys_train_t).item())
            val_loss = float(criterion(val_pred_n, ys_val_t).item())
            train_pred = (train_pred_n * output_std_t + output_mean_t).cpu().numpy()
            val_pred = (val_pred_n * output_std_t + output_mean_t).cpu().numpy()

        train_metrics = _regression_metrics_deg(ys_train, train_pred)
        val_metrics = _regression_metrics_deg(ys_val, val_pred)
        history.append(
            {
                "epoch": epoch_index + 1,
                "label": "epoch",
                "loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_mae": round(train_metrics["mae"], 6),
                "val_mae": round(val_metrics["mae"], 6),
                "train_rmse": round(train_metrics["rmse"], 6),
                "val_rmse": round(val_metrics["rmse"], 6),
            }
        )

        if val_metrics["mae"] <= best_val_mae - float(early_stop_min_delta):
            best_val_mae = float(val_metrics["mae"])
            best_epoch = epoch_index + 1
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1

        if progress_enabled:
            if not _set_motor_training_progress(
                job_id,
                epoch=epoch_index + 1,
                total_epochs=int(epochs),
                history=history,
                model_name=progress_model_name,
                model_label=progress_model_label,
                message=(
                    f"{progress_prefix} {epoch_index + 1}/{epochs} · "
                    f"train MAE {train_metrics['mae']:.3f} deg · "
                    f"val MAE {val_metrics['mae']:.3f} deg"
                ),
            ):
                raise RuntimeError("motor training job was replaced")
        time.sleep(0)
        if early_stop_patience > 0 and (epoch_index + 1) >= max(1, int(min_epochs)) and no_improve_epochs >= int(early_stop_patience):
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_pred_n = model(xs_train_t)
        val_pred_n = model(xs_val_t)
        train_pred = (train_pred_n * output_std_t + output_mean_t).cpu().numpy()
        val_pred = (val_pred_n * output_std_t + output_mean_t).cpu().numpy()

    train_metrics = _regression_metrics_deg(ys_train, train_pred)
    val_metrics = _regression_metrics_deg(ys_val, val_pred)
    trained_epochs = int(len(history))

    if artifact_path is not None:
        torch.save(
            {
                "hand": hand,
                "job_id": job_id,
                "model_name": model_name,
                "model_label": model_label,
                "kind": model_kind,
                "feature_count": feature_count,
                "epochs": trained_epochs,
                "best_epoch": int(best_epoch),
                "step_ids": step_ids,
                "model_state_dict": model.state_dict(),
                "input_mean": input_mean.tolist(),
                "input_std": input_std.tolist(),
                "output_mean": output_mean.tolist(),
                "output_std": output_std.tolist(),
                "history": history,
                **artifact_meta,
            },
            artifact_path,
        )

    return {
        "model_name": model_name,
        "label": model_label,
        "status": "done",
        "artifact_path": str(artifact_path) if artifact_path is not None else "",
        "train_mae": round(train_metrics["mae"], 6),
        "val_mae": round(val_metrics["mae"], 6),
        "train_rmse": round(train_metrics["rmse"], 6),
        "val_rmse": round(val_metrics["rmse"], 6),
        "epochs": trained_epochs,
        "best_iteration": int(best_epoch),
        "history": history,
        "error": None,
    }


def _train_mlp_motor_candidate(
    *,
    job_id: str,
    hand: str,
    progress_model_name: str = "mlp",
    progress_model_label: str = "MLP PyTorch",
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    output_mean: np.ndarray,
    output_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "MLP",
    progress_enabled: bool = True,
) -> dict[str, Any]:
    hidden_dims = (96, 64, 32)
    dropout = 0.08
    return _train_torch_motor_candidate(
        job_id=job_id,
        hand=hand,
        model_name="mlp",
        model_label="MLP PyTorch",
        model_kind="mlp",
        build_model=lambda: _build_motor_mlp(feature_count, hidden_dims=hidden_dims, dropout=dropout),
        optimizer_factory=lambda params: torch.optim.AdamW(params, lr=8e-4, weight_decay=2e-4),
        artifact_meta={
            "hidden_dims": list(hidden_dims),
            "dropout": float(dropout),
        },
        progress_model_name=progress_model_name,
        progress_model_label=progress_model_label,
        feature_count=feature_count,
        epochs=epochs,
        xs_train=xs_train,
        ys_train=ys_train,
        xs_train_aug=xs_train_aug,
        ys_train_aug=ys_train_aug,
        xs_val=xs_val,
        ys_val=ys_val,
        input_mean=input_mean,
        input_std=input_std,
        output_mean=output_mean,
        output_std=output_std,
        step_ids=step_ids,
        artifact_path=artifact_path,
        progress_prefix=progress_prefix,
        progress_enabled=progress_enabled,
        batch_size_min=8,
        batch_size_max=24,
        criterion_beta=0.75,
        seed=42,
    )


def _train_mlp_v2_motor_candidate(
    *,
    job_id: str,
    hand: str,
    progress_model_name: str = "mlp_v2",
    progress_model_label: str = "MLP v2 Residual",
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    output_mean: np.ndarray,
    output_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "MLP v2",
    progress_enabled: bool = True,
) -> dict[str, Any]:
    hidden_dim = 192
    block_count = 3
    dropout = 0.1
    return _train_torch_motor_candidate(
        job_id=job_id,
        hand=hand,
        model_name="mlp_v2",
        model_label="MLP v2 Residual",
        model_kind="mlp_v2",
        build_model=lambda: _build_motor_mlp_v2(
            feature_count,
            hidden_dim=hidden_dim,
            block_count=block_count,
            dropout=dropout,
        ),
        optimizer_factory=lambda params: torch.optim.AdamW(params, lr=7e-4, weight_decay=3.5e-4),
        artifact_meta={
            "hidden_dim": int(hidden_dim),
            "block_count": int(block_count),
            "dropout": float(dropout),
        },
        progress_model_name=progress_model_name,
        progress_model_label=progress_model_label,
        feature_count=feature_count,
        epochs=epochs,
        xs_train=xs_train,
        ys_train=ys_train,
        xs_train_aug=xs_train_aug,
        ys_train_aug=ys_train_aug,
        xs_val=xs_val,
        ys_val=ys_val,
        input_mean=input_mean,
        input_std=input_std,
        output_mean=output_mean,
        output_std=output_std,
        step_ids=step_ids,
        artifact_path=artifact_path,
        progress_prefix=progress_prefix,
        progress_enabled=progress_enabled,
        batch_size_min=10,
        batch_size_max=24,
        criterion_beta=0.65,
        seed=77,
        grad_clip_norm=1.0,
        early_stop_patience=max(14, min(30, int(epochs) // 5)),
        min_epochs=max(24, min(60, int(epochs) // 3)),
        early_stop_min_delta=0.002,
        scheduler_factory=lambda optimizer: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(epochs)),
            eta_min=1e-5,
        ),
    )


def _train_landmark_mixer_motor_candidate(
    *,
    job_id: str,
    hand: str,
    progress_model_name: str = "landmark_mixer",
    progress_model_label: str = "Landmark Mixer DL",
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    output_mean: np.ndarray,
    output_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "Mixer",
    progress_enabled: bool = True,
) -> dict[str, Any]:
    token_dim = 40
    bone_dim = 24
    flat_dim = 48
    head_hidden_dims = (128, 64)
    dropout = 0.08
    return _train_torch_motor_candidate(
        job_id=job_id,
        hand=hand,
        model_name="landmark_mixer",
        model_label="Landmark Mixer DL",
        model_kind="landmark_mixer",
        build_model=lambda: _build_motor_landmark_mixer(
            feature_count,
            token_dim=token_dim,
            bone_dim=bone_dim,
            flat_dim=flat_dim,
            head_hidden_dims=head_hidden_dims,
            dropout=dropout,
        ),
        optimizer_factory=lambda params: torch.optim.AdamW(params, lr=6.5e-4, weight_decay=3e-4),
        artifact_meta={
            "token_dim": int(token_dim),
            "bone_dim": int(bone_dim),
            "flat_dim": int(flat_dim),
            "head_hidden_dims": list(head_hidden_dims),
            "dropout": float(dropout),
        },
        progress_model_name=progress_model_name,
        progress_model_label=progress_model_label,
        feature_count=feature_count,
        epochs=epochs,
        xs_train=xs_train,
        ys_train=ys_train,
        xs_train_aug=xs_train_aug,
        ys_train_aug=ys_train_aug,
        xs_val=xs_val,
        ys_val=ys_val,
        input_mean=input_mean,
        input_std=input_std,
        output_mean=output_mean,
        output_std=output_std,
        step_ids=step_ids,
        artifact_path=artifact_path,
        progress_prefix=progress_prefix,
        progress_enabled=progress_enabled,
        batch_size_min=12,
        batch_size_max=24,
        criterion_beta=0.6,
        seed=123,
        grad_clip_norm=1.0,
        early_stop_patience=max(10, min(20, int(epochs) // 6)),
        min_epochs=max(20, min(40, int(epochs) // 4)),
        early_stop_min_delta=0.015,
        scheduler_factory=lambda optimizer: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(epochs)),
            eta_min=1e-5,
        ),
    )


def _train_xgboost_motor_candidate(
    *,
    job_id: str,
    hand: str,
    progress_model_name: str = "xgboost",
    progress_model_label: str = "XGBoost",
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "XGBoost",
    progress_enabled: bool = True,
) -> dict[str, Any]:
    if xgb is None:
        raise RuntimeError("xgboost is not installed in the backend environment")

    round_count = max(60, min(int(epochs), 240))
    xs_train_aug_n = np.ascontiguousarray(((xs_train_aug - input_mean) / input_std).astype(np.float32))
    xs_train_n = np.ascontiguousarray(((xs_train - input_mean) / input_std).astype(np.float32))
    xs_val_n = np.ascontiguousarray(((xs_val - input_mean) / input_std).astype(np.float32))
    ys_train = np.asarray(ys_train, dtype=np.float32)
    ys_train_aug = np.asarray(ys_train_aug, dtype=np.float32)
    ys_val = np.asarray(ys_val, dtype=np.float32)

    train_pred = np.zeros_like(ys_train, dtype=np.float32)
    val_pred = np.zeros_like(ys_val, dtype=np.float32)
    target_models: list[Any] = []
    train_mae_histories: list[np.ndarray] = []
    val_mae_histories: list[np.ndarray] = []
    train_rmse_histories: list[np.ndarray] = []
    val_rmse_histories: list[np.ndarray] = []

    for target_index in range(ys_train.shape[1]):
        model = xgb.XGBRegressor(
            n_estimators=round_count,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=42 + target_index,
            eval_metric=["rmse", "mae"],
            n_jobs=MOTOR_TRAIN_TREE_THREADS,
            verbosity=0,
        )
        model.fit(
            xs_train_aug_n,
            ys_train_aug[:, target_index],
            eval_set=[(xs_train_n, ys_train[:, target_index]), (xs_val_n, ys_val[:, target_index])],
            verbose=False,
        )

        target_models.append(model)
        train_pred[:, target_index] = model.predict(xs_train_n)
        val_pred[:, target_index] = model.predict(xs_val_n)

        evals = model.evals_result()
        train_mae_histories.append(np.asarray(evals.get("validation_0", {}).get("mae", []), dtype=np.float64))
        val_mae_histories.append(np.asarray(evals.get("validation_1", {}).get("mae", []), dtype=np.float64))
        train_rmse_histories.append(np.asarray(evals.get("validation_0", {}).get("rmse", []), dtype=np.float64))
        val_rmse_histories.append(np.asarray(evals.get("validation_1", {}).get("rmse", []), dtype=np.float64))

        mean_train_mae = np.mean(np.stack(train_mae_histories, axis=0), axis=0)
        mean_val_mae = np.mean(np.stack(val_mae_histories, axis=0), axis=0)
        mean_train_rmse = np.mean(np.stack(train_rmse_histories, axis=0), axis=0)
        mean_val_rmse = np.mean(np.stack(val_rmse_histories, axis=0), axis=0)
        history = _build_training_history_points(
            label="round",
            train_loss=np.square(mean_train_rmse),
            val_loss=np.square(mean_val_rmse),
            train_mae=mean_train_mae,
            val_mae=mean_val_mae,
            train_rmse=mean_train_rmse,
            val_rmse=mean_val_rmse,
        )
        if progress_enabled:
            if not _set_motor_training_progress(
                job_id,
                epoch=target_index + 1,
                total_epochs=int(ys_train.shape[1]),
                history=history,
                model_name=progress_model_name,
                model_label=progress_model_label,
                message=(
                    f"{progress_prefix} cible {target_index + 1}/{ys_train.shape[1]} · "
                    f"train MAE {mean_train_mae[-1]:.3f} deg · "
                    f"val MAE {mean_val_mae[-1]:.3f} deg"
                ),
            ):
                raise RuntimeError("motor training job was replaced")

    train_metrics = _regression_metrics_deg(ys_train, train_pred)
    val_metrics = _regression_metrics_deg(ys_val, val_pred)
    train_mae_mean = np.mean(np.stack(train_mae_histories, axis=0), axis=0)
    val_mae_mean = np.mean(np.stack(val_mae_histories, axis=0), axis=0)
    train_rmse_mean = np.mean(np.stack(train_rmse_histories, axis=0), axis=0)
    val_rmse_mean = np.mean(np.stack(val_rmse_histories, axis=0), axis=0)
    history = _build_training_history_points(
        label="round",
        train_loss=np.square(train_rmse_mean),
        val_loss=np.square(val_rmse_mean),
        train_mae=train_mae_mean,
        val_mae=val_mae_mean,
        train_rmse=train_rmse_mean,
        val_rmse=val_rmse_mean,
    )
    best_iteration = int(np.argmin(val_mae_mean)) + 1 if val_mae_mean.size else round_count

    if artifact_path is not None:
        with artifact_path.open("wb") as handle:
            pickle.dump(
                {
                    "hand": hand,
                    "job_id": job_id,
                    "model_name": "xgboost",
                    "model_label": "XGBoost",
                    "feature_count": feature_count,
                    "rounds": int(round_count),
                    "step_ids": step_ids,
                    "input_mean": input_mean.tolist(),
                    "input_std": input_std.tolist(),
                    "target_models": target_models,
                    "history": history,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    return {
        "model_name": "xgboost",
        "label": "XGBoost",
        "status": "done",
        "artifact_path": str(artifact_path) if artifact_path is not None else "",
        "train_mae": round(train_metrics["mae"], 6),
        "val_mae": round(val_metrics["mae"], 6),
        "train_rmse": round(train_metrics["rmse"], 6),
        "val_rmse": round(val_metrics["rmse"], 6),
        "epochs": int(round_count),
        "best_iteration": int(best_iteration),
        "history": history,
        "error": None,
    }


def _train_sklearn_motor_candidate(
    *,
    job_id: str,
    hand: str,
    feature_count: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    step_ids: list[str],
    model_name: str,
    label: str,
    artifact_path: Path | None,
    estimator: Any,
    progress_prefix: str,
    progress_enabled: bool,
    progress_model_name: str | None = None,
    progress_model_label: str | None = None,
) -> dict[str, Any]:
    xs_train_aug_n = np.ascontiguousarray(((xs_train_aug - input_mean) / input_std).astype(np.float32))
    xs_train_n = np.ascontiguousarray(((xs_train - input_mean) / input_std).astype(np.float32))
    xs_val_n = np.ascontiguousarray(((xs_val - input_mean) / input_std).astype(np.float32))

    if progress_enabled:
        if not _set_motor_training_progress(
            job_id,
            epoch=1,
            total_epochs=1,
            history=[],
            model_name=progress_model_name or model_name,
            model_label=progress_model_label or label,
            message=f"{progress_prefix} fit en cours...",
        ):
            raise RuntimeError("motor training job was replaced")

    estimator.fit(xs_train_aug_n, ys_train_aug)
    train_pred = _ensure_2d_prediction(estimator.predict(xs_train_n))
    val_pred = _ensure_2d_prediction(estimator.predict(xs_val_n))
    train_metrics = _regression_metrics_deg(ys_train, train_pred)
    val_metrics = _regression_metrics_deg(ys_val, val_pred)
    history = [
        {
            "epoch": 1,
            "label": "fit",
            "loss": round(float(train_metrics["rmse"] ** 2), 6),
            "val_loss": round(float(val_metrics["rmse"] ** 2), 6),
            "train_mae": round(float(train_metrics["mae"]), 6),
            "val_mae": round(float(val_metrics["mae"]), 6),
            "train_rmse": round(float(train_metrics["rmse"]), 6),
            "val_rmse": round(float(val_metrics["rmse"]), 6),
        }
    ]

    if artifact_path is not None:
        with artifact_path.open("wb") as handle:
            pickle.dump(
                {
                    "kind": "sklearn",
                    "hand": hand,
                    "job_id": job_id,
                    "model_name": model_name,
                    "model_label": label,
                    "feature_count": feature_count,
                    "step_ids": step_ids,
                    "input_mean": input_mean.tolist(),
                    "input_std": input_std.tolist(),
                    "estimator": estimator,
                    "history": history,
                },
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    return {
        "model_name": model_name,
        "label": label,
        "status": "done",
        "artifact_path": str(artifact_path) if artifact_path is not None else "",
        "train_mae": round(float(train_metrics["mae"]), 6),
        "val_mae": round(float(val_metrics["mae"]), 6),
        "train_rmse": round(float(train_metrics["rmse"]), 6),
        "val_rmse": round(float(val_metrics["rmse"]), 6),
        "epochs": 1,
        "best_iteration": 1,
        "history": history,
        "error": None,
    }


def _train_knn_motor_candidate(
    *,
    job_id: str,
    hand: str,
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "kNN",
    progress_enabled: bool = True,
    progress_model_name: str | None = None,
    progress_model_label: str | None = None,
) -> dict[str, Any]:
    neighbor_count = max(3, min(15, int(round(np.sqrt(max(9, xs_train_aug.shape[0]))))))
    estimator = KNeighborsRegressor(
        n_neighbors=neighbor_count,
        weights="distance",
        p=2,
    )
    return _train_sklearn_motor_candidate(
        job_id=job_id,
        hand=hand,
        feature_count=feature_count,
        xs_train=xs_train,
        ys_train=ys_train,
        xs_train_aug=xs_train_aug,
        ys_train_aug=ys_train_aug,
        xs_val=xs_val,
        ys_val=ys_val,
        input_mean=input_mean,
        input_std=input_std,
        step_ids=step_ids,
        model_name="knn",
        label="kNN Distance",
        artifact_path=artifact_path,
        estimator=estimator,
        progress_prefix=progress_prefix,
        progress_enabled=progress_enabled,
        progress_model_name=progress_model_name,
        progress_model_label=progress_model_label,
    )


def _train_ridge_motor_candidate(
    *,
    job_id: str,
    hand: str,
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "Ridge",
    progress_enabled: bool = True,
    progress_model_name: str | None = None,
    progress_model_label: str | None = None,
) -> dict[str, Any]:
    estimator = Ridge(alpha=2.0, random_state=42)
    return _train_sklearn_motor_candidate(
        job_id=job_id,
        hand=hand,
        feature_count=feature_count,
        xs_train=xs_train,
        ys_train=ys_train,
        xs_train_aug=xs_train_aug,
        ys_train_aug=ys_train_aug,
        xs_val=xs_val,
        ys_val=ys_val,
        input_mean=input_mean,
        input_std=input_std,
        step_ids=step_ids,
        model_name="ridge",
        label="Ridge Linear",
        artifact_path=artifact_path,
        estimator=estimator,
        progress_prefix=progress_prefix,
        progress_enabled=progress_enabled,
        progress_model_name=progress_model_name,
        progress_model_label=progress_model_label,
    )


def _train_pls_motor_candidate(
    *,
    job_id: str,
    hand: str,
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "PLS",
    progress_enabled: bool = True,
    progress_model_name: str | None = None,
    progress_model_label: str | None = None,
) -> dict[str, Any]:
    n_components = max(
        1,
        min(
            10,
            feature_count - 1,
            ys_train.shape[1],
            xs_train_aug.shape[0] - 1,
        ),
    )
    estimator = PLSRegression(n_components=n_components)
    return _train_sklearn_motor_candidate(
        job_id=job_id,
        hand=hand,
        feature_count=feature_count,
        xs_train=xs_train,
        ys_train=ys_train,
        xs_train_aug=xs_train_aug,
        ys_train_aug=ys_train_aug,
        xs_val=xs_val,
        ys_val=ys_val,
        input_mean=input_mean,
        input_std=input_std,
        step_ids=step_ids,
        model_name="pls",
        label="PLS Regression",
        artifact_path=artifact_path,
        estimator=estimator,
        progress_prefix=progress_prefix,
        progress_enabled=progress_enabled,
        progress_model_name=progress_model_name,
        progress_model_label=progress_model_label,
    )


def _train_extra_trees_motor_candidate(
    *,
    job_id: str,
    hand: str,
    feature_count: int,
    epochs: int,
    xs_train: np.ndarray,
    ys_train: np.ndarray,
    xs_train_aug: np.ndarray,
    ys_train_aug: np.ndarray,
    xs_val: np.ndarray,
    ys_val: np.ndarray,
    input_mean: np.ndarray,
    input_std: np.ndarray,
    step_ids: list[str],
    artifact_path: Path | None = None,
    progress_prefix: str = "ExtraTrees",
    progress_enabled: bool = True,
    progress_model_name: str | None = None,
    progress_model_label: str | None = None,
) -> dict[str, Any]:
    estimator = ExtraTreesRegressor(
        n_estimators=320,
        max_features=0.65,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=MOTOR_TRAIN_TREE_THREADS,
    )
    return _train_sklearn_motor_candidate(
        job_id=job_id,
        hand=hand,
        feature_count=feature_count,
        xs_train=xs_train,
        ys_train=ys_train,
        xs_train_aug=xs_train_aug,
        ys_train_aug=ys_train_aug,
        xs_val=xs_val,
        ys_val=ys_val,
        input_mean=input_mean,
        input_std=input_std,
        step_ids=step_ids,
        model_name="extra_trees",
        label="Extra Trees",
        artifact_path=artifact_path,
        estimator=estimator,
        progress_prefix=progress_prefix,
        progress_enabled=progress_enabled,
        progress_model_name=progress_model_name,
        progress_model_label=progress_model_label,
    )


def _group_motor_sample_indices_by_step(samples: list[dict[str, Any]]) -> dict[str, list[int]]:
    buckets: dict[str, list[int]] = {}
    for sample_index, sample in enumerate(samples):
        step_id = str(sample.get("step_id") or f"step_{sample_index}")
        buckets.setdefault(step_id, []).append(sample_index)
    return buckets


def _build_motor_holdout_test_split(
    samples: list[dict[str, Any]],
    rng: np.random.Generator,
    *,
    holdout_per_step: int = MOTOR_TRAIN_TEST_SAMPLES_PER_STEP,
) -> tuple[list[int], list[int]]:
    buckets = _group_motor_sample_indices_by_step(samples)
    pool_idx: list[int] = []
    test_idx: list[int] = []
    for step_id in sorted(buckets):
        indices = list(buckets[step_id])
        rng.shuffle(indices)
        if len(indices) <= 2:
            pool_idx.extend(indices)
            continue
        test_count = max(1, min(len(indices) - 2, int(holdout_per_step)))
        test_idx.extend(indices[:test_count])
        pool_idx.extend(indices[test_count:])

    if not pool_idx:
        pool_idx = sorted(range(len(samples)))
    return sorted(pool_idx), sorted(test_idx)


def _build_repeated_motor_cv_splits(
    samples: list[dict[str, Any]],
    *,
    fold_count: int = MOTOR_TRAIN_CV_FOLDS,
    repeat_count: int = MOTOR_TRAIN_CV_REPEATS,
    seed: int = 42,
) -> list[dict[str, Any]]:
    buckets = _group_motor_sample_indices_by_step(samples)
    all_indices = sorted(range(len(samples)))
    safe_fold_count = max(2, int(fold_count))
    safe_repeat_count = max(1, int(repeat_count))
    splits: list[dict[str, Any]] = []

    for repeat_index in range(safe_repeat_count):
        repeat_rng = np.random.default_rng(seed + repeat_index)
        fold_buckets: list[list[int]] = [[] for _ in range(safe_fold_count)]
        for step_id in sorted(buckets):
            shuffled = list(buckets[step_id])
            repeat_rng.shuffle(shuffled)
            for position, sample_index in enumerate(shuffled):
                fold_buckets[position % safe_fold_count].append(sample_index)

        for fold_index in range(safe_fold_count):
            val_idx = sorted(fold_buckets[fold_index])
            val_set = set(val_idx)
            train_idx = sorted(idx for idx in all_indices if idx not in val_set)
            if not train_idx or not val_idx:
                continue
            splits.append(
                {
                    "repeat_index": repeat_index,
                    "repeat_count": safe_repeat_count,
                    "fold_index": fold_index,
                    "fold_count": safe_fold_count,
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                }
            )
    return splits


def _aggregate_training_histories(histories: list[list[dict[str, Any]]], *, label: str = "cv_mean") -> list[dict[str, Any]]:
    if not histories:
        return []

    max_points = max(len(history) for history in histories)
    metric_keys = ["loss", "val_loss", "train_mae", "val_mae", "train_rmse", "val_rmse"]
    aggregated: list[dict[str, Any]] = []
    for point_index in range(max_points):
        point: dict[str, Any] = {
            "epoch": point_index + 1,
            "label": label,
        }
        for metric_key in metric_keys:
            values = [
                float(history[point_index].get(metric_key))
                for history in histories
                if point_index < len(history) and history[point_index].get(metric_key) is not None
            ]
            point[metric_key] = round(float(np.mean(values)), 6) if values else None
        aggregated.append(point)
    return aggregated


def _metric_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr)), 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def _load_motor_training_sessions_payload() -> dict[str, Any]:
    if not MOTOR_TRAINING_SESSIONS_PATH.exists():
        return {
            "version": "motor-training-sessions-v1",
            "updatedAt": _iso_utc_now(),
            "sessions": [],
        }
    try:
        payload = json.loads(MOTOR_TRAINING_SESSIONS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {
            "version": "motor-training-sessions-v1",
            "updatedAt": _iso_utc_now(),
            "sessions": [],
        }
    sessions = payload.get("sessions") if isinstance(payload, dict) else []
    return {
        "version": "motor-training-sessions-v1",
        "updatedAt": str(payload.get("updatedAt") or _iso_utc_now()) if isinstance(payload, dict) else _iso_utc_now(),
        "sessions": _normalize_artifact_paths(sessions if isinstance(sessions, list) else []),
    }


def _append_motor_training_session(session_entry: dict[str, Any]) -> None:
    payload = _load_motor_training_sessions_payload()
    payload["updatedAt"] = _iso_utc_now()
    sessions = [entry for entry in payload["sessions"] if isinstance(entry, dict)]
    sessions = [entry for entry in sessions if str(entry.get("session_id") or "") != str(session_entry.get("session_id") or "")]
    sessions.append(session_entry)
    sessions.sort(key=lambda entry: str(entry.get("created_at") or ""), reverse=True)
    payload["sessions"] = sessions
    _write_json_atomic(MOTOR_TRAINING_SESSIONS_PATH, payload)


def _find_motor_training_session(session_id: str) -> dict[str, Any]:
    payload = _load_motor_training_sessions_payload()
    target = str(session_id or "").strip()
    for session in payload["sessions"]:
        if not isinstance(session, dict):
            continue
        if str(session.get("session_id") or "") == target:
            return session
    raise HTTPException(status_code=404, detail="motor training session not found")


def _resolve_motor_artifact_path(artifact_path: str) -> Path:
    raw_text = str(artifact_path or "").strip()
    if not raw_text:
        return (ROOT / "models").resolve()

    raw = Path(raw_text).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(ROOT / raw)
    if raw.name:
        candidates.append(ROOT / "models" / raw.name)

    seen: set[str] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        if resolved.exists():
            return resolved

    return candidates[0].resolve()


def _artifact_reference_for_storage(artifact_path: str | Path) -> str:
    raw_text = str(artifact_path or "").strip()
    if not raw_text:
        return ""

    resolved = _resolve_motor_artifact_path(raw_text)
    try:
        return str(resolved.relative_to(ROOT))
    except Exception:
        return raw_text


def _normalize_artifact_paths(value: Any) -> Any:
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if key == "artifact_path" and str(item or "").strip():
                normalized[key] = _artifact_reference_for_storage(str(item))
            else:
                normalized[key] = _normalize_artifact_paths(item)
        return normalized
    if isinstance(value, list):
        return [_normalize_artifact_paths(item) for item in value]
    return value


def _load_motor_model_artifact_cached(artifact_path: str) -> tuple[dict[str, Any], bool]:
    path = _resolve_motor_artifact_path(artifact_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="model artifact not found")
    stat = path.stat()
    cache_key = str(path)
    with state.lock:
        cached = state.motor_model_cache.get(cache_key)
        if cached and cached.get("mtime_ns") == stat.st_mtime_ns:
            return cached["payload"], True

    if path.suffix == ".pt":
        raw = torch.load(path, map_location="cpu")
        kind = str(raw.get("kind") or "mlp").strip().lower()
        feature_count = int(raw.get("feature_count") or 0)
        if kind == "mlp":
            hidden_dims = tuple(int(value) for value in raw.get("hidden_dims") or [96, 64, 32])
            dropout = float(raw.get("dropout") or 0.0)
            model = _build_motor_mlp(
                feature_count,
                hidden_dims=hidden_dims,
                dropout=dropout,
            )
        elif kind == "mlp_v2":
            model = _build_motor_mlp_v2(
                feature_count,
                hidden_dim=int(raw.get("hidden_dim") or 192),
                block_count=int(raw.get("block_count") or 3),
                dropout=float(raw.get("dropout") or 0.1),
            )
        elif kind == "landmark_mixer":
            model = _build_motor_landmark_mixer(
                feature_count,
                token_dim=int(raw.get("token_dim") or 48),
                bone_dim=int(raw.get("bone_dim") or 32),
                flat_dim=int(raw.get("flat_dim") or 64),
                head_hidden_dims=tuple(int(value) for value in raw.get("head_hidden_dims") or [160, 80]),
                dropout=float(raw.get("dropout") or 0.08),
            )
        else:
            raise HTTPException(status_code=400, detail=f"unsupported torch motor model kind: {kind}")
        model.load_state_dict(raw["model_state_dict"])
        model.eval()
        payload = {
            "kind": kind,
            "feature_count": feature_count,
            "model": model,
            "input_mean": np.asarray(raw.get("input_mean", []), dtype=np.float32),
            "input_std": np.asarray(raw.get("input_std", []), dtype=np.float32),
            "output_mean": np.asarray(raw.get("output_mean", []), dtype=np.float32),
            "output_std": np.asarray(raw.get("output_std", []), dtype=np.float32),
            "raw": raw,
        }
    elif path.suffix == ".pkl":
        with path.open("rb") as handle:
            raw = pickle.load(handle)
        kind = str(raw.get("kind") or "xgboost")
        payload = {
            "kind": kind,
            "feature_count": int(raw.get("feature_count") or 0),
            "target_models": raw.get("target_models") or [],
            "estimator": raw.get("estimator"),
            "input_mean": np.asarray(raw.get("input_mean", []), dtype=np.float32),
            "input_std": np.asarray(raw.get("input_std", []), dtype=np.float32),
            "raw": raw,
        }
    else:
        raise HTTPException(status_code=400, detail="unsupported model artifact format")

    with state.lock:
        state.motor_model_cache[cache_key] = {
            "mtime_ns": stat.st_mtime_ns,
            "payload": payload,
        }
    return payload, False


def _serialize_trace_values(values: Any) -> list[float]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    serialized: list[float] = []
    for value in arr.tolist():
        numeric = float(value)
        serialized.append(round(numeric, 6) if np.isfinite(numeric) else 0.0)
    return serialized


def _build_trace_layer(
    *,
    key: str,
    label: str,
    kind: str,
    tensor: torch.Tensor | np.ndarray,
    equation: str = "",
) -> dict[str, Any]:
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().numpy().astype(np.float32).reshape(-1)
    else:
        arr = np.asarray(tensor, dtype=np.float32).reshape(-1)
    safe = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    abs_safe = np.abs(safe)
    top_count = min(6, safe.shape[0])
    if top_count > 0:
        top_indices = np.argsort(abs_safe)[-top_count:][::-1]
    else:
        top_indices = np.asarray([], dtype=np.int64)
    return {
        "key": key,
        "label": label,
        "kind": kind,
        "equation": equation,
        "size": int(safe.shape[0]),
        "values": _serialize_trace_values(safe),
        "min": round(float(np.min(safe)) if safe.size else 0.0, 6),
        "max": round(float(np.max(safe)) if safe.size else 0.0, 6),
        "mean_abs": round(float(np.mean(abs_safe)) if safe.size else 0.0, 6),
        "max_abs": round(float(np.max(abs_safe)) if safe.size else 0.0, 6),
        "top_neurons": [
            {
                "index": int(index),
                "value": round(float(safe[index]), 6),
            }
            for index in top_indices.tolist()
        ],
    }


def _trace_motor_mlp_forward(
    model_payload: dict[str, Any],
    *,
    x: np.ndarray,
    x_norm: np.ndarray,
) -> dict[str, Any] | None:
    model = model_payload.get("model")
    if not isinstance(model, nn.Sequential):
        return None

    current = torch.tensor(x_norm[None, :], dtype=torch.float32)
    layers = [
        _build_trace_layer(
            key="input_raw",
            label="Input features",
            kind="input",
            tensor=x,
            equation="MediaPipe features sent to the model",
        ),
        _build_trace_layer(
            key="input_norm",
            label="Normalized input",
            kind="input_norm",
            tensor=x_norm,
            equation="(x - mean) / std",
        ),
    ]

    linear_index = 0
    norm_index = 0
    activation_index = 0
    dropout_index = 0
    for module in model:
        current = module(current)
        if isinstance(module, nn.Linear):
            linear_index += 1
            label = f"Linear {linear_index}"
            kind = "linear"
            equation = "W * x + b"
        elif isinstance(module, nn.LayerNorm):
            norm_index += 1
            label = f"LayerNorm {norm_index}"
            kind = "norm"
            equation = "normalize activations"
        elif isinstance(module, nn.GELU):
            activation_index += 1
            label = f"GELU {activation_index}"
            kind = "activation"
            equation = "GELU(x)"
        elif isinstance(module, nn.Dropout):
            dropout_index += 1
            label = f"Dropout {dropout_index}"
            kind = "dropout"
            equation = "inactive at eval time"
        else:
            label = module.__class__.__name__
            kind = "layer"
            equation = ""
        layers.append(
            _build_trace_layer(
                key=f"{kind}_{len(layers)}",
                label=label,
                kind=kind,
                tensor=current[0],
                equation=equation,
            )
        )

    output_mean = np.asarray(model_payload.get("output_mean", []), dtype=np.float32)
    output_std = np.asarray(model_payload.get("output_std", []), dtype=np.float32)
    pred_norm = current.detach().cpu().numpy()[0]
    pred = pred_norm * np.clip(output_std, 1e-6, None) + output_mean
    return {
        "input": {
            "raw": _serialize_trace_values(x),
            "normalized": _serialize_trace_values(x_norm),
        },
        "layers": layers,
        "output": {
            "normalized": _serialize_trace_values(pred_norm),
            "model_output_deg": _serialize_trace_values(pred),
        },
    }


def _trace_motor_mlp_v2_forward(
    model_payload: dict[str, Any],
    *,
    x: np.ndarray,
    x_norm: np.ndarray,
) -> dict[str, Any] | None:
    model = model_payload.get("model")
    if not isinstance(model, _MotorFeatureMLPV2):
        return None

    current = torch.tensor(x_norm[None, :], dtype=torch.float32)
    layers = [
        _build_trace_layer(
            key="input_raw",
            label="Input features",
            kind="input",
            tensor=x,
            equation="MediaPipe features sent to the model",
        ),
        _build_trace_layer(
            key="input_norm",
            label="Normalized input",
            kind="input_norm",
            tensor=x_norm,
            equation="(x - mean) / std",
        ),
    ]

    batch = current.shape[0]
    coords = current.view(batch, 21, 3)
    wrist = coords[:, :1, :]
    rel = coords - wrist
    bones = rel[:, model.bone_child_idx] - rel[:, model.bone_parent_idx]
    bone_lengths = torch.linalg.norm(bones, dim=-1)
    tip_vectors = rel[:, model.tip_idx] - rel[:, model.root_idx]
    derived = torch.cat(
        (
            coords.reshape(batch, -1),
            rel.reshape(batch, -1),
            bones.reshape(batch, -1),
            bone_lengths,
            tip_vectors.reshape(batch, -1),
        ),
        dim=1,
    )
    layers.append(
        _build_trace_layer(
            key="derived_geometry",
            label="Derived geometry",
            kind="derived",
            tensor=derived[0],
            equation="coords + relative coords + bones + lengths + tip vectors",
        )
    )

    stem_current = derived
    stem_linear_index = 0
    stem_norm_index = 0
    stem_activation_index = 0
    stem_dropout_index = 0
    for module in model.stem:
        stem_current = module(stem_current)
        if isinstance(module, nn.Linear):
            stem_linear_index += 1
            label = f"Stem Linear {stem_linear_index}"
            kind = "linear"
            equation = "W * x + b"
        elif isinstance(module, nn.LayerNorm):
            stem_norm_index += 1
            label = f"Stem LayerNorm {stem_norm_index}"
            kind = "norm"
            equation = "normalize activations"
        elif isinstance(module, nn.GELU):
            stem_activation_index += 1
            label = f"Stem GELU {stem_activation_index}"
            kind = "activation"
            equation = "GELU(x)"
        elif isinstance(module, nn.Dropout):
            stem_dropout_index += 1
            label = f"Stem Dropout {stem_dropout_index}"
            kind = "dropout"
            equation = "inactive at eval time"
        else:
            label = module.__class__.__name__
            kind = "layer"
            equation = ""
        layers.append(
            _build_trace_layer(
                key=f"stem_{kind}_{len(layers)}",
                label=label,
                kind=kind,
                tensor=stem_current[0],
                equation=equation,
            )
        )

    hidden = stem_current
    for block_index, block in enumerate(model.blocks, start=1):
        normed = block.norm(hidden)
        layers.append(
            _build_trace_layer(
                key=f"block_{block_index}_norm",
                label=f"Residual block {block_index} norm",
                kind="norm",
                tensor=normed[0],
                equation="LayerNorm(x)",
            )
        )
        ff_current = normed
        ff_linear_index = 0
        ff_activation_index = 0
        ff_dropout_index = 0
        for module in block.ff:
            ff_current = module(ff_current)
            if isinstance(module, nn.Linear):
                ff_linear_index += 1
                label = f"Block {block_index} Linear {ff_linear_index}"
                kind = "linear"
                equation = "W * x + b"
            elif isinstance(module, nn.GELU):
                ff_activation_index += 1
                label = f"Block {block_index} GELU {ff_activation_index}"
                kind = "activation"
                equation = "GELU(x)"
            elif isinstance(module, nn.Dropout):
                ff_dropout_index += 1
                label = f"Block {block_index} Dropout {ff_dropout_index}"
                kind = "dropout"
                equation = "inactive at eval time"
            else:
                label = module.__class__.__name__
                kind = "layer"
                equation = ""
            layers.append(
                _build_trace_layer(
                    key=f"block_{block_index}_{kind}_{len(layers)}",
                    label=label,
                    kind=kind,
                    tensor=ff_current[0],
                    equation=equation,
                )
            )
        hidden = hidden + ff_current
        layers.append(
            _build_trace_layer(
                key=f"block_{block_index}_residual",
                label=f"Residual block {block_index} output",
                kind="residual",
                tensor=hidden[0],
                equation="x + FF(LayerNorm(x))",
            )
        )

    head_current = hidden
    head_linear_index = 0
    head_norm_index = 0
    head_activation_index = 0
    head_dropout_index = 0
    for module in model.head:
        head_current = module(head_current)
        if isinstance(module, nn.Linear):
            head_linear_index += 1
            label = f"Head Linear {head_linear_index}"
            kind = "linear"
            equation = "W * x + b"
        elif isinstance(module, nn.LayerNorm):
            head_norm_index += 1
            label = f"Head LayerNorm {head_norm_index}"
            kind = "norm"
            equation = "normalize activations"
        elif isinstance(module, nn.GELU):
            head_activation_index += 1
            label = f"Head GELU {head_activation_index}"
            kind = "activation"
            equation = "GELU(x)"
        elif isinstance(module, nn.Dropout):
            head_dropout_index += 1
            label = f"Head Dropout {head_dropout_index}"
            kind = "dropout"
            equation = "inactive at eval time"
        else:
            label = module.__class__.__name__
            kind = "layer"
            equation = ""
        layers.append(
            _build_trace_layer(
                key=f"head_{kind}_{len(layers)}",
                label=label,
                kind=kind,
                tensor=head_current[0],
                equation=equation,
            )
        )

    output_mean = np.asarray(model_payload.get("output_mean", []), dtype=np.float32)
    output_std = np.asarray(model_payload.get("output_std", []), dtype=np.float32)
    pred_norm = head_current.detach().cpu().numpy()[0]
    pred = pred_norm * np.clip(output_std, 1e-6, None) + output_mean
    return {
        "input": {
            "raw": _serialize_trace_values(x),
            "normalized": _serialize_trace_values(x_norm),
        },
        "layers": layers,
        "output": {
            "normalized": _serialize_trace_values(pred_norm),
            "model_output_deg": _serialize_trace_values(pred),
        },
    }


def _predict_motor_targets_from_model_payload(
    model_payload: dict[str, Any],
    features: list[float],
    *,
    include_trace: bool = False,
) -> dict[str, Any]:
    feature_count = int(model_payload.get("feature_count") or 0)
    x = np.asarray([float(value) for value in features], dtype=np.float32)
    if x.shape[0] != feature_count:
        raise HTTPException(
            status_code=400,
            detail=f"feature vector length mismatch: expected {feature_count}, got {x.shape[0]}",
        )

    input_mean = np.asarray(model_payload.get("input_mean", []), dtype=np.float32)
    input_std = np.asarray(model_payload.get("input_std", []), dtype=np.float32)
    x_norm = ((x - input_mean) / np.clip(input_std, 1e-6, None)).astype(np.float32)
    kind = str(model_payload.get("kind") or "").strip().lower()

    trace: dict[str, Any] | None = None
    if kind in {"mlp", "mlp_v2", "landmark_mixer"}:
        model = model_payload["model"]
        output_mean = np.asarray(model_payload.get("output_mean", []), dtype=np.float32)
        output_std = np.asarray(model_payload.get("output_std", []), dtype=np.float32)
        with torch.no_grad():
            pred_norm = model(torch.tensor(x_norm[None, :], dtype=torch.float32)).cpu().numpy()[0]
        pred = pred_norm * np.clip(output_std, 1e-6, None) + output_mean
        if include_trace and kind == "mlp":
            trace = _trace_motor_mlp_forward(model_payload, x=x, x_norm=x_norm)
        elif include_trace and kind == "mlp_v2":
            trace = _trace_motor_mlp_v2_forward(model_payload, x=x, x_norm=x_norm)
    elif kind == "xgboost":
        target_models = list(model_payload.get("target_models") or [])
        pred = np.asarray([float(model.predict(x_norm[None, :])[0]) for model in target_models], dtype=np.float32)
    else:
        estimator = model_payload.get("estimator")
        if estimator is None:
            raise HTTPException(status_code=500, detail="stored sklearn estimator is missing")
        pred = _ensure_2d_prediction(estimator.predict(x_norm[None, :]))[0]

    return {
        "kind": kind,
        "feature_count": int(feature_count),
        "motor_targets_deg": [_clamp_deg(float(value), lo=-SERVO_ABS_LIMIT_DEG, hi=SERVO_ABS_LIMIT_DEG) for value in pred.tolist()],
        "trace": trace,
    }


def _predict_motor_targets_from_artifact(artifact_path: str, features: list[float]) -> list[float]:
    model_payload, _ = _load_motor_model_artifact_cached(artifact_path)
    prediction = _predict_motor_targets_from_model_payload(model_payload, features, include_trace=False)
    return list(prediction.get("motor_targets_deg") or [])


def _remap_motor_features_between_hands(
    features: list[float],
    *,
    source_hand: str,
    target_hand: str,
) -> list[float]:
    if source_hand == target_hand:
        return [float(value) for value in features]

    remapped: list[float] = []
    for index, value in enumerate(features):
        axis = index % 3
        numeric = float(value)
        remapped.append(-numeric if axis == 2 else numeric)
    return remapped


def _run_motor_training_thread(*, job_id: str, hand: str, samples: list[dict[str, Any]], epochs: int) -> None:
    try:
        valid_samples, feature_count, xs, ys, step_ids = _prepare_motor_training_samples(samples)
        if len(valid_samples) < 12:
            raise RuntimeError("need at least 12 valid motor training samples")

        models_dir = ROOT / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42)
        train_pool_idx, test_idx = _build_motor_holdout_test_split(valid_samples, rng)
        if len(train_pool_idx) < 12:
            train_pool_idx = sorted(range(len(valid_samples)))
            test_idx = []

        train_pool_samples = [valid_samples[idx] for idx in train_pool_idx]
        xs_train_pool = xs[train_pool_idx]
        ys_train_pool = ys[train_pool_idx]
        xs_test = xs[test_idx] if test_idx else np.empty((0, feature_count), dtype=np.float32)
        ys_test = ys[test_idx] if test_idx else np.empty((0, 8), dtype=np.float32)
        train_pool_step_ids = [str(sample.get("step_id") or "") for sample in train_pool_samples]

        cv_splits = _build_repeated_motor_cv_splits(
            train_pool_samples,
            fold_count=MOTOR_TRAIN_CV_FOLDS,
            repeat_count=MOTOR_TRAIN_CV_REPEATS,
            seed=42,
        )
        if not cv_splits:
            raise RuntimeError("unable to build repeated validation folds for motor training")

        eda_summary = _build_motor_eda_bundle(xs_train_pool, ys_train_pool, train_pool_step_ids)
        augmentation_preview = eda_summary["augmentation_preview"]

        candidate_specs = [
            (
                "mlp",
                "MLP PyTorch",
                _train_mlp_motor_candidate,
                ".pt",
            ),
            (
                "mlp_v2",
                "MLP v2 Residual",
                _train_mlp_v2_motor_candidate,
                ".pt",
            ),
            (
                "landmark_mixer",
                "Landmark Mixer DL",
                _train_landmark_mixer_motor_candidate,
                ".pt",
            ),
            (
                "xgboost",
                "XGBoost",
                _train_xgboost_motor_candidate,
                ".pkl",
            ),
            (
                "knn",
                "kNN Distance",
                _train_knn_motor_candidate,
                ".pkl",
            ),
            (
                "ridge",
                "Ridge Linear",
                _train_ridge_motor_candidate,
                ".pkl",
            ),
            (
                "pls",
                "PLS Regression",
                _train_pls_motor_candidate,
                ".pkl",
            ),
            (
                "extra_trees",
                "Extra Trees",
                _train_extra_trees_motor_candidate,
                ".pkl",
            ),
        ]

        total_cv_runs = len(cv_splits)

        with state.lock:
            if _motor_training_job_matches_locked(job_id):
                job = state.motor_training_job
                job["message"] = f"Running {len(candidate_specs)} training candidates in parallel."
                job["total_models"] = len(candidate_specs)
                _refresh_motor_training_job_counts_locked(job)

        def train_candidate(
            model_index: int,
            model_name: str,
            label: str,
            trainer: Any,
            artifact_ext: str,
        ) -> dict[str, Any]:
            _set_motor_training_progress(
                job_id,
                model_name=model_name,
                model_label=label,
                model_patch={
                    "status": "running",
                    "phase": "cross_validation",
                    "message": f"{label} queued",
                    "epochs": int(epochs),
                    "cv_runs_completed": 0,
                    "cv_run_count": int(total_cv_runs),
                    "fold_runs": [],
                    "history": [],
                    "final_history": [],
                    "error": None,
                },
                message=f"{label} queued",
            )
            try:
                fold_results: list[dict[str, Any]] = []
                fold_histories: list[list[dict[str, Any]]] = []
                fold_best_iterations: list[int] = []

                for split_order, split in enumerate(cv_splits):
                    _set_motor_training_progress(
                        job_id,
                        model_name=model_name,
                        model_label=label,
                        model_patch={
                            "status": "running",
                            "phase": "cross_validation",
                            "cv_runs_completed": int(split_order),
                            "cv_run_count": int(total_cv_runs),
                            "fold_runs": list(fold_results),
                        },
                        message=(
                            f"{label} CV repeat {split['repeat_index'] + 1}/{split['repeat_count']} "
                            f"fold {split['fold_index'] + 1}/{split['fold_count']}"
                        ),
                    )
                    fold_rng = np.random.default_rng(10_000 + model_index * 1_000 + split_order)
                    xs_train = xs_train_pool[split["train_idx"]]
                    ys_train = ys_train_pool[split["train_idx"]]
                    xs_val = xs_train_pool[split["val_idx"]]
                    ys_val = ys_train_pool[split["val_idx"]]
                    xs_train_aug, ys_train_aug, _ = _augment_motor_training_features(xs_train, ys_train, fold_rng)
                    input_mean = xs_train.mean(axis=0).astype(np.float32)
                    input_std = np.clip(xs_train.std(axis=0), 1e-4, None).astype(np.float32)
                    output_mean = ys_train.mean(axis=0).astype(np.float32)
                    output_std = np.clip(ys_train.std(axis=0), 1e-3, None).astype(np.float32)

                    trainer_kwargs = {
                        "job_id": job_id,
                        "hand": hand,
                        "feature_count": feature_count,
                        "epochs": int(epochs),
                        "xs_train": xs_train,
                        "ys_train": ys_train,
                        "xs_train_aug": xs_train_aug,
                        "ys_train_aug": ys_train_aug,
                        "xs_val": xs_val,
                        "ys_val": ys_val,
                        "input_mean": input_mean,
                        "input_std": input_std,
                        "step_ids": step_ids,
                        "artifact_path": None,
                        "progress_prefix": (
                            f"CV r{split['repeat_index'] + 1}/{split['repeat_count']} "
                            f"f{split['fold_index'] + 1}/{split['fold_count']} · {label}"
                        ),
                        "progress_enabled": True,
                        "progress_model_name": model_name,
                        "progress_model_label": label,
                    }
                    if trainer in {_train_mlp_motor_candidate, _train_mlp_v2_motor_candidate, _train_landmark_mixer_motor_candidate}:
                        trainer_kwargs["output_mean"] = output_mean
                        trainer_kwargs["output_std"] = output_std

                    fold_result = trainer(**trainer_kwargs)
                    fold_histories.append(fold_result.get("history", []))
                    fold_best_iterations.append(int(fold_result.get("best_iteration") or epochs))
                    fold_results.append(
                        {
                            "repeat_index": int(split["repeat_index"]),
                            "repeat_count": int(split["repeat_count"]),
                            "fold_index": int(split["fold_index"]),
                            "fold_count": int(split["fold_count"]),
                            "train_sample_count": int(xs_train.shape[0]),
                            "val_sample_count": int(xs_val.shape[0]),
                            "train_mae": round(float(fold_result.get("train_mae") or 0.0), 6),
                            "val_mae": round(float(fold_result.get("val_mae") or 0.0), 6),
                            "train_rmse": round(float(fold_result.get("train_rmse") or 0.0), 6),
                            "val_rmse": round(float(fold_result.get("val_rmse") or 0.0), 6),
                            "best_iteration": int(fold_result.get("best_iteration") or epochs),
                        }
                    )

                    _set_motor_training_progress(
                        job_id,
                        model_name=model_name,
                        model_label=label,
                        model_patch={
                            "status": "running",
                            "phase": "cross_validation",
                            "cv_runs_completed": int(split_order + 1),
                            "cv_run_count": int(total_cv_runs),
                            "fold_runs": list(fold_results),
                        },
                        message=(
                            f"{label} CV {split_order + 1}/{total_cv_runs} complete · "
                            f"val MAE {float(fold_result.get('val_mae') or 0.0):.3f} deg"
                        ),
                    )

                cv_val_mae_stats = _metric_stats([float(run["val_mae"]) for run in fold_results])
                cv_val_rmse_stats = _metric_stats([float(run["val_rmse"]) for run in fold_results])
                cv_train_mae_stats = _metric_stats([float(run["train_mae"]) for run in fold_results])
                cv_train_rmse_stats = _metric_stats([float(run["train_rmse"]) for run in fold_results])
                cv_history = _aggregate_training_histories(fold_histories, label="cv_mean")
                final_rng = np.random.default_rng(99_000 + model_index)
                xs_train_aug, ys_train_aug, augmentation_meta = _augment_motor_training_features(
                    xs_train_pool,
                    ys_train_pool,
                    final_rng,
                )
                input_mean = xs_train_pool.mean(axis=0).astype(np.float32)
                input_std = np.clip(xs_train_pool.std(axis=0), 1e-4, None).astype(np.float32)
                output_mean = ys_train_pool.mean(axis=0).astype(np.float32)
                output_std = np.clip(ys_train_pool.std(axis=0), 1e-3, None).astype(np.float32)
                final_artifact_path = models_dir / f"motor_model_{hand}_{job_id}_{model_name}{artifact_ext}"
                final_val_xs = xs_test if len(test_idx) > 0 else xs_train_pool
                final_val_ys = ys_test if len(test_idx) > 0 else ys_train_pool
                final_trainer_kwargs = {
                    "job_id": job_id,
                    "hand": hand,
                    "feature_count": feature_count,
                    "epochs": int(epochs),
                    "xs_train": xs_train_pool,
                    "ys_train": ys_train_pool,
                    "xs_train_aug": xs_train_aug,
                    "ys_train_aug": ys_train_aug,
                    "xs_val": final_val_xs,
                    "ys_val": final_val_ys,
                    "input_mean": input_mean,
                    "input_std": input_std,
                    "step_ids": step_ids,
                    "artifact_path": final_artifact_path,
                    "progress_prefix": f"Final fit · {label}",
                    "progress_enabled": True,
                    "progress_model_name": model_name,
                    "progress_model_label": label,
                }
                if trainer in {_train_mlp_motor_candidate, _train_mlp_v2_motor_candidate, _train_landmark_mixer_motor_candidate}:
                    final_trainer_kwargs["output_mean"] = output_mean
                    final_trainer_kwargs["output_std"] = output_std

                _set_motor_training_progress(
                    job_id,
                    model_name=model_name,
                    model_label=label,
                    model_patch={
                        "status": "running",
                        "phase": "final_fit",
                        "history": cv_history,
                        "fold_runs": list(fold_results),
                        "cv_train_mae": cv_train_mae_stats,
                        "cv_val_mae": cv_val_mae_stats,
                        "cv_train_rmse": cv_train_rmse_stats,
                        "cv_val_rmse": cv_val_rmse_stats,
                        "cv_runs_completed": int(total_cv_runs),
                        "cv_run_count": int(total_cv_runs),
                    },
                    message=f"{label} final fit on full train pool",
                )

                final_result = trainer(**final_trainer_kwargs)
                final_epochs = int(final_result.get("epochs") or epochs)
                candidate = {
                    "model_name": model_name,
                    "label": label,
                    "status": "done",
                    "phase": "done",
                    "message": f"{label} complete",
                    "artifact_path": _artifact_reference_for_storage(str(final_result.get("artifact_path") or final_artifact_path)),
                    "train_mae": round(float(final_result.get("train_mae") or 0.0), 6),
                    "val_mae": round(float(cv_val_mae_stats["mean"]), 6),
                    "train_rmse": round(float(final_result.get("train_rmse") or 0.0), 6),
                    "val_rmse": round(float(cv_val_rmse_stats["mean"]), 6),
                    "test_mae": round(float(final_result.get("val_mae") or 0.0), 6),
                    "test_rmse": round(float(final_result.get("val_rmse") or 0.0), 6),
                    "epochs": int(final_epochs),
                    "epoch": int(final_epochs),
                    "total_epochs": int(final_epochs),
                    "best_iteration": int(round(float(np.mean(fold_best_iterations)))) if fold_best_iterations else int(epochs),
                    "history": cv_history,
                    "final_history": final_result.get("history", []),
                    "fold_runs": fold_results,
                    "cv_train_mae": cv_train_mae_stats,
                    "cv_val_mae": cv_val_mae_stats,
                    "cv_train_rmse": cv_train_rmse_stats,
                    "cv_val_rmse": cv_val_rmse_stats,
                    "cv_fold_count": int(MOTOR_TRAIN_CV_FOLDS),
                    "cv_repeat_count": int(MOTOR_TRAIN_CV_REPEATS),
                    "cv_run_count": int(total_cv_runs),
                    "cv_runs_completed": int(total_cv_runs),
                    "augmentation": augmentation_meta,
                    "error": None,
                }
                _set_motor_training_progress(
                    job_id,
                    model_name=model_name,
                    model_label=label,
                    history=final_result.get("history", []),
                    message=f"{label} complete",
                    model_patch=candidate,
                )
                return candidate
            except Exception as exc:
                candidate = {
                    "model_name": model_name,
                    "label": label,
                    "status": "error",
                    "phase": "error",
                    "message": f"{label} failed",
                    "artifact_path": "",
                    "train_mae": None,
                    "val_mae": None,
                    "train_rmse": None,
                    "val_rmse": None,
                    "test_mae": None,
                    "test_rmse": None,
                    "epochs": int(epochs),
                    "best_iteration": None,
                    "history": [],
                    "final_history": [],
                    "fold_runs": [],
                    "cv_train_mae": None,
                    "cv_val_mae": None,
                    "cv_train_rmse": None,
                    "cv_val_rmse": None,
                    "cv_fold_count": int(MOTOR_TRAIN_CV_FOLDS),
                    "cv_repeat_count": int(MOTOR_TRAIN_CV_REPEATS),
                    "cv_run_count": int(total_cv_runs),
                    "cv_runs_completed": int(len(fold_results)),
                    "augmentation": None,
                    "error": str(exc),
                }
                _set_motor_training_progress(
                    job_id,
                    model_name=model_name,
                    model_label=label,
                    message=f"{label} failed: {exc}",
                    model_patch=candidate,
                )
                return candidate

        futures: dict[Any, tuple[str, str]] = {}
        candidates: list[dict[str, Any]] = []
        workers = max(1, min(len(candidate_specs), MOTOR_TRAIN_PARALLEL_MODELS))
        with ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix=f"motor-{job_id}",
        ) as executor:
            for model_index, (model_name, label, trainer, artifact_ext) in enumerate(candidate_specs):
                futures[
                    executor.submit(train_candidate, model_index, model_name, label, trainer, artifact_ext)
                ] = (model_name, label)
            for future in as_completed(futures):
                candidates.append(future.result())

        order_map = {name: index for index, (name, _, _, _) in enumerate(candidate_specs)}
        candidates.sort(key=lambda candidate: order_map.get(str(candidate.get("model_name") or ""), 10_000))
        candidate_errors = [
            f"{candidate.get('label')}: {candidate.get('error')}"
            for candidate in candidates
            if candidate.get("status") == "error" and candidate.get("error")
        ]

        done_candidates = [
            candidate
            for candidate in candidates
            if candidate.get("status") == "done" and candidate.get("val_mae") is not None
        ]
        if not done_candidates:
            raise RuntimeError("all training candidates failed" + (f": {'; '.join(candidate_errors)}" if candidate_errors else ""))

        best_candidate = min(
            done_candidates,
            key=lambda candidate: (
                float(candidate.get("val_mae") or float("inf")),
                float(candidate.get("test_mae") or float("inf")),
            ),
        )
        summary = {
            "model_name": str(best_candidate.get("model_name") or ""),
            "model_label": str(best_candidate.get("label") or ""),
            "train_mae": round(float(best_candidate.get("train_mae") or 0.0), 6),
            "val_mae": round(float(best_candidate.get("val_mae") or 0.0), 6),
            "train_rmse": round(float(best_candidate.get("train_rmse") or 0.0), 6),
            "val_rmse": round(float(best_candidate.get("val_rmse") or 0.0), 6),
            "test_mae": round(float(best_candidate.get("test_mae") or 0.0), 6),
            "test_rmse": round(float(best_candidate.get("test_rmse") or 0.0), 6),
            "epochs": int(best_candidate.get("epochs") or 0),
            "artifact_path": _artifact_reference_for_storage(str(best_candidate.get("artifact_path") or "")),
            "train_sample_count": int(xs_train_pool.shape[0]),
            "val_sample_count": int(round(float(np.mean([len(split["val_idx"]) for split in cv_splits])))),
            "test_sample_count": int(len(test_idx)),
            "validation_strategy": "holdout test + repeated stratified folds by pose",
            "cv_fold_count": int(MOTOR_TRAIN_CV_FOLDS),
            "cv_repeat_count": int(MOTOR_TRAIN_CV_REPEATS),
            "cv_run_count": int(len(cv_splits)),
            "test_samples_per_step": int(MOTOR_TRAIN_TEST_SAMPLES_PER_STEP),
            "augmentation": augmentation_preview,
            "eda": eda_summary,
            "candidates": candidates,
        }
        session_entry = {
            "session_id": job_id,
            "job_id": job_id,
            "hand": hand,
            "created_at": _iso_utc_now(),
            "sample_count": int(len(valid_samples)),
            "feature_count": int(feature_count),
            "step_ids": step_ids,
            "summary": summary,
        }
        _append_motor_training_session(session_entry)

        with state.lock:
            if not _motor_training_job_matches_locked(job_id):
                return
            state.motor_training_job["status"] = "done"
            state.motor_training_job["updated_at"] = time.time()
            state.motor_training_job["history"] = best_candidate.get("final_history", []) or best_candidate.get("history", [])
            state.motor_training_job["message"] = f"Motor model training finished. Best: {best_candidate.get('label')}"
            state.motor_training_job["summary"] = summary
    except Exception as exc:
        with state.lock:
            if not _motor_training_job_matches_locked(job_id):
                return
            state.motor_training_job["status"] = "error"
            state.motor_training_job["updated_at"] = time.time()
            state.motor_training_job["error"] = str(exc)
            state.motor_training_job["message"] = f"Motor training failed: {exc}"


def _clamp_deg(value: float, lo: float = -180.0, hi: float = 180.0) -> float:
    return clamp_angle(value, lo, hi)


def _close_sign_for_finger(hand: str, finger_index: int) -> float:
    return float(close_sign_for_finger(hand, finger_index))


def _side_scale_for_finger(finger_index: int) -> float:
    idx = int(finger_index)
    if idx == 1:
        return 0.0
    return 0.52


def _side_sign_for_finger(hand: str, finger_index: int) -> float:
    hand = hand.strip().lower()
    idx = int(finger_index)
    if idx == 1:
        return 0.0
    if idx == 0:
        return 1.0 if hand == "right" else -1.0
    return -1.0 if hand == "right" else 1.0


def _controller_error_to_http(exc: Exception, *, context: str = "Motor command") -> HTTPException:
    message = str(exc).strip() or exc.__class__.__name__
    low = message.lower()
    if "timed out" in low or "timeout" in low:
        detail = (
            f"{context} timed out. Possible mechanical obstruction/stall or serial bus issue. "
            "Reduce speed/range, verify linkage/power, then retry."
        )
        if message and message.lower() not in detail.lower():
            detail = f"{detail} ({message})"
        return HTTPException(status_code=409, detail=detail)
    return HTTPException(status_code=400, detail=f"{context} failed: {message}")


def _read_many_deg_soft(
    controller: AHController,
    motor_ids: list[int],
    *,
    fallback_deg: list[float] | None = None,
    delay_s: float = 0.002,
) -> tuple[dict[int, float], list[dict[str, Any]]]:
    values: dict[int, float] = {}
    failures: list[dict[str, Any]] = []

    for idx, motor_id in enumerate(motor_ids):
        motor_id = int(motor_id)
        try:
            values[motor_id] = float(controller.read_motor_deg(motor_id))
        except Exception as exc:
            msg = str(exc).strip() or exc.__class__.__name__
            fallback_value: float | None = None
            if fallback_deg is not None and idx < len(fallback_deg):
                try:
                    fallback_value = float(fallback_deg[idx])
                    values[motor_id] = fallback_value
                except Exception:
                    fallback_value = None
            failures.append(
                {
                    "id": motor_id,
                    "error": msg,
                    "fallback_deg": fallback_value,
                }
            )
        if delay_s:
            time.sleep(delay_s)

    return values, failures


def _finger_targets_from_close_side(
    config: dict[str, Any],
    hand: str,
    finger_index: int,
    close_deg: float,
    side_deg: float,
    ids_override: list[int] | None = None,
) -> dict[str, Any]:
    ids = [int(x) for x in (ids_override if isinstance(ids_override, list) and len(ids_override) >= 8 else hand_expected_ids(config, hand))]
    mids = hand_middle_positions(config, hand)
    dirs = hand_motor_directions(config, hand)

    if len(ids) < 8 or len(mids) < 8 or len(dirs) < 8:
        raise HTTPException(status_code=400, detail="hand config must include 8 ids, middle_pos_deg and motor_direction values")

    if finger_index < 0 or finger_index > 3:
        raise HTTPException(status_code=400, detail="finger_index must be 0..3")

    base = finger_index * 2
    motor_id_a = int(ids[base])
    motor_id_b = int(ids[base + 1])
    mid_a = float(mids[base])
    mid_b = float(mids[base + 1])
    dir_a = 1 if int(dirs[base]) >= 0 else -1
    dir_b = 1 if int(dirs[base + 1]) >= 0 else -1

    close_sign = _close_sign_for_finger(hand, finger_index)
    side_sign = _side_sign_for_finger(hand, finger_index)
    side_scale = _side_scale_for_finger(finger_index)
    close = _clamp_deg(close_deg) * close_sign
    side = _clamp_deg(side_deg) * side_sign * side_scale

    safety = config.get("safety", {}) if isinstance(config.get("safety"), dict) else {}
    open_angle = abs(float(safety.get("open_angle_deg", 35.0)))
    close_angle = abs(float(safety.get("close_angle_deg", 180.0)))

    # Physical range for each motor command (from open position to close position).
    # Motor A open = -open_angle * close_sign, close = close_angle * close_sign
    # Motor B open = open_angle * close_sign,  close = -close_angle * close_sign
    open_cmd_a = -open_angle * close_sign
    close_cmd_a = close_angle * close_sign
    range_lo_a = min(open_cmd_a, close_cmd_a)
    range_hi_a = max(open_cmd_a, close_cmd_a)

    open_cmd_b = open_angle * close_sign
    close_cmd_b = -close_angle * close_sign
    range_lo_b = min(open_cmd_b, close_cmd_b)
    range_hi_b = max(open_cmd_b, close_cmd_b)

    # Raw differential commands, then clamp each motor within its physical range.
    # This ensures side never pushes a motor beyond its open/close stops.
    # When side is large, one motor hits its limit while the other tilts freely.
    raw_a = close + side
    raw_b = -close + side
    cmd_a = _clamp_deg(max(range_lo_a, min(range_hi_a, raw_a)))
    cmd_b = _clamp_deg(max(range_lo_b, min(range_hi_b, raw_b)))
    target_a = _clamp_deg(mid_a + dir_a * cmd_a, lo=-SERVO_ABS_LIMIT_DEG, hi=SERVO_ABS_LIMIT_DEG)
    target_b = _clamp_deg(mid_b + dir_b * cmd_b, lo=-SERVO_ABS_LIMIT_DEG, hi=SERVO_ABS_LIMIT_DEG)

    return {
        "ids": [motor_id_a, motor_id_b],
        "middle_pos_deg": [mid_a, mid_b],
        "motor_direction": [dir_a, dir_b],
        "close_deg": close,
        "side_deg": side,
        "command_deg": [cmd_a, cmd_b],
        "target_deg": [target_a, target_b],
    }


def _finger_close_side_from_targets(
    config: dict[str, Any],
    hand: str,
    finger_index: int,
    target_a: float,
    target_b: float,
) -> dict[str, Any]:
    mids = hand_middle_positions(config, hand)
    dirs = hand_motor_directions(config, hand)

    if len(mids) < 8 or len(dirs) < 8:
        raise HTTPException(status_code=400, detail="hand config must include 8 middle_pos_deg and motor_direction values")

    if finger_index < 0 or finger_index > 3:
        raise HTTPException(status_code=400, detail="finger_index must be 0..3")

    base = finger_index * 2
    mid_a = float(mids[base])
    mid_b = float(mids[base + 1])
    dir_a = 1 if int(dirs[base]) >= 0 else -1
    dir_b = 1 if int(dirs[base + 1]) >= 0 else -1

    close_sign = _close_sign_for_finger(hand, finger_index)
    side_sign = _side_sign_for_finger(hand, finger_index)
    side_scale = _side_scale_for_finger(finger_index)

    cmd_a = _clamp_deg((float(target_a) - mid_a) * dir_a)
    cmd_b = _clamp_deg((float(target_b) - mid_b) * dir_b)
    side_raw = _clamp_deg((cmd_a + cmd_b) * 0.5)

    close_deg = 0.0
    if abs(close_sign) > 1e-6:
        close_deg = _clamp_deg(((cmd_a - cmd_b) * 0.5) / close_sign)

    side_deg = 0.0
    if side_scale > 1e-6 and abs(side_sign) > 1e-6:
        side_deg = _clamp_deg(side_raw / (side_sign * side_scale))

    return {
        "middle_pos_deg": [mid_a, mid_b],
        "motor_direction": [dir_a, dir_b],
        "command_deg": [cmd_a, cmd_b],
        "close_deg": close_deg,
        "side_deg": side_deg,
        "target_deg": [
            _clamp_deg(float(target_a), lo=-SERVO_ABS_LIMIT_DEG, hi=SERVO_ABS_LIMIT_DEG),
            _clamp_deg(float(target_b), lo=-SERVO_ABS_LIMIT_DEG, hi=SERVO_ABS_LIMIT_DEG),
        ],
    }


def _remap_motor_targets_between_hands(
    config: dict[str, Any],
    *,
    source_hand: str,
    target_hand: str,
    motor_targets_deg: list[float],
) -> dict[str, Any]:
    targets = [
        _clamp_deg(float(value), lo=-SERVO_ABS_LIMIT_DEG, hi=SERVO_ABS_LIMIT_DEG)
        for value in motor_targets_deg[:8]
    ]
    if len(targets) != 8:
        raise HTTPException(status_code=400, detail="motor_targets_deg must contain exactly 8 motor targets")

    remapped_targets: list[float] = []
    logical_pairs: list[dict[str, Any]] = []
    for finger_index in range(4):
        base = finger_index * 2
        logical = _finger_close_side_from_targets(
            config,
            source_hand,
            finger_index,
            targets[base],
            targets[base + 1],
        )
        logical_pairs.append(
            {
                "finger_index": int(finger_index),
                "close_deg": float(logical["close_deg"]),
                "side_deg": float(logical["side_deg"]),
            }
        )
        mapped = _finger_targets_from_close_side(
            config,
            target_hand,
            finger_index,
            close_deg=float(logical["close_deg"]),
            side_deg=float(logical["side_deg"]),
        )
        remapped_targets.extend(
            [
                float(mapped["target_deg"][0]),
                float(mapped["target_deg"][1]),
            ]
        )

    return {
        "source_hand": source_hand,
        "target_hand": target_hand,
        "cross_hand_remap": source_hand != target_hand,
        "logical_pairs": logical_pairs,
        "motor_targets_deg": remapped_targets,
    }


def _prepare_hand_vector_batch_locked(
    *,
    hand: str,
    vectors: list[FingerVectorItem],
    ids_override: list[int] | None = None,
) -> tuple[list[int], list[float], list[dict[str, Any]]]:
    latest_per_finger: dict[int, FingerVectorItem] = {}
    for cmd in vectors:
        latest_per_finger[int(cmd.finger_index)] = cmd

    ids: list[int] = []
    targets_deg: list[float] = []
    commands: list[dict[str, Any]] = []

    for finger_index in sorted(latest_per_finger.keys()):
        cmd = latest_per_finger[finger_index]
        mapped = _finger_targets_from_close_side(
            state.config,
            hand,
            finger_index,
            close_deg=float(cmd.close_deg),
            side_deg=float(cmd.side_deg),
            ids_override=ids_override,
        )

        pair_ids = [int(mapped["ids"][0]), int(mapped["ids"][1])]
        pair_targets = [float(mapped["target_deg"][0]), float(mapped["target_deg"][1])]
        ids.extend(pair_ids)
        targets_deg.extend(pair_targets)

        commands.append(
            {
                "finger_index": finger_index,
                "ids": pair_ids,
                "close_deg": round(float(mapped["close_deg"]), 2),
                "side_deg": round(float(mapped["side_deg"]), 2),
                "command_deg": [round(float(mapped["command_deg"][0]), 2), round(float(mapped["command_deg"][1]), 2)],
                "target_deg": [round(pair_targets[0], 2), round(pair_targets[1], 2)],
            }
        )

    return ids, targets_deg, commands


def _serial_defaults() -> tuple[str, int, float]:
    serial_cfg = state.config.get("serial", {})
    return (
        str(serial_cfg.get("port", "")),
        int(serial_cfg.get("baudrate", 1_000_000)),
        float(serial_cfg.get("timeout", 0.1)),
    )


def _normalize_esp32_firmware_wifi(value: Any) -> dict[str, Any]:
    raw = value if isinstance(value, dict) else {}
    ssid = str(raw.get("ssid", ESP32_WIFI_DEFAULT_SSID) or "")
    password = str(raw.get("password", ESP32_WIFI_DEFAULT_PASSWORD) or "")
    device_host = str(raw.get("device_host", ESP32_WIFI_DEFAULT_DEVICE_HOST) or "").strip()
    tcp_port_raw = raw.get("tcp_port", ESP32_WIFI_DEFAULT_TCP_PORT)
    try:
        tcp_port = int(tcp_port_raw)
    except Exception:
        tcp_port = ESP32_WIFI_DEFAULT_TCP_PORT
    tcp_port = max(1, min(65535, tcp_port))
    return {
        "ssid": ssid,
        "password": password,
        "tcp_port": tcp_port,
        "device_host": device_host,
    }


def _env_bool_local(name: str, default: bool = False) -> bool:
    raw = str(os.getenv(name, "") or "").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "y", "on"}


def _normalize_tcp_target(host_or_target: str, default_port: int) -> str:
    text = str(host_or_target or "").strip()
    if not text:
        return ""
    if ":" in text:
        host, raw_port = text.rsplit(":", 1)
        host = host.strip()
        try:
            port = int(raw_port.strip())
        except Exception:
            port = default_port
        port = max(1, min(65535, port))
        return f"{host}:{port}" if host else ""
    return f"{text}:{default_port}"


def _extract_host_from_target(target: str) -> str:
    value = str(target or "").strip()
    if ":" in value:
        return value.rsplit(":", 1)[0].strip()
    return value


def _is_ipv4_literal(value: str) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    try:
        ip = ipaddress.ip_address(text)
    except Exception:
        return False
    return isinstance(ip, ipaddress.IPv4Address)


def _is_private_ipv4(value: str) -> bool:
    try:
        addr = ipaddress.ip_address(value)
    except Exception:
        return False
    return isinstance(addr, ipaddress.IPv4Address) and (addr.is_private or addr.is_link_local)


def _local_ipv4_seeds() -> list[str]:
    out: list[str] = []
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = str(sock.getsockname()[0] or "").strip()
            if _is_private_ipv4(ip) and ip not in out:
                out.append(ip)
    except Exception:
        pass

    try:
        host_ips = socket.gethostbyname_ex(socket.gethostname())[2]
        for ip in host_ips:
            ip = str(ip or "").strip()
            if _is_private_ipv4(ip) and ip not in out:
                out.append(ip)
    except Exception:
        pass

    return out


def _arp_ipv4_candidates(max_hosts: int) -> list[str]:
    arp_path = shutil.which("arp")
    if not arp_path:
        return []
    res = _exec_capture([arp_path, "-a"], ROOT)
    text = f"{res.get('stdout', '')}\n{res.get('stderr', '')}"
    out: list[str] = []
    for m in _IPV4_RE.finditer(text):
        ip = m.group(0)
        if not _is_private_ipv4(ip):
            continue
        octets = ip.split(".")
        if len(octets) != 4:
            continue
        if any((not x.isdigit()) or int(x) > 255 for x in octets):
            continue
        if ip not in out:
            out.append(ip)
        if len(out) >= max_hosts:
            break
    return out


def _tcp_port_open(host: str, port: int, timeout_s: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except Exception:
        return False


def _scan_wifi_hosts_for_port(*, port: int, timeout_ms: int, max_hosts: int) -> list[str]:
    timeout_s = max(0.02, min(1.0, float(timeout_ms) / 1000.0))
    max_hosts = max(8, min(512, int(max_hosts)))

    seed_ips = _local_ipv4_seeds()
    arp_ips = _arp_ipv4_candidates(max_hosts=max_hosts)

    candidates: list[str] = []
    for ip in arp_ips:
        if ip not in candidates:
            candidates.append(ip)

    for seed in seed_ips:
        parts = seed.split(".")
        if len(parts) != 4 or any((not x.isdigit()) for x in parts):
            continue
        prefix = ".".join(parts[:3])
        own = int(parts[3])
        ordered = sorted(range(1, 255), key=lambda n: abs(n - own))
        for last in ordered:
            if last == own:
                continue
            candidate = f"{prefix}.{last}"
            if candidate not in candidates:
                candidates.append(candidate)
            if len(candidates) >= max_hosts:
                break
        if len(candidates) >= max_hosts:
            break

    if not candidates:
        return []

    workers = min(48, max(8, len(candidates) // 2))
    found: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(_tcp_port_open, host, port, timeout_s): host
            for host in candidates[:max_hosts]
        }
        for future in as_completed(future_map):
            host = future_map[future]
            try:
                if bool(future.result()):
                    found.append(host)
            except Exception:
                continue

    found.sort()
    return found


def _start_wifi_discovery_scan_async(*, port: int, timeout_ms: int, max_hosts: int) -> None:
    def _run() -> None:
        try:
            found = _scan_wifi_hosts_for_port(
                port=port,
                timeout_ms=timeout_ms,
                max_hosts=max_hosts,
            )
        except Exception as exc:
            found = []
            _debug_log(f"wifi autodiscovery scan failed: {exc}")

        with state.lock:
            state.wifi_discovery_targets = [_normalize_tcp_target(ip, port) for ip in found if _normalize_tcp_target(ip, port)]
            state.wifi_discovery_scan_in_progress = False
        _debug_log(f"wifi autodiscovery scan done targets={len(found)} port={port}")

    thread = threading.Thread(target=_run, name="wifi-autodiscovery", daemon=True)
    thread.start()


def _build_wifi_discovery_targets_locked() -> list[str]:
    wifi_cfg = _get_esp32_firmware_wifi_locked(persist_defaults=False)
    port = int(wifi_cfg.get("tcp_port", ESP32_WIFI_DEFAULT_TCP_PORT) or ESP32_WIFI_DEFAULT_TCP_PORT)
    host = str(wifi_cfg.get("device_host", "") or "").strip()

    targets: list[str] = []
    seen: set[str] = set()

    def _push(target_like: str) -> None:
        target = _normalize_tcp_target(target_like, port)
        if not target or target in seen:
            return
        host = _extract_host_from_target(target)
        allow_hostname = _env_bool_local("ARDUINO_WIFI_ALLOW_HOSTNAME_PROBE", default=False)
        if (not _is_ipv4_literal(host)) and (not allow_hostname):
            return
        seen.add(target)
        targets.append(target)

    if host:
        # Do not probe unresolved hostnames by default; autodiscovery should provide a real IP.
        _push(host)

    for cached in state.wifi_discovery_targets:
        _push(cached)

    if _env_bool_local("ARDUINO_WIFI_AUTODISCOVERY", default=True):
        scan_interval_ms_raw = os.getenv("ARDUINO_WIFI_SCAN_INTERVAL_MS", str(WIFI_DISCOVERY_DEFAULT_SCAN_INTERVAL_MS))
        scan_timeout_ms_raw = os.getenv("ARDUINO_WIFI_SCAN_TIMEOUT_MS", str(WIFI_DISCOVERY_DEFAULT_TIMEOUT_MS))
        scan_max_hosts_raw = os.getenv("ARDUINO_WIFI_SCAN_MAX_HOSTS", str(WIFI_DISCOVERY_DEFAULT_MAX_HOSTS))
        try:
            scan_interval_ms = int(scan_interval_ms_raw)
        except Exception:
            scan_interval_ms = WIFI_DISCOVERY_DEFAULT_SCAN_INTERVAL_MS
        try:
            scan_timeout_ms = int(scan_timeout_ms_raw)
        except Exception:
            scan_timeout_ms = WIFI_DISCOVERY_DEFAULT_TIMEOUT_MS
        try:
            scan_max_hosts = int(scan_max_hosts_raw)
        except Exception:
            scan_max_hosts = WIFI_DISCOVERY_DEFAULT_MAX_HOSTS

        now = time.monotonic()
        due = (now - float(state.wifi_discovery_last_scan_ts or 0.0)) * 1000.0 >= max(2_000, scan_interval_ms)
        if due and not state.wifi_discovery_scan_in_progress:
            state.wifi_discovery_last_scan_ts = now
            state.wifi_discovery_scan_in_progress = True
            _debug_log(
                f"wifi autodiscovery scan start timeout_ms={scan_timeout_ms} max_hosts={scan_max_hosts} port={port}"
            )
            _start_wifi_discovery_scan_async(
                port=port,
                timeout_ms=scan_timeout_ms,
                max_hosts=scan_max_hosts,
            )

    return targets


def _get_esp32_firmware_wifi_locked(*, persist_defaults: bool) -> dict[str, Any]:
    normalized = _normalize_esp32_firmware_wifi(state.config.get("esp32_firmware_wifi", {}))
    if state.config.get("esp32_firmware_wifi") != normalized:
        state.config["esp32_firmware_wifi"] = normalized
        if persist_defaults:
            save_user_config(state.config)
    return dict(normalized)


def _escape_cpp_macro_string(value: str) -> str:
    # Build a valid C string literal for -D macros passed directly via subprocess args.
    # Example: AmazingHand-Setup -> "AmazingHand-Setup"
    # json.dumps gives us robust escaping for quotes/backslashes.
    return json.dumps(str(value))


def _esp32_wifi_build_flags(*, ssid: str, password: str, tcp_port: int) -> str:
    safe_port = max(1, min(65535, int(tcp_port)))
    return (
        f"-DWIFI_SSID={_escape_cpp_macro_string(ssid)} "
        f"-DWIFI_PASSWORD={_escape_cpp_macro_string(password)} "
        f"-DTCP_PORT={safe_port}"
    )


def _get_arduino_bridge_locked() -> ArduinoBridge:
    serial_default_port, _, _ = _serial_defaults()
    default_target = str(state.connected_port or serial_default_port or "")
    bridge_candidate = build_bridge_from_env(default_serial_target=default_target)
    transport_env = str(os.getenv("ARDUINO_TRANSPORT", "") or "").strip().lower()
    transport_forced = transport_env in {"serial", "tcp"}

    if (
        not transport_forced
        and not bridge_candidate.simulation
        and bridge_candidate.transport == "serial"
    ):
        wifi_cfg = _get_esp32_firmware_wifi_locked(persist_defaults=False)
        wifi_host = str(wifi_cfg.get("device_host", "") or "").strip()
        wifi_port = int(wifi_cfg.get("tcp_port", ESP32_WIFI_DEFAULT_TCP_PORT) or ESP32_WIFI_DEFAULT_TCP_PORT)
        if (not _is_ipv4_literal(wifi_host)) and state.wifi_discovery_targets:
            wifi_host = _extract_host_from_target(state.wifi_discovery_targets[0])
        if not _is_ipv4_literal(wifi_host):
            allow_hostname = _env_bool_local("ARDUINO_WIFI_ALLOW_HOSTNAME_PROBE", default=False)
            if not allow_hostname:
                wifi_host = ""
        wifi_target = f"{wifi_host}:{wifi_port}" if wifi_host else ""

        serial_target = str(bridge_candidate.target or "").strip()
        serial_target_alt = _alternate_serial_port(serial_target)
        available = {str(p.device or "").strip() for p in _ports()}
        serial_available = bool(serial_target and (serial_target in available or serial_target_alt in available))

        if wifi_target and not serial_available:
            bridge_candidate = ArduinoBridge(
                transport="tcp",
                target=wifi_target,
                simulation=False,
                timeout_s=bridge_candidate.timeout_s,
                response_window_ms=max(5, int(bridge_candidate.response_window_s * 1000)),
                configured_hand_profile=bridge_candidate.configured_hand_profile,
                prefer_configured_hand_profile=bridge_candidate.prefer_configured_hand_profile,
                left_id_range=",".join(str(x) for x in sorted(bridge_candidate.left_ids)) or "1-8",
                right_id_range=",".join(str(x) for x in sorted(bridge_candidate.right_ids)) or "9-16",
                serial_baudrate=bridge_candidate.serial_baudrate,
            )

    key = json.dumps(
        {
            "transport": bridge_candidate.transport,
            "target": bridge_candidate.target,
            "simulation": bridge_candidate.simulation,
            "configured_profile": bridge_candidate.configured_hand_profile,
            "prefer_configured_profile": bridge_candidate.prefer_configured_hand_profile,
            "left_ids": sorted(bridge_candidate.left_ids),
            "right_ids": sorted(bridge_candidate.right_ids),
            "serial_baudrate": bridge_candidate.serial_baudrate,
            "timeout_s": bridge_candidate.timeout_s,
            "response_window_s": bridge_candidate.response_window_s,
        },
        sort_keys=True,
    )
    if state.arduino_bridge is None or state.arduino_bridge_cache_key != key:
        state.arduino_bridge = bridge_candidate
        state.arduino_bridge_cache_key = key
    return state.arduino_bridge


def _controller_holds_bridge_serial_port(bridge: ArduinoBridge) -> bool:
    if bridge.transport != "serial":
        return False
    if state.controller is None or not state.controller.is_connected():
        return False
    active_port = str(state.connected_port or "").strip()
    target = str(bridge.target or "").strip()
    if not active_port or not target:
        return False

    def _canonical_serial(path: str) -> str:
        if path.startswith("/dev/cu."):
            return path[len("/dev/cu.") :]
        if path.startswith("/dev/tty."):
            return path[len("/dev/tty.") :]
        return path

    return _canonical_serial(target) == _canonical_serial(active_port)


def _controller_for_serial_port_locked(port: str) -> AHController | None:
    key = _serial_port_key(port)
    if not key:
        return None
    if state.controller is not None and state.controller.is_connected():
        if _serial_port_key(str(state.connected_port or "")) == key:
            return state.controller
    routed = state.routed_controllers.get(key)
    if routed is not None and routed.is_connected():
        return routed
    return None


def _hands_from_profile(profile: str) -> list[str]:
    value = str(profile or "").strip().lower()
    if value == "left":
        return ["left"]
    if value == "right":
        return ["right"]
    if value == "both":
        return ["left", "right"]
    return []


def _profile_to_motor_count(profile: str) -> int | None:
    value = str(profile or "").strip().lower()
    if value == "both":
        return 2
    if value in {"left", "right"}:
        return 1
    return None


def _controller_detect_ids_locked(*, force_scan_if_empty: bool) -> list[int]:
    if state.controller is None or not state.controller.is_connected():
        return []

    return _detect_ids_for_controller_locked(
        state.controller,
        force_scan_if_empty=force_scan_if_empty,
        allow_broad_fallback=True,
        cache_to_state=True,
    )


def _detect_ids_for_controller_locked(
    controller: AHController,
    *,
    force_scan_if_empty: bool,
    allow_broad_fallback: bool,
    cache_to_state: bool,
) -> list[int]:
    ids: list[int] = []
    if cache_to_state:
        ids = sorted({int(x) for x in state.last_probe_ids if 1 <= int(x) <= 253})
    if ids or not force_scan_if_empty:
        return ids

    scan_cfg = state.config.get("scan", {})
    min_id = int(scan_cfg.get("min_id", 1))
    max_id = int(scan_cfg.get("max_id", 30))
    min_id = max(1, min(min_id, 253))
    max_id = max(1, min(max_id, 253))
    if min_id > max_id:
        min_id, max_id = max_id, min_id

    try:
        ids = sorted(controller.scan_ids(min_id=min_id, max_id=max_id, per_id_sleep=0.0005))
    except Exception:
        ids = []

    if allow_broad_fallback and (not ids) and (max_id - min_id) < 120:
        try:
            ids = sorted(controller.scan_ids(min_id=1, max_id=253, per_id_sleep=0.0))
        except Exception:
            ids = []

    if cache_to_state:
        state.last_probe_ids = ids
    return ids


def _infer_profile_from_ids_locked(ids: list[int], bridge: ArduinoBridge) -> tuple[str, str, int | None]:
    clean_ids = sorted({int(x) for x in ids if 1 <= int(x) <= 253})
    if not clean_ids:
        return "unknown", "unknown", None

    inferred_from_ranges = infer_hand_profile_from_ids(
        clean_ids,
        left_ids=bridge.left_ids,
        right_ids=bridge.right_ids,
    )
    # Avoid left/right flips from generic ID ranges.
    # IDs are authoritative for dual-hand detection (both), but for single-hand
    # we rely on explicit per-hand config mapping when available.
    if inferred_from_ranges == "both":
        profile = "both"
    else:
        profile = "unknown"
        left_cfg = set(hand_expected_ids(state.config, "left"))
        right_cfg = set(hand_expected_ids(state.config, "right"))
        id_set = set(clean_ids)
        has_left_cfg = bool(id_set & left_cfg)
        has_right_cfg = bool(id_set & right_cfg)
        if has_left_cfg and has_right_cfg:
            profile = "both"
        elif has_left_cfg:
            profile = "left"
        elif has_right_cfg:
            profile = "right"

    source = "device" if profile != "unknown" else "unknown"
    return profile, source, _profile_to_motor_count(profile)


def _merge_bridge_profile_with_id_inference(
    *,
    current_profile: str,
    current_source: str,
    inferred_profile: str,
    inferred_source: str,
    inferred_motor_count: int | None,
) -> tuple[str, str, int | None]:
    current = str(current_profile or "").strip().lower()
    source = str(current_source or "").strip().lower()
    inferred = str(inferred_profile or "").strip().lower()

    if inferred == "both":
        return "both", (inferred_source or "device"), _profile_to_motor_count("both")
    if current in {"left", "right", "both"}:
        return current, (source or "device"), _profile_to_motor_count(current)
    if inferred in {"left", "right"}:
        return inferred, (inferred_source or "device"), inferred_motor_count
    return "unknown", "unknown", None


def _board_type_for_port(port: str, ports: list[Any] | None = None) -> str:
    if not port:
        return "Unknown serial"
    ports = ports if ports is not None else _ports()
    for p in ports:
        if p.device == port:
            return p.board_type
    return "Unknown serial"


def _sanitize_baudrates(values: list[int]) -> list[int]:
    out: list[int] = []
    for raw in values:
        try:
            value = int(raw)
        except Exception:
            continue
        if value < 9_600 or value > 2_000_000:
            continue
        if value not in out:
            out.append(value)
    if not out:
        out = [1_000_000, 115_200, 500_000]
    return out[:6]


def _exec_capture(cmd: list[str], cwd: Path) -> dict[str, Any]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    return {
        "cmd": cmd,
        "returncode": int(proc.returncode),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def _alternate_serial_port(port: str) -> str:
    if port.startswith("/dev/cu."):
        return "/dev/tty." + port[len("/dev/cu.") :]
    if port.startswith("/dev/tty."):
        return "/dev/cu." + port[len("/dev/tty.") :]
    return ""


def _upload_failed_port_missing(text: str) -> bool:
    t = text.lower()
    return (
        "could not open" in t
        or "port is busy or doesn't exist" in t
        or "no such file or directory" in t
    )


def _upload_failed_no_serial_data(text: str) -> bool:
    return "failed to connect to esp32: no serial data received" in text.lower()


def _resolve_upload_port(
    requested_port: str,
    *,
    ref_serial_number: str = "",
    ref_vid: int | None = None,
    ref_pid: int | None = None,
) -> str:
    ports = _ports()
    device_set = {p.device for p in ports}

    if requested_port and requested_port in device_set:
        return requested_port

    alternate = _alternate_serial_port(requested_port)
    if alternate and alternate in device_set:
        return alternate

    if ref_serial_number:
        for p in ports:
            if str(getattr(p, "serial_number", "") or "") == ref_serial_number:
                return p.device

    if ref_vid is not None and ref_pid is not None:
        vid_pid_matches = [p for p in ports if getattr(p, "vid", None) == ref_vid and getattr(p, "pid", None) == ref_pid]
        if len(vid_pid_matches) == 1:
            return vid_pid_matches[0].device
        if vid_pid_matches:
            return choose_best_port(vid_pid_matches, preferred=requested_port)

    candidates = auto_connect_candidates(ports)
    if candidates:
        return choose_best_port(candidates, preferred=requested_port)

    return requested_port


def _esp32_upload_hints(
    *,
    combined_output: str,
    attempted_ports: list[str],
) -> list[str]:
    hints: list[str] = []
    if _upload_failed_port_missing(combined_output):
        hints.append(
            "USB port changed during reset. Refresh ports and retry using the current /dev/cu.* or /dev/tty.* device."
        )
    if _upload_failed_no_serial_data(combined_output):
        hints.append(
            "ESP32 did not enter bootloader. Hold BOOT, tap EN/RESET, keep BOOT pressed until 'Connecting...' appears."
        )
        hints.append("Disconnect Waveshare RX/TX during flashing, then reconnect after upload succeeds.")
        hints.append("If board type is unknown, try FQBN esp32:esp32:esp32s3, then esp32:esp32:esp32c3.")
    if attempted_ports:
        hints.append(f"Ports tried: {', '.join(attempted_ports)}")
    return hints


def _module_installed(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _tool_status(name: str, version_args: list[str] | None = None) -> dict[str, Any]:
    path = shutil.which(name)
    if not path:
        return {"installed": False, "path": "", "version": ""}

    version = ""
    if version_args:
        res = _exec_capture([path, *version_args], ROOT)
        version = (res.get("stdout") or res.get("stderr") or "").strip().splitlines()[0:1]
        version = version[0] if version else ""
    return {"installed": True, "path": path, "version": version}


def _arduino_esp32_core_installed(arduino_cli_path: str) -> bool:
    if not arduino_cli_path:
        return False
    res = _exec_capture([arduino_cli_path, "core", "list"], ROOT)
    text = f"{res.get('stdout', '')}\n{res.get('stderr', '')}".lower()
    return "esp32:esp32" in text


def _gemini_config_locked() -> dict[str, Any]:
    config = state.config if isinstance(state.config, dict) else {}
    integrations = config.get("integrations")
    if not isinstance(integrations, dict):
        return {}
    gemini = integrations.get("gemini")
    return gemini if isinstance(gemini, dict) else {}


def _gemini_api_key_locked() -> str:
    env_key = str(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if env_key:
        return env_key
    gemini_cfg = _gemini_config_locked()
    return str(gemini_cfg.get("api_key") or "").strip()


def _gemini_voice_name_locked(requested: str | None) -> str:
    if requested and str(requested).strip():
        return str(requested).strip()
    gemini_cfg = _gemini_config_locked()
    return str(gemini_cfg.get("tts_voice") or GEMINI_PIANO_TTS_VOICE).strip() or GEMINI_PIANO_TTS_VOICE


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    for candidate in payload.get("candidates") or []:
        content = candidate.get("content") if isinstance(candidate, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                return str(part["text"]).strip()
    raise HTTPException(status_code=502, detail="Gemini returned no text candidate")


def _extract_gemini_inline_audio(payload: dict[str, Any]) -> tuple[bytes, str]:
    for candidate in payload.get("candidates") or []:
        content = candidate.get("content") if isinstance(candidate, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData")
            if not isinstance(inline, dict):
                continue
            data = inline.get("data")
            if not isinstance(data, str) or not data.strip():
                continue
            mime_type = str(inline.get("mimeType") or "application/octet-stream").strip() or "application/octet-stream"
            try:
                return base64.b64decode(data), mime_type
            except Exception as exc:
                raise HTTPException(status_code=502, detail="Gemini returned invalid audio payload") from exc
    raise HTTPException(status_code=502, detail="Gemini returned no audio candidate")


def _pcm_audio_to_wav_bytes(pcm_bytes: bytes, sample_rate_hz: int = 24_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(pcm_bytes)
    return buffer.getvalue()


def _normalize_piano_plan(raw: Any, fixed_notes_by_hand: dict[str, dict[str, str]]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise HTTPException(status_code=502, detail="Gemini piano plan is not a JSON object")

    title = str(raw.get("title") or "Plan piano Gemini").strip()[:120] or "Plan piano Gemini"
    summary = str(raw.get("summary") or "").strip()[:400]
    tempo_bpm = int(clamp(float(raw.get("tempo_bpm") or 100), 40, 240))
    steps_raw = raw.get("steps")
    if not isinstance(steps_raw, list):
        raise HTTPException(status_code=502, detail="Gemini piano plan is missing steps")

    note_to_finger: dict[str, tuple[str, str]] = {}
    for hand, mapping in fixed_notes_by_hand.items():
        for finger, note in mapping.items():
            note_to_finger[note] = (hand, finger)

    normalized_steps: list[dict[str, Any]] = []
    for item in steps_raw[:32]:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key") or "").strip()
        if not _PIANO_KEY_RE.match(key):
            continue
        mapped = note_to_finger.get(key)
        hand = str(item.get("hand") or "").strip().lower()
        if mapped is not None:
            hand = mapped[0]
        if hand not in {"left", "right"}:
            continue
        finger = str(item.get("finger") or "").strip().lower()
        if mapped is not None:
            finger = mapped[1]
        if finger not in {"index", "middle", "ring"}:
            continue
        if fixed_notes_by_hand.get(hand, {}).get(finger) != key:
            continue
        duration_ms = int(clamp(float(item.get("duration_ms") or 180), 60, 1500))
        normalized_steps.append({
            "key": key,
            "hand": hand,
            "finger": finger,
            "duration_ms": duration_ms,
        })

    if not normalized_steps:
        raise HTTPException(status_code=502, detail="Gemini piano plan contains no usable steps")

    spoken_text = str(raw.get("spoken_text") or "").strip()
    if not spoken_text:
        short_steps = ", ".join(
            f"{step['key']} {step['hand']} {step['finger']}" for step in normalized_steps[:10]
        )
        spoken_text = f"{title}. {summary or 'Sequence piano prete.'} {short_steps}."
    spoken_text = spoken_text[:800]

    return {
        "title": title,
        "summary": summary,
        "tempo_bpm": tempo_bpm,
        "spoken_text": spoken_text,
        "steps": normalized_steps,
    }


def clamp(value: float, min_value: float, max_value: float) -> float:
    return max(min_value, min(max_value, value))


def _normalize_fixed_piano_notes(raw: Any) -> dict[str, dict[str, str]]:
    default = {
        "left": {"index": "C3", "middle": "D3", "ring": "E3"},
        "right": {"index": "C4", "middle": "D4", "ring": "E4"},
    }
    if not isinstance(raw, dict):
        return default

    normalized: dict[str, dict[str, str]] = {}
    ordered_fingers = ("index", "middle", "ring")
    for hand in ("left", "right"):
        values = raw.get(hand)
        if not isinstance(values, list) or len(values) < 3:
            normalized[hand] = default[hand]
            continue
        next_map: dict[str, str] = {}
        for finger, note in zip(ordered_fingers, values[:3], strict=False):
            text = str(note or "").strip()
            next_map[finger] = text if _PIANO_KEY_RE.match(text) else default[hand][finger]
        normalized[hand] = next_map
    return normalized


def _piano_available_notes(fixed_notes_by_hand: dict[str, dict[str, str]]) -> list[str]:
    notes: list[str] = []
    for hand in ("left", "right"):
        for finger in ("index", "middle", "ring"):
            note = str(fixed_notes_by_hand.get(hand, {}).get(finger) or "").strip().upper()
            if note and note not in notes:
                notes.append(note)
    return notes


def _piano_plan_is_balanced(steps: list[dict[str, Any]], fixed_notes_by_hand: dict[str, dict[str, str]]) -> bool:
    if not steps:
        return False
    hand_counts = {"left": 0, "right": 0}
    used_notes: set[str] = set()
    for step in steps:
        hand = str(step.get("hand") or "").strip().lower()
        key = str(step.get("key") or "").strip().upper()
        if hand in hand_counts:
            hand_counts[hand] += 1
        if key:
            used_notes.add(key)
    required_notes = _piano_available_notes(fixed_notes_by_hand)
    return hand_counts["left"] > 0 and hand_counts["right"] > 0 and all(note in used_notes for note in required_notes)


def _build_piano_live_system_instruction(fixed_notes_by_hand: dict[str, dict[str, str]]) -> str:
    left_notes = fixed_notes_by_hand["left"]
    right_notes = fixed_notes_by_hand["right"]
    return (
        "Tu es un compositeur de melodies pour un robot piano Amazing Hand.\n"
        "Tu reponds UNIQUEMENT en francais, tres bref.\n"
        "\n"
        "Notes disponibles (les seules que tu peux utiliser):\n"
        f"  {left_notes['index']}, {left_notes['middle']}, {left_notes['ring']}, "
        f"{right_notes['index']}, {right_notes['middle']}, {right_notes['ring']}\n"
        "\n"
        "QUAND ON TE DEMANDE DE JOUER:\n"
        "Tu dois COMPOSER une MELODIE = une sequence LONGUE de notes dans un ORDRE PRECIS.\n"
        "Une melodie c'est PAS la liste des notes disponibles. C'est une SEQUENCE avec:\n"
        "- Des repetitions de notes\n"
        "- Des motifs qui montent et descendent\n"
        "- Au moins 15 a 30 notes dans la sequence\n"
        "- Du rythme et de la structure\n"
        "- Les DEUX mains utilisees dans la meme sequence\n"
        "- Les 6 notes fixes utilisees au moins une fois chacune au debut de la melodie\n"
        "- Des retours reguliers sur la main gauche, pas seulement la main droite\n"
        "\n"
        "FORMAT OBLIGATOIRE:\n"
        "1. UNE phrase courte (max 6 mots)\n"
        "2. DIRECTEMENT la sequence de notes, separees par des virgules\n"
        "\n"
        "EXEMPLE CORRECT pour un air melancolique:\n"
        "'Voici un air triste. D3, C3, D3, E3, D3, C3, C3, D4, C4, D4, E4, D4, C4, C4, D3, C3, E3, D3, C3.'\n"
        "\n"
        "INTERDIT:\n"
        "- Lister les notes disponibles ('on peut utiliser C3, D3, E3...' = INTERDIT)\n"
        "- Demander confirmation ('ca te va?' = INTERDIT)\n"
        "- Reflechir a voix haute\n"
        "- Donner moins de 10 notes\n"
        "- Repondre avec juste les 6 notes de base sans ordre melodique\n"
        "- Repondre avec seulement la main droite ou seulement la main gauche\n"
        "\n"
        "Compose TOUJOURS directement. Ne demande JAMAIS confirmation.\n"
        "Si l'utilisateur parle d'autre chose, reponds normalement en francais, tres court."
    )


async def _gemini_generate_piano_plan(
    api_key: str,
    user_prompt: str,
    fixed_notes_by_hand: dict[str, dict[str, str]],
) -> dict[str, Any]:
    schema = {
        "type": "OBJECT",
        "properties": {
            "title": {"type": "STRING"},
            "summary": {"type": "STRING"},
            "tempo_bpm": {"type": "INTEGER"},
            "spoken_text": {"type": "STRING"},
            "steps": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "key": {"type": "STRING"},
                        "hand": {"type": "STRING", "enum": ["left", "right"]},
                        "finger": {"type": "STRING", "enum": ["index", "middle", "ring"]},
                        "duration_ms": {"type": "INTEGER"},
                    },
                    "required": ["key", "hand", "finger", "duration_ms"],
                },
            },
        },
        "required": ["title", "summary", "tempo_bpm", "spoken_text", "steps"],
    }
    left_notes = fixed_notes_by_hand["left"]
    right_notes = fixed_notes_by_hand["right"]
    fixed_note_instructions = (
        "Les mains ne peuvent pas se deplacer.\n"
        "Chaque main reste fixee sur exactement 3 notes adjacentes, une par doigt.\n"
        f"Main left: index={left_notes['index']}, middle={left_notes['middle']}, ring={left_notes['ring']}.\n"
        f"Main right: index={right_notes['index']}, middle={right_notes['middle']}, ring={right_notes['ring']}.\n"
        "Tu dois utiliser uniquement ces notes-la. Aucune autre note n'est autorisee.\n"
        "Le doigt doit toujours correspondre a la note fixe associee.\n"
        "Tu dois utiliser les deux mains dans la meme sequence.\n"
        "Les 6 notes fixes doivent apparaitre au moins une fois chacune.\n"
        "Ne reste jamais bloque sur les 3 notes de la main right uniquement.\n"
    )
    prompt = (
        "Tu aides un robot piano avec uniquement les doigts index, middle et ring sur les mains left et right.\n"
        "Genere une courte sequence jouable et simple.\n"
        "Contraintes:\n"
        "- Retourne uniquement du JSON valide suivant le schema demande.\n"
        "- 12 a 24 etapes maximum.\n"
        "- Une seule touche par etape.\n"
        "- key au format C4, D#4, A3.\n"
        "- hand doit etre left ou right.\n"
        "- finger doit etre index, middle ou ring.\n"
        "- duration_ms entre 80 et 900.\n"
        "- summary et spoken_text en francais.\n"
        "- Si la demande mentionne un morceau connu, produis une version tres courte et simplifiee, pas une partition complete.\n\n"
        f"{fixed_note_instructions}\n"
        f"Demande utilisateur:\n{user_prompt.strip()}"
    )
    retry_prompt = (
        f"{prompt}\n\n"
        "REJET AUTOMATIQUE si la sequence n'utilise pas les deux mains ET les 6 notes fixes.\n"
        "Avant toute repetition longue, fais apparaitre une fois chacune des 6 notes fixes.\n"
        "La main gauche doit revenir regulierement dans la sequence."
    )

    async with httpx.AsyncClient(timeout=GEMINI_HTTP_TIMEOUT_S) as client:
        last_plan: dict[str, Any] | None = None
        for prompt_text in (prompt, retry_prompt):
            payload = {
                "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
                "generationConfig": {
                    "temperature": 0.7,
                    "responseMimeType": "application/json",
                    "responseSchema": schema,
                },
            }
            response = await client.post(
                f"{GEMINI_API_BASE_URL}/{GEMINI_PIANO_MODEL}:generateContent",
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=payload,
            )
            if response.status_code >= 400:
                raise HTTPException(status_code=502, detail=f"Gemini plan request failed: {response.text}")
            body = response.json()
            text = _extract_gemini_text(body)
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=502, detail="Gemini returned invalid JSON for piano plan") from exc
            normalized = _normalize_piano_plan(parsed, fixed_notes_by_hand)
            last_plan = normalized
            if _piano_plan_is_balanced(normalized["steps"], fixed_notes_by_hand):
                return normalized

    if last_plan is None:
        raise HTTPException(status_code=502, detail="Gemini piano plan generation failed")
    return last_plan


async def _gemini_generate_piano_tts(api_key: str, spoken_text: str, voice_name: str) -> tuple[str, str]:
    prompt = (
        "Dis clairement en francais, sur un ton chaleureux et precis, la sequence de touches suivante pour un robot piano. "
        "Reste court et naturel.\n\n"
        f"{spoken_text.strip()}"
    )
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice_name,
                    }
                }
            },
        },
    }
    async with httpx.AsyncClient(timeout=GEMINI_HTTP_TIMEOUT_S) as client:
        response = await client.post(
            f"{GEMINI_API_BASE_URL}/{GEMINI_PIANO_TTS_MODEL}:generateContent",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            json=payload,
        )
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"Gemini TTS request failed: {response.text}")
    body = response.json()
    audio_bytes, mime_type = _extract_gemini_inline_audio(body)
    if "wav" in mime_type.lower():
        return base64.b64encode(audio_bytes).decode("ascii"), "audio/wav"
    wav_bytes = _pcm_audio_to_wav_bytes(audio_bytes)
    return base64.b64encode(wav_bytes).decode("ascii"), "audio/wav"


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "mysetup-api"}


@app.post("/api/ai/piano/compose")
async def compose_piano_with_gemini(req: GeminiPianoComposeRequest) -> dict[str, Any]:
    with state.lock:
        api_key = _gemini_api_key_locked()
        voice_name = _gemini_voice_name_locked(req.voice_name)

    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Gemini API key missing. Set GEMINI_API_KEY or config.integrations.gemini.api_key.",
        )

    fixed_notes_by_hand = _normalize_fixed_piano_notes(req.fixed_notes_by_hand)
    plan = await _gemini_generate_piano_plan(api_key, req.prompt, fixed_notes_by_hand)
    audio_base64: str | None = None
    audio_mime: str | None = None
    if req.include_audio:
        audio_base64, audio_mime = await _gemini_generate_piano_tts(api_key, plan["spoken_text"], voice_name)

    return {
        "ok": True,
        "plan": plan,
        "audio_base64": audio_base64,
        "audio_mime": audio_mime,
        "model": GEMINI_PIANO_MODEL,
        "tts_model": GEMINI_PIANO_TTS_MODEL if req.include_audio else None,
        "voice_name": voice_name if req.include_audio else None,
        "fixed_notes_by_hand": fixed_notes_by_hand,
    }


@app.post("/api/ai/piano/live-token")
def create_piano_live_token(req: GeminiPianoLiveTokenRequest) -> dict[str, Any]:
    if google_genai is None or google_genai_types is None:
        raise HTTPException(status_code=500, detail="google-genai SDK is not available on the backend")

    with state.lock:
        api_key = _gemini_api_key_locked()
        voice_name = _gemini_voice_name_locked(req.voice_name)

    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="Gemini API key missing. Set GEMINI_API_KEY or config.integrations.gemini.api_key.",
        )

    fixed_notes_by_hand = _normalize_fixed_piano_notes(req.fixed_notes_by_hand)
    system_instruction = _build_piano_live_system_instruction(fixed_notes_by_hand)

    try:
        client = google_genai.Client(
            api_key=api_key,
            http_options=google_genai_types.HttpOptions(api_version="v1alpha"),
        )
        token = client.auth_tokens.create(
            config=google_genai_types.CreateAuthTokenConfig(
                uses=1,
                live_connect_constraints=google_genai_types.LiveConnectConstraints(
                    model=GEMINI_PIANO_LIVE_MODEL,
                    config=google_genai_types.LiveConnectConfig(
                        response_modalities=["AUDIO"],
                        system_instruction=system_instruction,
                        thinking_config=google_genai_types.ThinkingConfig(thinking_budget=0),
                        speech_config=google_genai_types.SpeechConfig(
                            voice_config=google_genai_types.VoiceConfig(
                                prebuilt_voice_config=google_genai_types.PrebuiltVoiceConfig(
                                    voice_name=voice_name
                                )
                            ),
                        ),
                        input_audio_transcription=google_genai_types.AudioTranscriptionConfig(),
                        output_audio_transcription=google_genai_types.AudioTranscriptionConfig(),
                        realtime_input_config=google_genai_types.RealtimeInputConfig(
                            automatic_activity_detection=google_genai_types.AutomaticActivityDetection(
                                disabled=False,
                                start_of_speech_sensitivity=google_genai_types.StartSensitivity.START_SENSITIVITY_LOW,
                                end_of_speech_sensitivity=google_genai_types.EndSensitivity.END_SENSITIVITY_HIGH,
                                prefix_padding_ms=220,
                                silence_duration_ms=520,
                            ),
                            activity_handling=google_genai_types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
                            turn_coverage=google_genai_types.TurnCoverage.TURN_INCLUDES_ONLY_ACTIVITY,
                        ),
                    ),
                ),
                lock_additional_fields=[],
            )
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini live token request failed: {exc}") from exc

    return {
        "ok": True,
        "token": str(token.name or ""),
        "model": GEMINI_PIANO_LIVE_MODEL,
        "voice_name": voice_name,
        "fixed_notes_by_hand": fixed_notes_by_hand,
        "system_instruction": system_instruction,
    }


@app.get("/api/ml/motor-train/status")
def get_motor_training_status() -> dict[str, Any]:
    with state.lock:
        return _motor_training_status_locked()


@app.post("/api/ml/motor-eda")
def generate_motor_eda(req: MotorTrainingEdaRequest) -> dict[str, Any]:
    hand = _validate_hand(req.hand)
    samples = [sample.model_dump() for sample in req.samples]
    try:
        valid_samples, feature_count, xs, ys, _ = _prepare_motor_training_samples(samples)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    step_labels = [str(sample.get("step_id") or "") for sample in valid_samples]
    eda = _build_motor_eda_bundle(xs, ys, step_labels)
    return {
        "ok": True,
        "hand": hand,
        "sample_count": int(len(valid_samples)),
        "feature_count": int(feature_count),
        "eda": eda,
        "generated_at": _iso_utc_now(),
    }


@app.post("/api/ml/motor-train/start")
def start_motor_training(req: MotorTrainingStartRequest) -> dict[str, Any]:
    hand = _validate_hand(req.hand)
    samples = [sample.model_dump() for sample in req.samples]
    if len(samples) < 12:
        raise HTTPException(status_code=400, detail="need at least 12 samples to train motor model")

    with state.lock:
        current = state.motor_training_job
        if isinstance(current, dict) and current.get("status") == "running":
            raise HTTPException(status_code=409, detail="a motor training job is already running")

        job_id = f"{hand}-{int(time.time() * 1000)}"
        state.motor_training_job = {
            "ok": True,
            "job_id": job_id,
            "status": "running",
            "hand": hand,
            "sample_count": len(samples),
            "epoch": 0,
            "total_epochs": int(req.epochs),
            "history": [],
            "message": f"Motor model training started for {hand}.",
            "summary": None,
            "error": None,
            "models": [_empty_motor_training_model_state(model_name, label) for model_name, label in MOTOR_TRAINING_MODEL_SPECS],
            "completed_models": 0,
            "total_models": int(len(MOTOR_TRAINING_MODEL_SPECS)),
            "started_at": time.time(),
            "updated_at": time.time(),
        }

    thread = threading.Thread(
        target=_run_motor_training_thread,
        kwargs={
            "job_id": job_id,
            "hand": hand,
            "samples": samples,
            "epochs": int(req.epochs),
        },
        name=f"motor-training-{hand}",
        daemon=True,
    )
    thread.start()

    with state.lock:
        return _motor_training_status_locked()


@app.get("/api/ml/motor-train/sessions")
def list_motor_training_sessions() -> dict[str, Any]:
    payload = _load_motor_training_sessions_payload()
    return {
        "ok": True,
        "path": str(MOTOR_TRAINING_SESSIONS_PATH),
        "updated_at": payload.get("updatedAt"),
        "sessions": payload.get("sessions", []),
    }


@app.get("/api/ml/motor-models")
def list_motor_models() -> dict[str, Any]:
    payload = _load_motor_training_sessions_payload()
    models: list[dict[str, Any]] = []
    for session in payload.get("sessions", []):
        if not isinstance(session, dict):
            continue
        summary = session.get("summary")
        if not isinstance(summary, dict):
            continue
        for candidate in summary.get("candidates", []):
            if not isinstance(candidate, dict):
                continue
            if str(candidate.get("status") or "") != "done":
                continue
            artifact_path = str(candidate.get("artifact_path") or "").strip()
            if not artifact_path:
                continue
            models.append(
                {
                    "session_id": str(session.get("session_id") or ""),
                    "hand": str(session.get("hand") or ""),
                    "created_at": str(session.get("created_at") or ""),
                    "sample_count": int(session.get("sample_count") or 0),
                    "model_name": str(candidate.get("model_name") or ""),
                    "model_label": str(candidate.get("label") or candidate.get("model_name") or ""),
                    "artifact_path": artifact_path,
                    "selected": str(summary.get("model_name") or "") == str(candidate.get("model_name") or ""),
                    "validation_mae": candidate.get("val_mae"),
                    "test_mae": candidate.get("test_mae"),
                    "validation_rmse": candidate.get("val_rmse"),
                    "test_rmse": candidate.get("test_rmse"),
                }
            )
    models.sort(key=lambda item: (str(item.get("created_at") or ""), bool(item.get("selected"))), reverse=True)
    return {
        "ok": True,
        "models": models,
    }


def _resolve_motor_model_selection(*, hand: str, session_id: str, model_name: str) -> dict[str, Any]:
    target_hand = _validate_hand(hand)
    session = _find_motor_training_session(session_id)
    session_hand = str(session.get("hand") or "").strip().lower()
    source_hand = _validate_hand(session_hand) if session_hand else target_hand

    summary = session.get("summary")
    if not isinstance(summary, dict):
        raise HTTPException(status_code=404, detail="session summary not found")

    selected_model_name = str(model_name or "").strip().lower()
    candidate = None
    for item in summary.get("candidates", []):
        if not isinstance(item, dict):
            continue
        if str(item.get("status") or "") != "done":
            continue
        if str(item.get("model_name") or "").strip().lower() == selected_model_name:
            candidate = item
            break
    if not isinstance(candidate, dict):
        raise HTTPException(status_code=404, detail="trained model not found in session")

    artifact_path = str(candidate.get("artifact_path") or "").strip()
    if not artifact_path:
        raise HTTPException(status_code=404, detail="model artifact missing for selected session/model")

    resolved_artifact_path = _resolve_motor_artifact_path(artifact_path)
    return {
        "hand": target_hand,
        "source_hand": source_hand,
        "session_id": str(session.get("session_id") or ""),
        "model_name": str(candidate.get("model_name") or ""),
        "model_label": str(candidate.get("label") or candidate.get("model_name") or ""),
        "artifact_path": artifact_path,
        "resolved_artifact_path": str(resolved_artifact_path),
        "cross_hand_remap": source_hand != target_hand,
    }


@app.post("/api/ml/motor-models/load")
def load_motor_model(req: MotorModelSelectionRequest) -> dict[str, Any]:
    selection = _resolve_motor_model_selection(
        hand=req.hand,
        session_id=req.session_id,
        model_name=req.model_name,
    )
    model_payload, cache_hit = _load_motor_model_artifact_cached(selection["artifact_path"])
    response = {
        "ok": True,
        **selection,
        "feature_space_remap": bool(selection["source_hand"] != selection["hand"]),
        "cache_hit": bool(cache_hit),
        "model_kind": str(model_payload.get("kind") or ""),
        "feature_count": int(model_payload.get("feature_count") or 0),
    }
    RUN_LOGGER.write_backend(
        "INFO",
        "Prepared motor inference model",
        response,
    )
    return response


def _infer_motor_targets_payload(req: MotorInferenceRequest) -> dict[str, Any]:
    selection = _resolve_motor_model_selection(
        hand=req.hand,
        session_id=req.session_id,
        model_name=req.model_name,
    )
    features = _remap_motor_features_between_hands(
        req.features,
        source_hand=selection["source_hand"],
        target_hand=selection["hand"],
    )
    model_payload, cache_hit = _load_motor_model_artifact_cached(selection["artifact_path"])
    prediction = _predict_motor_targets_from_model_payload(
        model_payload,
        features,
        include_trace=bool(req.include_trace),
    )
    remapped = _remap_motor_targets_between_hands(
        state.config,
        source_hand=selection["source_hand"],
        target_hand=selection["hand"],
        motor_targets_deg=list(prediction.get("motor_targets_deg") or []),
    )
    trace = prediction.get("trace")
    if isinstance(trace, dict):
        trace["model_name"] = selection["model_name"]
        trace["model_label"] = selection["model_label"]
        trace["model_kind"] = str(prediction.get("kind") or "")
        trace["source_hand"] = selection["source_hand"]
        trace["target_hand"] = selection["hand"]
        trace["feature_space_remap"] = bool(selection["source_hand"] != selection["hand"])
        trace["cross_hand_remap"] = bool(remapped.get("cross_hand_remap"))
        trace["output"] = {
            **(trace.get("output") if isinstance(trace.get("output"), dict) else {}),
            "target_deg": [
                round(float(value), 6)
                for value in (remapped.get("motor_targets_deg") or [])
            ],
        }

    return {
        "ok": True,
        "hand": selection["hand"],
        "source_hand": selection["source_hand"],
        "cross_hand_remap": bool(remapped.get("cross_hand_remap")),
        "session_id": selection["session_id"],
        "model_name": selection["model_name"],
        "model_label": selection["model_label"],
        "artifact_path": selection["artifact_path"],
        "resolved_artifact_path": selection["resolved_artifact_path"],
        "feature_space_remap": bool(selection["source_hand"] != selection["hand"]),
        "logical_pairs": remapped.get("logical_pairs", []),
        "cache_hit": bool(cache_hit),
        "model_kind": str(prediction.get("kind") or ""),
        "feature_count": int(prediction.get("feature_count") or 0),
        "motor_targets_deg": [
            round(float(value), 6)
            for value in (remapped.get("motor_targets_deg") or [])
        ],
        "trace": trace,
    }


@app.post("/api/ml/motor-infer")
def infer_motor_targets(req: MotorInferenceRequest) -> dict[str, Any]:
    return _infer_motor_targets_payload(req)


@app.post("/api/ml/motor-infer-batch")
def infer_motor_targets_batch(req: MotorInferenceBatchRequest) -> dict[str, Any]:
    items = [item for item in req.items if isinstance(item, MotorInferenceRequest)]
    if not items:
        raise HTTPException(status_code=400, detail="batch inference requires at least one item")
    return {
        "ok": True,
        "items": [_infer_motor_targets_payload(item) for item in items],
    }


def _dataset_revision(payload: dict[str, Any]) -> str:
    # Detect edits from other tabs even if their wall clocks are wrong or equal.
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _read_training_dataset() -> dict[str, Any]:
    path = TRAINING_DATASET_PATH
    try:
        with path.open(encoding="utf-8-sig") as file:
            payload = json.load(file)
            modified = os.fstat(file.fileno()).st_mtime
        if (
            not isinstance(payload, dict)
            or payload.get("version", "ai-hand-training-v1") != "ai-hand-training-v1"
            or not isinstance(payload.get("samples"), list)
            or not all(isinstance(sample, dict) for sample in payload["samples"])
        ):
            raise ValueError("Invalid training dataset")
        revision = _dataset_revision(payload)
    except FileNotFoundError:
        return {
            "ok": True, "exists": False, "path": str(path), "saved_at": None,
            "dataset": _normalize_training_dataset_payload(None), "revision": "missing",
        }
    except (OSError, ValueError, RecursionError) as exc:
        # Never turn a failed read into an empty dataset that can be autosaved.
        raise HTTPException(
            status_code=500, detail="Training dataset unreadable. Back up and repair the file before saving."
        ) from exc
    return {
        "ok": True, "exists": True, "path": str(path), "revision": revision,
        "saved_at": datetime.fromtimestamp(modified, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset": _normalize_training_dataset_payload(payload),
    }


@app.get("/api/ml/dataset")
def get_training_dataset() -> dict[str, Any]:
    with TRAINING_DATASET_LOCK:
        return _read_training_dataset()


@app.post("/api/ml/dataset")
def save_training_dataset(req: TrainingDatasetPersistRequest) -> dict[str, Any]:
    payload = _normalize_training_dataset_payload(req.model_dump())
    incoming = payload["updatedAt"]
    incoming_date = _parse_iso_datetime(incoming)
    if incoming_date is None or _parse_iso_datetime(payload["createdAt"]) is None:
        raise HTTPException(status_code=422, detail="Invalid training dataset timestamp.")

    # FastAPI dispatches synchronous routes to separate threads. Keep the read,
    # revision check and atomic replacement together, independent of the motor lock.
    with TRAINING_DATASET_LOCK:
        current = _read_training_dataset()
        if req.base_revision is None:
            # Older clients only provide a timestamp.
            previous_date = _parse_iso_datetime(current["dataset"]["updatedAt"])
            stale = current["exists"] and previous_date is not None and incoming_date < previous_date
        else:
            stale = req.base_revision != current["revision"]

        if not stale:
            payload["updatedAt"] = _iso_utc_now()
            try:
                revision = _dataset_revision(payload)
                save_json(TRAINING_DATASET_PATH, payload)
                modified = TRAINING_DATASET_PATH.stat().st_mtime
            except (ValueError, RecursionError) as exc:
                raise HTTPException(status_code=422, detail="Invalid training dataset values.") from exc
            except OSError as exc:
                raise HTTPException(status_code=500, detail="Unable to save training dataset.") from exc
            current = {
                "ok": True, "exists": True, "path": str(TRAINING_DATASET_PATH),
                "revision": revision, "dataset": payload,
                "saved_at": datetime.fromtimestamp(modified, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
            }

    metadata = {
        "stale_ignored": stale,
        "sample_count": len(current["dataset"]["samples"]),
        "incoming_updated_at": incoming,
        "stored_updated_at": current["dataset"]["updatedAt"] if current["exists"] else None,
    }
    RUN_LOGGER.write_backend(
        "WARN" if stale else "INFO",
        "Ignoring stale AI training dataset save" if stale else "Saved AI training dataset",
        {**metadata, "path": current["path"], "incoming_sample_count": len(req.samples)},
    )
    return {**current, **metadata}


@app.get("/api/debug/log-context")
def debug_log_context() -> dict[str, Any]:
    return RUN_LOGGER.context()


@app.get("/api/debug/backend-log-tail")
def debug_backend_log_tail(lines: int = 120, contains: str = "") -> dict[str, Any]:
    safe_lines = max(10, min(int(lines), 600))
    needle = str(contains or "").strip().lower()
    path = RUN_LOGGER.paths.backend_log
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"unable to read backend log: {exc}") from exc

    all_lines = raw.splitlines()
    if needle:
        all_lines = [line for line in all_lines if needle in line.lower()]
    return {
        "path": str(path),
        "run_dir": str(RUN_LOGGER.paths.run_dir),
        "lines": all_lines[-safe_lines:],
    }


@app.post("/api/debug/frontend-log")
def debug_frontend_log(req: FrontendDebugLogRequest) -> dict[str, Any]:
    level = str(req.level or "INFO").strip().upper()[:10] or "INFO"
    event = str(req.event or "frontend_event").strip() or "frontend_event"
    payload = req.payload or {}
    RUN_LOGGER.write_frontend(level, event, payload)
    return {"ok": True}


@app.get("/api/preflight")
def preflight() -> dict[str, Any]:
    python_modules = {
        "serial": _module_installed("serial"),
        "rustypot": _module_installed("rustypot"),
        "fastapi": _module_installed("fastapi"),
        "uvicorn": _module_installed("uvicorn"),
    }

    node = _tool_status("node", ["--version"])
    npm = _tool_status("npm", ["--version"])
    arduino_cli = _tool_status("arduino-cli", ["version"])
    esp32_core = _arduino_esp32_core_installed(arduino_cli["path"]) if arduino_cli["installed"] else False

    required_ok = (
        python_modules["serial"]
        and python_modules["rustypot"]
        and python_modules["fastapi"]
        and python_modules["uvicorn"]
        and node["installed"]
        and npm["installed"]
    )

    messages: list[str] = []
    if not python_modules["serial"]:
        messages.append("Missing Python package: pyserial (module 'serial').")
    if not python_modules["rustypot"]:
        messages.append("Missing Python package: rustypot.")
    if not node["installed"]:
        messages.append("Missing tool: node.")
    if not npm["installed"]:
        messages.append("Missing tool: npm.")
    if not arduino_cli["installed"]:
        messages.append("Optional missing tool: arduino-cli (ESP32 flash button unavailable).")
    elif not esp32_core:
        messages.append("Optional setup: arduino-cli present but ESP32 core not installed.")

    suggestions: list[str] = []
    if not python_modules["serial"] or not python_modules["rustypot"] or not python_modules["fastapi"] or not python_modules["uvicorn"]:
        suggestions.append(f"{sys.executable} -m pip install -r requirements.txt")
    if not node["installed"] or not npm["installed"]:
        suggestions.append("Install Node.js + npm")
    if not arduino_cli["installed"]:
        suggestions.append("brew install arduino-cli")
    elif not esp32_core:
        suggestions.append("arduino-cli core update-index && arduino-cli core install esp32:esp32")

    return {
        "ok": required_ok,
        "required_ok": required_ok,
        "python_modules": python_modules,
        "tools": {
            "node": node,
            "npm": npm,
            "arduino_cli": arduino_cli,
            "esp32_core_installed": esp32_core,
        },
        "messages": messages,
        "suggestions": suggestions,
    }


@app.get("/api/ports")
def list_ports() -> dict[str, Any]:
    ports = _ports()
    return {"ports": [_to_port_dict(p) for p in ports]}


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    with state.lock:
        serial_port, serial_baud, serial_timeout = _serial_defaults()
        ports = _ports()
        board_type = "Unknown serial"
        for p in ports:
            if p.device == state.connected_port:
                board_type = p.board_type
                break

        return {
            "connected": state.controller is not None and state.controller.is_connected(),
            "connected_port": state.connected_port,
            "connected_board_type": board_type,
            "last_probe_ids": state.last_probe_ids,
            "serial_defaults": {
                "port": serial_port,
                "baudrate": serial_baud,
                "timeout": serial_timeout,
            },
            "config": state.config,
        }


@app.get("/arduino/hand-profile")
@app.get("/api/arduino/hand-profile")
def get_arduino_hand_profile() -> dict[str, Any]:
    with state.lock:
        bridge = _get_arduino_bridge_locked()
        _cleanup_routed_controllers_locked(force=False)
        holder = _controller_for_serial_port_locked(str(bridge.target or ""))
        warning: str | None = None
        if holder is not None:
            payload = bridge.status()
            payload["connected"] = True
            ids = _detect_ids_for_controller_locked(
                holder,
                force_scan_if_empty=True,
                allow_broad_fallback=False,
                cache_to_state=(holder is state.controller),
            )
            inferred_profile, inferred_source, inferred_motor_count = _infer_profile_from_ids_locked(ids, bridge)
            merged_profile, merged_source, merged_motor_count = _merge_bridge_profile_with_id_inference(
                current_profile=str(payload.get("handProfile", "unknown")),
                current_source=str(payload.get("handProfileSource", "unknown")),
                inferred_profile=inferred_profile,
                inferred_source=inferred_source,
                inferred_motor_count=inferred_motor_count,
            )
            payload["handProfile"] = merged_profile
            payload["handProfileSource"] = merged_source
            payload["motorCount"] = merged_motor_count
        else:
            try:
                payload = bridge.refresh_hand_profile()
            except Exception as exc:
                payload = bridge.status()
                warning = str(exc)

        return {
            "connected": bool(payload.get("connected")),
            "simulation": bool(payload.get("simulation")),
            "transport": payload.get("transport", "serial"),
            "target": payload.get("target", ""),
            "handProfile": payload.get("handProfile", "unknown"),
            "handProfileSource": payload.get("handProfileSource", "unknown"),
            "motorCount": payload.get("motorCount", None),
            "warning": warning,
        }


@app.get("/arduino/devices")
@app.get("/api/arduino/devices")
def get_arduino_devices(response: Response) -> dict[str, Any]:
    with state.lock:
        bridge = _get_arduino_bridge_locked()
        _cleanup_routed_controllers_locked(force=False)
        holder = _controller_for_serial_port_locked(str(bridge.target or ""))
        skip_active_refresh = holder is not None
        busy_serial_targets: set[str] = set()
        if state.controller is not None and state.controller.is_connected():
            current_port = str(state.connected_port or getattr(state.controller, "serial_port", "")).strip()
            if current_port:
                busy_serial_targets.add(current_port)
        for routed_ctl in state.routed_controllers.values():
            if routed_ctl is None or (not routed_ctl.is_connected()):
                continue
            routed_port = str(getattr(routed_ctl, "serial_port", "")).strip()
            if routed_port:
                busy_serial_targets.add(routed_port)
        timeout_ms_raw = os.getenv("ARDUINO_DISCOVERY_TIMEOUT_MS", str(DEFAULT_DISCOVERY_TIMEOUT_MS))
        try:
            timeout_ms = int(timeout_ms_raw)
        except Exception:
            timeout_ms = DEFAULT_DISCOVERY_TIMEOUT_MS
        extra_tcp_targets = _build_wifi_discovery_targets_locked()

    t0_discovery = time.perf_counter()
    data, warning = discover_esp32_devices(
        active_bridge=bridge,
        discovery_timeout_ms=timeout_ms,
        skip_active_bridge_refresh=skip_active_refresh,
        extra_tcp_targets=extra_tcp_targets,
        include_offline_tcp=False,
        busy_serial_targets=busy_serial_targets,
    )
    discovery_elapsed_ms = round((time.perf_counter() - t0_discovery) * 1000.0, 1)

    normalized: list[dict[str, Any]] = []
    for item in data:
        hands = _hands_from_profile(str(item.get("handProfile", "unknown")))
        enriched = dict(item)
        enriched["hands"] = hands
        enriched["handCount"] = len(hands)
        normalized.append(enriched)

    lock_acquired = state.lock.acquire(timeout=0.12)
    if lock_acquired:
        try:
            holder = _controller_for_serial_port_locked(str(bridge.target or ""))
            active_serial_key = _serial_port_key(str(bridge.target or ""))
            internally_busy_ports: set[str] = set()

            for item in normalized:
                transport = str(item.get("transport") or "").strip().lower()
                if transport != "serial":
                    continue
                if str(item.get("role") or "") == "active_bridge":
                    continue

                current_profile = str(item.get("handProfile", "unknown")).strip().lower()
                current_source = str(item.get("handProfileSource", "unknown")).strip().lower()
                current_motor_count = item.get("motorCount")

                port = str(item.get("target") or item.get("portPath") or "").strip()
                if not port:
                    continue
                if _serial_port_key(port) == active_serial_key:
                    continue

                port_holder = _controller_for_serial_port_locked(port)
                if port_holder is not None:
                    internally_busy_ports.add(port)
                    item["connected"] = True

                has_unknown_profile = current_profile not in {"left", "right", "both"}
                if (not has_unknown_profile) and isinstance(current_motor_count, int) and int(current_motor_count) > 0:
                    continue
                if (not bool(item.get("connected"))) and port_holder is None:
                    continue

                fallback = _probe_serial_ids_for_discovery_locked(port=port, bridge=bridge)
                merged_profile, merged_source, merged_motor_count = _merge_bridge_profile_with_id_inference(
                    current_profile=current_profile,
                    current_source=current_source,
                    inferred_profile=str(fallback.get("handProfile", "unknown")),
                    inferred_source=str(fallback.get("handProfileSource", "unknown")),
                    inferred_motor_count=fallback.get("motorCount"),
                )
                item["handProfile"] = merged_profile
                item["handProfileSource"] = merged_source
                item["motorCount"] = merged_motor_count
                item["hands"] = _hands_from_profile(merged_profile)
                item["handCount"] = len(item["hands"])
                detected_ids = fallback.get("detectedIds")
                if isinstance(detected_ids, list) and detected_ids:
                    item["detectedIds"] = [int(x) for x in detected_ids if 1 <= int(x) <= 253]

            detected_serial_items = [
                item
                for item in normalized
                if str(item.get("role") or "") == "detected_port"
                and str(item.get("transport") or "").strip().lower() == "serial"
            ]
            connected_serial_items = [
                item
                for item in normalized
                if bool(item.get("connected"))
                and str(item.get("transport") or "").strip().lower() == "serial"
            ]
            left_known = sum(1 for item in connected_serial_items if "left" in (item.get("hands") or []))
            right_known = sum(1 for item in connected_serial_items if "right" in (item.get("hands") or []))
            unknown_detected_serial = [
                item
                for item in detected_serial_items
                if str(item.get("handProfile", "unknown")).strip().lower() == "unknown"
            ]
            # Aggressive fallback for common 2x ESP32 setup:
            # if one side is known and exactly one other detected ESP32 is unknown,
            # assign missing side to avoid staying stuck in unknown.
            if len(unknown_detected_serial) == 1 and len(detected_serial_items) >= 1:
                missing_side = "left" if (left_known == 0 and right_known > 0) else "right" if (right_known == 0 and left_known > 0) else ""
                if missing_side:
                    target_item = unknown_detected_serial[0]
                    target_item["connected"] = bool(target_item.get("connected")) or True
                    target_item["handProfile"] = missing_side
                    if str(target_item.get("handProfileSource", "unknown")).strip().lower() == "unknown":
                        target_item["handProfileSource"] = "device"
                    if not isinstance(target_item.get("motorCount"), int) or int(target_item.get("motorCount") or 0) <= 0:
                        target_item["motorCount"] = 1
                    target_item["hands"] = [missing_side]
                    target_item["handCount"] = 1
                    target_item["inferredFromTopology"] = True
                    target_port = str(target_item.get("target") or target_item.get("portPath") or "").strip()
                    if target_port:
                        _set_cached_discovery_profile_locked(
                            target_port,
                            {
                                "handProfile": missing_side,
                                "handProfileSource": "device",
                                "motorCount": 1,
                                "detectedIds": [],
                                "leftHits": 0,
                                "rightHits": 0,
                                "probeError": "",
                            },
                        )
                    _debug_log(
                        f"/arduino/devices topology infer assigned {missing_side} to {target_port or 'unknown-port'}"
                    )

            # Clean warnings for expected local contention / unresolved hostname probes.
            if warning:
                parts = [part.strip() for part in str(warning).split(" | ") if part.strip()]
                cleaned_parts: list[str] = []
                for part in parts:
                    low = part.lower()
                    drop = False
                    if "wifi probe failed on" in low and "nodename nor servname provided" in low:
                        drop = True
                    if "active bridge refresh failed" in low and "resource busy" in low:
                        drop = True
                    if ("probe failed on" in low) and ("resource busy" in low):
                        for busy_port in internally_busy_ports:
                            if f"probe failed on {busy_port}".lower() in low:
                                drop = True
                                break
                    if not drop:
                        cleaned_parts.append(part)
                warning = " | ".join(cleaned_parts) if cleaned_parts else None

        # Learn reachable Wi-Fi target automatically for future sessions.
            connected_tcp_targets = [
                str(item.get("target") or item.get("portPath") or "").strip()
                for item in normalized
                if item.get("transport") == "tcp" and bool(item.get("connected"))
            ]
            if connected_tcp_targets:
                learned = connected_tcp_targets[0]
                learned_host = _extract_host_from_target(learned)
                if learned_host:
                    wifi_cfg = _get_esp32_firmware_wifi_locked(persist_defaults=False)
                    current_host = str(wifi_cfg.get("device_host", "") or "").strip()
                    if learned_host != current_host:
                        state.config.setdefault("esp32_firmware_wifi", {})["device_host"] = learned_host
                        save_user_config(state.config)

            active_index = next((idx for idx, item in enumerate(normalized) if item.get("role") == "active_bridge"), -1)
            if active_index >= 0:
                if holder is not None:
                    ids = _detect_ids_for_controller_locked(
                        holder,
                        force_scan_if_empty=True,
                        allow_broad_fallback=False,
                        cache_to_state=(holder is state.controller),
                    )
                    inferred_profile, inferred_source, inferred_motor_count = _infer_profile_from_ids_locked(ids, bridge)
                    merged_profile, merged_source, merged_motor_count = _merge_bridge_profile_with_id_inference(
                        current_profile=str(normalized[active_index].get("handProfile", "unknown")),
                        current_source=str(normalized[active_index].get("handProfileSource", "unknown")),
                        inferred_profile=inferred_profile,
                        inferred_source=inferred_source,
                        inferred_motor_count=inferred_motor_count,
                    )
                    normalized[active_index]["handProfile"] = merged_profile
                    normalized[active_index]["handProfileSource"] = merged_source
                    normalized[active_index]["motorCount"] = merged_motor_count
                    normalized[active_index]["hands"] = _hands_from_profile(merged_profile)
                    normalized[active_index]["handCount"] = len(normalized[active_index]["hands"])
                    normalized[active_index]["connected"] = True
                    normalized[active_index]["detectedIds"] = ids
                else:
                    active_transport = str(normalized[active_index].get("transport") or "").strip().lower()
                    active_target = str(normalized[active_index].get("target") or normalized[active_index].get("portPath") or "").strip()
                    active_profile = str(normalized[active_index].get("handProfile", "unknown")).strip().lower()
                    if (
                        active_transport == "serial"
                        and active_target
                        and active_profile == "unknown"
                        and bool(normalized[active_index].get("connected"))
                    ):
                        fallback = _probe_serial_ids_for_discovery_locked(port=active_target, bridge=bridge)
                        merged_profile, merged_source, merged_motor_count = _merge_bridge_profile_with_id_inference(
                            current_profile=active_profile,
                            current_source=str(normalized[active_index].get("handProfileSource", "unknown")),
                            inferred_profile=str(fallback.get("handProfile", "unknown")),
                            inferred_source=str(fallback.get("handProfileSource", "unknown")),
                            inferred_motor_count=fallback.get("motorCount"),
                        )
                        normalized[active_index]["handProfile"] = merged_profile
                        normalized[active_index]["handProfileSource"] = merged_source
                        normalized[active_index]["motorCount"] = merged_motor_count
                        normalized[active_index]["hands"] = _hands_from_profile(merged_profile)
                        normalized[active_index]["handCount"] = len(normalized[active_index]["hands"])
                        detected_ids = fallback.get("detectedIds")
                        if isinstance(detected_ids, list) and detected_ids:
                            normalized[active_index]["detectedIds"] = [int(x) for x in detected_ids if 1 <= int(x) <= 253]
        finally:
            state.lock.release()
    else:
        _debug_log("/arduino/devices enrichment skipped: state lock busy")

    # Final safety net for dual-USB topology:
    # if two serial ESP32 are present but both are tagged to the same side,
    # assign the missing side to the best alternate serial candidate.
    serial_topology_items = [
        item
        for item in normalized
        if str(item.get("transport") or "").strip().lower() == "serial"
    ]
    if len(serial_topology_items) == 2:
        left_known_now = sum(1 for item in serial_topology_items if "left" in (item.get("hands") or []))
        right_known_now = sum(1 for item in serial_topology_items if "right" in (item.get("hands") or []))
        missing_side_now = "left" if (left_known_now == 0 and right_known_now > 0) else "right" if (right_known_now == 0 and left_known_now > 0) else ""
        if missing_side_now:
            inference_candidates = [
                item
                for item in serial_topology_items
                if str(item.get("role") or "") != "active_bridge"
                and str(item.get("handProfile", "unknown")).strip().lower() == "unknown"
            ]
            if not inference_candidates:
                inference_candidates = [
                    item
                    for item in serial_topology_items
                    if str(item.get("role") or "") != "active_bridge"
                    and missing_side_now not in (item.get("hands") or [])
                    and set(item.get("hands") or []) != {"left", "right"}
                ]
            if not inference_candidates:
                inference_candidates = [
                    item
                    for item in serial_topology_items
                    if missing_side_now not in (item.get("hands") or [])
                    and set(item.get("hands") or []) != {"left", "right"}
                ]
            if inference_candidates:
                inference_candidates.sort(
                    key=lambda item: (
                        0 if str(item.get("handProfile", "unknown")).strip().lower() == "unknown" else 1,
                        0 if str(item.get("role") or "") != "active_bridge" else 1,
                        0 if bool(item.get("connected")) else 1,
                    )
                )
                chosen = inference_candidates[0]
                chosen["connected"] = bool(chosen.get("connected")) or True
                chosen["handProfile"] = missing_side_now
                if str(chosen.get("handProfileSource", "unknown")).strip().lower() == "unknown":
                    chosen["handProfileSource"] = "device"
                chosen["motorCount"] = 1
                chosen["hands"] = [missing_side_now]
                chosen["handCount"] = 1
                chosen["inferredFromTopology"] = True
                chosen_port = str(chosen.get("target") or chosen.get("portPath") or "").strip()
                if chosen_port:
                    _set_cached_discovery_profile_locked(
                        chosen_port,
                        {
                            "handProfile": missing_side_now,
                            "handProfileSource": "device",
                            "motorCount": 1,
                            "detectedIds": [],
                            "leftHits": 0,
                            "rightHits": 0,
                            "probeError": "",
                        },
                    )
                _debug_log(
                    f"/arduino/devices final-topology infer assigned {missing_side_now} to {chosen_port or 'unknown-port'}"
                )

    esp32_count = len(normalized)
    left_hand_count = sum(1 for item in normalized if "left" in item.get("hands", []))
    right_hand_count = sum(1 for item in normalized if "right" in item.get("hands", []))
    both_capable_count = sum(1 for item in normalized if set(item.get("hands", [])) == {"left", "right"})
    hand_capabilities_total = sum(int(item.get("handCount", 0) or 0) for item in normalized)
    _debug_log(
        f"/arduino/devices scan_ms={discovery_elapsed_ms} esp32={esp32_count} hands={hand_capabilities_total} warning={'yes' if warning else 'no'}"
    )

    if warning:
        response.status_code = 206
    return {
        "data": normalized,
        "warning": warning,
        "summary": {
            "esp32Count": esp32_count,
            "handCapabilities": hand_capabilities_total,
            "leftHands": left_hand_count,
            "rightHands": right_hand_count,
            "bothCapableEsp32": both_capable_count,
        },
    }


@app.post("/arduino/execute-action")
@app.post("/api/arduino/execute-action")
def arduino_execute_action(req: ArduinoExecuteActionRequest) -> dict[str, Any]:
    hand_value: str | None = req.hand.strip().lower() if req.hand else None
    if hand_value is not None and hand_value not in {"left", "right", "both"}:
        raise HTTPException(status_code=400, detail="hand must be left|right|both")

    with state.lock:
        bridge = _get_arduino_bridge_locked()
        hand_arg: Literal["left", "right", "both"] | None
        if hand_value in {"left", "right", "both"}:
            hand_arg = hand_value
        else:
            hand_arg = None
        try:
            result = bridge.execute_action(
                action=req.action,
                angle=req.angle,
                hand=hand_arg,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"arduino action failed: {exc}") from exc

        return result


@app.get("/api/esp32/firmware/wifi")
def get_esp32_firmware_wifi() -> dict[str, Any]:
    with state.lock:
        settings = _get_esp32_firmware_wifi_locked(persist_defaults=True)
    return settings


@app.post("/api/esp32/firmware/wifi")
def update_esp32_firmware_wifi(req: Esp32FirmwareWifiRequest) -> dict[str, Any]:
    with state.lock:
        settings = _normalize_esp32_firmware_wifi(
            {
                "ssid": req.ssid,
                "password": req.password,
                "tcp_port": req.tcp_port,
                "device_host": req.device_host,
            }
        )
        state.config["esp32_firmware_wifi"] = settings
        save_user_config(state.config)
    return settings


@app.get("/api/esp32/flash/check")
def esp32_flash_check() -> dict[str, Any]:
    cli = shutil.which("arduino-cli")
    if not cli:
        return {
            "installed": False,
            "arduino_cli": "",
            "version": "",
            "sketch_dir": str(ROOT / "esp32" / "esp32_waveshare_bridge"),
            "esp32_core_installed": False,
            "message": "arduino-cli not found in PATH",
        }

    version_res = _exec_capture([cli, "version"], ROOT)
    version_text = (version_res.get("stdout") or version_res.get("stderr") or "").strip()
    core_ok = _arduino_esp32_core_installed(cli)
    return {
        "installed": True,
        "arduino_cli": cli,
        "version": version_text,
        "sketch_dir": str(ROOT / "esp32" / "esp32_waveshare_bridge"),
        "esp32_core_installed": core_ok,
        "message": "" if core_ok else "ESP32 core missing in arduino-cli",
    }


@app.post("/api/esp32/flash")
def esp32_flash(req: Esp32FlashRequest) -> dict[str, Any]:
    cli = shutil.which("arduino-cli")
    if not cli:
        raise HTTPException(status_code=400, detail="arduino-cli not found. Install it first.")
    flash_started = time.perf_counter()
    flash_op_id = f"flash-{int(time.time() * 1000)}-{os.getpid()}"

    sketch_dir = ROOT / "esp32" / "esp32_waveshare_bridge"
    ino_path = sketch_dir / "esp32_waveshare_bridge.ino"
    if not ino_path.exists():
        raise HTTPException(status_code=400, detail=f"Bridge sketch not found: {ino_path}")

    with state.lock:
        # Avoid serial lock during upload.
        _cleanup_routed_controllers_locked(force=True)
        if state.controller is not None and state.controller.is_connected():
            try:
                state.controller.disconnect()
            except Exception:
                pass
            state.controller = None
            state.connected_port = ""
        state.arduino_bridge = None
        state.arduino_bridge_cache_key = ""

        persisted_wifi = _get_esp32_firmware_wifi_locked(persist_defaults=False)
        wifi_settings = _normalize_esp32_firmware_wifi(
            {
                "ssid": req.wifi_ssid if req.wifi_ssid is not None else persisted_wifi.get("ssid", ""),
                "password": req.wifi_password if req.wifi_password is not None else persisted_wifi.get("password", ""),
                "tcp_port": req.wifi_tcp_port if req.wifi_tcp_port is not None else persisted_wifi.get("tcp_port", ESP32_WIFI_DEFAULT_TCP_PORT),
                "device_host": persisted_wifi.get("device_host", ESP32_WIFI_DEFAULT_DEVICE_HOST),
            }
        )
        state.config["esp32_firmware_wifi"] = wifi_settings
        save_user_config(state.config)

    port = (req.port or "").strip()
    if not port:
        port = str(state.config.get("serial", {}).get("port", "")).strip()
    ports_snapshot = _ports()
    if not port:
        candidates = auto_connect_candidates(ports_snapshot)
        if candidates:
            port = choose_best_port(candidates)

    port_ref = next((p for p in ports_snapshot if p.device == port), None)
    ref_serial_number = str(getattr(port_ref, "serial_number", "") or "")
    ref_vid = getattr(port_ref, "vid", None)
    ref_pid = getattr(port_ref, "pid", None)

    requested_fqbn = str(req.fqbn or "").strip() or "esp32:esp32:esp32"
    user_extra_flags = req.extra_flags.strip()
    board_hint_text = " ".join(
        [
            str(getattr(port_ref, "description", "") or ""),
            str(getattr(port_ref, "product", "") or ""),
            str(getattr(port_ref, "manufacturer", "") or ""),
            str(getattr(port_ref, "hwid", "") or ""),
        ]
    ).lower()
    s3_hint = ("s3" in board_hint_text) or ("esp32-s3" in board_hint_text) or ("xh-s3" in board_hint_text)
    c3_hint = ("c3" in board_hint_text) or ("esp32-c3" in board_hint_text)
    # Bridge UART pins are now hard-coded in firmware (especially for ESP32-S3).
    auto_bus_flags = ""
    wifi_flags = _esp32_wifi_build_flags(
        ssid=str(wifi_settings.get("ssid", "")),
        password=str(wifi_settings.get("password", "")),
        tcp_port=int(wifi_settings.get("tcp_port", ESP32_WIFI_DEFAULT_TCP_PORT)),
    )
    extra_flags = " ".join(part for part in [wifi_flags, auto_bus_flags, user_extra_flags] if part).strip()
    RUN_LOGGER.write_backend(
        "INFO",
        "[ESP32_FLASH] start",
        {
            "op_id": flash_op_id,
            "requested_port": port,
            "requested_fqbn": requested_fqbn,
            "upload": bool(req.upload),
            "wifi_ssid": str(wifi_settings.get("ssid", "")),
            "wifi_tcp_port": int(wifi_settings.get("tcp_port", ESP32_WIFI_DEFAULT_TCP_PORT)),
            "auto_bus_flags": auto_bus_flags,
            "user_extra_flags": user_extra_flags,
        },
    )
    fqbn_candidates: list[str] = []

    def _add_fqbn(value: str) -> None:
        text = str(value or "").strip()
        if text and text not in fqbn_candidates:
            fqbn_candidates.append(text)

    # If request is generic default, prefer variant hinted by the USB descriptor.
    if requested_fqbn == "esp32:esp32:esp32" and s3_hint:
        _add_fqbn("esp32:esp32:esp32s3")
        _add_fqbn(requested_fqbn)
    elif requested_fqbn == "esp32:esp32:esp32" and c3_hint:
        _add_fqbn("esp32:esp32:esp32c3")
        _add_fqbn(requested_fqbn)
    else:
        # Explicit user request stays first.
        _add_fqbn(requested_fqbn)

    if s3_hint:
        _add_fqbn("esp32:esp32:esp32s3")
    if c3_hint:
        _add_fqbn("esp32:esp32:esp32c3")

    # Always try common fallbacks for robustness.
    _add_fqbn("esp32:esp32:esp32")
    _add_fqbn("esp32:esp32:esp32s3")
    _add_fqbn("esp32:esp32:esp32c3")
    RUN_LOGGER.write_backend(
        "INFO",
        "[ESP32_FLASH] compile plan",
        {"op_id": flash_op_id, "fqbns": list(fqbn_candidates)},
    )

    build_root = Path(str(os.getenv("MYSETUP_ARDUINO_BUILD_ROOT", "/tmp/mysetup-arduino-build") or "/tmp/mysetup-arduino-build"))
    build_root.mkdir(parents=True, exist_ok=True)
    compile_attempts: list[dict[str, Any]] = []
    selected_fqbn = requested_fqbn
    compile_res: dict[str, Any] = {}

    for idx, candidate_fqbn in enumerate(fqbn_candidates):
        build_path = build_root / f"{int(time.time() * 1000)}-{os.getpid()}-{idx}"
        build_path.mkdir(parents=True, exist_ok=True)
        compile_cmd = [
            cli,
            "compile",
            "--fqbn",
            candidate_fqbn,
            "--build-path",
            str(build_path),
            str(sketch_dir),
        ]
        if extra_flags:
            compile_cmd.extend(["--build-property", f"build.extra_flags={extra_flags}"])

        compile_step_started = time.perf_counter()
        RUN_LOGGER.write_backend(
            "INFO",
            "[ESP32_FLASH] compile attempt start",
            {
                "op_id": flash_op_id,
                "index": idx + 1,
                "total": len(fqbn_candidates),
                "fqbn": candidate_fqbn,
                "build_path": str(build_path),
            },
        )
        attempt = _exec_capture(compile_cmd, ROOT)
        attempt["fqbn"] = candidate_fqbn
        attempt["build_path"] = str(build_path)
        attempt["elapsed_ms"] = round((time.perf_counter() - compile_step_started) * 1000.0, 1)
        compile_attempts.append(attempt)
        compile_res = attempt
        RUN_LOGGER.write_backend(
            "INFO" if int(attempt.get("returncode", 1)) == 0 else "WARN",
            "[ESP32_FLASH] compile attempt done",
            {
                "op_id": flash_op_id,
                "index": idx + 1,
                "total": len(fqbn_candidates),
                "fqbn": candidate_fqbn,
                "rc": int(attempt.get("returncode", 1)),
                "elapsed_ms": attempt.get("elapsed_ms"),
                "stdout_tail": str(attempt.get("stdout", ""))[-400:],
                "stderr_tail": str(attempt.get("stderr", ""))[-400:],
            },
        )
        if int(attempt.get("returncode", 1)) == 0:
            selected_fqbn = candidate_fqbn
            break

    result: dict[str, Any] = {
        "ok": False,
        "fqbn": selected_fqbn,
        "requested_fqbn": requested_fqbn,
        "selected_build_path": str(compile_res.get("build_path", "") or ""),
        "compile_attempts": compile_attempts,
        "attempted_fqbns": fqbn_candidates,
        "port": port,
        "extra_flags": user_extra_flags,
        "auto_bus_flags": auto_bus_flags,
        "resolved_extra_flags": extra_flags,
        "wifi": {
            "ssid": str(wifi_settings.get("ssid", "")),
            "password": str(wifi_settings.get("password", "")),
            "tcp_port": int(wifi_settings.get("tcp_port", ESP32_WIFI_DEFAULT_TCP_PORT)),
        },
        "compile": compile_res,
        "upload": None,
        "upload_attempts": [],
        "attempted_ports": [],
        "hints": [],
        "message": "",
    }

    if int(compile_res["returncode"]) != 0:
        if len(fqbn_candidates) > 1:
            result["message"] = f"Compile failed on all FQBNs ({', '.join(fqbn_candidates)})"
        else:
            result["message"] = "Compile failed"
        RUN_LOGGER.write_backend(
            "ERROR",
            "[ESP32_FLASH] compile failed",
            {
                "op_id": flash_op_id,
                "message": result["message"],
                "elapsed_ms": round((time.perf_counter() - flash_started) * 1000.0, 1),
            },
        )
        return result

    if not req.upload:
        result["ok"] = True
        result["message"] = "Compile successful (upload skipped)"
        RUN_LOGGER.write_backend(
            "INFO",
            "[ESP32_FLASH] done (compile only)",
            {
                "op_id": flash_op_id,
                "fqbn": selected_fqbn,
                "elapsed_ms": round((time.perf_counter() - flash_started) * 1000.0, 1),
            },
        )
        return result

    if not port:
        result["message"] = "Compile successful, but no serial port provided for upload"
        RUN_LOGGER.write_backend(
            "WARN",
            "[ESP32_FLASH] upload skipped: missing port",
            {
                "op_id": flash_op_id,
                "fqbn": selected_fqbn,
                "elapsed_ms": round((time.perf_counter() - flash_started) * 1000.0, 1),
            },
        )
        return result

    selected_build_path = str(compile_res.get("build_path", "") or "").strip()

    attempted_ports: list[str] = []
    upload_attempts: list[dict[str, Any]] = []

    def _upload_attempt(upload_port: str, upload_speed: int | None = None) -> dict[str, Any]:
        upload_cmd = [cli, "upload", "-p", upload_port, "--fqbn", selected_fqbn]
        if selected_build_path:
            upload_cmd.extend(["--build-path", selected_build_path])
        upload_cmd.append(str(sketch_dir))
        if upload_speed is not None:
            upload_cmd.extend(["--upload-property", f"UploadSpeed={upload_speed}"])
        upload_step_started = time.perf_counter()
        RUN_LOGGER.write_backend(
            "INFO",
            "[ESP32_FLASH] upload attempt start",
            {
                "op_id": flash_op_id,
                "port": upload_port,
                "fqbn": selected_fqbn,
                "build_path": selected_build_path,
                "upload_speed": upload_speed,
            },
        )
        upload_res = _exec_capture(upload_cmd, ROOT)
        upload_res["port"] = upload_port
        if upload_speed is not None:
            upload_res["upload_speed"] = upload_speed
        upload_res["elapsed_ms"] = round((time.perf_counter() - upload_step_started) * 1000.0, 1)
        upload_attempts.append(upload_res)
        if upload_port not in attempted_ports:
            attempted_ports.append(upload_port)
        RUN_LOGGER.write_backend(
            "INFO" if int(upload_res.get("returncode", 1)) == 0 else "WARN",
            "[ESP32_FLASH] upload attempt done",
            {
                "op_id": flash_op_id,
                "port": upload_port,
                "rc": int(upload_res.get("returncode", 1)),
                "elapsed_ms": upload_res.get("elapsed_ms"),
                "stdout_tail": str(upload_res.get("stdout", ""))[-400:],
                "stderr_tail": str(upload_res.get("stderr", ""))[-400:],
            },
        )
        return upload_res

    resolved_port = _resolve_upload_port(
        port,
        ref_serial_number=ref_serial_number,
        ref_vid=ref_vid,
        ref_pid=ref_pid,
    )
    if resolved_port:
        port = resolved_port
        result["port"] = port

    upload_res = _upload_attempt(port)
    combined = f"{upload_res.get('stdout', '')}\n{upload_res.get('stderr', '')}"

    if int(upload_res["returncode"]) != 0 and _upload_failed_port_missing(combined):
        with state.lock:
            _cleanup_routed_controllers_locked(force=True)
            if state.controller is not None and state.controller.is_connected():
                try:
                    state.controller.disconnect()
                except Exception:
                    pass
                state.controller = None
                state.connected_port = ""
            state.arduino_bridge = None
            state.arduino_bridge_cache_key = ""
        time.sleep(1.0)
        retry_port = _resolve_upload_port(
            port,
            ref_serial_number=ref_serial_number,
            ref_vid=ref_vid,
            ref_pid=ref_pid,
        )
        if retry_port:
            port = retry_port
            result["port"] = port
            if retry_port == upload_res.get("port") or retry_port not in attempted_ports:
                upload_res = _upload_attempt(port)
                combined = f"{upload_res.get('stdout', '')}\n{upload_res.get('stderr', '')}"

    if int(upload_res["returncode"]) != 0 and _upload_failed_no_serial_data(combined):
        alt_port = _alternate_serial_port(port)
        if alt_port and alt_port not in attempted_ports:
            port = alt_port
            result["port"] = port
            upload_res = _upload_attempt(port)
            combined = f"{upload_res.get('stdout', '')}\n{upload_res.get('stderr', '')}"

    if int(upload_res["returncode"]) != 0 and _upload_failed_no_serial_data(combined):
        upload_res = _upload_attempt(port, upload_speed=115_200)
        combined = f"{upload_res.get('stdout', '')}\n{upload_res.get('stderr', '')}"

    result["upload"] = upload_res
    result["upload_attempts"] = upload_attempts
    result["attempted_ports"] = attempted_ports

    if int(upload_res["returncode"]) != 0:
        all_output = "\n".join(f"{x.get('stdout', '')}\n{x.get('stderr', '')}" for x in upload_attempts)
        hints = _esp32_upload_hints(combined_output=all_output, attempted_ports=attempted_ports)
        result["hints"] = hints
        result["message"] = f"Upload failed. {hints[0]}" if hints else "Upload failed"
        RUN_LOGGER.write_backend(
            "ERROR",
            "[ESP32_FLASH] upload failed",
            {
                "op_id": flash_op_id,
                "message": result["message"],
                "attempted_ports": attempted_ports,
                "elapsed_ms": round((time.perf_counter() - flash_started) * 1000.0, 1),
            },
        )
        return result

    with state.lock:
        state.config.setdefault("serial", {})["port"] = port
        save_user_config(state.config)

    result["ok"] = True
    result["message"] = "Compile + upload successful"
    RUN_LOGGER.write_backend(
        "INFO",
        "[ESP32_FLASH] success",
        {
            "op_id": flash_op_id,
            "port": port,
            "fqbn": selected_fqbn,
            "elapsed_ms": round((time.perf_counter() - flash_started) * 1000.0, 1),
        },
    )
    return result


@app.post("/api/connect")
def connect(req: ConnectRequest) -> dict[str, Any]:
    with state.lock:
        _cleanup_routed_controllers_locked(force=True)
        ports = _ports()
        candidates = auto_connect_candidates(ports)

        port = (req.port or "").strip()
        if not port and req.auto_detect:
            preferred = str(state.config.get("serial", {}).get("port", ""))
            if not candidates:
                raise HTTPException(status_code=400, detail="No hardware-like serial device found")
            port = choose_best_port(candidates, preferred=preferred)

        if not port:
            raise HTTPException(status_code=400, detail="port is required")

        if state.controller is not None and state.controller.is_connected():
            state.controller.disconnect()
            state.controller = None
            state.connected_port = ""

        controller = AHController(serial_port=port, baudrate=req.baudrate, timeout=req.timeout)
        try:
            controller.connect()
        except SetupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        state.controller = controller
        state.connected_port = port
        state.config.setdefault("serial", {})["port"] = port
        state.config.setdefault("serial", {})["baudrate"] = req.baudrate
        state.config.setdefault("serial", {})["timeout"] = req.timeout
        save_user_config(state.config)
        _debug_log(f"primary controller connected on {port} @ {req.baudrate}")

        board_type = "Unknown serial"
        for p in ports:
            if p.device == port:
                board_type = p.board_type
                break

        return {
            "connected": True,
            "port": port,
            "board_type": board_type,
            "baudrate": req.baudrate,
            "timeout": req.timeout,
        }


@app.post("/api/disconnect")
def disconnect() -> dict[str, Any]:
    with state.lock:
        if state.controller is not None:
            state.controller.disconnect()
        state.controller = None
        state.connected_port = ""
        state.last_probe_ids = []
        _cleanup_routed_controllers_locked(force=True)
    return {"connected": False}


@app.post("/api/probe")
def probe(req: ProbeRequest) -> dict[str, Any]:
    with state.lock:
        controller = _controller_or_400()
        scan_cfg = state.config.get("scan", {})
        min_id = int(req.min_id if req.min_id is not None else scan_cfg.get("min_id", 1))
        max_id = int(req.max_id if req.max_id is not None else scan_cfg.get("max_id", 30))
        ids = controller.scan_ids(min_id, max_id)
        state.last_probe_ids = sorted(ids)

        board_type = "Unknown serial"
        for p in _ports():
            if p.device == state.connected_port:
                board_type = p.board_type
                break

        return {
            "ids": state.last_probe_ids,
            "board_type": board_type,
            "mode": _describe_connection_mode(board_type, state.last_probe_ids),
        }


@app.post("/api/connection-audit")
def connection_audit(req: ConnectionAuditRequest) -> dict[str, Any]:
    before = {p.device: p for p in _ports()}
    time.sleep(float(req.wait_seconds))
    after = {p.device: p for p in _ports()}

    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    candidates_added = auto_connect_candidates(after[d] for d in added if d in after)
    candidates_all = auto_connect_candidates(after.values())
    candidates = candidates_added or candidates_all

    selected_port = ""
    auto_connected = False

    with state.lock:
        if candidates:
            preferred = str(state.config.get("serial", {}).get("port", ""))
            selected_port = choose_best_port(candidates, preferred=preferred)

            if req.auto_connect_if_found and (state.controller is None or not state.controller.is_connected()):
                baud = int(state.config.get("serial", {}).get("baudrate", 1_000_000))
                timeout = float(state.config.get("serial", {}).get("timeout", 0.1))
                ctl = AHController(serial_port=selected_port, baudrate=baud, timeout=timeout)
                try:
                    ctl.connect()
                    state.controller = ctl
                    state.connected_port = selected_port
                    auto_connected = True
                except SetupError:
                    auto_connected = False

        report = {
            "before": [_to_port_dict(x) for x in before.values()],
            "after": [_to_port_dict(x) for x in after.values()],
            "added": added,
            "removed": removed,
            "candidate_source": "added" if candidates_added else ("existing" if candidates_all else "none"),
            "candidates": [_to_port_dict(x) for x in candidates],
            "selected_port": selected_port,
            "auto_connected": auto_connected,
        }
        state.last_connection_audit = report

    return report


@app.post("/api/diagnose/bridge")
def diagnose_bridge(req: BridgeDiagnosisRequest) -> dict[str, Any]:
    with state.lock:
        ports = _ports()
        candidates = auto_connect_candidates(ports)

        port = (req.port or "").strip()
        if not port:
            if state.connected_port:
                port = state.connected_port
            else:
                preferred = str(state.config.get("serial", {}).get("port", ""))
                if candidates:
                    port = choose_best_port(candidates, preferred=preferred)

        if not port:
            raise HTTPException(status_code=400, detail="No serial candidate found")

        board_type = _board_type_for_port(port, ports)
        serial_visible = any(p.device == port for p in ports)

        scan_cfg = state.config.get("scan", {})
        min_id = int(req.min_id if req.min_id is not None else scan_cfg.get("min_id", 1))
        max_id = int(req.max_id if req.max_id is not None else scan_cfg.get("max_id", 30))
        min_id = max(1, min(min_id, 253))
        max_id = max(1, min(max_id, 253))
        if min_id > max_id:
            min_id, max_id = max_id, min_id

        baudrates = _sanitize_baudrates(req.baudrates)
        timeout = float(req.timeout)

        previous = {
            "controller": state.controller,
            "connected": state.controller is not None and state.controller.is_connected(),
            "port": state.connected_port,
            "baudrate": int(state.config.get("serial", {}).get("baudrate", 1_000_000)),
            "timeout": float(state.config.get("serial", {}).get("timeout", 0.1)),
        }

        if previous["connected"] and state.controller is not None:
            state.controller.disconnect()
        state.controller = None
        state.connected_port = ""

        tests: list[dict[str, Any]] = []
        open_ok_any = False
        working_baud: int | None = None
        detected_ids: list[int] = []

        for baud in baudrates:
            t0 = time.perf_counter()
            test_case: dict[str, Any] = {"baudrate": int(baud)}
            ctl = AHController(serial_port=port, baudrate=int(baud), timeout=timeout)

            try:
                ctl.connect()
                open_ok_any = True
            except SetupError as exc:
                test_case.update(
                    {
                        "status": "open_error",
                        "ids": [],
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "error": str(exc),
                    }
                )
                tests.append(test_case)
                continue

            try:
                ids = sorted(ctl.scan_ids(min_id=min_id, max_id=max_id, per_id_sleep=0.003))
                test_case.update(
                    {
                        "status": "ok",
                        "ids": ids,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                    }
                )
                tests.append(test_case)

                if ids:
                    working_baud = int(baud)
                    detected_ids = ids
                    break
            except Exception as exc:
                test_case.update(
                    {
                        "status": "scan_error",
                        "ids": [],
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "error": str(exc),
                    }
                )
                tests.append(test_case)
            finally:
                ctl.disconnect()

        auto_connected = False
        restore_notes: list[str] = []

        if detected_ids and req.auto_connect_on_success:
            ctl = AHController(serial_port=port, baudrate=working_baud or baudrates[0], timeout=timeout)
            try:
                ctl.connect()
                state.controller = ctl
                state.connected_port = port
                auto_connected = True
                state.config.setdefault("serial", {})["port"] = port
                state.config.setdefault("serial", {})["baudrate"] = int(working_baud or baudrates[0])
                state.config.setdefault("serial", {})["timeout"] = timeout
                save_user_config(state.config)
            except SetupError as exc:
                restore_notes.append(f"auto_connect_failed: {exc}")
                state.controller = None
                state.connected_port = ""

        if not auto_connected and previous["connected"] and previous["port"]:
            prev_ctl = previous["controller"]
            try:
                if isinstance(prev_ctl, AHController):
                    prev_ctl.connect()
                    state.controller = prev_ctl
                    state.connected_port = str(previous["port"])
                else:
                    old = AHController(
                        serial_port=str(previous["port"]),
                        baudrate=int(previous["baudrate"]),
                        timeout=float(previous["timeout"]),
                    )
                    old.connect()
                    state.controller = old
                    state.connected_port = str(previous["port"])
                restore_notes.append("restored_previous_connection")
            except SetupError as exc:
                restore_notes.append(f"restore_previous_failed: {exc}")
                state.controller = None
                state.connected_port = ""

        if detected_ids:
            state.last_probe_ids = detected_ids

        checklist: list[dict[str, str]] = [
            {
                "key": "serial_port_visible",
                "status": "pass" if serial_visible else "fail",
                "detail": "Serial port appears in system list" if serial_visible else "Selected serial port is not visible",
            },
            {
                "key": "serial_open",
                "status": "pass" if open_ok_any else "fail",
                "detail": "Serial device can be opened" if open_ok_any else "Cannot open serial device (port busy/driver issue)",
            },
            {
                "key": "feetech_bus_response",
                "status": "pass" if bool(detected_ids) else "fail",
                "detail": (
                    f"Servo IDs responded at {working_baud}: {detected_ids}"
                    if detected_ids
                    else "No servo ID responded on tested baudrates"
                ),
            },
        ]

        if board_type in {"ESP32", "Arduino", "Arduino-compatible"}:
            checklist.append(
                {
                    "key": "bridge_firmware",
                    "status": "pass" if bool(detected_ids) else "warn",
                    "detail": (
                        "Bridge firmware appears to pass Feetech frames."
                        if detected_ids
                        else "Load UART passthrough firmware (USB <-> UART1) and verify TX/RX cross wiring."
                    ),
                }
            )

        if board_type in {"Waveshare", "USB-UART bridge", "USB CDC serial"}:
            checklist.append(
                {
                    "key": "servo_power",
                    "status": "pass" if bool(detected_ids) else "warn",
                    "detail": (
                        "Servo bus power and wiring appear OK."
                        if detected_ids
                        else "Check external 5V servo power and common GND with controller."
                    ),
                }
            )

        next_actions: list[str] = []
        if not open_ok_any:
            next_actions.extend(
                [
                    "Close Serial Monitor/Arduino IDE and retry (port may be busy).",
                    "Replug USB cable and try another data-capable cable/port.",
                    "On macOS, verify USB-UART driver if required by your board.",
                ]
            )
        elif not detected_ids:
            next_actions.extend(
                [
                    "Behind an ESP32 bridge, Waveshare usually does not appear as a separate USB device; only ESP32 port is expected.",
                    "Verify servo external power (5V) and common ground between Waveshare and controller.",
                    "Verify UART cross wiring: controller TX -> Waveshare RX, controller RX -> Waveshare TX, GND -> GND.",
                    "If using ESP32 bridge, flash passthrough firmware and set the same baudrate on USB and UART.",
                    "Try Waveshare direct USB test. If direct works but ESP32 fails, issue is bridge firmware/wiring.",
                ]
            )
        else:
            next_actions.extend(
                [
                    "Run Setup tab calibration and assign IDs if needed.",
                    "Use 3D Control tab for per-finger validation.",
                ]
            )

        summary = (
            f"Feetech bus responsive on {port} at {working_baud}."
            if detected_ids
            else f"Serial detected on {port} ({board_type}) but no Feetech response."
        )

        report = {
            "timestamp": time.time(),
            "summary": summary,
            "port": port,
            "board_type": board_type,
            "scan_range": [min_id, max_id],
            "baudrates_tested": baudrates,
            "working_baudrate": working_baud,
            "detected_ids": detected_ids,
            "open_ok_any": open_ok_any,
            "auto_connected": auto_connected,
            "restore_notes": restore_notes,
            "tests": tests,
            "checklist": checklist,
            "next_actions": next_actions,
        }
        state.last_bridge_diagnosis = report
        return report


@app.get("/api/diagnose/bridge/last")
def get_last_bridge_diagnosis() -> dict[str, Any]:
    with state.lock:
        if state.last_bridge_diagnosis is None:
            return {"ok": False, "message": "No bridge diagnosis yet"}
        return {"ok": True, "report": state.last_bridge_diagnosis}


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    with state.lock:
        return {"config": state.config}


@app.post("/api/config/safety")
def update_safety(req: SafetyUpdateRequest) -> dict[str, Any]:
    with state.lock:
        updated = deepcopy(state.config)
        safety = updated.setdefault("safety", {})

        if req.max_speed is not None:
            safety["max_speed"] = max(1, min(int(req.max_speed), MAX_SERVO_SPEED))
        if req.close_angle_deg is not None:
            safety["close_angle_deg"] = max(10.0, min(float(req.close_angle_deg), 180.0))
        if req.open_angle_deg is not None:
            safety["open_angle_deg"] = max(5.0, min(float(req.open_angle_deg), 90.0))

        save_user_config(updated)
        state.config = updated
        return {"safety": safety}


@app.get("/api/hands/{hand}")
def get_hand(hand: str) -> dict[str, Any]:
    hand = _validate_hand(hand)
    with state.lock:
        return {
            "hand": hand,
            "ids": hand_expected_ids(state.config, hand),
            "middle_pos_deg": hand_middle_positions(state.config, hand),
            "motor_direction": hand_motor_directions(state.config, hand),
        }


@app.put("/api/hands/{hand}")
def update_hand(hand: str, req: HandUpdateRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)
    with state.lock:
        updated = deepcopy(state.config)
        hand_cfg = updated.setdefault("hands", {}).setdefault(hand, {})

        if req.ids is not None:
            if len(req.ids) != 8:
                raise HTTPException(status_code=400, detail="ids must have length 8")
            if len(set(req.ids)) != 8 or any(not 1 <= motor_id <= 253 for motor_id in req.ids):
                raise HTTPException(status_code=400, detail="ids must be distinct and in range 1..253")
            hand_cfg["ids"] = [int(x) for x in req.ids]

        if req.middle_pos_deg is not None:
            if len(req.middle_pos_deg) != 8:
                raise HTTPException(status_code=400, detail="middle_pos_deg must have length 8")
            hand_cfg["middle_pos_deg"] = [float(x) for x in req.middle_pos_deg]

        if req.motor_direction is not None:
            if len(req.motor_direction) != 8:
                raise HTTPException(status_code=400, detail="motor_direction must have length 8")
            hand_cfg["motor_direction"] = [1 if int(x) >= 0 else -1 for x in req.motor_direction]

        save_user_config(updated)
        state.config = updated
        return {
            "hand": hand,
            "ids": hand_expected_ids(state.config, hand),
            "middle_pos_deg": hand_middle_positions(state.config, hand),
            "motor_direction": hand_motor_directions(state.config, hand),
        }


@app.post("/api/hands/{hand}/capture-middle")
def capture_middle(hand: str) -> dict[str, Any]:
    hand = _validate_hand(hand)
    with state.lock:
        controller = _controller_or_400()
        ids = hand_expected_ids(state.config, hand)
        previous_mids = hand_middle_positions(state.config, hand)
        values, failures = _read_many_deg_soft(controller, ids, fallback_deg=previous_mids)
        if len(failures) >= len(ids):
            message = "all motor reads failed during middle capture"
            first_err = failures[0]["error"] if failures else "unknown error"
            raise _controller_error_to_http(RuntimeError(f"{message}: {first_err}"), context=f"{hand} capture middle")
        mids = [round(values[m], 2) for m in ids]
        updated = deepcopy(state.config)
        updated.setdefault("hands", {}).setdefault(hand, {})["middle_pos_deg"] = mids
        save_user_config(updated)
        state.config = updated
        failed_ids = [int(item["id"]) for item in failures]
        warning = ""
        if failures:
            warning = (
                f"Middle captured with partial read errors on IDs {failed_ids}. "
                "Fallback values were kept for failed motors."
            )
        return {
            "hand": hand,
            "middle_pos_deg": mids,
            "failed_ids": failed_ids,
            "warning": warning,
            "partial": bool(failures),
        }


@app.post("/api/hands/{hand}/torque")
def set_torque(hand: str, req: TorqueRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)
    with state.lock:
        controller = _controller_or_400()
        ids = hand_expected_ids(state.config, hand)
        try:
            controller.set_torque_many(ids, mode=req.mode)
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"{hand} torque") from exc
        return {"hand": hand, "mode": req.mode, "ids": ids}


@app.post("/api/hands/{hand}/motion")
def run_motion(hand: str, req: MotionRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)
    action = req.action.strip().lower()

    with state.lock:
        controller = _controller_or_400()
        tester = SequentialHandTester(controller, state.config)

        try:
            if action == "open":
                tester.open_hand(hand)
            elif action == "close":
                tester.close_hand(hand)
            elif action == "test":
                tester.test_hand(hand, cycles=req.cycles, pause=req.pause)
            else:
                raise HTTPException(status_code=400, detail="action must be open|close|test")
        except HTTPException:
            raise
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"{hand} motion '{action}'") from exc

        return {"ok": True, "hand": hand, "action": action}


@app.post("/api/hands/{hand}/targets-from-states")
def get_hand_targets_from_states(hand: str, req: HandStateTargetsRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)

    with state.lock:
        try:
            mapping = hand_targets_from_states(state.config, hand, req.states)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {
            "ok": True,
            **mapping,
        }


@app.post("/api/hands/{hand}/motor-targets")
def move_hand_motor_targets(hand: str, req: HandMotorTargetsRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)
    if len(req.target_deg) != 8:
        raise HTTPException(status_code=400, detail="target_deg must contain exactly 8 motor targets")

    with state.lock:
        route_port = str(req.port or "").strip()
        ids_source = "configured"
        if route_port:
            ids, ids_source = _resolve_hand_ids_for_route_locked(hand=hand, route_port=route_port)
            baudrate, timeout = _resolve_routed_serial_params_for_port(
                port=route_port,
                baudrate=req.baudrate,
                timeout=req.timeout,
            )
            try:
                controller = _routed_controller_or_connect_locked(
                    port=route_port,
                    baudrate=baudrate,
                    timeout=timeout,
                )
            except SetupError as exc:
                raise _controller_error_to_http(exc, context=f"{hand} routed motor targets") from exc
        else:
            controller = _controller_or_400()
            ids = hand_expected_ids(state.config, hand)

        if len(ids) < 8:
            raise HTTPException(status_code=400, detail="hand config must include 8 ids")

        speed = int(req.speed if req.speed is not None else state.config.get("safety", {}).get("max_speed", 5))
        speed = max(1, min(speed, MAX_SERVO_SPEED))
        target_deg = [
            _clamp_deg(float(value), lo=-SERVO_ABS_LIMIT_DEG, hi=SERVO_ABS_LIMIT_DEG)
            for value in req.target_deg[:8]
        ]
        target_ids = [int(value) for value in ids[:8]]

        try:
            controller.move_many_deg(target_ids, target_deg, speed=speed)
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"{hand} motor targets") from exc
        if route_port:
            _cleanup_routed_controllers_locked(force=False)

        return {
            "ok": True,
            "hand": hand,
            "ids": target_ids,
            "target_deg": [round(value, 2) for value in target_deg],
            "ids_source": ids_source,
            "speed": speed,
        }


@app.post("/api/hands/{hand}/finger/{finger_index}")
def run_finger_motion(hand: str, finger_index: int, req: FingerMotionRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)
    if finger_index < 0 or finger_index > 3:
        raise HTTPException(status_code=400, detail="finger_index must be 0..3")

    action = req.state.strip().lower()
    if action not in {"open", "close", "middle", "toggle"}:
        raise HTTPException(status_code=400, detail="state must be open|close|middle|toggle")

    with state.lock:
        controller = _controller_or_400()

        speed = int(req.speed if req.speed is not None else state.config.get("safety", {}).get("max_speed", 5))
        speed = max(1, min(speed, MAX_SERVO_SPEED))

        if action == "toggle":
            # Simple deterministic toggle: close for now; frontend tracks per-finger state.
            action = "close"

        try:
            mapped = pair_targets_from_state(state.config, hand, finger_index, action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pair_ids = mapped["ids"]
        target_deg = mapped["target_deg"]
        cmd = mapped["command_deg"]
        close_deg = float(mapped["close_deg"])
        side_deg = 0.0

        try:
            controller.move_many_deg(pair_ids, target_deg, speed=speed)
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"{hand} finger {finger_index} '{action}'") from exc

        return {
            "ok": True,
            "hand": hand,
            "finger_index": finger_index,
            "ids": pair_ids,
            "state": action,
            "close_deg": round(float(close_deg), 2),
            "side_deg": round(float(side_deg), 2),
            "command_deg": [round(float(cmd[0]), 2), round(float(cmd[1]), 2)],
            "target_deg": [round(target_deg[0], 2), round(target_deg[1], 2)],
            "speed": speed,
        }


@app.post("/api/hands/{hand}/finger/{finger_index}/vector")
def run_finger_vector(hand: str, finger_index: int, req: FingerVectorRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)
    if finger_index < 0 or finger_index > 3:
        raise HTTPException(status_code=400, detail="finger_index must be 0..3")

    with state.lock:
        route_port = str(req.port or "").strip()
        ids_override: list[int] | None = None
        ids_source = "configured"
        if route_port:
            ids_override, ids_source = _resolve_hand_ids_for_route_locked(hand=hand, route_port=route_port)
            baudrate, timeout = _resolve_routed_serial_params_for_port(
                port=route_port,
                baudrate=req.baudrate,
                timeout=req.timeout,
            )
            try:
                controller = _routed_controller_or_connect_locked(
                    port=route_port,
                    baudrate=baudrate,
                    timeout=timeout,
                )
            except SetupError as exc:
                raise _controller_error_to_http(exc, context=f"{hand} finger {finger_index} routed vector") from exc
        else:
            controller = _controller_or_400()
        speed = int(req.speed if req.speed is not None else state.config.get("safety", {}).get("max_speed", 5))
        speed = max(1, min(speed, MAX_SERVO_SPEED))

        mapped = _finger_targets_from_close_side(
            state.config,
            hand,
            finger_index,
            close_deg=float(req.close_deg),
            side_deg=float(req.side_deg),
            ids_override=ids_override,
        )
        pair_ids = mapped["ids"]
        target_deg = mapped["target_deg"]
        cmd = mapped["command_deg"]

        try:
            controller.move_many_deg(pair_ids, target_deg, speed=speed)
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"{hand} finger {finger_index} vector") from exc
        if route_port:
            _cleanup_routed_controllers_locked(force=False)

        return {
            "ok": True,
            "hand": hand,
            "finger_index": finger_index,
            "ids": pair_ids,
            "close_deg": round(float(mapped["close_deg"]), 2),
            "side_deg": round(float(mapped["side_deg"]), 2),
            "command_deg": [round(float(cmd[0]), 2), round(float(cmd[1]), 2)],
            "target_deg": [round(float(target_deg[0]), 2), round(float(target_deg[1]), 2)],
            "motor_direction": mapped["motor_direction"],
            "middle_pos_deg": mapped["middle_pos_deg"],
            "ids_source": ids_source,
            "speed": speed,
        }


@app.post("/api/hands/{hand}/vector-batch")
def run_hand_vector_batch(hand: str, req: FingerVectorBatchRequest) -> dict[str, Any]:
    hand = _validate_hand(hand)
    if not req.vectors:
        raise HTTPException(status_code=400, detail="vectors must contain at least one finger command")

    with state.lock:
        route_port = str(req.port or "").strip()
        ids_override: list[int] | None = None
        ids_source = "configured"
        if route_port:
            ids_override, ids_source = _resolve_hand_ids_for_route_locked(hand=hand, route_port=route_port)
            baudrate, timeout = _resolve_routed_serial_params_for_port(
                port=route_port,
                baudrate=req.baudrate,
                timeout=req.timeout,
            )
            try:
                controller = _routed_controller_or_connect_locked(
                    port=route_port,
                    baudrate=baudrate,
                    timeout=timeout,
                )
            except SetupError as exc:
                raise _controller_error_to_http(exc, context=f"{hand} routed vector batch") from exc
        else:
            controller = _controller_or_400()
        speed = int(req.speed if req.speed is not None else state.config.get("safety", {}).get("max_speed", 5))
        speed = max(1, min(speed, MAX_SERVO_SPEED))
        ids, targets_deg, commands = _prepare_hand_vector_batch_locked(
            hand=hand,
            vectors=req.vectors,
            ids_override=ids_override,
        )

        t0 = time.perf_counter()
        try:
            controller.move_many_deg(ids, targets_deg, speed=speed)
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"{hand} vector batch") from exc
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        _debug_log(
            f"vector-batch hand={hand} ids={len(ids)} ids_source={ids_source} speed={speed} port={route_port or state.connected_port or 'primary'} elapsed_ms={elapsed_ms}"
        )
        if route_port:
            _cleanup_routed_controllers_locked(force=False)

        return {
            "ok": True,
            "hand": hand,
            "speed": speed,
            "count": len(commands),
            "commands": commands,
            "ids_source": ids_source,
        }


@app.post("/api/hands/vector-batch-dual")
def run_dual_hand_vector_batch(req: DualHandVectorBatchRequest) -> dict[str, Any]:
    if not req.left_vectors and not req.right_vectors:
        raise HTTPException(status_code=400, detail="left_vectors or right_vectors must be provided")

    with state.lock:
        speed = int(req.speed if req.speed is not None else state.config.get("safety", {}).get("max_speed", 5))
        speed = max(1, min(speed, MAX_SERVO_SPEED))
        left_port = str(req.left_port or "").strip()
        right_port = str(req.right_port or "").strip()
        use_routed = bool(left_port or right_port)
        left_ids_source = "configured"
        right_ids_source = "configured"

        routed_baudrate: int | None = None
        routed_timeout: float | None = None
        if use_routed:
            serial_cfg = state.config.get("serial", {})
            default_port = str(state.connected_port or serial_cfg.get("port", "")).strip()
            if req.left_vectors and not left_port:
                left_port = default_port
            if req.right_vectors and not right_port:
                right_port = default_port
            if req.left_vectors and not left_port:
                raise HTTPException(status_code=400, detail="left_port is required for routed dual batch")
            if req.right_vectors and not right_port:
                raise HTTPException(status_code=400, detail="right_port is required for routed dual batch")
            sample_port = left_port if left_port else right_port
            routed_baudrate, routed_timeout = _resolve_routed_serial_params_for_port(
                port=sample_port,
                baudrate=req.baudrate,
                timeout=req.timeout,
            )

        ids: list[int] = []
        targets_deg: list[float] = []
        left_commands: list[dict[str, Any]] = []
        right_commands: list[dict[str, Any]] = []
        left_ids: list[int] = []
        left_targets: list[float] = []
        right_ids: list[int] = []
        right_targets: list[float] = []

        if req.left_vectors:
            left_override: list[int] | None = None
            if use_routed:
                left_override, left_ids_source = _resolve_hand_ids_for_route_locked(hand="left", route_port=left_port)
            left_ids, left_targets, left_commands = _prepare_hand_vector_batch_locked(
                hand="left",
                vectors=req.left_vectors,
                ids_override=left_override,
            )
            ids.extend(left_ids)
            targets_deg.extend(left_targets)
        if req.right_vectors:
            right_override: list[int] | None = None
            if use_routed:
                right_override, right_ids_source = _resolve_hand_ids_for_route_locked(hand="right", route_port=right_port)
            right_ids, right_targets, right_commands = _prepare_hand_vector_batch_locked(
                hand="right",
                vectors=req.right_vectors,
                ids_override=right_override,
            )
            ids.extend(right_ids)
            targets_deg.extend(right_targets)

        if not ids:
            raise HTTPException(status_code=400, detail="No valid dual-hand vector command")

        t0 = time.perf_counter()
        if not use_routed:
            controller = _controller_or_400()
            try:
                controller.move_many_deg(ids, targets_deg, speed=speed)
            except (SetupError, RuntimeError) as exc:
                raise _controller_error_to_http(exc, context="dual-hand vector batch") from exc
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            _debug_log(
                f"dual-batch primary ids={len(ids)} speed={speed} elapsed_ms={elapsed_ms}"
            )
        else:
            grouped: dict[str, dict[str, list[float] | list[int]]] = {}

            def _add_group(port_name: str, cmd_ids: list[int], cmd_targets: list[float]) -> None:
                group = grouped.setdefault(port_name, {"ids": [], "targets": []})
                cast_ids = group["ids"]
                cast_targets = group["targets"]
                assert isinstance(cast_ids, list)
                assert isinstance(cast_targets, list)
                cast_ids.extend(int(x) for x in cmd_ids)
                cast_targets.extend(float(x) for x in cmd_targets)

            if req.left_vectors:
                _add_group(left_port, left_ids, left_targets)
            if req.right_vectors:
                _add_group(right_port, right_ids, right_targets)

            for port_name, payload in grouped.items():
                cmd_ids = [int(x) for x in payload["ids"]]
                cmd_targets = [float(x) for x in payload["targets"]]
                assert routed_baudrate is not None
                assert routed_timeout is not None
                # Keep learned per-port baud in sync while routing both hands.
                port_baud, port_timeout = _resolve_routed_serial_params_for_port(
                    port=port_name,
                    baudrate=routed_baudrate,
                    timeout=routed_timeout,
                )
                try:
                    ctl = _routed_controller_or_connect_locked(
                        port=port_name,
                        baudrate=port_baud,
                        timeout=port_timeout,
                    )
                    ctl.move_many_deg(cmd_ids, cmd_targets, speed=speed)
                except (SetupError, RuntimeError) as exc:
                    raise _controller_error_to_http(exc, context=f"dual-hand routed vector batch ({port_name})") from exc
            _cleanup_routed_controllers_locked(force=False)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            _debug_log(
                f"dual-batch routed left_port={left_port or 'n/a'} right_port={right_port or 'n/a'} "
                f"left_ids_source={left_ids_source} right_ids_source={right_ids_source} speed={speed} elapsed_ms={elapsed_ms}"
            )

        return {
            "ok": True,
            "speed": speed,
            "left_count": len(left_commands),
            "right_count": len(right_commands),
            "left_commands": left_commands,
            "right_commands": right_commands,
            "routed": use_routed,
            "left_port": left_port or None,
            "right_port": right_port or None,
            "left_ids_source": left_ids_source,
            "right_ids_source": right_ids_source,
        }


@app.post("/api/motion/sequential")
def run_sequential_motion(req: SequentialMotionRequest) -> dict[str, Any]:
    hands = [h.strip().lower() for h in req.hands if h.strip()]
    if not hands:
        hands = ["right", "left"]
    for h in hands:
        _validate_hand(h)

    with state.lock:
        controller = _controller_or_400()
        tester = SequentialHandTester(controller, state.config)
        try:
            executed = tester.test_hands_sequential(hands=hands, cycles=req.cycles, pause=req.pause)
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context="Sequential motion") from exc
        return {"ok": True, "executed": executed}


@app.get("/api/hands/{hand}/positions")
def get_hand_positions(
    hand: str,
    port: str | None = None,
    baudrate: int | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    hand = _validate_hand(hand)
    with state.lock:
        route_port = str(port or "").strip()
        ids_source = "configured"
        if route_port:
            ids, ids_source = _resolve_hand_ids_for_route_locked(hand=hand, route_port=route_port)
            resolved_baudrate, resolved_timeout = _resolve_routed_serial_params_for_port(
                port=route_port,
                baudrate=baudrate,
                timeout=timeout,
            )
            try:
                controller = _routed_controller_or_connect_locked(
                    port=route_port,
                    baudrate=resolved_baudrate,
                    timeout=resolved_timeout,
                )
            except SetupError as exc:
                raise _controller_error_to_http(exc, context=f"{hand} position routed read") from exc
        else:
            controller = _controller_or_400()
            ids = hand_expected_ids(state.config, hand)
        t0 = time.perf_counter()
        values, failures = _read_many_deg_soft(controller, ids, fallback_deg=None)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        out = [{"id": motor_id, "deg": round(float(values[motor_id]), 3)} for motor_id in ids if motor_id in values]
        if not out:
            first_err = failures[0]["error"] if failures else "unknown error"
            raise _controller_error_to_http(RuntimeError(first_err), context=f"{hand} position read")
        failed_ids = [int(item["id"]) for item in failures]
        warning = ""
        if failures:
            warning = f"Partial telemetry read error on IDs {failed_ids}"
        _debug_log(
            f"positions hand={hand} port={route_port or state.connected_port or 'primary'} "
            f"ids={len(ids)} ids_source={ids_source} partial={bool(failures)} elapsed_ms={elapsed_ms}"
        )
        if route_port:
            _cleanup_routed_controllers_locked(force=False)
        return {
            "hand": hand,
            "positions": out,
            "failed_ids": failed_ids,
            "warning": warning,
            "partial": bool(failures),
            "ids_source": ids_source,
        }


@app.post("/api/motors/{motor_id}/move")
def move_motor(motor_id: int, req: MotorMoveRequest) -> dict[str, Any]:
    if motor_id < 1 or motor_id > 253:
        raise HTTPException(status_code=400, detail="motor_id must be in range 1..253")

    with state.lock:
        controller = _controller_or_400()
        speed = int(req.speed if req.speed is not None else state.config.get("safety", {}).get("max_speed", 5))
        speed = max(1, min(speed, MAX_SERVO_SPEED))
        try:
            controller.move_motor_deg(int(motor_id), float(req.target_deg), speed=speed)
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"Motor {motor_id} move") from exc
        return {
            "ok": True,
            "id": int(motor_id),
            "target_deg": round(float(req.target_deg), 3),
            "speed": speed,
        }


@app.get("/api/motors/{motor_id}/position")
def get_motor_position(motor_id: int) -> dict[str, Any]:
    if motor_id < 1 or motor_id > 253:
        raise HTTPException(status_code=400, detail="motor_id must be in range 1..253")

    with state.lock:
        controller = _controller_or_400()
        try:
            deg = float(controller.read_motor_deg(int(motor_id)))
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"Motor {motor_id} position read") from exc
        return {
            "ok": True,
            "id": int(motor_id),
            "deg": round(deg, 3),
        }


@app.post("/api/motors/{motor_id}/torque")
def set_motor_torque(motor_id: int, req: MotorTorqueRequest) -> dict[str, Any]:
    if motor_id < 1 or motor_id > 253:
        raise HTTPException(status_code=400, detail="motor_id must be in range 1..253")

    with state.lock:
        controller = _controller_or_400()
        try:
            controller.set_torque(int(motor_id), mode=int(req.mode))
        except (SetupError, RuntimeError) as exc:
            raise _controller_error_to_http(exc, context=f"Motor {motor_id} torque") from exc
        return {
            "ok": True,
            "id": int(motor_id),
            "mode": int(req.mode),
        }


@app.post("/api/id/change")
def change_id(req: ChangeIdRequest) -> dict[str, Any]:
    with state.lock:
        controller = _controller_or_400()
        try:
            controller.write_id_mapping({req.old_id: req.new_id})
        except SetupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        old_alive = bool(controller.ping(int(req.old_id)))
        new_alive = bool(controller.ping(int(req.new_id)))
        warning = ""
        if int(req.old_id) != int(req.new_id) and old_alive:
            warning = (
                f"Old ID {req.old_id} still responds. "
                "Likely multiple motors with same old ID are connected, or ID write did not persist."
            )

        if not new_alive:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"ID write verification failed: new ID {req.new_id} is not responding. "
                    "Check wiring/power and keep only one motor connected during ID assignment."
                ),
            )

        return {
            "ok": True,
            "old_id": req.old_id,
            "new_id": req.new_id,
            "old_alive": old_alive,
            "new_alive": new_alive,
            "warning": warning,
        }


@app.post("/api/id/mapping")
def change_id_mapping(req: IdMappingRequest) -> dict[str, Any]:
    with state.lock:
        controller = _controller_or_400()

        mapping: dict[int, int] = {}
        for pair in req.pairs:
            old_id = int(pair.old_id)
            new_id = int(pair.new_id)
            if old_id < 1 or old_id > 253 or new_id < 1 or new_id > 253:
                raise HTTPException(status_code=400, detail="ID values must be in range 1..253")
            if old_id == new_id:
                continue
            if old_id in mapping and mapping[old_id] != new_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Conflicting mapping for old_id {old_id}: {mapping[old_id]} vs {new_id}",
                )
            mapping[old_id] = new_id

        if not mapping:
            return {"ok": True, "changed": 0, "mapping": []}

        try:
            controller.write_id_mapping(mapping)
        except SetupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        applied = [{"old_id": old_id, "new_id": new_id} for old_id, new_id in sorted(mapping.items())]
        return {"ok": True, "changed": len(applied), "mapping": applied}


@app.post("/api/id/automap")
def automap(req: AutoMapRequest) -> dict[str, Any]:
    hand = _validate_hand(req.hand)

    with state.lock:
        controller = _controller_or_400()
        found = sorted(req.found_ids if req.found_ids is not None else state.last_probe_ids)
        expected = hand_expected_ids(state.config, hand)

        if not found:
            raise HTTPException(status_code=400, detail="No found_ids available")

        count = min(len(found), len(expected))
        mapping = {found[i]: expected[i] for i in range(count) if found[i] != expected[i]}
        if not mapping:
            return {"ok": True, "mapping": {}, "message": "Already aligned"}

        try:
            controller.write_id_mapping(mapping)
        except SetupError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"ok": True, "mapping": mapping}


@app.post("/api/audit")
def run_audit(req: HardwareAuditRequest) -> dict[str, Any]:
    hands = [h.strip().lower() for h in req.hands if h.strip()]
    if not hands:
        hands = ["right", "left"]
    for h in hands:
        _validate_hand(h)

    with state.lock:
        controller = _controller_or_400()
        report = run_hardware_audit(
            controller,
            state.config,
            expected_hands=hands,
            scans=req.scans,
        )
        report_text = render_audit_report(report)
        report_path = save_audit_report(report)

        state.last_hardware_audit = {
            "report": report,
            "report_text": report_text,
            "path": str(report_path),
        }

        return {
            "ok": True,
            "path": str(report_path),
            "report": report,
            "report_text": report_text,
        }


@app.get("/api/audit/last")
def get_last_audit() -> dict[str, Any]:
    with state.lock:
        if state.last_hardware_audit is None:
            return {"ok": False, "message": "No audit yet"}
        return {"ok": True, **state.last_hardware_audit}


@app.get("/api/reports")
def list_reports() -> dict[str, Any]:
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(reports_dir.glob("*.json"), reverse=True)

    out = []
    for p in files[:100]:
        try:
            stat = p.stat()
            out.append({"name": p.name, "path": str(p), "size": stat.st_size, "mtime": stat.st_mtime})
        except FileNotFoundError:
            continue

    return {"reports": out}


@app.get("/api/reports/{name}")
def get_report(name: str) -> dict[str, Any]:
    reports_dir = ROOT / "reports"
    path = (reports_dir / name).resolve()

    if reports_dir.resolve() not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid report path")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found")

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to parse report: {exc}") from exc

    return {"name": name, "path": str(path), "report": payload}
