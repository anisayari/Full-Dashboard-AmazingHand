from __future__ import annotations

import os
import re
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .device_detect import list_serial_devices
from .runtime_logs import get_run_logger
from .utils import clamp_angle

HandProfile = Literal["left", "right", "both", "unknown"]
HandProfileSource = Literal["configured", "device", "unknown"]
TransportType = Literal["serial", "tcp"]

KNOWN_ESP32_VENDOR_IDS = {0x303A, 0x10C4, 0x1A86, 0x0403}
USB_DEV_PATTERNS = (
    "/dev/tty.usb*",
    "/dev/cu.usb*",
    "/dev/ttyUSB*",
    "/dev/ttyACM*",
    "/dev/tty.wchusbserial*",
)
DEFAULT_LEFT_RANGE = "1-8"
DEFAULT_RIGHT_RANGE = "9-16"
DEFAULT_DISCOVERY_TIMEOUT_MS = 220
DEFAULT_RESPONSE_WINDOW_MS = 55

_DISCOVERY_BAUD_CACHE: dict[str, int] = {}
_DISCOVERY_BAUD_CACHE_LOCK = threading.Lock()
RUN_LOGGER = get_run_logger()

_RANGE_RE = re.compile(r"\b(\d{1,3})\s*(?:\.\.|-|to)\s*(\d{1,3})\b", re.IGNORECASE)
_INT_RE = re.compile(r"\b(\d{1,3})\b")
_HAND_OK_RE = re.compile(r"\bOK\s+HAND\s+(LEFT|RIGHT|BOTH)\b", re.IGNORECASE)
_HAND_LABEL_RE = re.compile(r"\bHAND\s*[:=]\s*(LEFT|RIGHT|BOTH)\b", re.IGNORECASE)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "")
    if not raw:
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _debug_enabled() -> bool:
    return _env_bool("MYSETUP_DEBUG_LOGS", default=True)


def _debug_log(message: str) -> None:
    if not _debug_enabled():
        return
    stamp = time.strftime("%H:%M:%S")
    print(f"[ARDUINO][{stamp}] {message}", flush=True)
    RUN_LOGGER.write_backend("DEBUG", message, {"source": "arduino_bridge"})


def _normalize_hand_profile(value: str | None) -> HandProfile:
    text = str(value or "").strip().lower()
    if text in {"left", "right", "both"}:
        return text  # type: ignore[return-value]
    return "unknown"


def _motor_count_from_profile(profile: HandProfile) -> int | None:
    if profile == "both":
        return 2
    if profile in {"left", "right"}:
        return 1
    return None


def parse_id_range_spec(spec: str, fallback: str) -> set[int]:
    text = str(spec or fallback).strip()
    if not text:
        text = fallback

    out: set[int] = set()
    for token in re.split(r"[,;\s]+", text):
        token = token.strip()
        if not token:
            continue
        m = re.fullmatch(r"(\d{1,3})\s*(?:\.\.|-|to)\s*(\d{1,3})", token, flags=re.IGNORECASE)
        if m:
            a = int(m.group(1))
            b = int(m.group(2))
            if not (1 <= a <= 253 and 1 <= b <= 253):
                continue
            if abs(b - a) > 128:
                out.add(a)
                out.add(b)
                continue
            step = 1 if b >= a else -1
            for i in range(a, b + step, step):
                out.add(i)
            continue
        try:
            one = int(token)
        except ValueError:
            continue
        if 1 <= one <= 253:
            out.add(one)

    if out:
        return out

    if text != fallback:
        return parse_id_range_spec(fallback, fallback)
    return set()


def _extract_explicit_hand_profile(text: str) -> HandProfile:
    profile: HandProfile = "unknown"
    for regex in (_HAND_OK_RE, _HAND_LABEL_RE):
        for match in regex.finditer(text):
            profile = _normalize_hand_profile(match.group(1))
    return profile


def _extract_ids_from_line(line: str) -> set[int]:
    found: set[int] = set()
    for m in _RANGE_RE.finditer(line):
        a = int(m.group(1))
        b = int(m.group(2))
        if not (1 <= a <= 253 and 1 <= b <= 253):
            continue
        if abs(b - a) > 128:
            found.add(a)
            found.add(b)
            continue
        step = 1 if b >= a else -1
        for i in range(a, b + step, step):
            found.add(i)
    for m in _INT_RE.finditer(line):
        n = int(m.group(1))
        if 1 <= n <= 253:
            found.add(n)
    return found


def extract_probe_ids(text: str) -> list[int]:
    lines = text.splitlines()
    ids: set[int] = set()
    collect_next_numeric_lines = 0

    for raw_line in lines:
        line = raw_line.strip()
        low = line.lower()
        if not line:
            continue

        use_line = False
        if collect_next_numeric_lines > 0:
            collect_next_numeric_lines -= 1
            if re.search(r"\d", line):
                use_line = True

        if "probe ids" in low:
            use_line = True
            collect_next_numeric_lines = max(collect_next_numeric_lines, 2)
        elif re.search(r"\bids?\b", low):
            use_line = True
            collect_next_numeric_lines = max(collect_next_numeric_lines, 1)
        elif re.fullmatch(r"[0-9,\s.\-]+", line) and re.search(r"\d", line):
            use_line = True

        if use_line:
            ids.update(_extract_ids_from_line(line))

    return sorted(ids)


def infer_hand_profile_from_ids(
    ids: list[int],
    *,
    left_ids: set[int],
    right_ids: set[int],
) -> HandProfile:
    if not ids:
        return "unknown"
    id_set = set(int(x) for x in ids if 1 <= int(x) <= 253)
    if not id_set:
        return "unknown"

    has_left = bool(id_set & left_ids)
    has_right = bool(id_set & right_ids)
    if has_left and has_right:
        return "both"
    if has_left:
        return "left"
    if has_right:
        return "right"
    return "unknown"


@dataclass(frozen=True)
class ParsedHandStatus:
    hand_profile: HandProfile
    hand_profile_source: HandProfileSource
    explicit_profile: HandProfile
    inferred_profile_from_ids: HandProfile
    detected_ids: list[int]


def parse_hand_status_text(
    response_text: str,
    *,
    recent_logs_text: str = "",
    configured_profile: str = "unknown",
    prefer_configured_profile: bool = False,
    left_ids: set[int] | None = None,
    right_ids: set[int] | None = None,
) -> ParsedHandStatus:
    left_id_set = left_ids or parse_id_range_spec(DEFAULT_LEFT_RANGE, DEFAULT_LEFT_RANGE)
    right_id_set = right_ids or parse_id_range_spec(DEFAULT_RIGHT_RANGE, DEFAULT_RIGHT_RANGE)

    response_text = str(response_text or "")
    recent_logs_text = str(recent_logs_text or "")
    combined = "\n".join(x for x in [response_text, recent_logs_text] if x).strip()
    explicit_profile = _extract_explicit_hand_profile(combined)
    detected_ids = extract_probe_ids(combined)
    inferred_profile = infer_hand_profile_from_ids(
        detected_ids,
        left_ids=left_id_set,
        right_ids=right_id_set,
    )

    # IDs inference has priority for detecting BOTH if both ranges are present.
    device_profile = explicit_profile
    if inferred_profile == "both":
        device_profile = "both"
    elif device_profile == "unknown" and inferred_profile in {"left", "right"}:
        device_profile = inferred_profile

    configured = _normalize_hand_profile(configured_profile)

    if prefer_configured_profile and configured != "unknown":
        final_profile: HandProfile = configured
        source: HandProfileSource = "configured"
    elif device_profile != "unknown":
        final_profile = device_profile
        source = "device"
    elif configured != "unknown":
        final_profile = configured
        source = "configured"
    else:
        final_profile = "unknown"
        source = "unknown"

    return ParsedHandStatus(
        hand_profile=final_profile,
        hand_profile_source=source,
        explicit_profile=explicit_profile,
        inferred_profile_from_ids=inferred_profile,
        detected_ids=detected_ids,
    )


class ArduinoBridge:
    def __init__(
        self,
        *,
        transport: TransportType,
        target: str,
        simulation: bool = False,
        timeout_s: float = 0.85,
        response_window_ms: int = DEFAULT_RESPONSE_WINDOW_MS,
        configured_hand_profile: str = "unknown",
        prefer_configured_hand_profile: bool = False,
        left_id_range: str = DEFAULT_LEFT_RANGE,
        right_id_range: str = DEFAULT_RIGHT_RANGE,
        serial_baudrate: int = 115_200,
    ) -> None:
        self.transport: TransportType = transport
        self.target = str(target or "")
        self.simulation = bool(simulation)
        self.timeout_s = max(0.05, float(timeout_s))
        self.response_window_s = max(0.005, float(response_window_ms) / 1000.0)
        self.configured_hand_profile = _normalize_hand_profile(configured_hand_profile)
        self.prefer_configured_hand_profile = bool(prefer_configured_hand_profile)
        self.left_ids = parse_id_range_spec(left_id_range, DEFAULT_LEFT_RANGE)
        self.right_ids = parse_id_range_spec(right_id_range, DEFAULT_RIGHT_RANGE)
        self.serial_baudrate = int(serial_baudrate)

        self._lock = threading.RLock()
        self._logs: deque[str] = deque(maxlen=80)
        self._last_connected = bool(self.simulation)
        self._last_hand_profile: HandProfile = (
            self.configured_hand_profile if self.configured_hand_profile != "unknown" else "unknown"
        )
        self._last_hand_profile_source: HandProfileSource = (
            "configured" if self.configured_hand_profile != "unknown" else "unknown"
        )
        self._sim_servo_angles: dict[str, float] = {"left": 90.0, "right": 90.0}

    def _push_log(self, line: str) -> None:
        text = str(line or "").strip()
        if not text:
            return
        for part in text.splitlines():
            item = part.strip()
            if item:
                self._logs.append(item)

    def _recent_logs_text(self, max_lines: int = 40) -> str:
        if not self._logs:
            return ""
        return "\n".join(list(self._logs)[-max_lines:])

    def _serial_command(self, command: str, timeout_s: float, *, retry_no_data: bool = False) -> str:
        try:
            import serial  # type: ignore
        except Exception as exc:
            raise RuntimeError("pyserial not available") from exc

        target = self.target.strip()
        if not target:
            raise RuntimeError("Serial target is empty")

        cmd = (command.strip() + "\n").encode("utf-8", errors="ignore")
        chunks: list[bytes] = []
        command_timeout = max(0.05, timeout_s)
        deadline = time.monotonic() + command_timeout
        poll_timeout = min(0.03, max(0.005, timeout_s / 4.0))
        got_data = False
        idle_deadline = 0.0

        with serial.Serial(
            port=target,
            baudrate=self.serial_baudrate,
            timeout=poll_timeout,
            write_timeout=max(0.05, timeout_s),
        ) as ser:
            # Keep control lines low to reduce ESP32 auto-reset side effects during probing.
            try:
                ser.dtr = False
            except Exception:
                pass
            try:
                ser.rts = False
            except Exception:
                pass
            time.sleep(0.03)

            try:
                ser.reset_input_buffer()
            except Exception:
                pass
            try:
                ser.reset_output_buffer()
            except Exception:
                pass
            attempts = 2 if retry_no_data else 1
            for attempt in range(attempts):
                got_data = False
                idle_deadline = 0.0
                attempt_deadline = min(
                    deadline + (0.35 if retry_no_data else 0.0),
                    time.monotonic() + command_timeout,
                )
                warmup_deadline = time.monotonic() + min(0.22, max(self.response_window_s * 2.0, 0.06))

                try:
                    ser.write(cmd)
                    ser.flush()
                except Exception as exc:
                    raise RuntimeError(f"serial write failed: {exc}") from exc

                # Capture asynchronous status logs emitted right after open/write.
                while time.monotonic() < warmup_deadline:
                    data = ser.read(1024)
                    if not data:
                        continue
                    chunks.append(data)
                    got_data = True
                    idle_deadline = time.monotonic() + self.response_window_s

                while time.monotonic() < attempt_deadline:
                    data = ser.read(1024)
                    if data:
                        chunks.append(data)
                        got_data = True
                        idle_deadline = time.monotonic() + self.response_window_s
                        continue
                    if got_data and time.monotonic() >= idle_deadline:
                        break

                if got_data:
                    break
                if attempt + 1 < attempts:
                    time.sleep(min(0.14, max(0.02, timeout_s * 0.2)))
                    try:
                        ser.reset_input_buffer()
                    except Exception:
                        pass

        return b"".join(chunks).decode("utf-8", errors="ignore").strip()

    def _tcp_host_port(self) -> tuple[str, int]:
        target = self.target.strip()
        if ":" in target:
            host, raw_port = target.rsplit(":", 1)
            host = host.strip() or "127.0.0.1"
            try:
                port = int(raw_port.strip())
            except Exception as exc:
                raise RuntimeError(f"Invalid TCP target port in '{target}'") from exc
            return host, port
        if not target:
            return "127.0.0.1", 7777
        return target, 7777

    def _tcp_command(self, command: str, timeout_s: float) -> str:
        host, port = self._tcp_host_port()
        cmd = (command.strip() + "\n").encode("utf-8", errors="ignore")
        chunks: list[bytes] = []
        deadline = time.monotonic() + max(0.05, timeout_s)
        poll_timeout = min(0.03, max(0.005, timeout_s / 4.0))
        got_data = False
        idle_deadline = 0.0

        with socket.create_connection((host, port), timeout=max(0.05, timeout_s)) as sock:
            sock.settimeout(poll_timeout)
            sock.sendall(cmd)
            while time.monotonic() < deadline:
                try:
                    data = sock.recv(1024)
                except socket.timeout:
                    data = b""
                if data:
                    chunks.append(data)
                    got_data = True
                    idle_deadline = time.monotonic() + self.response_window_s
                    continue
                if got_data and time.monotonic() >= idle_deadline:
                    break
                if got_data and data == b"":
                    break

        return b"".join(chunks).decode("utf-8", errors="ignore").strip()

    def send_command(self, command: str, *, timeout_s: float | None = None, retry_no_data: bool = False) -> str:
        with self._lock:
            cmd = str(command or "").strip()
            if not cmd:
                return ""

            if self.simulation:
                if cmd.upper().startswith("HAND STATUS") or cmd.upper().startswith("WHOAMI"):
                    profile = self.configured_hand_profile if self.configured_hand_profile != "unknown" else "both"
                    if profile == "both":
                        ids_line = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16"
                    elif profile == "left":
                        ids_line = "1, 2, 3, 4, 5, 6, 7, 8"
                    else:
                        ids_line = "9, 10, 11, 12, 13, 14, 15, 16"
                    response = "\n".join(
                        [
                            "Connected",
                            f"Hand: {profile}",
                            "Probe IDs",
                            ids_line,
                            "OK HAND " + profile.upper(),
                        ]
                    )
                elif cmd.upper().startswith("SERVO"):
                    response = f"OK {cmd.upper()}"
                else:
                    response = "OK"
                self._last_connected = True
                self._push_log(f"> {cmd}")
                self._push_log(response)
                return response

            timeout_value = max(0.05, float(timeout_s if timeout_s is not None else self.timeout_s))
            self._push_log(f"> {cmd}")
            try:
                if self.transport == "tcp":
                    out = self._tcp_command(cmd, timeout_value)
                else:
                    out = self._serial_command(cmd, timeout_value, retry_no_data=retry_no_data)
            except Exception as exc:
                self._last_connected = False
                self._push_log(f"! {exc}")
                raise

            # Opening + writing successfully means the endpoint is reachable,
            # even if this specific command did not emit a payload yet.
            self._last_connected = True
            self._push_log(out)
            return out

    def refresh_hand_profile(
        self,
        *,
        timeout_s: float | None = None,
        retry_no_data: bool = True,
        fallback_whoami: bool = True,
    ) -> dict[str, object]:
        with self._lock:
            recent = self._recent_logs_text()
            response = self.send_command("HAND STATUS", timeout_s=timeout_s, retry_no_data=retry_no_data)
            if not response:
                if fallback_whoami:
                    response = self.send_command("WHOAMI", timeout_s=timeout_s, retry_no_data=retry_no_data)
            elif fallback_whoami:
                parsed_once = parse_hand_status_text(
                    response,
                    recent_logs_text=recent,
                    configured_profile=self.configured_hand_profile,
                    prefer_configured_profile=self.prefer_configured_hand_profile,
                    left_ids=self.left_ids,
                    right_ids=self.right_ids,
                )
                if parsed_once.hand_profile == "unknown":
                    whoami = self.send_command("WHOAMI", timeout_s=timeout_s, retry_no_data=retry_no_data)
                    if whoami:
                        response = "\n".join([response, whoami]).strip()
            parsed = parse_hand_status_text(
                response,
                recent_logs_text=recent,
                configured_profile=self.configured_hand_profile,
                prefer_configured_profile=self.prefer_configured_hand_profile,
                left_ids=self.left_ids,
                right_ids=self.right_ids,
            )

            self._last_hand_profile = parsed.hand_profile
            self._last_hand_profile_source = parsed.hand_profile_source

            return {
                "connected": bool(self._last_connected),
                "simulation": self.simulation,
                "transport": self.transport,
                "target": self.target,
                "handProfile": parsed.hand_profile,
                "handProfileSource": parsed.hand_profile_source,
                "motorCount": _motor_count_from_profile(parsed.hand_profile),
                "detectedIds": parsed.detected_ids,
                "raw": response,
            }

    def status(self) -> dict[str, object]:
        with self._lock:
            return {
                "connected": bool(self._last_connected),
                "simulation": self.simulation,
                "transport": self.transport,
                "target": self.target,
                "handProfile": self._last_hand_profile,
                "handProfileSource": self._last_hand_profile_source,
                "motorCount": _motor_count_from_profile(self._last_hand_profile),
            }

    def execute_action(
        self,
        *,
        action: str,
        angle: float | None = None,
        hand: Literal["left", "right", "both"] | None = None,
    ) -> dict[str, object]:
        op = str(action or "").strip().lower()
        if op == "hand_status":
            data = self.refresh_hand_profile()
            return {
                "ok": True,
                "action": "hand_status",
                "handProfile": data["handProfile"],
                "handProfileSource": data["handProfileSource"],
                "motorCount": data["motorCount"],
                "transport": data["transport"],
                "target": data["target"],
                "response": data.get("raw", ""),
            }

        if op.startswith("servo"):
            if angle is None:
                raise ValueError("angle is required for servo actions")
            deg = clamp_angle(angle, 0.0, 180.0)
            hand_sel = (hand or "both").lower()
            if hand_sel not in {"left", "right", "both"}:
                raise ValueError("hand must be left|right|both")

            if self.simulation:
                if hand_sel in {"left", "both"}:
                    self._sim_servo_angles["left"] = deg
                if hand_sel in {"right", "both"}:
                    self._sim_servo_angles["right"] = deg
                response = f"OK SERVO {hand_sel.upper()} {deg:.1f}"
                self._push_log(response)
            else:
                if hand_sel == "both":
                    cmd = f"SERVO BOTH {deg:.1f}"
                else:
                    cmd = f"SERVO {hand_sel.upper()} {deg:.1f}"
                response = self.send_command(cmd)

            profile_data = self.refresh_hand_profile()
            ok = "ERR" not in str(response).upper()
            return {
                "ok": ok,
                "action": f"servo_{hand_sel}",
                "angle": round(deg, 2),
                "response": response,
                "handProfile": profile_data["handProfile"],
                "handProfileSource": profile_data["handProfileSource"],
                "motorCount": profile_data["motorCount"],
            }

        raise ValueError(f"Unsupported action '{action}'")


@dataclass(frozen=True)
class SerialCandidate:
    path: str
    label: str
    manufacturer: str
    description: str
    product: str
    vendor_id: int | None


def _candidate_from_list_ports() -> tuple[list[SerialCandidate], str | None]:
    entries = list_serial_devices()
    if not entries:
        return [], "serialport.list() returned no entries, using /dev fallback"

    out: list[SerialCandidate] = []
    for item in entries:
        label = str(item.product or item.description or item.board_type or item.device).strip()
        out.append(
            SerialCandidate(
                path=item.device,
                label=label or Path(item.device).name,
                manufacturer=str(item.manufacturer or ""),
                description=str(item.description or ""),
                product=str(item.product or ""),
                vendor_id=item.vid,
            )
        )
    return out, None


def _candidate_from_dev_scan() -> list[SerialCandidate]:
    seen: set[str] = set()
    out: list[SerialCandidate] = []
    for pattern in USB_DEV_PATTERNS:
        for p in sorted(Path("/").glob(pattern.lstrip("/"))):
            path = str(p)
            if path in seen:
                continue
            seen.add(path)
            out.append(
                SerialCandidate(
                    path=path,
                    label=p.name,
                    manufacturer="",
                    description="",
                    product="",
                    vendor_id=None,
                )
            )
    out.sort(key=lambda x: x.path)
    return out


def _is_probable_esp32_port(candidate: SerialCandidate) -> bool:
    text = " ".join(
        x
        for x in [
            candidate.path,
            candidate.label,
            candidate.manufacturer,
            candidate.description,
            candidate.product,
        ]
        if x
    ).lower()

    if candidate.vendor_id is not None and int(candidate.vendor_id) in KNOWN_ESP32_VENDOR_IDS:
        return True
    if any(k in text for k in ("espressif", "silicon labs", "wch", "ftdi")):
        return True
    if any(k in text for k in ("esp32", "cp210", "usb serial")):
        return True
    if re.search(r"/dev/(tty|cu)\.(usb|wchusbserial)", text):
        return True
    if re.search(r"/dev/tty(usb|acm)", text):
        return True
    return False


def _target_label(target: str, transport: TransportType) -> str:
    if not target:
        return "Bridge actif"
    if transport == "tcp":
        return f"ESP32 Wi-Fi ({target})"
    return f"ESP32 USB ({Path(target).name})"


def _serial_detected_label(item: SerialCandidate) -> str:
    raw_label = str(item.label or "").strip()
    low = raw_label.lower()
    if not raw_label:
        return _target_label(item.path, "serial")
    if any(token in low for token in ("usb single serial", "usb serial", "serial")) and "esp32" not in low:
        return _target_label(item.path, "serial")
    return raw_label


def _alternate_serial_path(path: str) -> str:
    if path.startswith("/dev/cu."):
        return "/dev/tty." + path[len("/dev/cu.") :]
    if path.startswith("/dev/tty."):
        return "/dev/cu." + path[len("/dev/tty.") :]
    return ""


def _serial_identity(path: str) -> str:
    raw = str(path or "").strip()
    if raw.startswith("/dev/cu."):
        return raw[len("/dev/cu.") :]
    if raw.startswith("/dev/tty."):
        return raw[len("/dev/tty.") :]
    return raw


def _discovery_fast_mode() -> bool:
    return _env_bool("ARDUINO_DISCOVERY_FAST_MODE", default=True)


def _cached_baud_for_target(target: str) -> int | None:
    key = _serial_identity(target)
    if not key:
        return None
    with _DISCOVERY_BAUD_CACHE_LOCK:
        value = _DISCOVERY_BAUD_CACHE.get(key)
    return int(value) if value is not None else None


def _remember_baud_for_target(target: str, baudrate: int) -> None:
    key = _serial_identity(target)
    if not key:
        return
    with _DISCOVERY_BAUD_CACHE_LOCK:
        _DISCOVERY_BAUD_CACHE[key] = int(baudrate)


def _probe_baud_candidates(
    *,
    target: str,
    preferred_baudrate: int,
    fast_mode: bool,
) -> list[int]:
    out: list[int] = []

    def _add(value: int | None) -> None:
        if value is None:
            return
        v = int(value)
        if v <= 0:
            return
        if v not in out:
            out.append(v)

    _add(_cached_baud_for_target(target))
    _add(preferred_baudrate)
    _add(115_200)

    if not fast_mode:
        _add(1_000_000)
        _add(921_600)
        _add(500_000)
        _add(230_400)
    else:
        _add(1_000_000)

    return out


def discover_esp32_devices(
    *,
    active_bridge: ArduinoBridge,
    discovery_timeout_ms: int = DEFAULT_DISCOVERY_TIMEOUT_MS,
    skip_active_bridge_refresh: bool = False,
    extra_tcp_targets: list[str] | None = None,
    include_offline_tcp: bool = False,
    busy_serial_targets: set[str] | None = None,
) -> tuple[list[dict[str, object]], str | None]:
    warnings: list[str] = []
    fast_mode = _discovery_fast_mode()
    timeout_s = max(0.06, float(discovery_timeout_ms) / 1000.0)
    if fast_mode:
        timeout_s = min(timeout_s, 0.18)
    scan_t0 = time.perf_counter()
    active_status = active_bridge.status()
    active_refresh_error: str | None = None
    _debug_log(
        f"discover start fast={fast_mode} timeout_ms={round(timeout_s * 1000)} transport={active_bridge.transport} target={active_bridge.target}"
    )

    if not active_bridge.simulation and not skip_active_bridge_refresh:
        try:
            active_status = active_bridge.refresh_hand_profile(timeout_s=timeout_s)
        except Exception as exc:
            active_refresh_error = str(exc)

    # Active bridge can be flashed with different baudrates than env/default.
    # Try a short multi-baud probe before declaring it unknown.
    active_profile = _normalize_hand_profile(str(active_status.get("handProfile", "unknown")))
    if (
        active_bridge.transport == "serial"
        and not active_bridge.simulation
        and not skip_active_bridge_refresh
        and str(active_bridge.target or "").strip()
        and (not bool(active_status.get("connected")) or active_profile == "unknown")
    ):
        baud_candidates = _probe_baud_candidates(
            target=str(active_bridge.target or "").strip(),
            preferred_baudrate=int(active_bridge.serial_baudrate),
            fast_mode=fast_mode,
        )

        last_error: str | None = None
        for baud in baud_candidates:
            probe_bridge = ArduinoBridge(
                transport="serial",
                target=str(active_bridge.target or "").strip(),
                simulation=False,
                timeout_s=timeout_s,
                response_window_ms=max(int(active_bridge.response_window_s * 1000), 5),
                configured_hand_profile=active_bridge.configured_hand_profile,
                prefer_configured_hand_profile=active_bridge.prefer_configured_hand_profile,
                left_id_range=",".join(str(x) for x in sorted(active_bridge.left_ids)) or DEFAULT_LEFT_RANGE,
                right_id_range=",".join(str(x) for x in sorted(active_bridge.right_ids)) or DEFAULT_RIGHT_RANGE,
                serial_baudrate=baud,
            )
            try:
                probed = probe_bridge.refresh_hand_profile(timeout_s=timeout_s)
                if bool(probed.get("connected")):
                    active_status = probed
                    _remember_baud_for_target(str(active_bridge.target or "").strip(), baud)
                    if int(active_bridge.serial_baudrate) != int(baud):
                        active_bridge.serial_baudrate = int(baud)
                        warnings.append(f"active bridge baud auto-detected: {baud}")
                    active_refresh_error = None
                    break
            except Exception as exc:
                last_error = str(exc)

        if (not bool(active_status.get("connected"))) and (active_refresh_error or last_error):
            warnings.append(f"active bridge refresh failed: {active_refresh_error or last_error}")
    elif active_refresh_error:
        warnings.append(f"active bridge refresh failed: {active_refresh_error}")

    active_target = str(active_status.get("target") or "")
    active_target_alt = _alternate_serial_path(active_target)
    busy_serial_identities = {
        identity
        for identity in (
            _serial_identity(str(path or "").strip())
            for path in (busy_serial_targets or set())
        )
        if identity
    }
    active_device: dict[str, object] = {
        "id": f"active:{active_bridge.transport}:{active_target or 'none'}",
        "label": _target_label(active_target, active_bridge.transport),
        "portPath": active_target,
        "connected": bool(active_status.get("connected")),
        "simulation": bool(active_status.get("simulation")),
        "handProfile": _normalize_hand_profile(str(active_status.get("handProfile", "unknown"))),
        "handProfileSource": str(active_status.get("handProfileSource", "unknown")),
        "motorCount": active_status.get("motorCount"),
        "role": "active_bridge",
        "transport": active_bridge.transport,
        "target": active_target,
    }

    devices: list[dict[str, object]] = [active_device]
    if active_bridge.simulation:
        warning = "simulation mode enabled: serial discovery skipped"
        warnings.append(warning)
        return devices, " | ".join(warnings)

    list_port_candidates, list_warning = _candidate_from_list_ports()
    candidates = list(list_port_candidates)
    fallback_candidates = _candidate_from_dev_scan()
    if list_warning:
        warnings.append(list_warning)
        if fallback_candidates:
            candidates = list(fallback_candidates)
    elif fallback_candidates:
        existing_paths = {c.path for c in candidates}
        for fallback in fallback_candidates:
            if fallback.path not in existing_paths:
                candidates.append(fallback)
                existing_paths.add(fallback.path)
    _debug_log(
        f"discover candidates total={len(candidates)} list_ports={len(list_port_candidates)} dev_scan={len(fallback_candidates)}"
    )

    dedup: dict[str, SerialCandidate] = {}
    for item in candidates:
        identity = _serial_identity(item.path)
        if not identity:
            continue
        existing = dedup.get(identity)
        if existing is None:
            dedup[identity] = item
            continue
        chosen = existing
        if existing.path.startswith("/dev/tty.") and item.path.startswith("/dev/cu."):
            chosen = item
        elif (not existing.label or existing.label == Path(existing.path).name) and (
            item.label and item.label != Path(item.path).name
        ):
            chosen = item
        dedup[identity] = chosen

    filtered = [
        item
        for item in dedup.values()
        if item.path
        and _serial_identity(item.path) != _serial_identity(active_target)
        and _serial_identity(item.path) != _serial_identity(active_target_alt)
        and _is_probable_esp32_port(item)
    ]
    filtered.sort(key=lambda x: (x.label.lower(), x.path.lower()))
    _debug_log(
        "discover filtered serial="
        + (", ".join(item.path for item in filtered) if filtered else "none")
    )

    for item in filtered:
        item_identity = _serial_identity(item.path)
        if item_identity and item_identity in busy_serial_identities:
            _debug_log(f"discover skip busy serial port={item.path}")
            devices.append(
                {
                    "id": f"port:{item.path}",
                    "label": _serial_detected_label(item),
                    "portPath": item.path,
                    "connected": True,
                    "simulation": False,
                    "handProfile": "unknown",
                    "handProfileSource": "unknown",
                    "motorCount": None,
                    "role": "detected_port",
                    "transport": "serial",
                    "target": item.path,
                }
            )
            continue

        baud_candidates = _probe_baud_candidates(
            target=item.path,
            preferred_baudrate=int(active_bridge.serial_baudrate),
            fast_mode=fast_mode,
        )

        status: dict[str, object] = {
            "connected": False,
            "handProfile": "unknown",
            "handProfileSource": "unknown",
        }
        best_connected_status: dict[str, object] | None = None
        last_error: str | None = None
        port_t0 = time.perf_counter()

        for baud in baud_candidates:
            probe_bridge = ArduinoBridge(
                transport="serial",
                target=item.path,
                simulation=False,
                timeout_s=timeout_s,
                response_window_ms=max(int(active_bridge.response_window_s * 1000), 5),
                configured_hand_profile="unknown",
                prefer_configured_hand_profile=False,
                left_id_range=",".join(str(x) for x in sorted(active_bridge.left_ids)) or DEFAULT_LEFT_RANGE,
                right_id_range=",".join(str(x) for x in sorted(active_bridge.right_ids)) or DEFAULT_RIGHT_RANGE,
                serial_baudrate=baud,
            )
            try:
                status = probe_bridge.refresh_hand_profile(
                    timeout_s=timeout_s,
                    retry_no_data=not fast_mode,
                    fallback_whoami=not fast_mode,
                )
                if bool(status.get("connected")) and best_connected_status is None:
                    best_connected_status = dict(status)
                hand_profile = _normalize_hand_profile(str(status.get("handProfile", "unknown")))
                raw_text = str(status.get("raw", "") or "").strip()
                if hand_profile != "unknown" or raw_text:
                    _remember_baud_for_target(item.path, baud)
                    break
            except Exception as exc:
                last_error = str(exc)
                status = probe_bridge.status()

        if _normalize_hand_profile(str(status.get("handProfile", "unknown"))) == "unknown" and best_connected_status:
            status = best_connected_status

        if not bool(status.get("connected")) and last_error:
            warnings.append(f"probe failed on {item.path}: {last_error}")
        _debug_log(
            f"discover serial port={item.path} connected={bool(status.get('connected'))} hand={status.get('handProfile', 'unknown')} elapsed_ms={round((time.perf_counter() - port_t0) * 1000.0, 1)}"
        )

        hand_profile = _normalize_hand_profile(str(status.get("handProfile", "unknown")))
        devices.append(
            {
                "id": f"port:{item.path}",
                "label": _serial_detected_label(item),
                "portPath": item.path,
                "connected": bool(status.get("connected")),
                "simulation": False,
                "handProfile": hand_profile,
                "handProfileSource": str(status.get("handProfileSource", "unknown")),
                "motorCount": _motor_count_from_profile(hand_profile),
                "role": "detected_port",
                "transport": "serial",
                "target": item.path,
            }
        )

    tcp_targets: list[str] = []
    for raw_target in extra_tcp_targets or []:
        target = str(raw_target or "").strip()
        if not target:
            continue
        if target == active_target:
            continue
        if target not in tcp_targets:
            tcp_targets.append(target)

    for target in tcp_targets:
        probe_bridge = ArduinoBridge(
            transport="tcp",
            target=target,
            simulation=False,
            timeout_s=timeout_s,
            response_window_ms=max(int(active_bridge.response_window_s * 1000), 5),
            configured_hand_profile="unknown",
            prefer_configured_hand_profile=False,
            left_id_range=",".join(str(x) for x in sorted(active_bridge.left_ids)) or DEFAULT_LEFT_RANGE,
            right_id_range=",".join(str(x) for x in sorted(active_bridge.right_ids)) or DEFAULT_RIGHT_RANGE,
            serial_baudrate=active_bridge.serial_baudrate,
        )
        status: dict[str, object]
        try:
            status = probe_bridge.refresh_hand_profile(
                timeout_s=timeout_s,
                retry_no_data=not fast_mode,
                fallback_whoami=not fast_mode,
            )
        except Exception as exc:
            warnings.append(f"wifi probe failed on {target}: {exc}")
            status = probe_bridge.status()

        if (not include_offline_tcp) and (not bool(status.get("connected"))):
            continue

        hand_profile = _normalize_hand_profile(str(status.get("handProfile", "unknown")))
        devices.append(
            {
                "id": f"tcp:{target}",
                "label": _target_label(target, "tcp"),
                "portPath": target,
                "connected": bool(status.get("connected")),
                "simulation": False,
                "handProfile": hand_profile,
                "handProfileSource": str(status.get("handProfileSource", "unknown")),
                "motorCount": _motor_count_from_profile(hand_profile),
                "role": "detected_port",
                "transport": "tcp",
                "target": target,
            }
        )

    devices.sort(key=lambda d: (0 if d.get("role") == "active_bridge" else 1, str(d.get("label", "")).lower()))
    _debug_log(
        f"discover done devices={len(devices)} warnings={len(warnings)} elapsed_ms={round((time.perf_counter() - scan_t0) * 1000.0, 1)}"
    )
    warning_text = " | ".join(warnings) if warnings else None
    return devices, warning_text


def build_bridge_from_env(*, default_serial_target: str = "") -> ArduinoBridge:
    transport_raw = os.getenv("ARDUINO_TRANSPORT", "serial").strip().lower()
    transport: TransportType = "tcp" if transport_raw == "tcp" else "serial"

    sim = _env_bool("ARDUINO_SIMULATION", default=False)
    configured = _normalize_hand_profile(os.getenv("ARDUINO_HAND_PROFILE", "unknown"))
    prefer_configured = _env_bool("ARDUINO_HAND_PROFILE_PREFER_CONFIG", default=False)

    timeout_ms = int(os.getenv("ARDUINO_DISCOVERY_TIMEOUT_MS", str(DEFAULT_DISCOVERY_TIMEOUT_MS)) or DEFAULT_DISCOVERY_TIMEOUT_MS)
    timeout_s = max(0.1, float(timeout_ms) / 1000.0)
    response_window_ms = int(os.getenv("ARDUINO_RESPONSE_WINDOW_MS", str(DEFAULT_RESPONSE_WINDOW_MS)) or DEFAULT_RESPONSE_WINDOW_MS)
    left_range = os.getenv("ARDUINO_LEFT_ID_RANGE", DEFAULT_LEFT_RANGE)
    right_range = os.getenv("ARDUINO_RIGHT_ID_RANGE", DEFAULT_RIGHT_RANGE)
    serial_baudrate = int(os.getenv("ARDUINO_SERIAL_BAUDRATE", "115200") or "115200")

    if transport == "tcp":
        host = os.getenv("ARDUINO_TCP_HOST", "127.0.0.1").strip() or "127.0.0.1"
        port = os.getenv("ARDUINO_TCP_PORT", "7777").strip() or "7777"
        target = f"{host}:{port}"
    else:
        target = os.getenv("ARDUINO_SERIAL_PORT", "").strip() or str(default_serial_target or "").strip()

    return ArduinoBridge(
        transport=transport,
        target=target,
        simulation=sim,
        timeout_s=timeout_s,
        response_window_ms=response_window_ms,
        configured_hand_profile=configured,
        prefer_configured_hand_profile=prefer_configured,
        left_id_range=left_range,
        right_id_range=right_range,
        serial_baudrate=serial_baudrate,
    )
