from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterable, List

from .device_detect import list_serial_devices
from .utils import clamp_angle, deg_to_rad, parse_position_response, rad_to_deg

SERVO_ABS_LIMIT_DEG = 150.0


class SetupError(RuntimeError):
    pass


def _motor_target(angle_deg: float) -> float:
    try:
        return clamp_angle(angle_deg, -SERVO_ABS_LIMIT_DEG, SERVO_ABS_LIMIT_DEG)
    except (TypeError, ValueError, OverflowError) as exc:
        raise SetupError("Motor angle must be a finite number") from exc


def _validate_motion_ids(ids: list[int]) -> None:
    if len(set(ids)) != len(ids) or any(not 1 <= motor_id <= 253 for motor_id in ids):
        raise SetupError("Motion requires distinct motor IDs in range 1..253")


class AHController:
    def __init__(self, serial_port: str, baudrate: int = 1_000_000, timeout: float = 0.1):
        self.serial_port = serial_port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self._controller = None
        self._speed_cache: Dict[int, int] = {}

    def connect(self) -> None:
        if not self.serial_port:
            raise SetupError("Serial port is empty")

        try:
            from rustypot import Scs0009PyController  # type: ignore
        except ImportError as exc:
            raise SetupError(
                "Dependency missing: rustypot. Run `pip install -r requirements.txt`."
            ) from exc

        try:
            self._controller = Scs0009PyController(
                serial_port=self.serial_port,
                baudrate=self.baudrate,
                timeout=self.timeout,
            )
            self._speed_cache.clear()
        except OSError as exc:
            available = [d.device for d in list_serial_devices()]
            raise SetupError(
                "Cannot open serial port "
                f"'{self.serial_port}'. Available ports: {available}"
            ) from exc

    def disconnect(self) -> None:
        self._controller = None
        self._speed_cache.clear()

    def is_connected(self) -> bool:
        return self._controller is not None

    def _ensure_connected(self):
        if self._controller is None:
            raise SetupError("Controller not connected")
        return self._controller

    def ping(self, motor_id: int) -> bool:
        c = self._ensure_connected()
        try:
            c.read_present_position(int(motor_id))
            return True
        except Exception:
            return False

    def scan_ids(self, min_id: int = 1, max_id: int = 30, per_id_sleep: float = 0.01) -> List[int]:
        found: List[int] = []
        for motor_id in range(int(min_id), int(max_id) + 1):
            if self.ping(motor_id):
                found.append(motor_id)
            if per_id_sleep:
                time.sleep(per_id_sleep)
        return found

    def set_torque(self, motor_id: int, mode: int = 1) -> None:
        c = self._ensure_connected()
        c.write_torque_enable(int(motor_id), int(mode))

    def set_torque_many(self, motor_ids: Iterable[int], mode: int = 1, delay: float = 0.002) -> None:
        for motor_id in motor_ids:
            self.set_torque(int(motor_id), mode=mode)
            if delay:
                time.sleep(delay)

    def set_speed(self, motor_id: int, speed: int, force: bool = False) -> None:
        c = self._ensure_connected()
        motor_id = int(motor_id)
        speed = int(speed)
        if not force and self._speed_cache.get(motor_id) == speed:
            return
        try:
            c.write_goal_speed(motor_id, speed)
        except Exception as exc:
            msg = str(exc).strip() or exc.__class__.__name__
            raise SetupError(f"Unable to set speed on motor {motor_id}: {msg}") from exc
        self._speed_cache[motor_id] = speed

    def set_speed_many(self, motor_ids: Iterable[int], speed: int, force: bool = False) -> None:
        ids = [int(m) for m in motor_ids]
        if not ids:
            return
        c = self._ensure_connected()
        speed = int(speed)

        if not force and all(self._speed_cache.get(motor_id) == speed for motor_id in ids):
            return

        sync_write_speed = getattr(c, "sync_write_goal_speed", None)
        if callable(sync_write_speed):
            try:
                sync_write_speed(ids, [speed] * len(ids))
                for motor_id in ids:
                    self._speed_cache[motor_id] = speed
                return
            except Exception:
                # Fallback to per-motor commands.
                pass

        for motor_id in ids:
            self.set_speed(motor_id, speed, force=force)

    def move_motor_deg(self, motor_id: int, angle_deg: float, speed: int = 6) -> None:
        c = self._ensure_connected()
        motor_id = int(motor_id)
        _validate_motion_ids([motor_id])
        limited = _motor_target(angle_deg)
        self.set_speed(motor_id, speed)
        try:
            c.write_goal_position(motor_id, deg_to_rad(limited))
        except Exception as exc:
            msg = str(exc).strip() or exc.__class__.__name__
            if "timed out" in msg.lower() or "timeout" in msg.lower():
                raise SetupError(
                    f"Motor {motor_id} command timed out at {limited:.1f} deg "
                    "(possible obstruction/stall or noisy bus)."
                ) from exc
            raise SetupError(f"Unable to move motor {motor_id} to {limited:.1f} deg: {msg}") from exc

    def move_many_deg(self, motor_ids: Iterable[int], angles_deg: Iterable[float], speed: int = 6) -> None:
        ids = [int(motor_id) for motor_id in motor_ids]
        _validate_motion_ids(ids)
        angles = [_motor_target(angle) for angle in angles_deg]

        if len(ids) != len(angles):
            raise SetupError(f"move_many_deg expects same number of ids and angles, got {len(ids)} vs {len(angles)}")
        if not ids:
            return

        c = self._ensure_connected()
        self.set_speed_many(ids, speed)
        targets_rad = [deg_to_rad(angle) for angle in angles]

        sync_write_position = getattr(c, "sync_write_goal_position", None)
        if callable(sync_write_position):
            try:
                sync_write_position(ids, targets_rad)
                return
            except Exception:
                # Fallback to per-motor commands.
                pass

        failures: list[str] = []
        for motor_id, target_rad in zip(ids, targets_rad):
            try:
                c.write_goal_position(motor_id, target_rad)
            except Exception as exc:
                msg = str(exc).strip() or exc.__class__.__name__
                failures.append(f"{motor_id}: {msg}")

        if failures:
            timeout_like = any(("timed out" in item.lower() or "timeout" in item.lower()) for item in failures)
            reason = (
                "command timeout (possible obstruction/stall or noisy bus)"
                if timeout_like
                else "command error"
            )
            raise SetupError(f"Partial move_many_deg failure ({reason}) on IDs [{', '.join(failures)}]")

    def read_motor_deg(self, motor_id: int) -> float:
        c = self._ensure_connected()
        raw = c.read_present_position(int(motor_id))
        return rad_to_deg(parse_position_response(raw))

    def read_many_deg(self, motor_ids: Iterable[int], delay: float = 0.002) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for motor_id in motor_ids:
            out[int(motor_id)] = self.read_motor_deg(int(motor_id))
            if delay:
                time.sleep(delay)
        return out

    def write_id(self, old_id: int, new_id: int) -> None:
        if int(old_id) == int(new_id):
            return

        direct_error = None
        try:
            self._write_id_direct(int(old_id), int(new_id))
            if self.ping(int(new_id)):
                return
        except Exception as exc:
            direct_error = exc

        try:
            self._write_id_with_cargo(int(old_id), int(new_id))
        except Exception as cargo_exc:
            if direct_error:
                raise SetupError(
                    f"Unable to change ID {old_id}->{new_id}. Direct path error: {direct_error}. Cargo path error: {cargo_exc}"
                ) from cargo_exc
            raise

        if not self.ping(int(new_id)):
            raise SetupError(f"ID change did not confirm new ID {new_id}")

    def write_id_mapping(self, mapping: Dict[int, int]) -> None:
        pending: Dict[int, int] = {
            int(old): int(new)
            for old, new in mapping.items()
            if int(old) != int(new)
        }
        if not pending:
            return

        used_ids = set(pending.keys()) | set(pending.values())
        temp_id = self._find_free_id(used_ids)

        while pending:
            acyclic_old = None
            for old_id, new_id in pending.items():
                if new_id not in pending:
                    acyclic_old = old_id
                    break

            if acyclic_old is not None:
                target = pending.pop(acyclic_old)
                self.write_id(acyclic_old, target)
                time.sleep(0.05)
                continue

            old_id, target = next(iter(pending.items()))
            self.write_id(old_id, temp_id)
            pending.pop(old_id)
            pending[temp_id] = target
            used_ids.add(temp_id)
            temp_id = self._find_free_id(used_ids)
            time.sleep(0.05)

    def _write_id_direct(self, old_id: int, new_id: int) -> None:
        c = self._ensure_connected()

        # Some SCS setups require EEPROM unlock before ID write to make it persistent.
        write_lock = None
        for method_name in ("write_lock", "write_raw_lock"):
            method = getattr(c, method_name, None)
            if callable(method):
                write_lock = method
                break

        if write_lock is not None:
            unlocked = False
            for unlock_value in (0, False):
                try:
                    write_lock(old_id, unlock_value)
                    unlocked = True
                    time.sleep(0.05)
                    break
                except Exception:
                    continue
            if not unlocked:
                # Continue anyway, some firmwares do not expose a writable lock register.
                pass

        for method_name in ("write_id", "write_servo_id", "write_motor_id"):
            method = getattr(c, method_name, None)
            if callable(method):
                method(old_id, new_id)
                time.sleep(0.1)
                if write_lock is not None:
                    for lock_value in (1, True):
                        try:
                            write_lock(new_id, lock_value)
                            time.sleep(0.05)
                            break
                        except Exception:
                            continue
                time.sleep(0.2)
                return

        raise SetupError("No direct ID write method found in rustypot controller")

    def _write_id_with_cargo(self, old_id: int, new_id: int) -> None:
        cargo = shutil.which("cargo")
        if not cargo:
            raise SetupError("cargo not found; install Rust or use Feetech debug tool to set IDs")

        repo_root = Path(__file__).resolve().parents[2]
        manifest = repo_root / "Demo" / "AHControl" / "Cargo.toml"
        if not manifest.exists():
            raise SetupError(f"AHControl manifest not found: {manifest}")

        cmd = [
            cargo,
            "run",
            "--manifest-path",
            str(manifest),
            "--bin",
            "change_id",
            "--",
            "--serialport",
            self.serial_port,
            "--baudrate",
            str(self.baudrate),
            "--old-id",
            str(old_id),
            "--new-id",
            str(new_id),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SetupError(
                "cargo change_id failed\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )

    @staticmethod
    def _find_free_id(used_ids: set[int], start: int = 200, end: int = 252) -> int:
        for candidate in range(start, end + 1):
            if candidate not in used_ids:
                return candidate
        raise SetupError("No free temporary ID available")


def detect_serial_ports() -> List[str]:
    return [d.device for d in list_serial_devices()]
