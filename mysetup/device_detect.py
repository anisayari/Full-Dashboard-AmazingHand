from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class SerialDeviceInfo:
    device: str
    description: str
    manufacturer: str
    product: str
    hwid: str
    vid: int | None
    pid: int | None
    serial_number: str
    location: str
    board_type: str

    @property
    def vid_pid(self) -> str:
        if self.vid is None or self.pid is None:
            return ""
        return f"{self.vid:04X}:{self.pid:04X}"

    @property
    def is_system_port(self) -> bool:
        return self.board_type in {"System Bluetooth serial", "System debug serial"}

    @property
    def is_likely_hardware(self) -> bool:
        if self.is_system_port:
            return False
        if self.board_type != "Unknown serial":
            return True
        # Unknown with VID/PID still likely external USB device.
        return self.vid is not None and self.pid is not None


def _normalize(*parts: str) -> str:
    return " ".join(x for x in parts if x).lower()


def classify_board(
    *,
    device: str,
    manufacturer: str,
    product: str,
    description: str,
    hwid: str,
    vid: int | None,
    pid: int | None,
) -> str:
    text = _normalize(device, manufacturer, product, description, hwid)
    vid_pid = (int(vid) if vid is not None else None, int(pid) if pid is not None else None)

    if "bluetooth" in text:
        return "System Bluetooth serial"
    if "debug-console" in text or "debug console" in text:
        return "System debug serial"

    # Common ESP32 USB bridges and native USB variants.
    if any(k in text for k in ("esp32", "espressif", "cp210", "ch910", "ch340")):
        if "arduino" in text:
            return "Arduino-compatible"
        if "esp32" in text or "espressif" in text:
            return "ESP32"

    if "arduino" in text:
        return "Arduino"

    if "waveshare" in text:
        return "Waveshare"

    if any(
        k in text
        for k in ("ftdi", "usb serial", "single serial", "usb2.0-serial", "ch340", "cp210", "ch910", "wch")
    ):
        return "USB-UART bridge"

    # 0x1A86 is QinHeng/WCH, common USB-UART on adapter boards.
    if vid_pid[0] == 0x1A86:
        return "USB-UART bridge"

    if vid is not None and pid is not None:
        # CDC-ACM common value ranges, not definitive.
        if "cdc" in text or "acm" in text:
            return "USB CDC serial"

    return "Unknown serial"


def list_serial_devices() -> list[SerialDeviceInfo]:
    try:
        from serial.tools import list_ports
    except Exception:
        return []

    devices: list[SerialDeviceInfo] = []
    for p in list_ports.comports():
        description = str(getattr(p, "description", "") or "")
        manufacturer = str(getattr(p, "manufacturer", "") or "")
        product = str(getattr(p, "product", "") or "")
        hwid = str(getattr(p, "hwid", "") or "")
        vid = getattr(p, "vid", None)
        pid = getattr(p, "pid", None)
        serial_number = str(getattr(p, "serial_number", "") or "")
        location = str(getattr(p, "location", "") or "")

        board_type = classify_board(
            device=str(p.device),
            manufacturer=manufacturer,
            product=product,
            description=description,
            hwid=hwid,
            vid=vid,
            pid=pid,
        )

        devices.append(
            SerialDeviceInfo(
                device=str(p.device),
                description=description,
                manufacturer=manufacturer,
                product=product,
                hwid=hwid,
                vid=vid,
                pid=pid,
                serial_number=serial_number,
                location=location,
                board_type=board_type,
            )
        )

    devices.sort(key=lambda d: d.device)
    return devices


def choose_best_port(devices: Iterable[SerialDeviceInfo], preferred: str = "") -> str:
    devices = list(devices)
    if not devices:
        return ""

    if preferred and any(d.device == preferred for d in devices):
        return preferred

    ranking = {
        "Waveshare": 0,
        "Arduino": 1,
        "Arduino-compatible": 2,
        "ESP32": 3,
        "USB-UART bridge": 4,
        "USB CDC serial": 5,
        "Unknown serial": 6,
        "System debug serial": 98,
        "System Bluetooth serial": 99,
    }

    devices.sort(key=lambda d: (ranking.get(d.board_type, 99), d.device))
    return devices[0].device


def auto_connect_candidates(devices: Iterable[SerialDeviceInfo]) -> list[SerialDeviceInfo]:
    return [d for d in devices if d.is_likely_hardware]
