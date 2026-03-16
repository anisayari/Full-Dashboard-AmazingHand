#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mysetup.device_detect import list_serial_devices


def snapshot() -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for d in list_serial_devices():
        out[d.device] = (d.board_type, d.description)
    return out


def fmt(dev: str, meta: tuple[str, str]) -> str:
    typ, desc = meta
    return f"{dev}\t{typ}\t{desc}"


def print_snapshot(title: str, data: dict[str, tuple[str, str]]) -> None:
    print(f"\n=== {title} ===")
    if not data:
        print("(no serial ports)")
        return
    for dev in sorted(data):
        print(fmt(dev, data[dev]))


def suggest(before: dict[str, tuple[str, str]], after: dict[str, tuple[str, str]]) -> None:
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))

    print("\n=== Diff ===")
    if added:
        print("Added:")
        for d in added:
            print(" +", fmt(d, after[d]))
    if removed:
        print("Removed:")
        for d in removed:
            print(" -", fmt(d, before[d]))
    if not added and not removed:
        print("No serial port change detected.")

    print("\n=== Diagnosis ===")
    if added:
        if any("ESP32" in after[d][0] or "Arduino" in after[d][0] or "USB-UART" in after[d][0] for d in added):
            print("Controller serial interface detected (ESP32/USB-UART/Arduino). Use this port in GUI/CLI.")
        else:
            print("A port appeared, but not clearly identified as controller serial. Try it anyway.")
        return

    print("Controller serial port not detected (ESP32/USB-UART/Arduino).")
    print("Checklist:")
    print("1) Use a known DATA USB cable (many cables are power-only).")
    print("2) Try another USB port/hub and reconnect the board.")
    print("3) Press EN (reset) once after plugging.")
    print("4) If board uses CP210x/CH34 bridge, install matching macOS driver.")
    print("5) If board is ESP32-CAM/no native USB, you need an external USB-UART adapter.")
    print("6) Close apps that may lock serial ports (Arduino Serial Monitor, etc.).")


def main() -> int:
    p = argparse.ArgumentParser(description="Detect serial port changes when plugging ESP32")
    p.add_argument("--wait", type=float, default=8.0, help="seconds to wait before second snapshot")
    args = p.parse_args()

    before = snapshot()
    print_snapshot("Before", before)

    print(f"\nPlug/replug ESP32 now. Waiting {args.wait:.1f}s...")
    time.sleep(max(1.0, args.wait))

    after = snapshot()
    print_snapshot("After", after)

    suggest(before, after)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
