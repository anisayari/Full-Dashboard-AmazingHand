#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import time


def _open_serial(port: str, baud: int, timeout: float):
    try:
        import serial  # type: ignore
    except Exception as exc:
        raise RuntimeError("pyserial missing. Run: pip install -r requirements.txt") from exc

    try:
        return serial.Serial(port=port, baudrate=int(baud), timeout=float(timeout), write_timeout=float(timeout))
    except Exception as exc:
        raise RuntimeError(f"Cannot open serial port {port}: {exc}") from exc


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Test ESP32 bridge loopback (requires BUS_TX pin shorted to BUS_RX pin on ESP32)."
        )
    )
    p.add_argument("--port", required=True, help="Serial port, e.g. /dev/cu.usbmodem1101")
    p.add_argument("--baud", type=int, default=1_000_000)
    p.add_argument("--timeout", type=float, default=0.3)
    p.add_argument("--tries", type=int, default=3)
    args = p.parse_args()

    payload = b"AHBRIDGE-LOOP-TEST-" + os.urandom(12)

    print("Loopback test")
    print("- Ensure ESP32 firmware is UART passthrough")
    print("- Short BUS_TX pin to BUS_RX pin on ESP32")
    print(f"- Port={args.port} baud={args.baud}")

    ser = _open_serial(args.port, args.baud, args.timeout)
    try:
        ser.reset_input_buffer()
        ser.reset_output_buffer()

        ok = False
        for idx in range(max(1, int(args.tries))):
            ser.reset_input_buffer()
            ser.write(payload)
            ser.flush()

            time.sleep(0.05)
            got = ser.read(len(payload))
            match = got == payload
            print(f"try {idx + 1}: read={len(got)} bytes match={match}")
            if not match and got:
                print("  got(hex)=", got.hex())
                print("  exp(hex)=", payload.hex())
            if match:
                ok = True
                break

        if ok:
            print("PASS: ESP32 bridge UART path works (firmware + chosen pins likely correct).")
            return 0

        print("FAIL: No clean loopback. Likely wrong firmware or wrong BUS_RX/BUS_TX pins.")
        print("Tip: do NOT use RX0/TX0 pins connected to USB-UART; use dedicated GPIO pair in firmware.")
        return 2
    finally:
        try:
            ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
