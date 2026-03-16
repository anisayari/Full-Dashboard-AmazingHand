#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mysetup.audit import render_audit_report, run_hardware_audit, save_audit_report
from mysetup.config import load_config
from mysetup.controller import AHController, SetupError


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run automated AmazingHand hardware audit")
    p.add_argument("--port", type=str, default="", help="Serial port")
    p.add_argument("--baudrate", type=int, default=1_000_000)
    p.add_argument("--timeout", type=float, default=0.1)
    p.add_argument("--hands", type=str, default="right,left", help="Expected hands")
    p.add_argument("--scans", type=int, default=3, help="Scan passes")
    p.add_argument("--output", type=str, default="", help="Output report filename")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()

    port = args.port or str(cfg["serial"].get("port", ""))
    if not port:
        print("Missing serial port. Use --port or configure it in GUI.")
        return 1

    controller = AHController(serial_port=port, baudrate=args.baudrate, timeout=args.timeout)

    try:
        controller.connect()
    except SetupError as exc:
        print(f"Connection failed: {exc}")
        return 1

    hands = [h.strip() for h in args.hands.split(",") if h.strip()]
    report = run_hardware_audit(controller, cfg, expected_hands=hands, scans=args.scans)
    text = render_audit_report(report)

    print(text)
    out = save_audit_report(report, filename=args.output or None)
    print(f"\nSaved report: {out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
