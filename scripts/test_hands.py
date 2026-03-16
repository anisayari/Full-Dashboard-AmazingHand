#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mysetup.config import load_config
from mysetup.controller import AHController, SetupError
from mysetup.sequential_test import SequentialHandTester


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test AmazingHand droite puis gauche")
    p.add_argument("--port", type=str, default="", help="Port série (ex: /dev/tty.usbmodemXXXX)")
    p.add_argument("--baudrate", type=int, default=1_000_000)
    p.add_argument("--timeout", type=float, default=0.1)
    p.add_argument("--hands", type=str, default="right,left", help="Ordre des mains, ex: right,left")
    p.add_argument("--cycles", type=int, default=1)
    p.add_argument("--pause", type=float, default=0.5)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()

    port = args.port or str(cfg["serial"].get("port", ""))
    if not port:
        print("Port série manquant. Lance d'abord setup_interactive.py ou passe --port.")
        return 1

    controller = AHController(serial_port=port, baudrate=args.baudrate, timeout=args.timeout)
    try:
        controller.connect()
    except SetupError as exc:
        print(f"Connexion impossible: {exc}")
        return 1

    tester = SequentialHandTester(controller, cfg)
    hands = [h.strip() for h in args.hands.split(",") if h.strip()]

    print(f"Port: {port} | Hands: {hands} | Cycles: {args.cycles}")
    found = controller.scan_ids(int(cfg["scan"]["min_id"]), int(cfg["scan"]["max_id"]))
    print(f"IDs détectés: {found}")

    try:
        tester.test_hands_sequential(hands=hands, cycles=args.cycles, pause=args.pause)
    except Exception as exc:
        print(f"Erreur pendant le test: {exc}")
        return 1

    print("Test terminé.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
