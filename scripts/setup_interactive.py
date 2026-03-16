#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mysetup.config import hand_expected_ids, load_config, save_user_config
from mysetup.controller import AHController, SetupError, detect_serial_ports
from mysetup.sequential_test import SequentialHandTester


def prompt_yes_no(question: str, default: bool = True) -> bool:
    suffix = "[O/n]" if default else "[o/N]"
    while True:
        answer = input(f"{question} {suffix} ").strip().lower()
        if not answer:
            return default
        if answer in {"o", "oui", "y", "yes"}:
            return True
        if answer in {"n", "non", "no"}:
            return False
        print("Réponse invalide. Réponds par oui/non.")


def choose_port(ports: list[str], default: str = "") -> str:
    if not ports:
        return ""

    print("\nPorts détectés:")
    for i, port in enumerate(ports, start=1):
        mark = " (default)" if port == default else ""
        print(f"  {i}. {port}{mark}")

    while True:
        raw = input("Choisis le numéro du port (Entrée=default): ").strip()
        if not raw:
            if default and default in ports:
                return default
            return ports[0]
        if raw.isdigit() and 1 <= int(raw) <= len(ports):
            return ports[int(raw) - 1]
        print("Choix invalide.")


def ensure_dependencies() -> None:
    missing = []
    try:
        import rustypot  # noqa: F401
    except Exception:
        missing.append("rustypot")

    try:
        import serial  # noqa: F401
    except Exception:
        missing.append("pyserial")

    if not missing:
        return

    print(f"Dépendances manquantes: {', '.join(missing)}")
    if not prompt_yes_no("Installer automatiquement via pip ?", default=True):
        raise SystemExit(1)

    req_file = ROOT / "requirements.txt"
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(req_file)]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        raise SystemExit("Installation des dépendances échouée.")


def ask_connected_hands() -> list[str]:
    print("\nQuelle(s) main(s) sont branchées sur le bus ?")
    print("  1. right")
    print("  2. left")
    print("  3. both")
    while True:
        choice = input("Choix [1-3]: ").strip()
        if choice == "1":
            return ["right"]
        if choice == "2":
            return ["left"]
        if choice == "3":
            return ["right", "left"]
        print("Choix invalide.")


def propose_mapping(found_ids: list[int], expected_ids: list[int]) -> dict[int, int]:
    count = min(len(found_ids), len(expected_ids))
    found_sorted = sorted(found_ids)[:count]
    expected = expected_ids[:count]
    return {old_id: new_id for old_id, new_id in zip(found_sorted, expected)}


def remap_ids_if_needed(controller: AHController, expected_ids: list[int], found_ids: list[int]) -> list[int]:
    expected_set = set(expected_ids)
    found_set = set(found_ids)

    if expected_set.issubset(found_set):
        print("IDs attendus déjà présents.")
        return found_ids

    print("\nIDs attendus manquants.")
    print(f"Trouvés: {sorted(found_set)}")
    print(f"Attendus: {sorted(expected_set)}")

    if found_ids and prompt_yes_no("Proposer une réattribution automatique des IDs ?", default=True):
        mapping = propose_mapping(found_ids, expected_ids)
        print(f"Mapping proposé: {mapping}")
        if prompt_yes_no("Appliquer ce mapping ?", default=True):
            scan_floor = min(expected_ids + found_ids + [1])
            scan_ceil = max(expected_ids + found_ids + [30])
            controller.write_id_mapping(mapping)
            time.sleep(0.4)
            rescanned = controller.scan_ids(min_id=scan_floor, max_id=scan_ceil)
            print(f"IDs après mapping: {rescanned}")
            return rescanned

    if prompt_yes_no("Veux-tu faire une réattribution manuelle (old->new) ?", default=True):
        manual: dict[int, int] = {}
        while True:
            raw_old = input("Ancien ID (Entrée pour finir): ").strip()
            if not raw_old:
                break
            raw_new = input("Nouvel ID: ").strip()
            if not raw_new:
                break
            if raw_old.isdigit() and raw_new.isdigit():
                manual[int(raw_old)] = int(raw_new)
            else:
                print("IDs invalides.")
        if manual:
            scan_floor = min(expected_ids + found_ids + list(manual.keys()) + [1])
            scan_ceil = max(expected_ids + found_ids + list(manual.values()) + [30])
            controller.write_id_mapping(manual)
            time.sleep(0.4)
            rescanned = controller.scan_ids(min_id=scan_floor, max_id=scan_ceil)
            print(f"IDs après mapping manuel: {rescanned}")
            return rescanned

    return found_ids


def calibrate_hand_middle_positions(controller: AHController, config: dict, hand_name: str) -> None:
    ids = hand_expected_ids(config, hand_name)
    print(f"\nCalibration de la main '{hand_name}'")
    print("Je mets les moteurs en mode libre (torque free).")
    controller.set_torque_many(ids, mode=3)
    input("Place la main en position milieu mécanique, puis appuie sur Entrée...")

    print("Lecture des positions courantes...")
    controller.set_torque_many(ids, mode=1)
    time.sleep(0.2)
    values = controller.read_many_deg(ids)
    middle = [round(values[motor_id], 2) for motor_id in ids]
    config["hands"][hand_name]["middle_pos_deg"] = middle

    print(f"Nouvelles middle_pos_deg ({hand_name}): {middle}")


def run_motion_validation(controller: AHController, config: dict, hands: list[str]) -> None:
    tester = SequentialHandTester(controller, config)

    for hand in hands:
        print(f"\nTest mouvement pour: {hand}")
        for attempt in range(1, 4):
            tester.test_hand(hand, cycles=1, pause=0.5)
            ok = prompt_yes_no("Ça marche correctement ?", default=True)
            if ok:
                print("Validation OK.")
                break

            print("Ajustement sécurité: réduction vitesse + amplitude.")
            config["safety"]["max_speed"] = max(2, int(config["safety"]["max_speed"]) - 1)
            config["safety"]["close_angle_deg"] = max(
                35, float(config["safety"]["close_angle_deg"]) - 10
            )
            config["safety"]["open_angle_deg"] = max(
                15, float(config["safety"]["open_angle_deg"]) - 5
            )

            if attempt == 3:
                print("Le test reste instable. Vérifie mécanique/alim/câblage puis relance.")


def main() -> int:
    print("=== AmazingHand Full Dashboard interactive ===")
    ensure_dependencies()

    config = load_config()

    ports = detect_serial_ports()
    if not ports:
        print("Aucun port série détecté. Branche la carte Waveshare et réessaie.")
        return 1

    default_port = str(config["serial"].get("port", ""))
    port = choose_port(ports, default=default_port)
    config["serial"]["port"] = port

    baud = int(config["serial"].get("baudrate", 1_000_000))
    timeout = float(config["serial"].get("timeout", 0.1))

    controller = AHController(serial_port=port, baudrate=baud, timeout=timeout)
    try:
        controller.connect()
    except SetupError as exc:
        print(f"Connexion impossible: {exc}")
        return 1

    scan_min = int(config["scan"]["min_id"])
    scan_max = int(config["scan"]["max_id"])
    found = controller.scan_ids(scan_min, scan_max)
    print(f"IDs détectés: {found}")

    hands = ask_connected_hands()
    expected: list[int] = []
    for hand in hands:
        expected.extend(hand_expected_ids(config, hand))

    found = remap_ids_if_needed(controller, expected_ids=expected, found_ids=found)

    for hand in hands:
        if prompt_yes_no(f"Calibrer les middle_pos pour '{hand}' ?", default=True):
            calibrate_hand_middle_positions(controller, config, hand)

    run_motion_validation(controller, config, hands)

    save_user_config(config)
    print("\nConfiguration sauvegardée dans config/user_config.json")
    print("Tu peux maintenant lancer:")
    print(f"  python {ROOT / 'scripts' / 'test_hands.py'} --port {port}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
