from __future__ import annotations

import time
from typing import Iterable, List

from .config import hand_expected_ids, hand_middle_positions
from .controller import AHController
from .motor_mapping import hand_targets_from_states


class SequentialHandTester:
    def __init__(self, controller: AHController, config: dict):
        self.controller = controller
        self.config = config

    def open_hand(self, hand_name: str, speed: int | None = None) -> None:
        speed = int(speed if speed is not None else self.config["safety"]["max_speed"])
        mapping = hand_targets_from_states(self.config, hand_name, ["open", "open", "open", "open"])

        for motor_id, target in zip(mapping["ids"], mapping["target_deg"]):
            self.controller.move_motor_deg(int(motor_id), float(target), speed=speed)
            time.sleep(0.01)

    def close_hand(self, hand_name: str, speed: int | None = None) -> None:
        speed = int(speed if speed is not None else self.config["safety"]["max_speed"])
        mapping = hand_targets_from_states(self.config, hand_name, ["close", "close", "close", "close"])

        for motor_id, target in zip(mapping["ids"], mapping["target_deg"]):
            self.controller.move_motor_deg(int(motor_id), float(target), speed=speed)
            time.sleep(0.01)

    def wiggle_index(self, hand_name: str, speed: int | None = None, loops: int = 2) -> None:
        ids = hand_expected_ids(self.config, hand_name)
        mids = hand_middle_positions(self.config, hand_name)
        speed = int(speed if speed is not None else self.config["safety"]["max_speed"])

        id1, id2 = ids[0], ids[1]
        m1, m2 = mids[0], mids[1]

        for _ in range(loops):
            self.controller.move_motor_deg(id1, m1 - 15, speed=speed)
            self.controller.move_motor_deg(id2, m2 + 45, speed=speed)
            time.sleep(0.35)
            self.controller.move_motor_deg(id1, m1 - 45, speed=speed)
            self.controller.move_motor_deg(id2, m2 + 15, speed=speed)
            time.sleep(0.35)

    def test_hand(self, hand_name: str, cycles: int = 1, pause: float = 0.5) -> None:
        # Validate both poses before energizing any motor.
        for pose in ("open", "close"):
            hand_targets_from_states(self.config, hand_name, [pose] * 4)
        ids = hand_expected_ids(self.config, hand_name)
        self.controller.set_torque_many(ids, mode=1)
        time.sleep(0.2)

        for _ in range(cycles):
            self.open_hand(hand_name)
            time.sleep(pause)
            self.close_hand(hand_name)
            time.sleep(max(1.0, pause))
            self.open_hand(hand_name)
            time.sleep(pause)
            self.wiggle_index(hand_name)
            time.sleep(pause)

    def test_hands_sequential(self, hands: Iterable[str], cycles: int = 1, pause: float = 0.5) -> List[str]:
        executed: List[str] = []
        for hand_name in hands:
            self.test_hand(hand_name=hand_name, cycles=cycles, pause=pause)
            executed.append(hand_name)
        return executed
