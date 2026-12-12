from __future__ import annotations

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from mysetup.arduino_bridge import ArduinoBridge
from mysetup.config import load_json, save_json
from mysetup.controller import AHController, SetupError
from mysetup.motor_mapping import hand_targets_from_states
from mysetup.sequential_test import SequentialHandTester


class MotionSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.controller = AHController("mock")
        self.device = Mock()
        self.controller._controller = self.device

    def test_bad_angle_never_writes_speed_or_position(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(angle=bad):
                with self.assertRaises(SetupError):
                    self.controller.move_motor_deg(1, bad)
                with self.assertRaises(SetupError):
                    self.controller.move_many_deg([1, 2], [20, bad])
                self.assertEqual(self.device.mock_calls, [])

    def test_duplicate_and_invalid_ids_fail_before_any_write(self) -> None:
        for ids in ([1, 1], [1, 0], [1, 254]):
            with self.assertRaises(SetupError):
                self.controller.move_many_deg(ids, [10, 20])
        self.assertEqual(self.device.mock_calls, [])

    def test_finite_angles_still_use_servo_limits(self) -> None:
        self.controller.move_many_deg([1, 2], iter([-180, 160]), speed=3)
        self.device.sync_write_goal_position.assert_called_once_with(
            [1, 2], [math.radians(-150), math.radians(150)]
        )

    def test_invalid_feedback_cannot_be_saved_as_a_position(self) -> None:
        self.device.read_present_position.return_value = [math.nan]
        with self.assertRaises(ValueError):
            self.controller.read_motor_deg(1)

    def test_bridge_does_not_send_invalid_angles(self) -> None:
        bridge = ArduinoBridge(transport="serial", target="mock", simulation=False)
        with patch.object(bridge, "send_command") as send:
            with self.assertRaises(ValueError):
                bridge.execute_action(action="servo", angle=math.nan)
            send.assert_not_called()

    def test_invalid_second_pose_does_not_enable_torque(self) -> None:
        hand = {"ids": list(range(1, 9)), "middle_pos_deg": [0] * 8}
        config = {"hands": {"right": hand}, "safety": {"close_angle_deg": math.nan}}
        with self.assertRaises(ValueError):
            SequentialHandTester(self.controller, config).test_hand("right")
        self.assertEqual(self.device.mock_calls, [])

    def test_invalid_calibration_rejects_the_whole_hand(self) -> None:
        hand = {"ids": list(range(1, 9)), "middle_pos_deg": [0] * 8}
        config = {"hands": {"right": hand}}
        for field in ("middle_pos_deg", "motor_direction"):
            with patch.dict(hand, {field: [0] * 7 + [math.nan]}):
                with self.assertRaises(ValueError):
                    hand_targets_from_states(config, "right", ["close"] * 4)


class CalibrationSaveTests(unittest.TestCase):
    def test_serialization_and_replace_failures_preserve_the_old_file(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            original = {"max_speed": 5}
            save_json(path, original)
            with self.assertRaises(ValueError):
                save_json(path, {"angle": math.nan})
            self.assertEqual(load_json(path), original)
            with patch.object(Path, "replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_json(path, {"max_speed": 1})
            self.assertEqual(load_json(path), original)
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
