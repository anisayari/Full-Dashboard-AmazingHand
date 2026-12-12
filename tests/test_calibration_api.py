import unittest
from copy import deepcopy
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

from api.app import (
    HandMotorTargetsRequest,
    HandUpdateRequest,
    SafetyUpdateRequest,
    state,
    update_hand,
    update_safety,
)


class CalibrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.original = deepcopy(state.config)
        config = patch.object(state, "config", deepcopy(self.original))
        config.start()
        self.addCleanup(config.stop)
        save = patch("api.app.save_user_config")
        self.save = save.start()
        self.addCleanup(save.stop)

    def test_invalid_last_field_does_not_apply_earlier_fields(self) -> None:
        with self.assertRaises(HTTPException):
            update_hand("right", HandUpdateRequest(ids=list(range(21, 29)), middle_pos_deg=[0]))
        self.save.assert_not_called()
        self.assertEqual(state.config, self.original)

    def test_duplicate_or_reserved_ids_are_refused(self) -> None:
        for ids in ([1] * 8, list(range(247, 255)), list(range(8))):
            with self.assertRaises(HTTPException):
                update_hand("right", HandUpdateRequest(ids=ids))
        self.save.assert_not_called()
        self.assertEqual(state.config, self.original)

    def test_nonfinite_values_are_refused_before_routing(self) -> None:
        with self.assertRaises(ValidationError):
            HandMotorTargetsRequest(target_deg=[0] * 7 + ["NaN"])
        with self.assertRaises(ValidationError):
            SafetyUpdateRequest(close_angle_deg="Infinity")
        with self.assertRaises(ValidationError):
            HandUpdateRequest(middle_pos_deg=[float("-inf")] * 8)

    def test_write_failures_leave_the_previous_settings_in_memory(self) -> None:
        self.save.side_effect = OSError("write failed")
        with self.assertRaises(OSError):
            update_safety(SafetyUpdateRequest(open_angle_deg=43))
        with self.assertRaises(OSError):
            update_hand("right", HandUpdateRequest(ids=list(range(21, 29))))
        self.assertEqual(state.config, self.original)


if __name__ == "__main__":
    unittest.main()
